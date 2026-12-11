//! Zero-copy [`PageDecoder`] over [`FrsePage`]: full-block (`all`, `all_into`), contiguous range
//! (`range`, `append_range`), gather (`indices`, `mask`, `mask_range`), and `O(1)` single-row
//! (`row`, `row_into`) decoding using 64-row stack-unpacked `IndexedPackedU32` offsets and safe
//! stack-tail SIMD without `+64B` wire padding.

use std::ops::Range;

use fearless_simd::{Level, dispatch};

use super::{
    FramedPrefixView, FrsePage, PageValidity, ParsedRadixMeta, PrefixCursor, RadixGroupCtx,
    RadixPayloadView, RawPayloadView, SymbolPayloadView, compute_radix_group_spans,
    with_optional_page_symbol_table, with_page_radix_exceptions, with_page_symbol_table,
};
use crate::ResidualMode;
use crate::block::anchor_view::{AnchorView, FlatAnchorView};
use crate::block::layout::{
    AnchorEncoding, PrefixLayout, ResidualLayout, SectionSpan, ValidatedLayout,
};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
use crate::errors::FrseError;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, BYTE_BIT_MASK, BYTE_SHIFT, is_valid_bit,
    word_tail_mask,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::PACKED_GROUP_SIZE;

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
        let range_bytes = self.range_byte_len(range.clone());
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

        decode_indices_hoisted(self.page, row_ids, output, row_offsets)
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
        let required_words = range_len.div_ceil(BITMAP_WORD_BITS);
        if selection_mask.len() < required_words {
            return Err(FrseError::buffer_too_small(required_words as u64));
        }
        let mut all_selected = true;
        let mut selected_count = 0usize;
        for (word_idx, &word) in selection_mask.iter().take(required_words).enumerate() {
            let count = (range_len - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let tail = word_tail_mask(count);
            let masked = word & tail;
            if masked != tail {
                all_selected = false;
            }
            selected_count += masked.count_ones() as usize;
        }
        if all_selected {
            return self.range(range, output, row_offsets);
        }
        let mut selected_ids = Vec::with_capacity(selected_count);
        for (word_idx, &word) in selection_mask.iter().take(required_words).enumerate() {
            let count = (range_len - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mut bits = word & word_tail_mask(count);
            let base = range.start + narrow::<u32, _>(word_idx * BITMAP_WORD_BITS);
            while bits != 0 {
                let bit = bits.trailing_zeros();
                selected_ids.push(base + bit);
                bits &= bits - 1;
            }
        }
        self.indices(&selected_ids, output, row_offsets)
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
        let len = self.page.rows().byte_len(row_id)? as usize;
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
        let len = self.page.rows().byte_len(row_id)?;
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
        output.clear();
        let len = (range.end - range.start) as usize;
        if len == 0 {
            return Ok(false);
        }
        match self.page.page_validity() {
            PageValidity::AllValid => Ok(false),
            PageValidity::AllNull => {
                output.resize(len.div_ceil(8), 0);
                Ok(true)
            }
            PageValidity::Bitmap(src) => {
                output.resize(len.div_ceil(8), 0);
                let mut any_null = false;
                for i in 0..len {
                    if is_valid_bit(Some(src), range.start as usize + i) {
                        output[i >> BYTE_SHIFT] |= 1u8 << (i & BYTE_BIT_MASK);
                    } else {
                        any_null = true;
                    }
                }
                if !any_null {
                    output.clear();
                }
                Ok(any_null)
            }
        }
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
        output.clear();
        if row_ids.is_empty() {
            return Ok(false);
        }
        match self.page.page_validity() {
            PageValidity::AllValid => Ok(false),
            PageValidity::AllNull => {
                output.resize(row_ids.len().div_ceil(8), 0);
                Ok(true)
            }
            PageValidity::Bitmap(src) => {
                output.resize(row_ids.len().div_ceil(8), 0);
                let mut any_null = false;
                for (i, &id) in row_ids.iter().enumerate() {
                    if is_valid_bit(Some(src), id as usize) {
                        output[i >> BYTE_SHIFT] |= 1u8 << (i & BYTE_BIT_MASK);
                    } else {
                        any_null = true;
                    }
                }
                if !any_null {
                    output.clear();
                }
                Ok(any_null)
            }
        }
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
        let required_words = row_count.div_ceil(BITMAP_WORD_BITS);
        if selection_mask.len() < required_words {
            return Err(FrseError::buffer_too_small(required_words as u64));
        }
        output.clear();
        let validity = self.page.page_validity();
        if matches!(validity, PageValidity::AllValid) {
            return Ok(false);
        }
        let mut selected_count = 0usize;
        for (word_idx, &word) in selection_mask.iter().take(required_words).enumerate() {
            let count = (row_count - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            selected_count += (word & word_tail_mask(count)).count_ones() as usize;
        }
        if selected_count == 0 {
            return Ok(false);
        }
        if matches!(validity, PageValidity::AllNull) {
            output.resize(selected_count.div_ceil(8), 0);
            return Ok(true);
        }
        let PageValidity::Bitmap(src) = validity else {
            unreachable!()
        };
        output.resize(selected_count.div_ceil(8), 0);
        let mut out_idx = 0usize;
        let mut any_null = false;
        for (word_idx, &word) in selection_mask.iter().take(required_words).enumerate() {
            let count = (row_count - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mut bits = word & word_tail_mask(count);
            let base = word_idx * BITMAP_WORD_BITS;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                if is_valid_bit(Some(src), base + bit) {
                    output[out_idx >> BYTE_SHIFT] |= 1u8 << (out_idx & BYTE_BIT_MASK);
                } else {
                    any_null = true;
                }
                out_idx += 1;
                bits &= bits - 1;
            }
        }
        if !any_null {
            output.clear();
        }
        Ok(any_null)
    }

    // ============================================================================================
    // Internal decode kernels
    // ============================================================================================

    fn range_byte_len(&self, range: Range<u32>) -> usize {
        if range.start == 0 && range.end == self.page.row_count() {
            return self.page.total_raw_bytes() as usize;
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let anchor_view = AnchorView::open_trusted(
                    header.anchor_encoding(),
                    anchors.slice(self.page.bytes),
                    symbol_table.map(|s| s.slice(self.page.bytes)),
                )
                .expect("trusted anchors");
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    anchor_view.len(),
                )
                .expect("trusted ids");
                let range_len = (range.end - range.start) as usize;
                let mut dict_lens = Vec::new();
                let use_table =
                    anchor_view.as_flat().is_none() && range_len >= anchor_view.len() as usize;
                if use_table {
                    anchor_view.materialize_lens(&mut dict_lens);
                }
                let mut total = 0usize;
                let mut row = range.start as usize;
                let end = range.end as usize;
                let mut id_buf = [0u32; MINI_BLOCK_ROWS];
                while row < end {
                    let g = row >> 6;
                    let lane = row & 63;
                    let glen = ids_view.unpack_group(g, &mut id_buf);
                    let take = (glen - lane).min(end - row);
                    for &id in &id_buf[lane..lane + take] {
                        let entry_len = if use_table {
                            dict_lens[id as usize]
                        } else {
                            anchor_view.entry_len(id)
                        };
                        total += entry_len as usize;
                    }
                    row += take;
                }
                total
            }
            ValidatedLayout::Framed {
                header, row_lens, ..
            } => {
                let row_lens = IndexedPackedU32::open_trusted(
                    row_lens.slice(self.page.bytes),
                    header.num_rows,
                )
                .expect("trusted row_lens");
                (row_lens.offset_at(range.end as usize) - row_lens.offset_at(range.start as usize))
                    as usize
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
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                symbol_table,
                anchors,
                ids,
                ..
            } => Ok(decode_whole_dictionary_range(
                self.page,
                header.anchor_encoding(),
                symbol_table,
                anchors,
                ids,
                range,
                output,
                row_offsets,
            )),
            ValidatedLayout::Framed {
                header,
                prefix,
                row_lens,
                residuals,
                ..
            } => decode_framed_range(
                self.page,
                header.num_rows,
                prefix,
                row_lens,
                residuals,
                range,
                output,
                row_offsets,
            ),
        }
    }

    pub(super) fn decode_valid_row_into(&self, row_id: usize, target: &mut [u8]) {
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let anchor_view = AnchorView::open_trusted(
                    header.anchor_encoding(),
                    anchors.slice(self.page.bytes),
                    symbol_table.map(|s| s.slice(self.page.bytes)),
                )
                .expect("trusted anchors");
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    anchor_view.len(),
                )
                .expect("trusted ids");
                let dict_id = ids_view.id_at(row_id);
                if let Some(flat) = anchor_view.as_flat() {
                    target.copy_from_slice(flat.entry(dict_id));
                } else {
                    let mut scratch = Vec::new();
                    anchor_view.entry_into(dict_id, &mut scratch);
                    target.copy_from_slice(&scratch);
                }
            }
            ValidatedLayout::Framed {
                header,
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                let prefix_view =
                    FramedPrefixView::open_trusted(prefix, self.page.bytes, header.num_rows);
                let plen = prefix_view.row_prefix_len(row_id);
                if plen > 0 {
                    let mut pfx_cursor = PrefixCursor::new();
                    let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, None);
                    target[..plen].copy_from_slice(pfx);
                }
                let res_target = &mut target[plen..];
                if res_target.is_empty() {
                    return;
                }
                let row_lens = IndexedPackedU32::open_trusted(
                    row_lens.slice(self.page.bytes),
                    header.num_rows,
                )
                .expect("trusted row_lens");
                decode_valid_framed_residual(
                    self.page,
                    row_id,
                    row_lens,
                    prefix_view,
                    residuals,
                    res_target,
                );
            }
        }
    }
}

fn decode_valid_framed_residual(
    page: FrsePage<'_>,
    row_id: usize,
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    residuals: ResidualLayout,
    res_target: &mut [u8],
) {
    let num_rows = page.row_count();
    match residuals {
        ResidualLayout::Empty => {}
        ResidualLayout::Raw { payload } => {
            let raw_view =
                RawPayloadView::open_trusted(prefix_view, payload.slice(page.bytes), num_rows)
                    .expect("trusted raw payload");
            let off = raw_view.row_offset(row_lens, prefix_view, row_id);
            res_target.copy_from_slice(&raw_view.payload[off..off + res_target.len()]);
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)
                .expect("trusted symbol payload");
            let tok_start = sym_view.tok_counts.offset_at(row_id) as usize;
            let tok_len = sym_view.tok_counts.value_at(row_id) as usize;
            with_page_symbol_table(symbol_table.slice(page.bytes), |table| {
                let _ = table.decode_random_access_tokens::<true>(
                    sym_view.stream,
                    tok_start..tok_start + tok_len,
                    res_target,
                );
            });
        }
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => decode_valid_radix_row(
            page,
            row_id,
            row_lens,
            prefix_view,
            mode,
            meta,
            exceptions,
            payload,
            res_target,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-row radix decode helper"
)]
fn decode_valid_radix_row(
    page: FrsePage<'_>,
    row_id: usize,
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    res_target: &mut [u8],
) {
    let num_rows = page.row_count();
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes)).expect("trusted meta");
    let radix_view =
        RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows).expect("trusted radix");
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        if let Some(raw_exc) = exc.and_then(|e| e.get(narrow(row_id))) {
            res_target.copy_from_slice(raw_exc);
            return;
        }
        let group_index = row_id >> BITMAP_WORD_SHIFT;
        let lane = row_id & BITMAP_WORD_MASK;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let glen = row_lens.unpack_group(group_index, &mut rlen_buf);
        prefix_view.unpack_group_prefix_lens(group_index, glen, &mut plen_buf);
        for i in 0..glen {
            res_lens[i] = rlen_buf[i] - plen_buf[i];
        }
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        compute_radix_group_spans(
            RadixGroupCtx {
                radix_view,
                meta: &parsed_meta,
                exceptions: exc,
                validity: page.page_validity(),
                row_count: num_rows as usize,
            },
            group_index,
            &res_lens,
            &mut spans,
        );
        let (pstart, pend) = spans[lane];
        decode_radix_row_scalar(&parsed_meta, &radix_view.payload[pstart..pend], res_target);
    })
    .expect("trusted radix exceptions");
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal WholeDictionary range decoder"
)]
fn decode_whole_dictionary_range(
    page: FrsePage<'_>,
    encoding: AnchorEncoding,
    symbol_table: Option<SectionSpan>,
    anchors_span: SectionSpan,
    ids_span: SectionSpan,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    let anchors = AnchorView::open_trusted(
        encoding,
        anchors_span.slice(page.bytes),
        symbol_table.map(|s| s.slice(page.bytes)),
    )
    .expect("trusted anchors");
    let ids =
        MiniBlockIdsView::open_trusted(ids_span.slice(page.bytes), page.row_count(), anchors.len())
            .expect("trusted ids");
    if let Some(flat) = anchors.as_flat() {
        return match flat.fast_copy_width() {
            16 => decode_whole_dictionary_range_width::<16>(flat, ids, range, output, row_offsets),
            32 => decode_whole_dictionary_range_width::<32>(flat, ids, range, output, row_offsets),
            _ => decode_whole_dictionary_range_width::<64>(flat, ids, range, output, row_offsets),
        };
    }

    let range_len = (range.end - range.start) as usize;
    let materialize_threshold = (anchors.len() as usize / 2).max(16);
    if range_len >= materialize_threshold {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        anchors.materialize_all(&mut dict_data, &mut dict_offsets);
        let mut write_off = 0usize;
        let mut out_row = 0usize;
        let mut row = range.start as usize;
        let end = range.end as usize;
        let mut id_buf = [0u32; MINI_BLOCK_ROWS];
        while row < end {
            let group_index = row >> 6;
            let lane = row & 63;
            let group_len = ids.unpack_group(group_index, &mut id_buf);
            let take = (group_len - lane).min(end - row);
            for &id in &id_buf[lane..lane + take] {
                let s = dict_offsets[id as usize] as usize;
                let e = dict_offsets[id as usize + 1] as usize;
                let entry_len = e - s;
                output[write_off..write_off + entry_len].copy_from_slice(&dict_data[s..e]);
                write_off += entry_len;
                out_row += 1;
                row_offsets[out_row] = narrow(write_off);
            }
            row += take;
        }
        return narrow(write_off);
    }

    let mut scratch = Vec::new();
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start as usize;
    let end = range.end as usize;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    while row < end {
        let group_index = row >> 6;
        let lane = row & 63;
        let group_len = ids.unpack_group(group_index, &mut id_buf);
        let take = (group_len - lane).min(end - row);
        for &id in &id_buf[lane..lane + take] {
            anchors.entry_into(id, &mut scratch);
            output[write_off..write_off + scratch.len()].copy_from_slice(&scratch);
            write_off += scratch.len();
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

fn decode_whole_dictionary_range_width<const WIDTH: usize>(
    anchors: FlatAnchorView<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    dispatch!(Level::new(), simd => {
        let mut write_off = 0u32;
        let mut out_row = 0usize;
        let mut row = range.start as usize;
        let end = range.end as usize;
        let mut id_buf = [0u32; MINI_BLOCK_ROWS];
        while row < end {
            let group_index = row >> 6;
            let lane = row & 63;
            let group_len = ids.unpack_group(group_index, &mut id_buf);
            let take = (group_len - lane).min(end - row);
            for &id in &id_buf[lane..lane + take] {
                write_off = anchors.copy_entry_simd::<_, WIDTH>(simd, id, output, write_off);
                out_row += 1;
                row_offsets[out_row] = write_off;
            }
            row += take;
        }
        write_off
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal framed range decoder sharing layout parts"
)]
fn decode_framed_range(
    page: FrsePage<'_>,
    num_rows: u32,
    prefix_layout: Option<PrefixLayout>,
    row_lens_span: SectionSpan,
    residuals: ResidualLayout,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> Result<u32, FrseError> {
    let row_lens = IndexedPackedU32::open_trusted(row_lens_span.slice(page.bytes), num_rows)?;
    let prefix_view = FramedPrefixView::open_trusted(prefix_layout, page.bytes, num_rows);
    let range_usize = (range.start as usize)..(range.end as usize);

    // Fast path for Direct + Raw: single contiguous memcpy + prefix-sum offsets.
    if matches!(prefix_view, FramedPrefixView::Direct)
        && let ResidualLayout::Raw { payload } = residuals
    {
        return Ok(decode_direct_raw_range(
            payload.slice(page.bytes),
            row_lens,
            range_usize,
            output,
            row_offsets,
        ));
    }

    match residuals {
        ResidualLayout::Empty => Ok(decode_empty_residual_range(
            row_lens,
            prefix_view,
            range_usize,
            output,
            row_offsets,
        )),
        ResidualLayout::Raw { payload } => {
            let raw_view =
                RawPayloadView::open_trusted(prefix_view, payload.slice(page.bytes), num_rows)?;
            Ok(decode_prefixed_raw_range(
                raw_view,
                row_lens,
                prefix_view,
                range_usize,
                output,
                row_offsets,
            ))
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
            Ok(decode_symbol_range(
                symbol_table.slice(page.bytes),
                sym_view,
                row_lens,
                prefix_view,
                range_usize,
                output,
                row_offsets,
            ))
        }
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => decode_framed_radix_range(
            page,
            num_rows,
            mode,
            meta,
            exceptions,
            payload,
            row_lens,
            prefix_view,
            range_usize,
            output,
            row_offsets,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal framed radix range decoder sharing layout parts"
)]
fn decode_framed_radix_range(
    page: FrsePage<'_>,
    num_rows: u32,
    mode: ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> Result<u32, FrseError> {
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        decode_radix_range(
            RadixGroupCtx {
                radix_view,
                meta: &parsed_meta,
                exceptions: exc,
                validity: page.page_validity(),
                row_count: num_rows as usize,
            },
            row_lens,
            prefix_view,
            range,
            output,
            row_offsets,
        )
    })
}

fn decode_empty_residual_range(
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        let mut write_off = 0usize;
        let mut out_row = 0usize;
        let mut row = range.start;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        while row < range.end {
            let g = row >> 6;
            let lane = row & 63;
            let glen = row_lens.unpack_group(g, &mut rlen_buf);
            let take = (glen - lane).min(range.end - row);
            for offset in 0..take {
                let plen = rlen_buf[lane + offset] as usize;
                if plen > 0 {
                    let pfx = pfx_cursor.row_prefix(prefix_view, row + offset, plen, sym_table);
                    output[write_off..write_off + plen].copy_from_slice(pfx);
                    write_off += plen;
                }
                out_row += 1;
                row_offsets[out_row] = narrow(write_off);
            }
            row += take;
        }
        narrow(write_off)
    })
}

fn decode_direct_raw_range(
    raw: &[u8],
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    let raw_start = row_lens.offset_at(range.start) as usize;
    let raw_end = row_lens.offset_at(range.end) as usize;
    output[..raw_end - raw_start].copy_from_slice(&raw[raw_start..raw_end]);
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    let mut row = range.start;
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut len_buf);
        let take = (glen - lane).min(range.end - row);
        for &rlen in &len_buf[lane..lane + take] {
            write_off += rlen;
            out_row += 1;
            row_offsets[out_row] = write_off;
        }
        row += take;
    }
    write_off
}

fn decode_prefixed_raw_range(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        let raw = raw_view.payload;
        let mut raw_pos = raw_view.row_offset(row_lens, prefix_view, range.start);
        let mut write_off = 0usize;
        let mut out_row = 0usize;
        let mut row = range.start;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        while row < range.end {
            let g = row >> 6;
            let lane = row & 63;
            let glen = row_lens.unpack_group(g, &mut rlen_buf);
            prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            let take = (glen - lane).min(range.end - row);
            for offset in 0..take {
                let row_id = row + offset;
                let rlen = rlen_buf[lane + offset] as usize;
                let plen = plen_buf[lane + offset] as usize;
                let res_len = rlen - plen;
                if plen > 0 {
                    let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, sym_table);
                    output[write_off..write_off + plen].copy_from_slice(pfx);
                    write_off += plen;
                }
                if res_len > 0 {
                    output[write_off..write_off + res_len]
                        .copy_from_slice(&raw[raw_pos..raw_pos + res_len]);
                    raw_pos += res_len;
                    write_off += res_len;
                }
                out_row += 1;
                row_offsets[out_row] = narrow(write_off);
            }
            row += take;
        }
        narrow(write_off)
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal SIMD symbol range decoder"
)]
fn decode_symbol_range(
    symbol_table_section: &[u8],
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    if matches!(prefix_view, FramedPrefixView::Direct) {
        return decode_direct_symbol_range(
            symbol_table_section,
            sym_view,
            row_lens,
            range,
            output,
            row_offsets,
        );
    }
    with_page_symbol_table(symbol_table_section, |table| {
        dispatch!(Level::new(), simd => {
            let mut write_off = 0usize;
            let mut out_row = 0usize;
            let mut row = range.start;
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
            let mut pfx_cursor = PrefixCursor::new();
            while row < range.end {
                let g = row >> 6;
                let lane = row & 63;
                let glen = row_lens.unpack_group(g, &mut rlen_buf);
                prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
                let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
                let mut tok_pos = sym_view.tok_counts.group_cum(g) as usize;
                for &c in &tcnt_buf[..lane] {
                    tok_pos += c as usize;
                }
                let take = (glen - lane).min(range.end - row);
                for offset in 0..take {
                    let row_id = row + offset;
                    let rlen = rlen_buf[lane + offset] as usize;
                    let plen = plen_buf[lane + offset] as usize;
                    let res_len = rlen - plen;
                    let tcnt = tcnt_buf[lane + offset] as usize;
                    if plen > 0 {
                        let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, Some(table));
                        output[write_off..write_off + plen].copy_from_slice(pfx);
                        write_off += plen;
                    }
                    if res_len > 0 {
                        table.decode_tokens_simd(
                            simd,
                            sym_view.stream,
                            tok_pos..tok_pos + tcnt,
                            &mut output[write_off..],
                        );
                        write_off += res_len;
                    }
                    tok_pos += tcnt;
                    out_row += 1;
                    row_offsets[out_row] = narrow(write_off);
                }
                row += take;
            }
            narrow(write_off)
        })
    })
}

fn decode_direct_symbol_range(
    symbol_table_section: &[u8],
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    let mut write_off = 0u32;
    let mut out_row = 0usize;
    let mut row = range.start;
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut len_buf);
        let take = (glen - lane).min(range.end - row);
        for &rlen in &len_buf[lane..lane + take] {
            write_off += rlen;
            out_row += 1;
            row_offsets[out_row] = write_off;
        }
        row += take;
    }
    let total_out = write_off as usize;
    if total_out == 0 {
        return 0;
    }
    let row_count = range.end - range.start;
    let tok_start = sym_view.tok_counts.offset_at(range.start) as usize;
    let tok_end = sym_view.tok_counts.offset_at(range.end) as usize;
    with_page_symbol_table(symbol_table_section, |table| {
        dispatch!(Level::new(), simd => {
            if row_count >= 16 && total_out >= 512 {
                let q1 = row_count / 4;
                let q2 = row_count / 2;
                let q3 = (row_count * 3) / 4;
                let o1 = row_offsets[q1] as usize;
                let o2 = row_offsets[q2] as usize;
                let o3 = row_offsets[q3] as usize;
                let t1 = sym_view.tok_counts.offset_at(range.start + q1) as usize;
                let t2 = sym_view.tok_counts.offset_at(range.start + q2) as usize;
                let t3 = sym_view.tok_counts.offset_at(range.start + q3) as usize;
                let (first_half, second_half) = output[..total_out].split_at_mut(o2);
                let (out0, out1) = first_half.split_at_mut(o1);
                let (out2, out3) = second_half.split_at_mut(o3 - o2);
                table.decode_four_quarter(
                    simd,
                    sym_view.stream,
                    [
                        (tok_start..t1, out0),
                        (t1..t2, out1),
                        (t2..t3, out2),
                        (t3..tok_end, out3),
                    ],
                );
            } else {
                table.decode_tokens_simd(
                    simd,
                    sym_view.stream,
                    tok_start..tok_end,
                    &mut output[..total_out],
                );
            }
        });
    });
    write_off
}

fn decode_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        dispatch!(Level::new(), simd => {
            let regs = RadixRegs::load(simd, ctx.meta);
            let mut write_off = 0usize;
            let mut out_row = 0usize;
            let mut row = range.start;
            let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
            let mut res_lens = [0u32; PACKED_GROUP_SIZE];
            let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
            let mut pfx_cursor = PrefixCursor::new();

            while row < range.end {
                let g = row >> 6;
                let lane = row & 63;
                let glen = row_lens.unpack_group(g, &mut rlen_buf);
                prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
                for i in 0..glen {
                    res_lens[i] = rlen_buf[i] - plen_buf[i];
                }
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
                let take = (glen - lane).min(range.end - row);
                for offset in 0..take {
                    let row_id = row + offset;
                    let idx = lane + offset;
                    let plen = plen_buf[idx] as usize;
                    let res_len = res_lens[idx] as usize;
                    if plen > 0 {
                        let pfx = pfx_cursor.row_prefix(prefix_view, row_id, plen, sym_table);
                        output[write_off..write_off + plen].copy_from_slice(pfx);
                        write_off += plen;
                    }
                    if res_len > 0 {
                        decode_radix_row_dispatch(
                            simd,
                            ctx,
                            &regs,
                            row_id,
                            spans[idx],
                            res_len,
                            &mut output[write_off..],
                        );
                        write_off += res_len;
                    }
                    out_row += 1;
                    row_offsets[out_row] = narrow(write_off);
                }
                row += take;
            }
            narrow(write_off)
        })
    })
}

enum RadixRegs<S: fearless_simd::Simd> {
    Nibble16(NibbleSimdRegisters<S>),
    SkeletonNibble16 {
        nibble: NibbleSimdRegisters<S>,
        skel: SkeletonSimdRegisters<S>,
    },
    Radix64(Radix64SimdRegisters<S>),
}

impl<S: fearless_simd::Simd> RadixRegs<S> {
    fn load(simd: S, meta: &ParsedRadixMeta) -> Self {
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
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-row SIMD/scalar radix dispatcher"
)]
#[inline(always)]
fn decode_radix_row_dispatch<S: fearless_simd::Simd>(
    simd: S,
    ctx: RadixGroupCtx<'_>,
    regs: &RadixRegs<S>,
    row_id: usize,
    (pstart, pend): (usize, usize),
    res_len: usize,
    target: &mut [u8],
) {
    if pstart == pend {
        if let Some(raw_exc) = ctx.exceptions.and_then(|e| e.get(narrow(row_id))) {
            target[..raw_exc.len()].copy_from_slice(raw_exc);
        }
        return;
    }
    if pstart + 64 <= ctx.radix_view.payload.len() && res_len + 64 <= target.len() {
        match (regs, ctx.meta) {
            (&RadixRegs::Nibble16(nibble), _) => {
                decode_nibble16_simd(
                    simd,
                    &ctx.radix_view.payload[pstart..],
                    res_len,
                    nibble,
                    target,
                );
            }
            (&RadixRegs::Radix64(r64), ParsedRadixMeta::Radix64 { alphabet }) => {
                decode_radix64_simd(
                    ctx.radix_view.payload,
                    pstart..pend,
                    res_len,
                    r64,
                    alphabet,
                    target,
                );
            }
            (
                &RadixRegs::SkeletonNibble16 { nibble, skel },
                ParsedRadixMeta::SkeletonNibble16 { skeleton, .. },
            ) => {
                skeleton.decode_row_simd(
                    simd,
                    &ctx.radix_view.payload[pstart..],
                    nibble,
                    skel,
                    target,
                );
            }
            _ => unreachable!("RadixRegs::load always matches ctx.meta"),
        }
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

#[inline(always)]
fn checked_next_offset(current: usize, add: usize) -> Result<u32, FrseError> {
    current
        .checked_add(add)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(FrseError::OffsetOverflow {
            detail: "gathered output length exceeds u32::MAX",
        })
}

/// Hoisted gather-decoder for `PageDecoder::indices` and `PageDecoder::mask_range`:
/// opens page sections once, caches the last unpacked 64-row group, and decodes directly into
/// `output` without per-row `row_scratch` double-copying.
fn decode_indices_hoisted(
    page: FrsePage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let validity = page.page_validity();
    match page.layout {
        ValidatedLayout::WholeDictionary {
            header,
            symbol_table,
            anchors,
            ids,
            ..
        } => decode_indices_whole_dict(
            page.bytes,
            validity,
            header.anchor_encoding(),
            symbol_table,
            header.num_rows,
            anchors,
            ids,
            row_ids,
            output,
            row_offsets,
        ),
        ValidatedLayout::Framed {
            header,
            prefix,
            row_lens,
            residuals,
            ..
        } => decode_indices_framed(
            page.bytes,
            validity,
            header.num_rows,
            prefix,
            row_lens,
            residuals,
            row_ids,
            output,
            row_offsets,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted WholeDictionary gather decoder"
)]
fn decode_indices_whole_dict(
    bytes: &[u8],
    validity: PageValidity<'_>,
    encoding: AnchorEncoding,
    symbol_table: Option<SectionSpan>,
    num_rows: u32,
    anchors: SectionSpan,
    ids: SectionSpan,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let anchor_view = AnchorView::open_trusted(
        encoding,
        anchors.slice(bytes),
        symbol_table.map(|s| s.slice(bytes)),
    )?;
    let ids_view = MiniBlockIdsView::open_trusted(ids.slice(bytes), num_rows, anchor_view.len())?;
    let mut cached_group = usize::MAX;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    if let Some(flat) = anchor_view.as_flat() {
        for &id in row_ids {
            let row_idx = id as usize;
            if !is_row_valid_fast(validity, row_idx) {
                row_offsets.push(narrow(output.len()));
                continue;
            }
            let g = row_idx >> 6;
            if g != cached_group {
                let _ = ids_view.unpack_group(g, &mut id_buf);
                cached_group = g;
            }
            let entry = flat.entry(id_buf[row_idx & 63]);
            let next = checked_next_offset(output.len(), entry.len())?;
            output.extend_from_slice(entry);
            row_offsets.push(next);
        }
        return Ok(());
    }
    let materialize_threshold = (anchor_view.len() as usize / 2).max(32);
    if row_ids.len() >= materialize_threshold {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        anchor_view.materialize_all(&mut dict_data, &mut dict_offsets);
        for &id in row_ids {
            let row_idx = id as usize;
            if !is_row_valid_fast(validity, row_idx) {
                row_offsets.push(narrow(output.len()));
                continue;
            }
            let g = row_idx >> 6;
            if g != cached_group {
                let _ = ids_view.unpack_group(g, &mut id_buf);
                cached_group = g;
            }
            let dict_id = id_buf[row_idx & 63] as usize;
            let entry =
                &dict_data[dict_offsets[dict_id] as usize..dict_offsets[dict_id + 1] as usize];
            let next = checked_next_offset(output.len(), entry.len())?;
            output.extend_from_slice(entry);
            row_offsets.push(next);
        }
        return Ok(());
    }
    let mut scratch = Vec::new();
    for &id in row_ids {
        let row_idx = id as usize;
        if !is_row_valid_fast(validity, row_idx) {
            row_offsets.push(narrow(output.len()));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_group {
            let _ = ids_view.unpack_group(g, &mut id_buf);
            cached_group = g;
        }
        anchor_view.entry_into(id_buf[row_idx & 63], &mut scratch);
        let next = checked_next_offset(output.len(), scratch.len())?;
        output.extend_from_slice(&scratch);
        row_offsets.push(next);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted Framed gather decoder"
)]
fn decode_indices_framed(
    bytes: &[u8],
    validity: PageValidity<'_>,
    num_rows: u32,
    prefix: Option<PrefixLayout>,
    row_lens: SectionSpan,
    residuals: ResidualLayout,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let lens = IndexedPackedU32::open_trusted(row_lens.slice(bytes), num_rows)?;
    let prefix_view = FramedPrefixView::open_trusted(prefix, bytes, num_rows);
    match residuals {
        ResidualLayout::Empty => {
            decode_indices_empty(validity, lens, prefix_view, row_ids, output, row_offsets)
        }
        ResidualLayout::Raw { payload } => {
            let raw_view =
                RawPayloadView::open_trusted(prefix_view, payload.slice(bytes), num_rows)?;
            decode_indices_raw(
                validity,
                lens,
                prefix_view,
                raw_view,
                row_ids,
                output,
                row_offsets,
            )
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let sym_view = SymbolPayloadView::open_trusted(payload.slice(bytes), num_rows)?;
            with_page_symbol_table(symbol_table.slice(bytes), |table| {
                decode_indices_symbol(
                    validity,
                    lens,
                    prefix_view,
                    sym_view,
                    table,
                    row_ids,
                    output,
                    row_offsets,
                )
            })
        }
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => {
            let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(bytes))?;
            let radix_view = RadixPayloadView::open_trusted(payload.slice(bytes), num_rows)?;
            with_page_radix_exceptions(exceptions, bytes, num_rows as usize, |exc| {
                decode_indices_radix(
                    RadixGroupCtx {
                        radix_view,
                        meta: &parsed_meta,
                        exceptions: exc,
                        validity,
                        row_count: num_rows as usize,
                    },
                    lens,
                    prefix_view,
                    row_ids,
                    output,
                    row_offsets,
                )
            })?
        }
    }
}

#[inline(always)]
fn is_row_valid_fast(validity: PageValidity<'_>, row_idx: usize) -> bool {
    match validity {
        PageValidity::AllValid => true,
        PageValidity::AllNull => false,
        PageValidity::Bitmap(bitmap) => is_valid_bit(Some(bitmap), row_idx),
    }
}

fn decode_indices_empty(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        let mut cached_group = usize::MAX;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        for &id in row_ids {
            let row_idx = id as usize;
            if !is_row_valid_fast(validity, row_idx) {
                row_offsets.push(narrow(output.len()));
                continue;
            }
            let g = row_idx >> 6;
            if g != cached_group {
                let _ = lens.unpack_group(g, &mut rlen_buf);
                cached_group = g;
            }
            let plen = rlen_buf[row_idx & 63] as usize;
            let next = checked_next_offset(output.len(), plen)?;
            if plen > 0 {
                output.extend_from_slice(pfx_cursor.row_prefix(
                    prefix_view,
                    row_idx,
                    plen,
                    sym_table,
                ));
            }
            row_offsets.push(next);
        }
        Ok(())
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted Raw gather decoder"
)]
fn decode_indices_raw(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    raw_view: RawPayloadView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        let mut cached_group = usize::MAX;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut raw_offs = [0usize; PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        for &id in row_ids {
            let row_idx = id as usize;
            if !is_row_valid_fast(validity, row_idx) {
                row_offsets.push(narrow(output.len()));
                continue;
            }
            let g = row_idx >> 6;
            if g != cached_group {
                let glen = lens.unpack_group(g, &mut rlen_buf);
                prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
                let mut pos = match prefix_view {
                    FramedPrefixView::Direct => lens.group_cum(g) as usize,
                    FramedPrefixView::Stride8 { prefix_lens, .. } => {
                        (lens.group_cum(g) - prefix_lens.group_cum(g)) as usize
                    }
                    FramedPrefixView::PrefixDict { .. } => raw_view.group_raw_offset(g),
                };
                for lane in 0..glen {
                    raw_offs[lane] = pos;
                    pos += (rlen_buf[lane] - plen_buf[lane]) as usize;
                }
                cached_group = g;
            }
            let lane = row_idx & 63;
            let rlen = rlen_buf[lane] as usize;
            let plen = plen_buf[lane] as usize;
            let res_len = rlen - plen;
            let next = checked_next_offset(output.len(), rlen)?;
            if plen > 0 {
                output.extend_from_slice(pfx_cursor.row_prefix(
                    prefix_view,
                    row_idx,
                    plen,
                    sym_table,
                ));
            }
            if res_len > 0 {
                let off = raw_offs[lane];
                output.extend_from_slice(&raw_view.payload[off..off + res_len]);
            }
            row_offsets.push(next);
        }
        Ok(())
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted Symbol gather decoder"
)]
fn decode_indices_symbol(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    sym_view: SymbolPayloadView<'_>,
    table: &crate::codecs::symbol::SymbolTable,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let base_len = output.len();
    let offsets_start = row_offsets.len() - 1;
    let mut pos = base_len;
    let mut cached_len_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    for &id in row_ids {
        let row_idx = id as usize;
        if !is_row_valid_fast(validity, row_idx) {
            row_offsets.push(narrow(pos));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_len_group {
            let _ = lens.unpack_group(g, &mut rlen_buf);
            cached_len_group = g;
        }
        let rlen = rlen_buf[row_idx & 63] as usize;
        let next = checked_next_offset(pos, rlen)?;
        pos = next as usize;
        row_offsets.push(next);
    }
    let total_bytes = pos - base_len;
    if total_bytes == 0 {
        return Ok(());
    }
    output.resize(base_len + total_bytes, 0);

    let mut cached_group = usize::MAX;
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    let mut pfx_cursor = PrefixCursor::new();
    for (idx, &id) in row_ids.iter().enumerate() {
        let start = row_offsets[offsets_start + idx] as usize;
        let end = row_offsets[offsets_start + idx + 1] as usize;
        if start == end {
            continue;
        }
        let row_idx = id as usize;
        let g = row_idx >> 6;
        if g != cached_group {
            let glen = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
            prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
            tok_offs[0] = sym_view.tok_counts.group_cum(g) as usize;
            for i in 0..glen {
                tok_offs[i + 1] = tok_offs[i] + tcnt_buf[i] as usize;
            }
            cached_group = g;
        }
        let lane = row_idx & 63;
        let plen = plen_buf[lane] as usize;
        if plen > 0 {
            output[start..start + plen].copy_from_slice(pfx_cursor.row_prefix(
                prefix_view,
                row_idx,
                plen,
                Some(table),
            ));
        }
        if end - start > plen {
            let _ = table.decode_random_access_tokens::<true>(
                sym_view.stream,
                tok_offs[lane]..tok_offs[lane + 1],
                &mut output[start + plen..end],
            );
        }
    }
    Ok(())
}

fn decode_indices_radix(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    prefix_view: FramedPrefixView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    with_optional_page_symbol_table(prefix_view.symbol_table_wire(), |sym_table| {
        let mut cached_group = usize::MAX;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        let mut pfx_cursor = PrefixCursor::new();
        for &id in row_ids {
            let row_idx = id as usize;
            if !is_row_valid_fast(ctx.validity, row_idx) {
                row_offsets.push(narrow(output.len()));
                continue;
            }
            let g = row_idx >> 6;
            if g != cached_group {
                let glen = lens.unpack_group(g, &mut rlen_buf);
                prefix_view.unpack_group_prefix_lens(g, glen, &mut plen_buf);
                for i in 0..glen {
                    res_lens[i] = rlen_buf[i] - plen_buf[i];
                }
                compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
                cached_group = g;
            }
            let lane = row_idx & 63;
            let rlen = rlen_buf[lane] as usize;
            let plen = plen_buf[lane] as usize;
            let next = checked_next_offset(output.len(), rlen)?;
            if rlen > 0 {
                let base = output.len();
                output.resize(base + rlen, 0);
                if plen > 0 {
                    output[base..base + plen].copy_from_slice(pfx_cursor.row_prefix(
                        prefix_view,
                        row_idx,
                        plen,
                        sym_table,
                    ));
                }
                if rlen > plen {
                    let (pstart, pend) = spans[lane];
                    if pstart == pend {
                        if let Some(raw_exc) = ctx.exceptions.and_then(|e| e.get(id)) {
                            output[base + plen..base + rlen].copy_from_slice(raw_exc);
                        }
                    } else {
                        decode_radix_row_scalar(
                            ctx.meta,
                            &ctx.radix_view.payload[pstart..pend],
                            &mut output[base + plen..base + rlen],
                        );
                    }
                }
            }
            row_offsets.push(next);
        }
        Ok(())
    })
}
