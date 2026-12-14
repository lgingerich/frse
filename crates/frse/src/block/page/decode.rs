//! Zero-copy [`PageDecoder`] over [`FrsePage`]: full-block (`all`, `all_into`), contiguous range
//! (`range`, `append_range`), gather (`indices`, `mask`, `mask_range`), and `O(|row_i|)` single-row
//! (`row`, `row_into`) decoding using 64-row stack-unpacked `IndexedPackedU32` offsets, 4-quarter
//! SIMD `Symbol` decoding, and in-stream `Delta16` backward-skip random access.

use std::ops::{ControlFlow, Range};

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};

use super::{
    FrsePage, PageValidity, ParsedRadixMeta, RadixGroupCtx, RadixMultiPrefixView, RadixPayloadView,
    RawPayloadView, SymbolPayloadView, compute_radix_group_spans, decode_radix_row_prefix,
    delta16_backward_walk, whole_dict_flat_payload, with_page_radix_exceptions,
    with_page_symbol_table,
};
use crate::block::layout::{FramedLayout, ResidualLayout, SectionSpan, ValidatedLayout};
use crate::block::{DELTA16_GROUP_SIZE, ResidualMode};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::radix::{
    NibbleSimdRegisters, Radix64SimdRegisters, SkeletonSimdRegisters, decode_nibble16_scalar,
    decode_nibble16_simd, decode_radix64_scalar, decode_radix64_simd,
};
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, BYTE_BIT_MASK, BYTE_SHIFT, is_valid_bit,
    word_tail_mask,
};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

/// Minimum decoded suffix bytes to amortize 4-quarter SIMD dispatch (`decode_four_quarter`).
const SYMBOL_4Q_MIN_BYTES: usize = 512;
/// Target per-tile scratch byte cap for tiled 4-quarter symbol suffix decoding (`const_prefix +
/// Direct + Symbol` and `Delta16 + Symbol`): keeps `<= 1 MiB` pages in a single 4-quarter pass
/// while bounding peak scratch memory and keeping `suf_scratch` L2/L3-hot on multi-hundred-MiB
/// pages.
const SYMBOL_SCRATCH_TILE_BYTES_MAX: usize = 1024 * 1024;
/// Maximum rows unpacked into a single `Delta16 + Symbol` tile (`16K * 8 B = 128 KiB` for
/// `tile_rlens` + `tile_plens`, keeping metadata L2-hot on 122K-row+ groups while decoding all
/// `<= 16K`-row pages in one pass).
const DELTA16_TILE_ROWS_MAX: usize = 16_384;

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
                dict_page: dict_span,
                dict_layout,
                ids,
                ..
            } => {
                let dict_count = dict_layout.header.num_rows;
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    dict_count,
                )
                .expect("trusted ids");
                let dict_page = self.page.dict_page(dict_span, dict_layout);
                let dict_lens_view = IndexedPackedU32::open_trusted(
                    dict_layout.row_lens.slice(dict_page.bytes),
                    dict_count,
                )
                .expect("trusted dict row_lens");
                let range_len = (range.end - range.start) as usize;
                let mut dict_lens = Vec::new();
                let use_table = range_len >= (dict_count as usize / 2).max(16);
                if use_table {
                    unpack_all_u32(&dict_lens_view, dict_count as usize, &mut dict_lens);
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
                            dict_lens_view.value_at(id as usize)
                        };
                        total += entry_len as usize;
                    }
                    row += take;
                }
                total
            }
            ValidatedLayout::Framed(framed) => {
                let row_lens = IndexedPackedU32::open_trusted(
                    framed.row_lens.slice(self.page.bytes),
                    framed.header.num_rows,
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
                dict_page,
                dict_layout,
                ids,
                ..
            } => Ok(decode_whole_dictionary_range(
                self.page,
                dict_page,
                dict_layout,
                ids,
                range,
                output,
                row_offsets,
            )),
            ValidatedLayout::Framed(framed) => {
                decode_framed_range(self.page, framed, range, output, row_offsets)
            }
        }
    }

    fn decode_valid_row_into(&self, row_id: usize, target: &mut [u8]) {
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                header,
                dict_page: dict_span,
                dict_layout,
                ids,
                ..
            } => {
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.page.bytes),
                    header.num_rows,
                    dict_layout.header.num_rows,
                )
                .expect("trusted ids");
                let dict_id = ids_view.id_at(row_id);
                let _ = self
                    .page
                    .dict_page(dict_span, dict_layout)
                    .decode()
                    .row_into(dict_id, target)
                    .expect("validated dict_page row");
            }
            ValidatedLayout::Framed(framed) => {
                let row_lens = IndexedPackedU32::open_trusted(
                    framed.row_lens.slice(self.page.bytes),
                    framed.header.num_rows,
                )
                .expect("trusted row_lens");
                match framed.delta16_prefix_lens() {
                    None => decode_direct_valid_row(self.page, framed, row_id, row_lens, target),
                    Some(aux_span) => decode_delta16_valid_row(
                        self.page, framed, row_id, row_lens, aux_span, target,
                    ),
                }
            }
        }
    }
}

fn unpack_all_u32(view: &IndexedPackedU32<'_>, count: usize, out: &mut Vec<u32>) {
    out.clear();
    out.resize(count, 0);
    let mut buf = [0u32; PACKED_GROUP_SIZE];
    for g in 0..view.group_count() {
        let base = g * PACKED_GROUP_SIZE;
        let glen = view.unpack_group(g, &mut buf);
        out[base..base + glen].copy_from_slice(&buf[..glen]);
    }
}

fn unpack_all_offsets(view: &IndexedPackedU32<'_>, count: usize, offsets: &mut Vec<u32>) -> u32 {
    offsets.clear();
    offsets.reserve(count + 1);
    offsets.push(0);
    let mut buf = [0u32; PACKED_GROUP_SIZE];
    let mut cum = 0u32;
    let mut max_len = 0u32;
    for g in 0..view.group_count() {
        let glen = view.unpack_group(g, &mut buf);
        for &len in &buf[..glen] {
            max_len = max_len.max(len);
            cum += len;
            offsets.push(cum);
        }
    }
    max_len
}

// ================================================================================================
// Single-row `O(|row_i|)` decoders (`Direct` and `Delta16` backward-skip)
// ================================================================================================

fn decode_direct_valid_row(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_id: usize,
    row_lens: IndexedPackedU32<'_>,
    target: &mut [u8],
) {
    let num_rows = page.row_count();
    let cp = framed.const_prefix_slice(page.bytes);
    let cp_len: u32 = narrow(cp.len());
    if !cp.is_empty() {
        target[..cp.len()].copy_from_slice(cp);
        if target.len() == cp.len() {
            return;
        }
    }
    match framed.residuals {
        ResidualLayout::Empty => {}
        ResidualLayout::Raw { payload } => {
            let body_target = &mut target[cp.len()..];
            if cp.is_empty() {
                let off = row_lens.offset_at(row_id) as usize;
                let raw = payload.slice(page.bytes);
                body_target.copy_from_slice(&raw[off..off + body_target.len()]);
            } else {
                let raw_view =
                    RawPayloadView::open_trusted(framed, page.bytes, payload).expect("trusted raw");
                let g = row_id >> BITMAP_WORD_SHIFT;
                let lane = row_id & BITMAP_WORD_MASK;
                let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                let _ = row_lens.unpack_group(g, &mut rlen_buf);
                let mut off = raw_view.group_offset(g, row_lens, None);
                for &rl in &rlen_buf[..lane] {
                    off += RawPayloadView::row_res_len(rl, cp_len, 0);
                }
                body_target.copy_from_slice(&raw_view.data[off..off + body_target.len()]);
            }
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => {
            let body_target = &mut target[cp.len()..];
            let sym_view = SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)
                .expect("trusted symbol payload");
            let (tok_start, tok_len) = sym_view.tok_counts.offset_and_len_at(row_id);
            with_page_symbol_table(symbol_table.slice(page.bytes), |table| {
                let _ = table.decode_random_access_tokens::<true>(
                    sym_view.stream,
                    tok_start as usize..(tok_start + tok_len) as usize,
                    body_target,
                );
            });
        }
        ResidualLayout::Radix { .. } => {
            decode_direct_valid_radix_row(page, framed, row_id, row_lens, cp, target);
        }
    }
}

fn decode_direct_valid_radix_row(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_id: usize,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    target: &mut [u8],
) {
    let ResidualLayout::Radix {
        mode,
        meta,
        exceptions,
        payload,
    } = framed.residuals
    else {
        unreachable!("decode_direct_valid_radix_row called on non-Radix layout");
    };
    let num_rows = page.row_count();
    let cp_len: u32 = narrow(cp.len());
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes)).expect("trusted meta");
    let radix_view =
        RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows).expect("trusted radix");
    let rmp = framed.radix_multi_prefix().map(|span| {
        RadixMultiPrefixView::open_trusted(span.slice(page.bytes), num_rows).expect("trusted rmp")
    });
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        let g = row_id >> BITMAP_WORD_SHIFT;
        let lane = row_id & BITMAP_WORD_MASK;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let tail_target = if let Some(rmp_view) = rmp {
            let _ = rmp_view.unpack_ids_group(g, &mut id_buf);
            super::fill_rmp_res_lens(rmp_view, &rlen_buf[..glen], &id_buf, &mut res_lens);
            let pref = rmp_view.prefix(id_buf[lane] as usize);
            target[..pref.len()].copy_from_slice(pref);
            &mut target[pref.len()..]
        } else {
            super::fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            &mut target[cp.len()..]
        };
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        decode_radix_row_prefix(ctx, row_id, spans[lane], tail_target);
    })
    .expect("trusted radix exceptions");
}

fn decode_delta16_valid_row(
    page: FrsePage<'_>,
    framed: FramedLayout,
    row_id: usize,
    row_lens: IndexedPackedU32<'_>,
    aux_span: SectionSpan,
    target: &mut [u8],
) {
    let num_rows = page.row_count();
    let cp = framed.const_prefix_slice(page.bytes);
    let cp_len: u32 = narrow(cp.len());
    if !cp.is_empty() {
        target[..cp.len()].copy_from_slice(cp);
        if target.len() == cp.len() {
            return;
        }
    }
    let body_target = &mut target[cp.len()..];
    let plens = IndexedPackedU32::open_trusted(aux_span.slice(page.bytes), num_rows)
        .expect("trusted Delta16 prefix_lens");
    let g = row_id >> BITMAP_WORD_SHIFT;
    let lane = row_id & BITMAP_WORD_MASK;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let glen = row_lens.unpack_group(g, &mut rlen_buf);
    let _ = plens.unpack_group(g, &mut plen_buf);

    match framed.residuals {
        ResidualLayout::Empty => {}
        ResidualLayout::Raw { payload } => {
            let raw_view =
                RawPayloadView::open_trusted(framed, page.bytes, payload).expect("trusted raw");
            decode_delta16_row_raw(
                raw_view.data,
                raw_view.group_offset(g, row_lens, Some(plens)),
                cp_len,
                glen,
                &rlen_buf,
                &plen_buf,
                lane,
                body_target,
            );
        }
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => decode_delta16_row_symbol(
            symbol_table.slice(page.bytes),
            SymbolPayloadView::open_trusted(payload.slice(page.bytes), num_rows)
                .expect("trusted symbol payload"),
            cp_len,
            g,
            glen,
            &rlen_buf,
            &plen_buf,
            lane,
            body_target,
        ),
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => decode_delta16_row_radix(
            page,
            cp_len,
            g,
            glen,
            &rlen_buf,
            &plen_buf,
            lane,
            mode,
            meta,
            exceptions,
            payload,
            body_target,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Radix single-row backward-skip decoder"
)]
fn decode_delta16_row_radix(
    page: FrsePage<'_>,
    cp_len: u32,
    g: usize,
    glen: usize,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    lane: usize,
    mode: crate::block::ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    target: &mut [u8],
) {
    let num_rows = page.row_count();
    let plen = plen_buf[lane] as usize;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes)).expect("trusted meta");
    let radix_view =
        RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows).expect("trusted radix");
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    for i in 0..glen {
        res_lens[i] = narrow(RawPayloadView::row_res_len(
            rlen_buf[i],
            cp_len,
            plen_buf[i],
        ));
    }
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
        compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
        let base = g * PACKED_GROUP_SIZE;
        if target.len() > plen {
            decode_radix_row_prefix(ctx, base + lane, spans[lane], &mut target[plen..]);
        }
        if plen > 0 {
            delta16_fill_prefix_radix(
                ctx,
                base,
                cp_len,
                rlen_buf,
                plen_buf,
                &spans,
                lane,
                &mut target[..plen],
            );
        }
    })
    .expect("trusted radix exceptions");
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Raw single-row backward-skip decoder"
)]
fn decode_delta16_row_raw(
    raw: &[u8],
    group_byte_base: usize,
    cp_len: u32,
    glen: usize,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    lane: usize,
    target: &mut [u8],
) {
    let plen = plen_buf[lane] as usize;
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    raw_offs[0] = group_byte_base;
    for i in 0..glen {
        raw_offs[i + 1] =
            raw_offs[i] + RawPayloadView::row_res_len(rlen_buf[i], cp_len, plen_buf[i]);
    }
    if target.len() > plen {
        target[plen..].copy_from_slice(&raw[raw_offs[lane]..raw_offs[lane + 1]]);
    }
    if plen > 0 {
        delta16_fill_prefix_raw(
            raw,
            cp_len,
            rlen_buf,
            plen_buf,
            &raw_offs,
            lane,
            &mut target[..plen],
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol single-row backward-skip decoder"
)]
fn decode_delta16_row_symbol(
    symbol_table: &[u8],
    sym_view: SymbolPayloadView<'_>,
    cp_len: u32,
    g: usize,
    glen: usize,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    lane: usize,
    target: &mut [u8],
) {
    let plen = plen_buf[lane] as usize;
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    tok_offs[0] = sym_view.tok_counts.group_cum(g) as usize;
    for i in 0..glen {
        tok_offs[i + 1] = tok_offs[i] + tcnt_buf[i] as usize;
    }
    with_page_symbol_table(symbol_table, |table| {
        if target.len() > plen {
            let _ = table.decode_random_access_tokens::<true>(
                sym_view.stream,
                tok_offs[lane]..tok_offs[lane + 1],
                &mut target[plen..],
            );
        }
        if plen > 0 {
            delta16_fill_prefix_symbol(
                table,
                sym_view.stream,
                cp_len,
                rlen_buf,
                plen_buf,
                &tok_offs,
                lane,
                &mut target[..plen],
            );
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Raw backward-skip prefix decoder"
)]
#[inline]
fn delta16_fill_prefix_raw(
    raw: &[u8],
    cp_len: u32,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    raw_offs: &[usize; PACKED_GROUP_SIZE + 1],
    lane: usize,
    prefix_target: &mut [u8],
) {
    let plen = prefix_target.len();
    let _ = delta16_backward_walk(rlen_buf, plen_buf, cp_len, lane, plen, |k, pk, needed| {
        let take = needed - pk;
        prefix_target[pk..needed].copy_from_slice(&raw[raw_offs[k]..raw_offs[k] + take]);
        ControlFlow::Continue(())
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol backward-skip prefix decoder"
)]
#[inline]
fn delta16_fill_prefix_symbol(
    table: &SymbolTable,
    stream: &[u8],
    cp_len: u32,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    tok_offs: &[usize; PACKED_GROUP_SIZE + 1],
    lane: usize,
    prefix_target: &mut [u8],
) {
    let plen = prefix_target.len();
    let _ = delta16_backward_walk(rlen_buf, plen_buf, cp_len, lane, plen, |k, pk, needed| {
        let _ = table.decode_prefix_exact(
            stream,
            tok_offs[k]..tok_offs[k + 1],
            &mut prefix_target[pk..needed],
        );
        ControlFlow::Continue(())
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Radix backward-skip prefix decoder"
)]
#[inline]
fn delta16_fill_prefix_radix(
    ctx: RadixGroupCtx<'_>,
    group_base: usize,
    cp_len: u32,
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    spans: &[(usize, usize); PACKED_GROUP_SIZE],
    lane: usize,
    prefix_target: &mut [u8],
) {
    let plen = prefix_target.len();
    let _ = delta16_backward_walk(rlen_buf, plen_buf, cp_len, lane, plen, |k, pk, needed| {
        decode_radix_row_prefix(
            ctx,
            group_base + k,
            spans[k],
            &mut prefix_target[pk..needed],
        );
        ControlFlow::Continue(())
    });
}

// ================================================================================================
// WholeDictionary range & gather decoders
// ================================================================================================

#[inline(always)]
fn copy_flat_entry_simd<S: Simd, const WIDTH: usize>(
    simd: S,
    flat: &[u8],
    start: usize,
    len: usize,
    output: &mut [u8],
    write_off: u32,
) -> u32 {
    let dst = write_off as usize;
    if len <= WIDTH && start + WIDTH <= flat.len() && dst + WIDTH <= output.len() {
        u8x16::from_slice(simd, &flat[start..start + 16]).store_slice(&mut output[dst..dst + 16]);
        if WIDTH >= 32 {
            u8x16::from_slice(simd, &flat[start + 16..start + 32])
                .store_slice(&mut output[dst + 16..dst + 32]);
        }
        if WIDTH >= 64 {
            u8x16::from_slice(simd, &flat[start + 32..start + 48])
                .store_slice(&mut output[dst + 32..dst + 48]);
            u8x16::from_slice(simd, &flat[start + 48..start + 64])
                .store_slice(&mut output[dst + 48..dst + 64]);
        }
        return write_off + narrow::<u32, _>(len);
    }
    output[dst..dst + len].copy_from_slice(&flat[start..start + len]);
    write_off + narrow::<u32, _>(len)
}

#[derive(Clone, Copy)]
struct FlatDictSlice<'a> {
    data: &'a [u8],
    offsets: &'a [u32],
    max_entry_len: u32,
}

fn gather_from_flat_dict_range(
    dict: FlatDictSlice<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    if dict.max_entry_len <= 16 {
        gather_from_flat_dict_width::<16>(dict.data, dict.offsets, ids, range, output, row_offsets)
    } else if dict.max_entry_len <= 32 {
        gather_from_flat_dict_width::<32>(dict.data, dict.offsets, ids, range, output, row_offsets)
    } else {
        gather_from_flat_dict_width::<64>(dict.data, dict.offsets, ids, range, output, row_offsets)
    }
}

fn gather_from_flat_dict_width<const WIDTH: usize>(
    flat: &[u8],
    offsets: &[u32],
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
            let g = row >> 6;
            let lane = row & 63;
            let glen = ids.unpack_group(g, &mut id_buf);
            let take = (glen - lane).min(end - row);
            for &id in &id_buf[lane..lane + take] {
                let s = offsets[id as usize] as usize;
                let e = offsets[id as usize + 1] as usize;
                write_off =
                    copy_flat_entry_simd::<_, WIDTH>(simd, flat, s, e - s, output, write_off);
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
    reason = "internal WholeDictionary range decoder"
)]
fn decode_whole_dictionary_range(
    page: FrsePage<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    let dict_count = dict_layout.header.num_rows;
    let ids =
        MiniBlockIdsView::open_trusted(ids_span.slice(page.bytes), page.row_count(), dict_count)
            .expect("trusted ids");
    let dict_page = page.dict_page(dict_span, dict_layout);
    let range_len = (range.end - range.start) as usize;

    if let (Some(flat_bytes), _) = whole_dict_flat_payload(dict_span, dict_page.bytes, dict_layout)
    {
        let dict_row_lens =
            IndexedPackedU32::open_trusted(dict_layout.row_lens.slice(dict_page.bytes), dict_count)
                .expect("trusted dict row_lens");
        if range_len >= (dict_count as usize / 4).max(16) {
            let mut offsets = Vec::new();
            let max_entry_len =
                unpack_all_offsets(&dict_row_lens, dict_count as usize, &mut offsets);
            return gather_from_flat_dict_range(
                FlatDictSlice {
                    data: flat_bytes,
                    offsets: &offsets,
                    max_entry_len,
                },
                ids,
                range,
                output,
                row_offsets,
            );
        }
        return decode_whole_dict_flat_sparse_range(
            flat_bytes,
            dict_row_lens,
            ids,
            range,
            output,
            row_offsets,
        );
    }

    if range_len >= (dict_count as usize / 2).max(16) {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        dict_page.decode().all(&mut dict_data, &mut dict_offsets);
        let max_entry_len = dict_offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        return gather_from_flat_dict_range(
            FlatDictSlice {
                data: &dict_data,
                offsets: &dict_offsets,
                max_entry_len,
            },
            ids,
            range,
            output,
            row_offsets,
        );
    }

    decode_whole_dict_compressed_sparse_range(dict_page, ids, range, output, row_offsets)
}

fn decode_whole_dict_flat_sparse_range(
    flat_bytes: &[u8],
    dict_row_lens: IndexedPackedU32<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start as usize;
    let end = range.end as usize;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    while row < end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = ids.unpack_group(g, &mut id_buf);
        let take = (glen - lane).min(end - row);
        for &id in &id_buf[lane..lane + take] {
            let (off, len) = dict_row_lens.offset_and_len_at(id as usize);
            let l = len as usize;
            output[write_off..write_off + l]
                .copy_from_slice(&flat_bytes[off as usize..off as usize + l]);
            write_off += l;
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

fn decode_whole_dict_compressed_sparse_range(
    dict_page: FrsePage<'_>,
    ids: MiniBlockIdsView<'_>,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start as usize;
    let end = range.end as usize;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    while row < end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = ids.unpack_group(g, &mut id_buf);
        let take = (glen - lane).min(end - row);
        for &id in &id_buf[lane..lane + take] {
            let written = dict_page
                .decode()
                .row_into(id, &mut output[write_off..])
                .expect("validated dict_page row")
                .expect("dict_page has no NULL rows") as usize;
            write_off += written;
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

// ================================================================================================
// Framed range decoders (`Direct` and `Delta16`)
// ================================================================================================

fn decode_framed_range(
    page: FrsePage<'_>,
    framed: FramedLayout,
    range: Range<u32>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> Result<u32, FrseError> {
    let num_rows = framed.header.num_rows;
    let row_lens = IndexedPackedU32::open_trusted(framed.row_lens.slice(page.bytes), num_rows)?;
    let cp = framed.const_prefix_slice(page.bytes);
    let r = (range.start as usize)..(range.end as usize);

    match framed.residuals {
        ResidualLayout::Empty => Ok(0),
        ResidualLayout::Raw { payload } => decode_framed_raw_range(
            page.bytes,
            framed,
            payload,
            row_lens,
            cp,
            r,
            output,
            row_offsets,
        ),
        ResidualLayout::Symbol {
            symbol_table,
            payload,
        } => decode_framed_symbol_range(
            page.bytes,
            num_rows,
            symbol_table,
            payload,
            row_lens,
            framed.delta16_prefix_lens(),
            cp,
            r,
            output,
            row_offsets,
        ),
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } => decode_framed_radix_range(
            page,
            framed,
            mode,
            meta,
            exceptions,
            payload,
            row_lens,
            cp,
            r,
            output,
            row_offsets,
        ),
    }
}

struct RangeOut<'a> {
    output: &'a mut [u8],
    row_offsets: &'a mut [u32],
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Framed Raw range decoder dispatcher"
)]
fn decode_framed_raw_range(
    bytes: &[u8],
    framed: FramedLayout,
    payload: SectionSpan,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    r: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> Result<u32, FrseError> {
    let raw_view = RawPayloadView::open_trusted(framed, bytes, payload)?;
    if let Some(aux) = framed.delta16_prefix_lens() {
        let plens = IndexedPackedU32::open_trusted(aux.slice(bytes), framed.header.num_rows)?;
        Ok(decode_delta16_raw_range(
            raw_view,
            row_lens,
            plens,
            cp,
            r,
            RangeOut {
                output,
                row_offsets,
            },
        ))
    } else {
        Ok(decode_direct_raw_range(
            raw_view,
            row_lens,
            cp,
            r,
            output,
            row_offsets,
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Framed Symbol range decoder dispatcher"
)]
fn decode_framed_symbol_range(
    bytes: &[u8],
    num_rows: u32,
    symbol_table: SectionSpan,
    payload: SectionSpan,
    row_lens: IndexedPackedU32<'_>,
    aux: Option<SectionSpan>,
    cp: &[u8],
    r: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> Result<u32, FrseError> {
    let sym_view = SymbolPayloadView::open_trusted(payload.slice(bytes), num_rows)?;
    let tbl = symbol_table.slice(bytes);
    if let Some(aux) = aux {
        let plens = IndexedPackedU32::open_trusted(aux.slice(bytes), num_rows)?;
        Ok(decode_delta16_symbol_range(
            tbl,
            sym_view,
            row_lens,
            plens,
            cp,
            r,
            output,
            row_offsets,
        ))
    } else {
        Ok(decode_direct_symbol_range(
            tbl,
            sym_view,
            row_lens,
            cp,
            r,
            RangeOut {
                output,
                row_offsets,
            },
        ))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal framed radix range decoder sharing layout parts"
)]
fn decode_framed_radix_range(
    page: FrsePage<'_>,
    framed: FramedLayout,
    mode: ResidualMode,
    meta: SectionSpan,
    exceptions: Option<SectionSpan>,
    payload: SectionSpan,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> Result<u32, FrseError> {
    let num_rows = framed.header.num_rows;
    let parsed_meta = ParsedRadixMeta::parse(mode, meta.slice(page.bytes))?;
    let radix_view = RadixPayloadView::open_trusted(payload.slice(page.bytes), num_rows)?;
    let plens = match framed.delta16_prefix_lens() {
        Some(span) => Some(IndexedPackedU32::open_trusted(
            span.slice(page.bytes),
            num_rows,
        )?),
        None => None,
    };
    let rmp = match framed.radix_multi_prefix() {
        Some(span) => Some(RadixMultiPrefixView::open_trusted(
            span.slice(page.bytes),
            num_rows,
        )?),
        None => None,
    };
    with_page_radix_exceptions(exceptions, page.bytes, num_rows as usize, |exc| {
        let ctx = RadixGroupCtx {
            radix_view,
            meta: &parsed_meta,
            exceptions: exc,
            validity: page.page_validity(),
            row_count: num_rows as usize,
        };
        let out = RangeOut {
            output,
            row_offsets,
        };
        match plens {
            None => decode_direct_radix_range(ctx, row_lens, cp, rmp, range, out),
            Some(plens) => decode_delta16_radix_range(ctx, row_lens, plens, cp, range, out),
        }
    })
}

fn decode_direct_raw_range(
    raw_view: RawPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    if cp.is_empty() {
        let raw_start = row_lens.offset_at(range.start) as usize;
        let raw_end = row_lens.offset_at(range.end) as usize;
        output[..raw_end - raw_start].copy_from_slice(&raw_view.data[raw_start..raw_end]);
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
                output[write_off..write_off + cp.len()].copy_from_slice(cp);
                let body_len = rlen - cp.len();
                if body_len > 0 {
                    output[write_off + cp.len()..write_off + rlen]
                        .copy_from_slice(&raw_view.data[raw_pos..raw_pos + body_len]);
                    raw_pos += body_len;
                }
                write_off += rlen;
            }
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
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
    let RangeOut {
        output,
        row_offsets,
    } = out;
    let cp_len: u32 = narrow(cp.len());
    let mut write_off = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    let mut prev_body_start: Option<usize> = None;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];

    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = plens.unpack_group(g, &mut plen_buf);
        raw_offs[0] = raw_view.group_offset(g, row_lens, Some(plens));
        for i in 0..glen {
            raw_offs[i + 1] =
                raw_offs[i] + RawPayloadView::row_res_len(rlen_buf[i], cp_len, plen_buf[i]);
        }
        let take = (glen - lane).min(range.end - row);
        for idx in lane..lane + take {
            if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
                prev_body_start = None;
            }
            write_off = decode_delta16_raw_lane(
                raw_view.data,
                cp,
                &rlen_buf,
                &plen_buf,
                &raw_offs,
                idx,
                &mut prev_body_start,
                write_off,
                output,
            );
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
        }
        row += take;
    }
    narrow(write_off)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Raw single-lane decoder"
)]
#[inline]
fn decode_delta16_raw_lane(
    raw: &[u8],
    cp: &[u8],
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    raw_offs: &[usize; PACKED_GROUP_SIZE + 1],
    idx: usize,
    prev_body_start: &mut Option<usize>,
    write_off: usize,
    output: &mut [u8],
) -> usize {
    let rlen = rlen_buf[idx] as usize;
    if rlen == 0 {
        return write_off;
    }
    let row_start = write_off;
    if !cp.is_empty() {
        output[row_start..row_start + cp.len()].copy_from_slice(cp);
    }
    let body_start = row_start + cp.len();
    let body_len = rlen - cp.len();
    if body_len > 0 {
        let plen = plen_buf[idx] as usize;
        if plen > 0 {
            if let Some(pstart) = *prev_body_start {
                output.copy_within(pstart..pstart + plen, body_start);
            } else {
                delta16_fill_prefix_raw(
                    raw,
                    narrow(cp.len()),
                    rlen_buf,
                    plen_buf,
                    raw_offs,
                    idx,
                    &mut output[body_start..body_start + plen],
                );
            }
        }
        if body_len > plen {
            output[body_start + plen..row_start + rlen]
                .copy_from_slice(&raw[raw_offs[idx]..raw_offs[idx + 1]]);
        }
        *prev_body_start = Some(body_start);
    }
    row_start + rlen
}

#[inline(always)]
fn decode_symbol_four_quarter<S: Simd>(
    simd: S,
    table: &SymbolTable,
    stream: &[u8],
    quarters: [(Range<usize>, &mut [u8]); 4],
) {
    if table.has_long_prefixes() {
        table.decode_four_quarter_long_prefix(simd, stream, quarters);
    } else {
        table.decode_four_quarter(simd, stream, quarters);
    }
}

#[inline(always)]
fn decode_symbol_span<S: Simd>(
    simd: S,
    table: &SymbolTable,
    stream: &[u8],
    tokens: Range<usize>,
    target: &mut [u8],
) {
    if table.has_long_prefixes() {
        table.decode_tokens_long_prefix_simd(simd, stream, tokens, target);
    } else {
        table.decode_tokens_simd(simd, stream, tokens, target);
    }
}

fn decode_direct_symbol_range(
    symbol_table_section: &[u8],
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let RangeOut {
        output,
        row_offsets,
    } = out;
    let mut write_off = 0u32;
    let mut nonempty_rows = 0usize;
    let mut out_row = 0usize;
    let mut row = range.start;
    let mut len_buf = [0u32; PACKED_GROUP_SIZE];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut len_buf);
        let take = (glen - lane).min(range.end - row);
        for &rlen in &len_buf[lane..lane + take] {
            nonempty_rows += usize::from(rlen > 0);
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
    with_page_symbol_table(symbol_table_section, |table| {
        dispatch!(Level::new(), simd => {
            if cp.is_empty() {
                decode_direct_symbol_plain(
                    simd,
                    table,
                    sym_view,
                    range,
                    &mut output[..total_out],
                    row_offsets,
                );
            } else {
                let row_count = range.end - range.start;
                let total_suf = total_out - nonempty_rows * cp.len();
                if row_count >= 16 && total_suf >= SYMBOL_4Q_MIN_BYTES {
                    decode_direct_symbol_cp_4q(
                        simd,
                        table,
                        sym_view,
                        cp,
                        range,
                        RangeOut {
                            output,
                            row_offsets,
                        },
                    );
                } else {
                    decode_direct_symbol_prefixed(
                        simd,
                        table,
                        sym_view,
                        cp,
                        range,
                        RangeOut {
                            output,
                            row_offsets,
                        },
                    );
                }
            }
        });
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
    let row_count = range.end - range.start;
    let tok_start = sym_view.tok_counts.offset_at(range.start) as usize;
    let tok_end = sym_view.tok_counts.offset_at(range.end) as usize;
    if row_count >= 16 && output.len() >= SYMBOL_4Q_MIN_BYTES {
        let q1 = row_count / 4;
        let q2 = row_count / 2;
        let q3 = (row_count * 3) / 4;
        let o1 = row_offsets[q1] as usize;
        let o2 = row_offsets[q2] as usize;
        let o3 = row_offsets[q3] as usize;
        let t1 = sym_view.tok_counts.offset_at(range.start + q1) as usize;
        let t2 = sym_view.tok_counts.offset_at(range.start + q2) as usize;
        let t3 = sym_view.tok_counts.offset_at(range.start + q3) as usize;
        let (first_half, second_half) = output.split_at_mut(o2);
        let (out0, out1) = first_half.split_at_mut(o1);
        let (out2, out3) = second_half.split_at_mut(o3 - o2);
        decode_symbol_four_quarter(
            simd,
            table,
            sym_view.stream,
            [
                (tok_start..t1, out0),
                (t1..t2, out1),
                (t2..t3, out2),
                (t3..tok_end, out3),
            ],
        );
    } else {
        decode_symbol_span(simd, table, sym_view.stream, tok_start..tok_end, output);
    }
}

#[inline]
fn cp_range_suffix_bytes(row_offsets: &[u32], cp_len: usize, rows: Range<usize>) -> usize {
    let mut nonempty = 0usize;
    for i in rows.clone() {
        nonempty += usize::from(row_offsets[i + 1] > row_offsets[i]);
    }
    (row_offsets[rows.end] - row_offsets[rows.start]) as usize - nonempty * cp_len
}

fn decode_direct_symbol_cp_4q<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) {
    let RangeOut {
        output,
        row_offsets,
    } = out;
    let row_count = range.end - range.start;
    let cp_len = cp.len();
    let mut suf_scratch = Vec::new();
    let mut tile_start = 0usize;

    while tile_start < row_count {
        let mut tile_end = tile_start;
        let mut tile_suf = 0usize;
        while tile_end < row_count {
            let rlen = (row_offsets[tile_end + 1] - row_offsets[tile_end]) as usize;
            let body = rlen.saturating_sub(cp_len);
            tile_suf += body;
            tile_end += 1;
            if tile_suf >= SYMBOL_SCRATCH_TILE_BYTES_MAX && row_count - tile_end >= 16 {
                break;
            }
        }
        decode_cp_tile_suffixes(
            simd,
            table,
            sym_view,
            cp_len,
            range.start,
            tile_start..tile_end,
            tile_suf,
            row_offsets,
            &mut suf_scratch,
        );
        scatter_cp_tile(
            cp,
            tile_start..tile_end,
            &suf_scratch[..tile_suf],
            output,
            row_offsets,
        );
        tile_start = tile_end;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal tiled const_prefix+Direct+Symbol 4-quarter suffix decoder"
)]
fn decode_cp_tile_suffixes<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    cp_len: usize,
    base_row: usize,
    tile: Range<usize>,
    tile_suf: usize,
    row_offsets: &[u32],
    suf_scratch: &mut Vec<u8>,
) {
    if tile_suf == 0 {
        return;
    }
    suf_scratch.resize(tile_suf, 0);
    let tile_len = tile.end - tile.start;
    let tok_start = sym_view.tok_counts.offset_at(base_row + tile.start) as usize;
    let tok_end = sym_view.tok_counts.offset_at(base_row + tile.end) as usize;
    if tile_len >= 16 && tile_suf >= SYMBOL_4Q_MIN_BYTES {
        let q1 = tile.start + tile_len / 4;
        let q2 = tile.start + tile_len / 2;
        let q3 = tile.start + (tile_len * 3) / 4;
        let s0_len = cp_range_suffix_bytes(row_offsets, cp_len, tile.start..q1);
        let s1_len = cp_range_suffix_bytes(row_offsets, cp_len, q1..q2);
        let s2_len = cp_range_suffix_bytes(row_offsets, cp_len, q2..q3);
        let t1 = sym_view.tok_counts.offset_at(base_row + q1) as usize;
        let t2 = sym_view.tok_counts.offset_at(base_row + q2) as usize;
        let t3 = sym_view.tok_counts.offset_at(base_row + q3) as usize;
        let (first_half, second_half) = suf_scratch[..tile_suf].split_at_mut(s0_len + s1_len);
        let (s0, s1) = first_half.split_at_mut(s0_len);
        let (s2, s3) = second_half.split_at_mut(s2_len);
        decode_symbol_four_quarter(
            simd,
            table,
            sym_view.stream,
            [
                (tok_start..t1, s0),
                (t1..t2, s1),
                (t2..t3, s2),
                (t3..tok_end, s3),
            ],
        );
    } else {
        decode_symbol_span(
            simd,
            table,
            sym_view.stream,
            tok_start..tok_end,
            &mut suf_scratch[..tile_suf],
        );
    }
}

#[inline]
fn scatter_cp_tile(
    cp: &[u8],
    tile: Range<usize>,
    suf_bytes: &[u8],
    output: &mut [u8],
    row_offsets: &[u32],
) {
    let cp_len = cp.len();
    let mut suf_pos = 0usize;
    for i in tile {
        let row_start = row_offsets[i] as usize;
        let row_end = row_offsets[i + 1] as usize;
        if row_end > row_start {
            output[row_start..row_start + cp_len].copy_from_slice(cp);
            let body_len = row_end - row_start - cp_len;
            if body_len > 0 {
                output[row_start + cp_len..row_end]
                    .copy_from_slice(&suf_bytes[suf_pos..suf_pos + body_len]);
                suf_pos += body_len;
            }
        }
    }
    assert_eq!(
        suf_pos,
        suf_bytes.len(),
        "const_prefix tile scatter must consume every decoded suffix byte"
    );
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
    let RangeOut {
        output,
        row_offsets,
    } = out;
    let mut cur_row = range.start;
    let mut out_idx = 0usize;
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    while cur_row < range.end {
        let g = cur_row >> 6;
        let lane = cur_row & 63;
        let glen = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
        let mut tok_pos = sym_view.tok_counts.group_cum(g) as usize;
        for &tc in &tcnt_buf[..lane] {
            tok_pos += tc as usize;
        }
        let take = (glen - lane).min(range.end - cur_row);
        for &tc in &tcnt_buf[lane..lane + take] {
            let row_start = row_offsets[out_idx] as usize;
            let row_end = row_offsets[out_idx + 1] as usize;
            let tok_end = tok_pos + tc as usize;
            if row_end > row_start {
                if !cp.is_empty() {
                    output[row_start..row_start + cp.len()].copy_from_slice(cp);
                }
                if row_end > row_start + cp.len() {
                    table.decode_row_tokens_simd(
                        simd,
                        sym_view.stream,
                        tok_pos..tok_end,
                        &mut output[row_start + cp.len()..row_end],
                    );
                }
            }
            tok_pos = tok_end;
            out_idx += 1;
        }
        cur_row += take;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol whole-range 4-quarter SIMD tile loop"
)]
#[inline]
fn decode_delta16_symbol_tiles<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
    cursor: &mut Delta16DecodeCursor,
) {
    let mut tile_rlens = Vec::new();
    let mut tile_plens = Vec::new();
    let mut suf_scratch = Vec::new();
    let mut row = range.start;
    while row < range.end {
        if range.end - row < PACKED_GROUP_SIZE {
            decode_delta16_symbol_range_lanes(
                simd,
                table,
                sym_view,
                row_lens,
                plens,
                cp,
                row..range.end,
                output,
                row_offsets,
                cursor,
            );
            break;
        }
        let (next_row, tile_suf) = unpack_delta16_tile_meta(
            row_lens,
            plens,
            narrow(cp.len()),
            row..range.end,
            &mut tile_rlens,
            &mut tile_plens,
        );
        decode_delta16_tile_suffixes(
            simd,
            table,
            sym_view,
            narrow(cp.len()),
            row,
            &tile_rlens,
            &tile_plens,
            tile_suf,
            &mut suf_scratch,
        );
        assemble_delta16_tile(
            row,
            cp,
            &tile_rlens,
            &tile_plens,
            &suf_scratch[..tile_suf],
            output,
            row_offsets,
            cursor,
        );
        row = next_row;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol whole-range 4-quarter SIMD decoder"
)]
fn decode_delta16_symbol_range(
    symbol_table_section: &[u8],
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
) -> u32 {
    with_page_symbol_table(symbol_table_section, |table| {
        dispatch!(Level::new(), simd => {
            let mut cursor = Delta16DecodeCursor::default();
            if range.end - range.start < PACKED_GROUP_SIZE {
                decode_delta16_symbol_range_lanes(
                    simd,
                    table,
                    sym_view,
                    row_lens,
                    plens,
                    cp,
                    range,
                    output,
                    row_offsets,
                    &mut cursor,
                );
                return narrow(u64_to_usize(cursor.write_off));
            }
            // Peel any unaligned leading partial 16-row group (<= 15 rows) via the backward-skip
            // lane path so every subsequent tile begins on a `DELTA16_GROUP_SIZE` leader boundary.
            let aligned_start = range.start.next_multiple_of(DELTA16_GROUP_SIZE).min(range.end);
            if aligned_start > range.start {
                decode_delta16_symbol_range_lanes(
                    simd,
                    table,
                    sym_view,
                    row_lens,
                    plens,
                    cp,
                    range.start..aligned_start,
                    output,
                    row_offsets,
                    &mut cursor,
                );
            }
            decode_delta16_symbol_tiles(
                simd,
                table,
                sym_view,
                row_lens,
                plens,
                cp,
                aligned_start..range.end,
                output,
                row_offsets,
                &mut cursor,
            );
            narrow(u64_to_usize(cursor.write_off))
        })
    })
}

#[derive(Default)]
struct Delta16DecodeCursor {
    write_off: u64,
    out_row: u64,
    prev_out_start: Option<u64>,
}

/// Unpack `row_lens` and `plens` for one L2-bounded tile starting at `rows.start` (aligned to
/// `DELTA16_GROUP_SIZE`), returning `(next_row, total_suffix_bytes)`. Stops at a 64-row group
/// boundary (a multiple of `DELTA16_GROUP_SIZE`) or `rows.end`, absorbing any trailing `< 64`-row
/// tail when within the scratch cap.
fn unpack_delta16_tile_meta(
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp_len: u32,
    rows: Range<usize>,
    tile_rlens: &mut Vec<u32>,
    tile_plens: &mut Vec<u32>,
) -> (usize, usize) {
    tile_rlens.clear();
    tile_plens.clear();
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut cur = rows.start;
    let mut tile_suf = 0usize;
    while cur < rows.end {
        let g = cur >> 6;
        let lane = cur & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = plens.unpack_group(g, &mut plen_buf);
        let take = (glen - lane).min(rows.end - cur);
        let rslice = &rlen_buf[lane..lane + take];
        let pslice = &plen_buf[lane..lane + take];
        tile_rlens.extend_from_slice(rslice);
        tile_plens.extend_from_slice(pslice);
        for (&rl, &pl) in rslice.iter().zip(pslice) {
            tile_suf += RawPayloadView::row_res_len(rl, cp_len, pl);
        }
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
fn delta16_slice_suffix_bytes(rlens: &[u32], plens: &[u32], cp_len: u32) -> usize {
    let mut sum = 0usize;
    for (&rl, &pl) in rlens.iter().zip(plens) {
        sum += RawPayloadView::row_res_len(rl, cp_len, pl);
    }
    sum
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol whole-tile 4-quarter suffix decoder"
)]
fn decode_delta16_tile_suffixes<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    cp_len: u32,
    tile_start: usize,
    tile_rlens: &[u32],
    tile_plens: &[u32],
    tile_suf: usize,
    suf_scratch: &mut Vec<u8>,
) {
    if tile_suf == 0 {
        return;
    }
    suf_scratch.resize(tile_suf, 0);
    let tile_len = tile_rlens.len();
    let tok_start = sym_view.tok_counts.offset_at(tile_start) as usize;
    let tok_end = sym_view.tok_counts.offset_at(tile_start + tile_len) as usize;
    if tile_suf >= SYMBOL_4Q_MIN_BYTES && tile_len >= PACKED_GROUP_SIZE {
        let q1 = (tile_len / 4) & !(DELTA16_GROUP_SIZE - 1);
        let q2 = (tile_len / 2) & !(DELTA16_GROUP_SIZE - 1);
        let q3 = ((tile_len * 3) / 4) & !(DELTA16_GROUP_SIZE - 1);
        let s0_len = delta16_slice_suffix_bytes(&tile_rlens[..q1], &tile_plens[..q1], cp_len);
        let s1_len = delta16_slice_suffix_bytes(&tile_rlens[q1..q2], &tile_plens[q1..q2], cp_len);
        let s2_len = delta16_slice_suffix_bytes(&tile_rlens[q2..q3], &tile_plens[q2..q3], cp_len);
        let t1 = sym_view.tok_counts.offset_at(tile_start + q1) as usize;
        let t2 = sym_view.tok_counts.offset_at(tile_start + q2) as usize;
        let t3 = sym_view.tok_counts.offset_at(tile_start + q3) as usize;
        let (first_half, second_half) = suf_scratch[..tile_suf].split_at_mut(s0_len + s1_len);
        let (s0, s1) = first_half.split_at_mut(s0_len);
        let (s2, s3) = second_half.split_at_mut(s2_len);
        decode_symbol_four_quarter(
            simd,
            table,
            sym_view.stream,
            [
                (tok_start..t1, s0),
                (t1..t2, s1),
                (t2..t3, s2),
                (t3..tok_end, s3),
            ],
        );
    } else {
        decode_symbol_span(
            simd,
            table,
            sym_view.stream,
            tok_start..tok_end,
            &mut suf_scratch[..tile_suf],
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol tight L1d-streaming assembly loop"
)]
fn assemble_delta16_tile(
    tile_start: usize,
    cp: &[u8],
    tile_rlens: &[u32],
    tile_plens: &[u32],
    suf_bytes: &[u8],
    output: &mut [u8],
    row_offsets: &mut [u32],
    cursor: &mut Delta16DecodeCursor,
) {
    assert!(
        tile_start.is_multiple_of(DELTA16_GROUP_SIZE),
        "Delta16 bulk tile must begin on a DELTA16_GROUP_SIZE leader boundary"
    );
    let cp_len = cp.len();
    let mut suf_pos = 0usize;
    let mut write_off = u64_to_usize(cursor.write_off);
    let mut out_row = u64_to_usize(cursor.out_row);
    let mut prev_body_start = cursor.prev_out_start.map(u64_to_usize);
    for (idx, (&rlen_u32, &plen_u32)) in tile_rlens.iter().zip(tile_plens).enumerate() {
        if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
            prev_body_start = None;
        }
        let rlen = rlen_u32 as usize;
        if rlen == 0 {
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
            continue;
        }
        let row_start = write_off;
        if cp_len > 0 {
            output[row_start..row_start + cp_len].copy_from_slice(cp);
        }
        let body_start = row_start + cp_len;
        let body_len = rlen - cp_len;
        if body_len > 0 {
            let plen = plen_u32 as usize;
            let res_len = body_len - plen;
            if plen > 0 {
                let pstart =
                    prev_body_start.expect("aligned Delta16 group chains off previous row");
                output.copy_within(pstart..pstart + plen, body_start);
            }
            if res_len > 0 {
                output[body_start + plen..row_start + rlen]
                    .copy_from_slice(&suf_bytes[suf_pos..suf_pos + res_len]);
                suf_pos += res_len;
            }
            prev_body_start = Some(body_start);
        }
        write_off = row_start + rlen;
        out_row += 1;
        row_offsets[out_row] = narrow(write_off);
    }
    assert_eq!(
        suf_pos,
        suf_bytes.len(),
        "Delta16 tile assembly must consume every decoded suffix byte"
    );
    cursor.write_off = write_off as u64;
    cursor.out_row = out_row as u64;
    cursor.prev_out_start = prev_body_start.map(|v| v as u64);
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol small/unaligned per-lane range decoder"
)]
fn decode_delta16_symbol_range_lanes<S: Simd>(
    simd: S,
    table: &SymbolTable,
    sym_view: SymbolPayloadView<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
    cursor: &mut Delta16DecodeCursor,
) {
    let mut row = range.start;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = row_lens.unpack_group(g, &mut rlen_buf);
        let _ = plens.unpack_group(g, &mut plen_buf);
        let _ = sym_view.tok_counts.unpack_group(g, &mut tcnt_buf);
        tok_offs[0] = sym_view.tok_counts.group_cum(g) as usize;
        for i in 0..glen {
            tok_offs[i + 1] = tok_offs[i] + tcnt_buf[i] as usize;
        }
        let take = (glen - lane).min(range.end - row);
        decode_delta16_symbol_lanes(
            simd,
            table,
            sym_view.stream,
            cp,
            &rlen_buf,
            &plen_buf,
            &tok_offs,
            lane..lane + take,
            output,
            row_offsets,
            cursor,
        );
        row += take;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Delta16+Symbol per-lane range decoder"
)]
fn decode_delta16_symbol_lanes<S: Simd>(
    simd: S,
    table: &SymbolTable,
    stream: &[u8],
    cp: &[u8],
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    tok_offs: &[usize; PACKED_GROUP_SIZE + 1],
    lanes: Range<usize>,
    output: &mut [u8],
    row_offsets: &mut [u32],
    cursor: &mut Delta16DecodeCursor,
) {
    let cp_len: u32 = narrow(cp.len());
    let mut write_off = u64_to_usize(cursor.write_off);
    let mut out_row = u64_to_usize(cursor.out_row);
    let mut prev_body_start = cursor.prev_out_start.map(u64_to_usize);
    for idx in lanes {
        if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
            prev_body_start = None;
        }
        let rlen = rlen_buf[idx] as usize;
        if rlen == 0 {
            out_row += 1;
            row_offsets[out_row] = narrow(write_off);
            continue;
        }
        let row_start = write_off;
        if !cp.is_empty() {
            output[row_start..row_start + cp.len()].copy_from_slice(cp);
        }
        let body_start = row_start + cp.len();
        let body_len = rlen - cp.len();
        if body_len > 0 {
            let plen = plen_buf[idx] as usize;
            let res_len = body_len - plen;
            if plen > 0 {
                if let Some(pstart) = prev_body_start {
                    output.copy_within(pstart..pstart + plen, body_start);
                } else {
                    delta16_fill_prefix_symbol(
                        table,
                        stream,
                        cp_len,
                        rlen_buf,
                        plen_buf,
                        tok_offs,
                        idx,
                        &mut output[body_start..body_start + plen],
                    );
                }
            }
            if res_len > 0 {
                table.decode_row_tokens_simd(
                    simd,
                    stream,
                    tok_offs[idx]..tok_offs[idx + 1],
                    &mut output[body_start + plen..row_start + rlen],
                );
            }
            prev_body_start = Some(body_start);
        }
        write_off = row_start + rlen;
        out_row += 1;
        row_offsets[out_row] = narrow(write_off);
    }
    cursor.write_off = write_off as u64;
    cursor.out_row = out_row as u64;
    cursor.prev_out_start = prev_body_start.map(|v| v as u64);
}

fn decode_direct_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    cp: &[u8],
    rmp: Option<RadixMultiPrefixView<'_>>,
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let RangeOut {
        output,
        row_offsets,
    } = out;
    let cp_len: u32 = narrow(cp.len());
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut write_off = 0usize;
        let mut out_row = 0usize;
        let mut row = range.start;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut id_buf = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];

        while row < range.end {
            let g = row >> 6;
            let lane = row & 63;
            let glen = row_lens.unpack_group(g, &mut rlen_buf);
            if let Some(rmp_view) = rmp {
                let _ = rmp_view.unpack_ids_group(g, &mut id_buf);
                super::fill_rmp_res_lens(rmp_view, &rlen_buf[..glen], &id_buf, &mut res_lens);
            } else {
                super::fill_cp_res_lens(cp_len, &rlen_buf[..glen], &mut res_lens);
            }
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            let take = (glen - lane).min(range.end - row);
            for offset in 0..take {
                let row_id = row + offset;
                let idx = lane + offset;
                let rlen = rlen_buf[idx] as usize;
                if rlen > 0 {
                    let pref = match rmp {
                        Some(rmp_view) => rmp_view.prefix(id_buf[idx] as usize),
                        None => cp,
                    };
                    if !pref.is_empty() {
                        output[write_off..write_off + pref.len()].copy_from_slice(pref);
                    }
                    let res_len = res_lens[idx] as usize;
                    if res_len > 0 {
                        decode_radix_row_dispatch(
                            simd,
                            ctx,
                            &regs,
                            row_id,
                            spans[idx],
                            res_len,
                            &mut output[write_off + pref.len()..],
                        );
                    }
                    write_off += rlen;
                }
                out_row += 1;
                row_offsets[out_row] = narrow(write_off);
            }
            row += take;
        }
        narrow(write_off)
    })
}

fn decode_delta16_radix_range(
    ctx: RadixGroupCtx<'_>,
    row_lens: IndexedPackedU32<'_>,
    plens: IndexedPackedU32<'_>,
    cp: &[u8],
    range: Range<usize>,
    out: RangeOut<'_>,
) -> u32 {
    let RangeOut {
        output,
        row_offsets,
    } = out;
    let cp_len: u32 = narrow(cp.len());
    dispatch!(Level::new(), simd => {
        let regs = RadixRegs::load(simd, ctx.meta);
        let mut write_off = 0usize;
        let mut out_row = 0usize;
        let mut row = range.start;
        let mut prev_body_start: Option<usize> = None;
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut res_lens = [0u32; PACKED_GROUP_SIZE];
        let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];

        while row < range.end {
            let g = row >> 6;
            let lane = row & 63;
            let glen = row_lens.unpack_group(g, &mut rlen_buf);
            let _ = plens.unpack_group(g, &mut plen_buf);
            for i in 0..glen {
                res_lens[i] = narrow(RawPayloadView::row_res_len(
                    rlen_buf[i],
                    cp_len,
                    plen_buf[i],
                ));
            }
            compute_radix_group_spans(ctx, g, &res_lens, &mut spans);
            let base = g * PACKED_GROUP_SIZE;
            let take = (glen - lane).min(range.end - row);
            for idx in lane..lane + take {
                if (idx & (DELTA16_GROUP_SIZE - 1)) == 0 {
                    prev_body_start = None;
                }
                write_off = decode_delta16_radix_lane(
                    simd,
                    ctx,
                    &regs,
                    base,
                    idx,
                    cp,
                    &rlen_buf,
                    &plen_buf,
                    &res_lens,
                    &spans,
                    &mut prev_body_start,
                    write_off,
                    output,
                );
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
    reason = "internal Delta16+Radix single-lane SIMD helper"
)]
#[inline]
fn decode_delta16_radix_lane<S: Simd>(
    simd: S,
    ctx: RadixGroupCtx<'_>,
    regs: &RadixRegs<S>,
    base: usize,
    idx: usize,
    cp: &[u8],
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    res_lens: &[u32; PACKED_GROUP_SIZE],
    spans: &[(usize, usize); PACKED_GROUP_SIZE],
    prev_body_start: &mut Option<usize>,
    write_off: usize,
    output: &mut [u8],
) -> usize {
    let rlen = rlen_buf[idx] as usize;
    if rlen == 0 {
        return write_off;
    }
    let row_start = write_off;
    if !cp.is_empty() {
        output[row_start..row_start + cp.len()].copy_from_slice(cp);
    }
    let body_start = row_start + cp.len();
    let body_len = rlen - cp.len();
    if body_len > 0 {
        let plen = plen_buf[idx] as usize;
        let res_len = res_lens[idx] as usize;
        if plen > 0 {
            if let Some(pstart) = *prev_body_start {
                output.copy_within(pstart..pstart + plen, body_start);
            } else {
                delta16_fill_prefix_radix(
                    ctx,
                    base,
                    narrow(cp.len()),
                    rlen_buf,
                    plen_buf,
                    spans,
                    idx,
                    &mut output[body_start..body_start + plen],
                );
            }
        }
        if res_len > 0 {
            decode_radix_row_dispatch(
                simd,
                ctx,
                regs,
                base + idx,
                spans[idx],
                res_len,
                &mut output[body_start + plen..],
            );
        }
        *prev_body_start = Some(body_start);
    }
    row_start + rlen
}

enum RadixRegs<S: Simd> {
    Nibble16(NibbleSimdRegisters<S>),
    SkeletonNibble16 {
        nibble: NibbleSimdRegisters<S>,
        skel: SkeletonSimdRegisters<S>,
    },
    Radix64(Radix64SimdRegisters<S>),
}

impl<S: Simd> RadixRegs<S> {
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
fn decode_radix_row_dispatch<S: Simd>(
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

#[inline(always)]
fn is_row_valid_fast(validity: PageValidity<'_>, row_idx: usize) -> bool {
    match validity {
        PageValidity::AllValid => true,
        PageValidity::AllNull => false,
        PageValidity::Bitmap(bitmap) => is_valid_bit(Some(bitmap), row_idx),
    }
}

fn decode_indices_hoisted(
    page: FrsePage<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let validity = page.page_validity();
    match page.layout {
        ValidatedLayout::WholeDictionary {
            dict_page,
            dict_layout,
            ids,
            ..
        } => decode_indices_whole_dict(
            page,
            validity,
            dict_page,
            dict_layout,
            ids,
            row_ids,
            output,
            row_offsets,
        ),
        ValidatedLayout::Framed(framed) => {
            decode_indices_framed(page.bytes, validity, framed, row_ids, output, row_offsets)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted WholeDictionary gather decoder"
)]
fn decode_indices_whole_dict(
    page: FrsePage<'_>,
    validity: PageValidity<'_>,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids_span: SectionSpan,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let dict_count = dict_layout.header.num_rows;
    let ids_view =
        MiniBlockIdsView::open_trusted(ids_span.slice(page.bytes), page.row_count(), dict_count)?;
    let dict_page = page.dict_page(dict_span, dict_layout);
    let mut cached_group = usize::MAX;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];

    if let (Some(flat_bytes), _) = whole_dict_flat_payload(dict_span, dict_page.bytes, dict_layout)
    {
        let dict_row_lens = IndexedPackedU32::open_trusted(
            dict_layout.row_lens.slice(dict_page.bytes),
            dict_count,
        )?;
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
            let (off, len) = dict_row_lens.offset_and_len_at(id_buf[row_idx & 63] as usize);
            let next = checked_next_offset(output.len(), len as usize)?;
            output.extend_from_slice(&flat_bytes[off as usize..(off + len) as usize]);
            row_offsets.push(next);
        }
        return Ok(());
    }

    decode_indices_whole_dict_compressed(
        dict_page,
        dict_layout,
        validity,
        ids_view,
        row_ids,
        output,
        row_offsets,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal compressed WholeDictionary gather decoder"
)]
fn decode_indices_whole_dict_compressed(
    dict_page: FrsePage<'_>,
    dict_layout: FramedLayout,
    validity: PageValidity<'_>,
    ids_view: MiniBlockIdsView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let dict_count = dict_layout.header.num_rows;
    let mut cached_group = usize::MAX;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    if row_ids.len() >= (dict_count as usize / 2).max(32) {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        dict_page.decode().all(&mut dict_data, &mut dict_offsets);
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

    let dict_row_lens =
        IndexedPackedU32::open_trusted(dict_layout.row_lens.slice(dict_page.bytes), dict_count)?;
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
        let dict_id = id_buf[row_idx & 63];
        let entry_len = dict_row_lens.value_at(dict_id as usize) as usize;
        let next = checked_next_offset(output.len(), entry_len)?;
        if entry_len > 0 {
            let base = output.len();
            output.resize(base + entry_len, 0);
            let _ = dict_page
                .decode()
                .row_into(dict_id, &mut output[base..base + entry_len])?;
        }
        row_offsets.push(next);
    }
    Ok(())
}

fn decode_indices_framed(
    bytes: &[u8],
    validity: PageValidity<'_>,
    framed: FramedLayout,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let num_rows = framed.header.num_rows;
    let lens = IndexedPackedU32::open_trusted(framed.row_lens.slice(bytes), num_rows)?;
    let cp = framed.const_prefix_slice(bytes);
    let plens = match framed.delta16_prefix_lens() {
        Some(span) => Some(IndexedPackedU32::open_trusted(span.slice(bytes), num_rows)?),
        None => None,
    };
    match framed.residuals {
        ResidualLayout::Empty => {
            row_offsets.resize(row_ids.len() + 1, 0);
            Ok(())
        }
        ResidualLayout::Raw { payload } => {
            let raw_view = RawPayloadView::open_trusted(framed, bytes, payload)?;
            decode_indices_raw(
                validity,
                lens,
                plens,
                cp,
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
                    plens,
                    cp,
                    sym_view,
                    table,
                    row_ids,
                    output,
                    row_offsets,
                )
            })
        }
        ResidualLayout::Radix { .. } => decode_indices_radix_layout(
            bytes,
            validity,
            framed,
            lens,
            plens,
            cp,
            row_ids,
            output,
            row_offsets,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Framed Radix gather dispatcher"
)]
fn decode_indices_radix_layout(
    bytes: &[u8],
    validity: PageValidity<'_>,
    framed: FramedLayout,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let ResidualLayout::Radix {
        mode,
        meta,
        exceptions,
        payload,
    } = framed.residuals
    else {
        unreachable!("decode_indices_radix_layout called on non-Radix layout");
    };
    let num_rows = framed.header.num_rows;
    let rmp = match framed.radix_multi_prefix() {
        Some(span) => Some(RadixMultiPrefixView::open_trusted(
            span.slice(bytes),
            num_rows,
        )?),
        None => None,
    };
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
            plens,
            cp,
            rmp,
            row_ids,
            output,
            row_offsets,
        )
    })?
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted Raw gather decoder"
)]
fn decode_indices_raw(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    raw_view: RawPayloadView<'_>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let cp_len: u32 = narrow(cp.len());
    let mut cached_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    for &id in row_ids {
        let row_idx = id as usize;
        if !is_row_valid_fast(validity, row_idx) {
            row_offsets.push(narrow(output.len()));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_group {
            let glen = lens.unpack_group(g, &mut rlen_buf);
            if let Some(p) = plens {
                let _ = p.unpack_group(g, &mut plen_buf);
            } else {
                plen_buf[..glen].fill(0);
            }
            raw_offs[0] = raw_view.group_offset(g, lens, plens);
            for i in 0..glen {
                raw_offs[i + 1] =
                    raw_offs[i] + RawPayloadView::row_res_len(rlen_buf[i], cp_len, plen_buf[i]);
            }
            cached_group = g;
        }
        let lane = row_idx & 63;
        let rlen = rlen_buf[lane] as usize;
        let plen = plen_buf[lane] as usize;
        let next = checked_next_offset(output.len(), rlen)?;
        if rlen > 0 {
            let base = output.len();
            output.resize(base + rlen, 0);
            if !cp.is_empty() {
                output[base..base + cp.len()].copy_from_slice(cp);
            }
            let body_base = base + cp.len();
            let body_len = rlen - cp.len();
            if plen > 0 {
                delta16_fill_prefix_raw(
                    raw_view.data,
                    cp_len,
                    &rlen_buf,
                    &plen_buf,
                    &raw_offs,
                    lane,
                    &mut output[body_base..body_base + plen],
                );
            }
            if body_len > plen {
                output[body_base + plen..base + rlen]
                    .copy_from_slice(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]]);
            }
        }
        row_offsets.push(next);
    }
    Ok(())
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
        if !is_row_valid_fast(validity, row_idx) {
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

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted Symbol gather decoder"
)]
fn decode_indices_symbol(
    validity: PageValidity<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    sym_view: SymbolPayloadView<'_>,
    table: &SymbolTable,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let base_len = output.len();
    let offsets_start = row_offsets.len() - 1;
    let total_bytes = precompute_gather_offsets(validity, lens, row_ids, base_len, row_offsets)?;
    if total_bytes == 0 {
        return Ok(());
    }
    output.resize(base_len + total_bytes, 0);

    let cp_len: u32 = narrow(cp.len());
    let mut cached_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
    let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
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
            if let Some(p) = plens {
                let _ = lens.unpack_group(g, &mut rlen_buf);
                let _ = p.unpack_group(g, &mut plen_buf);
            } else {
                plen_buf[..glen].fill(0);
            }
            tok_offs[0] = sym_view.tok_counts.group_cum(g) as usize;
            for i in 0..glen {
                tok_offs[i + 1] = tok_offs[i] + tcnt_buf[i] as usize;
            }
            cached_group = g;
        }
        let lane = row_idx & 63;
        if !cp.is_empty() {
            output[start..start + cp.len()].copy_from_slice(cp);
        }
        let body_start = start + cp.len();
        let plen = plen_buf[lane] as usize;
        if plen > 0 {
            delta16_fill_prefix_symbol(
                table,
                sym_view.stream,
                cp_len,
                &rlen_buf,
                &plen_buf,
                &tok_offs,
                lane,
                &mut output[body_start..body_start + plen],
            );
        }
        if end - body_start > plen {
            let _ = table.decode_random_access_tokens::<true>(
                sym_view.stream,
                tok_offs[lane]..tok_offs[lane + 1],
                &mut output[body_start + plen..end],
            );
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Radix gather group unpacker"
)]
#[inline]
fn unpack_radix_gather_group(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp_len: u32,
    rmp: Option<RadixMultiPrefixView<'_>>,
    g: usize,
    rlen_buf: &mut [u32; PACKED_GROUP_SIZE],
    plen_buf: &mut [u32; PACKED_GROUP_SIZE],
    id_buf: &mut [u32; PACKED_GROUP_SIZE],
    res_lens: &mut [u32; PACKED_GROUP_SIZE],
    spans: &mut [(usize, usize); PACKED_GROUP_SIZE],
) {
    let glen = lens.unpack_group(g, rlen_buf);
    if let Some(rmp_view) = rmp {
        let _ = rmp_view.unpack_ids_group(g, id_buf);
        plen_buf[..glen].fill(0);
        super::fill_rmp_res_lens(rmp_view, &rlen_buf[..glen], id_buf, res_lens);
    } else {
        if let Some(p) = plens {
            let _ = p.unpack_group(g, plen_buf);
        } else {
            plen_buf[..glen].fill(0);
        }
        for i in 0..glen {
            res_lens[i] = narrow(RawPayloadView::row_res_len(
                rlen_buf[i],
                cp_len,
                plen_buf[i],
            ));
        }
    }
    compute_radix_group_spans(ctx, g, res_lens, spans);
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal hoisted Radix gather decoder"
)]
fn decode_indices_radix(
    ctx: RadixGroupCtx<'_>,
    lens: IndexedPackedU32<'_>,
    plens: Option<IndexedPackedU32<'_>>,
    cp: &[u8],
    rmp: Option<RadixMultiPrefixView<'_>>,
    row_ids: &[u32],
    output: &mut Vec<u8>,
    row_offsets: &mut Vec<u32>,
) -> Result<(), FrseError> {
    let cp_len: u32 = narrow(cp.len());
    let mut cached_group = usize::MAX;
    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let mut id_buf = [0u32; PACKED_GROUP_SIZE];
    let mut res_lens = [0u32; PACKED_GROUP_SIZE];
    let mut spans = [(0usize, 0usize); PACKED_GROUP_SIZE];
    for &id in row_ids {
        let row_idx = id as usize;
        if !is_row_valid_fast(ctx.validity, row_idx) {
            row_offsets.push(narrow(output.len()));
            continue;
        }
        let g = row_idx >> 6;
        if g != cached_group {
            unpack_radix_gather_group(
                ctx,
                lens,
                plens,
                cp_len,
                rmp,
                g,
                &mut rlen_buf,
                &mut plen_buf,
                &mut id_buf,
                &mut res_lens,
                &mut spans,
            );
            cached_group = g;
        }
        let lane = row_idx & 63;
        let rlen = rlen_buf[lane] as usize;
        let plen = plen_buf[lane] as usize;
        let next = checked_next_offset(output.len(), rlen)?;
        if rlen > 0 {
            let base = output.len();
            output.resize(base + rlen, 0);
            let pref = match rmp {
                Some(rmp_view) => rmp_view.prefix(id_buf[lane] as usize),
                None => cp,
            };
            if !pref.is_empty() {
                output[base..base + pref.len()].copy_from_slice(pref);
            }
            let body_base = base + pref.len();
            let body_len = rlen - pref.len();
            if plen > 0 {
                delta16_fill_prefix_radix(
                    ctx,
                    g * PACKED_GROUP_SIZE,
                    cp_len,
                    &rlen_buf,
                    &plen_buf,
                    &spans,
                    lane,
                    &mut output[body_base..body_base + plen],
                );
            }
            if body_len > plen {
                decode_radix_row_prefix(
                    ctx,
                    row_idx,
                    spans[lane],
                    &mut output[body_base + plen..base + rlen],
                );
            }
        }
        row_offsets.push(next);
    }
    Ok(())
}
