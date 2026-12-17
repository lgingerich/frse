//! Core zero-copy page representation ([`FrsePage`], [`FrseBuf`], [`WholeDictView`]) and internal
//! section/group views shared across `page` submodules.

use std::cell::Cell;
use std::cmp::Ordering;
use std::ops::{Bound, ControlFlow, Range};

use super::layout::{
    AnchorMode, DELTA16_GROUP_SIZE, FramedAuxLayout, FramedLayout, ResidualLayout, ResidualMode,
    SectionSpan, ValidatedLayout,
};
use super::prune::{is_empty_range, strip_prefix_from_bounds};
use crate::codecs::mini_block::{MiniBlockIdsView, group_row_count};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, PackedAlphabet, RadixExceptions, SkeletonTemplate,
    decode_nibble16_scalar, decode_radix64_scalar,
};
use crate::codecs::row_lz::RowLzPayloadView;
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::util::bitmap::{is_valid_bit, validity_word, validity_word_raw};
use crate::util::bytes::{ByteMask, lcp_len};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::{PACKED_GROUP_SIZE, WireReader};

const SYMBOL_TABLE_TLS_SLOTS: usize = 16;

struct SymbolTableCacheEntry {
    tag: u64,
    wire: Vec<u8>,
    table: SymbolTable,
}

/// Fast `O(1)` 64-bit pre-tag over `(len, head8, mid8, tail8)` so non-matching TLS cache slots
/// reject in 1 cycle before exact `wire == section` verification.
#[inline(always)]
fn symbol_section_tag(section: &[u8]) -> u64 {
    const K: u64 = 0x517C_C1B7_2722_0A95;
    let len = section.len();
    let mut h = (len as u64).wrapping_mul(K);
    if len >= 8 {
        let head = u64::from_le_bytes(
            section[..8]
                .try_into()
                .expect("len >= 8 has an 8-byte head"),
        );
        let mid_off = (len - 8) >> 1;
        let mid = u64::from_le_bytes(
            section[mid_off..mid_off + 8]
                .try_into()
                .expect("mid_off + 8 <= len"),
        );
        let tail = u64::from_le_bytes(
            section[len - 8..]
                .try_into()
                .expect("len >= 8 has an 8-byte tail"),
        );
        h = (h ^ head).wrapping_mul(K);
        h = (h.rotate_left(7) ^ mid).wrapping_mul(K);
        h = (h.rotate_left(11) ^ tail).wrapping_mul(K);
    } else {
        for &b in section {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
    }
    h ^ (h >> 33)
}

thread_local! {
    /// Small 16-slot per-thread LRU cache of unpacked `SymbolTable`s keyed by `[1] SYMBOL_TABLE`
    /// wire bytes (avoids multi-column thrashing when a worker thread scans several string columns
    /// concurrently; taken/returned via `Cell` so re-entrancy and unwinds stay safe).
    static PAGE_SYMBOL_TABLE: Cell<Vec<SymbolTableCacheEntry>> = const { Cell::new(Vec::new()) };
    /// Reusable per-thread `RadixExceptions` cached by `(row_count, [6] EXCEPTIONS)` wire bytes.
    static PAGE_RADIX_EXCEPTIONS: Cell<Option<(u32, Vec<u8>, RadixExceptions)>> =
        const { Cell::new(None) };
}

/// Zero-copy borrowed view over an `FRSE` (`version = 1`) directory-indexed block (`&'a [u8]`).
///
/// Opens with full zero-allocation canonical validation via [`Self::open`], or in `O(1)` (~15 ns)
/// for integrity-verified storage via [`Self::open_trusted`] (with optional hardware CRC32C check
/// via [`Self::verify_checksum`]).
#[derive(Debug, Clone, Copy)]
pub struct FrsePage<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) layout: ValidatedLayout,
}

impl<'a> FrsePage<'a> {
    /// Construct from an already-validated wire buffer and layout (internal block/test helper).
    #[cfg(test)]
    #[inline(always)]
    #[must_use]
    pub(super) const fn from_validated(bytes: &'a [u8], layout: ValidatedLayout) -> Self {
        Self { bytes, layout }
    }

    /// Project the embedded `DICT_PAGE` of a `WholeDictionary` page as a borrowed `Framed`
    /// [`FrsePage`].
    #[inline(always)]
    pub(super) fn dict_page(
        &self,
        dict_span: SectionSpan,
        dict_layout: FramedLayout,
    ) -> FrsePage<'a> {
        FrsePage {
            bytes: dict_span.slice(self.bytes),
            layout: ValidatedLayout::Framed(dict_layout),
        }
    }

    /// Verify the trailing Castagnoli CRC32C checksum over this page's wire buffer.
    ///
    /// # Errors
    /// Returns [`FrseError::MissingChecksum`] if the block was encoded without a checksum, or
    /// [`FrseError::ChecksumMismatch`] if the checksum does not match.
    #[inline]
    pub fn verify_checksum(&self) -> Result<(), FrseError> {
        if !self.layout.header().has_checksum() {
            return Err(FrseError::MissingChecksum);
        }
        ValidatedLayout::verify_checksum(self.bytes)
    }

    /// Number of rows in this page (including any `NULL` rows).
    #[inline(always)]
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.layout.header().num_rows
    }

    /// Returns `true` iff this page contains zero rows.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count() == 0
    }

    /// Total uncompressed string payload size in bytes across all valid (non-null) rows (`O(1)`
    /// from the 16-byte header).
    #[inline(always)]
    #[must_use]
    pub const fn total_raw_bytes(&self) -> u32 {
        self.layout.header().total_raw_bytes
    }

    /// Returns `true` iff every valid row in this page consists solely of ASCII bytes (`<= 0x7F`).
    #[inline(always)]
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        self.layout.header().all_ascii()
    }

    /// Stage 1 anchor framing mode.
    #[inline(always)]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.layout.header().anchor_mode
    }

    /// Stage 2 residual encoding mode.
    #[inline(always)]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        self.layout.header().residual_mode
    }

    /// Returns `true` iff this page contains at least one `NULL` row.
    #[inline(always)]
    #[must_use]
    pub const fn has_nulls(&self) -> bool {
        self.layout.header().has_nulls()
    }

    /// Returns `true` iff every row in this non-empty page is `NULL`.
    #[inline(always)]
    #[must_use]
    pub const fn all_null(&self) -> bool {
        self.layout.header().all_null()
    }

    /// Borrow the raw Arrow-compatible LSB-first validity bitmap (`Some` iff the page has partial
    /// nulls: `has_nulls() && !all_null()`).
    #[inline(always)]
    #[must_use]
    pub fn validity_bitmap(&self) -> Option<&'a [u8]> {
        self.layout.validity().map(|span| span.slice(self.bytes))
    }

    /// Borrow the complete underlying wire bytes of this page.
    #[inline(always)]
    #[must_use]
    pub const fn wire_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Fixed per-block wire overhead in bytes (header/directory, optional checksum, symbol table,
    /// and radix metadata) that does not grow with the number of rows (`O(1)`).
    #[inline(always)]
    #[must_use]
    pub const fn fixed_overhead_bytes(&self) -> usize {
        self.layout.fixed_overhead_bytes()
    }

    /// Borrow a zero-copy [`WholeDictView`] if this page uses [`AnchorMode::WholeDictionary`].
    #[inline]
    #[must_use]
    pub fn whole_dictionary(&self) -> Option<WholeDictView<'a>> {
        let PageKind::WholeDict(wd) = self.kind() else {
            return None;
        };
        let ids = wd.ids_view().ok()?;
        let (flat_data, flat_payload_offset) = wd.flat_payload();
        Some(WholeDictView {
            dict_page: wd.dict_page(),
            dict_layout: wd.dict_layout,
            flat_data,
            flat_payload_offset,
            ids,
            validity: self.validity_bitmap(),
            row_count: self.row_count(),
        })
    }

    #[inline(always)]
    pub(super) const fn kind(self) -> PageKind<'a> {
        match self.layout {
            ValidatedLayout::WholeDictionary {
                dict_page,
                dict_layout,
                ids,
                ..
            } => PageKind::WholeDict(WholeDictPage {
                page: self,
                dict_span: dict_page,
                dict_layout,
                ids_span: ids,
            }),
            ValidatedLayout::Framed(layout) => PageKind::Framed(FramedPage {
                bytes: self.bytes,
                layout,
            }),
        }
    }

    #[inline(always)]
    pub(super) fn page_validity(&self) -> PageValidity<'a> {
        page_validity_from(
            self.bytes,
            self.layout.header().all_null(),
            self.layout.validity(),
        )
    }

    #[inline(always)]
    pub(super) fn is_row_valid(&self, row_id: usize) -> bool {
        self.page_validity().is_valid(row_id)
    }
}

/// Extract zero-copy flat dictionary bytes and outer-page byte offset when `dict_layout` is an
/// uncompressed `Direct + Raw` (or `Direct + Empty`) dictionary page with no constant prefix or
/// auxiliary framing.
#[inline]
fn whole_dict_flat_payload(
    dict_span: SectionSpan,
    dict_bytes: &[u8],
    dict_layout: FramedLayout,
) -> (Option<&[u8]>, u32) {
    if dict_layout.const_prefix.is_some() || !matches!(dict_layout.aux, FramedAuxLayout::None) {
        return (None, 0);
    }
    match dict_layout.residuals {
        ResidualLayout::Raw { payload } => (
            Some(payload.slice(dict_bytes)),
            dict_span.offset + payload.offset,
        ),
        ResidualLayout::Empty => (Some(&[]), dict_span.offset + dict_span.len),
        ResidualLayout::Symbol { .. }
        | ResidualLayout::Radix { .. }
        | ResidualLayout::RowLz { .. } => (None, 0),
    }
}

/// Generic `'static + Send + Sync` buffer owner backed by any `AsRef<[u8]>` storage (`Vec<u8>`,
/// `Arc<[u8]>`, `bytes::Bytes`, `vortex_buffer::ByteBuffer`, etc.).
///
/// Validates the compact wire layout once at construction time so [`Self::as_page`] is a free
/// `Copy` projection.
#[derive(Debug, Clone)]
pub struct FrseBuf<B: AsRef<[u8]> = Vec<u8>> {
    pub(super) buf: B,
    pub(super) layout: ValidatedLayout,
}

impl<B: AsRef<[u8]>> FrseBuf<B> {
    /// Construct from an already-validated wire buffer and layout (internal encoder fast path).
    #[inline]
    pub(super) const fn from_validated(buf: B, layout: ValidatedLayout) -> Self {
        Self { buf, layout }
    }

    /// Project a zero-copy [`FrsePage`] view borrowing `self`.
    #[inline(always)]
    #[must_use]
    pub fn as_page(&self) -> FrsePage<'_> {
        FrsePage {
            bytes: self.buf.as_ref(),
            layout: self.layout,
        }
    }

    /// Exact compressed byte length of the underlying wire buffer.
    #[inline(always)]
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.buf.as_ref().len()
    }

    /// Borrow the underlying serialized wire bytes.
    #[inline(always)]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.buf.as_ref()
    }

    /// Borrow the underlying buffer `B` (for example to zero-copy slice `bytes::Bytes` or
    /// `vortex_buffer::ByteBuffer` using [`WholeDictView::flat_bytes_range`]).
    #[inline(always)]
    #[must_use]
    pub const fn inner(&self) -> &B {
        &self.buf
    }

    /// Consume `self` and return the underlying buffer `B`.
    #[inline(always)]
    #[must_use]
    pub fn into_inner(self) -> B {
        self.buf
    }
}

/// Zero-copy dictionary and ID view for [`AnchorMode::WholeDictionary`] pages.
///
/// Exposes [`Self::flat_bytes_range`] relative to the start of the full [`FrsePage`] wire buffer
/// so host engines (such as Vortex) can zero-copy slice `wire_bytes.slice(range)` directly into
/// view arrays without copying dictionary bytes when the embedded dictionary page is uncompressed
/// (`Direct + Raw`).
#[derive(Debug, Clone, Copy)]
pub struct WholeDictView<'a> {
    pub(super) dict_page: FrsePage<'a>,
    pub(super) dict_layout: FramedLayout,
    pub(super) flat_data: Option<&'a [u8]>,
    flat_payload_offset: u32,
    ids: MiniBlockIdsView<'a>,
    validity: Option<&'a [u8]>,
    row_count: u32,
}

impl<'a> WholeDictView<'a> {
    /// Number of unique sorted entries in the dictionary.
    #[inline(always)]
    #[must_use]
    pub const fn dictionary_count(&self) -> u32 {
        self.dict_layout.header.num_rows
    }

    /// Byte range of the contiguous flat dictionary byte payload relative to the start of the
    /// enclosing [`FrsePage::wire_bytes`] buffer (`Some` when the embedded dictionary page is
    /// uncompressed `Direct + Raw`; `None` for compressed dictionaries).
    #[inline(always)]
    #[must_use]
    pub const fn flat_bytes_range(&self) -> Option<Range<usize>> {
        match self.flat_data {
            Some(data) => {
                let start = self.flat_payload_offset as usize;
                Some(start..start + data.len())
            }
            None => None,
        }
    }

    /// Contiguous flat byte slice containing all dictionary entries concatenated (`Some` when the
    /// embedded dictionary page is uncompressed `Direct + Raw`; `None` for compressed
    /// dictionaries).
    #[inline(always)]
    #[must_use]
    pub const fn dictionary_data(&self) -> Option<&'a [u8]> {
        self.flat_data
    }

    /// Cumulative byte offset `index` (`0..=self.dictionary_count()`) into
    /// [`Self::dictionary_data`] for uncompressed `Direct + Raw` dictionaries (`None` for
    /// compressed dictionaries).
    ///
    /// # Panics
    /// Panics if `self` is flat and `index > self.dictionary_count()`.
    #[inline]
    #[must_use]
    pub fn dictionary_offset(&self, index: u32) -> Option<u32> {
        self.flat_data?;
        let count = self.dictionary_count();
        assert!(
            index <= count,
            "dictionary_offset index {index} exceeds dictionary_count {count}"
        );
        if index == count {
            return Some(self.dict_layout.header.total_raw_bytes);
        }
        let lens = IndexedPackedU32::open_trusted(
            self.dict_layout.row_lens.slice(self.dict_page.bytes),
            count,
        )
        .expect("trusted or validated dict_page row_lens");
        Some(lens.offset_at(index as usize))
    }

    /// Copy all `dictionary_count() + 1` cumulative byte offsets into `output` (clearing `output`
    /// first) when this dictionary is uncompressed `Direct + Raw`, returning `true` if flat and
    /// `false` if compressed.
    ///
    /// # Panics
    /// Panics only if this page was opened via [`FrsePage::open_trusted`] on corrupt bytes.
    #[inline]
    pub fn copy_flat_dictionary_offsets(&self, output: &mut Vec<u32>) -> bool {
        if self.flat_data.is_none() {
            return false;
        }
        let count = self.dictionary_count();
        output.clear();
        output.reserve(count as usize + 1);
        output.push(0);
        if count == 0 {
            return true;
        }
        let lens = IndexedPackedU32::open_trusted(
            self.dict_layout.row_lens.slice(self.dict_page.bytes),
            count,
        )
        .expect("trusted or validated dict_page row_lens");
        let mut cum = 0u32;
        for_each_packed_range_chunk(lens, 0..count as usize, |chunk| {
            for &len in chunk {
                cum += len;
                output.push(cum);
            }
        });
        true
    }

    /// Restart group size for lazy per-group dictionary decoding (`16`, matching `Delta16`).
    #[inline(always)]
    #[must_use]
    pub const fn group_size(&self) -> u32 {
        const {
            assert!(DELTA16_GROUP_SIZE == 16);
            16u32
        }
    }

    /// Unpack dictionary IDs for `range` in stack chunks and append patched 16-byte German-string
    /// `u128` views into `out_views`.
    ///
    /// Each entry in `dict_views` must use the little-endian Arrow `ByteView` / Vortex
    /// `BinaryView` layout with `buffer_index == 0` for out-of-line (`len > 12`) entries:
    /// - `len <= 12`: `[len: u32][bytes padded with 0 to 12 bytes]`
    /// - `len > 12`: `[len: u32][prefix: 4B][buf_idx: u32][offset: u32]`
    ///
    /// When `buffer_id == 0`, views are copied directly from `dict_views`; otherwise out-of-line
    /// views (`(view as u32) > 12`) have `buffer_id` OR'd into bits `64..96`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `self.row_count()`, or [`FrseError::BufferTooSmall`] if `dict_views.len() <
    /// self.dictionary_count()`.
    pub fn gather_views_range(
        &self,
        range: Range<u32>,
        dict_views: &[u128],
        buffer_id: u32,
        out_views: &mut Vec<u128>,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.row_count)?;
        let dict_count = self.dictionary_count() as usize;
        if dict_views.len() < dict_count {
            return Err(FrseError::buffer_too_small(dict_count as u64));
        }
        let len = (range.end - range.start) as usize;
        if len == 0 {
            return Ok(());
        }
        out_views.reserve(len);
        let buf_patch = u128::from(buffer_id) << 64;
        self.ids
            .for_each_range_chunk(range.start as usize..range.end as usize, |chunk| {
                if buffer_id == 0 {
                    out_views.extend(chunk.iter().map(|&id| dict_views[id as usize]));
                } else {
                    out_views.extend(chunk.iter().map(|&id| {
                        let view = dict_views[id as usize];
                        if (view & 0xffff_ffff) > 12 {
                            view | buf_patch
                        } else {
                            view
                        }
                    }));
                }
            });
        Ok(())
    }

    /// Borrow dictionary entry `dictionary_id` if this dictionary is uncompressed `Direct + Raw`
    /// (`Ok(None)` if compressed).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `dictionary_id >= self.dictionary_count()`.
    #[inline]
    pub fn flat_dictionary_entry(&self, dictionary_id: u32) -> Result<Option<&'a [u8]>, FrseError> {
        let count = self.dictionary_count();
        if dictionary_id >= count {
            return Err(FrseError::id_out_of_bounds(dictionary_id));
        }
        let Some(flat) = self.flat_data else {
            return Ok(None);
        };
        let lens = IndexedPackedU32::open_trusted(
            self.dict_layout.row_lens.slice(self.dict_page.bytes),
            count,
        )?;
        let (off, len) = lens.offset_and_len_at(dictionary_id as usize);
        Ok(Some(&flat[off as usize..(off + len) as usize]))
    }

    /// Total number of rows in the page.
    #[inline(always)]
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Optional Arrow-compatible LSB-first validity bitmap (`None` when non-nullable).
    #[inline(always)]
    #[must_use]
    pub const fn validity_bitmap(&self) -> Option<&'a [u8]> {
        self.validity
    }

    /// `O(1)` dictionary ID lookup for `row_id`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline]
    pub fn id_at(&self, row_id: u32) -> Result<u32, FrseError> {
        if row_id >= self.row_count {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        Ok(self.ids.id_at(row_id as usize))
    }

    /// Unpack all `row_count` dictionary IDs into `output`.
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `output.len() < self.row_count()`.
    pub fn unpack_ids(&self, output: &mut [u32]) -> Result<(), FrseError> {
        self.unpack_ids_range(0..self.row_count, output)
    }

    /// Unpack dictionary IDs for `range` into `output[..range.len()]`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `self.row_count()`, or [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    pub fn unpack_ids_range(&self, range: Range<u32>, output: &mut [u32]) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.row_count)?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(FrseError::buffer_too_small(len as u64));
        }
        if len == 0 {
            return Ok(());
        }
        self.ids
            .unpack_range(range.start as usize..range.end as usize, &mut output[..len]);
        Ok(())
    }

    /// Unpack dictionary IDs for `range` directly into `u8` `output[..range.len()]`.
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `self.dictionary_count() > 256` or ID bit-width
    /// exceeds 8, [`FrseError::RangeOutOfBounds`] if `range` is invalid, or
    /// [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    pub fn unpack_ids_u8_range(
        &self,
        range: Range<u32>,
        output: &mut [u8],
    ) -> Result<(), FrseError> {
        if self.dictionary_count() > u32::from(u8::MAX) + 1 || self.ids.bit_width() > 8 {
            return Err(FrseError::LimitExceeded {
                detail: "dictionary IDs do not fit in u8",
            });
        }
        self.unpack_ids_mapped_range(range, output, narrow::<u8, u32>)
    }

    /// Unpack dictionary IDs for `range` directly into `u16` `output[..range.len()]`.
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `self.dictionary_count() > 65536` or ID bit-width
    /// exceeds 16, [`FrseError::RangeOutOfBounds`] if `range` is invalid, or
    /// [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    pub fn unpack_ids_u16_range(
        &self,
        range: Range<u32>,
        output: &mut [u16],
    ) -> Result<(), FrseError> {
        if self.dictionary_count() > u32::from(u16::MAX) + 1 || self.ids.bit_width() > 16 {
            return Err(FrseError::LimitExceeded {
                detail: "dictionary IDs do not fit in u16",
            });
        }
        self.unpack_ids_mapped_range(range, output, narrow::<u16, u32>)
    }

    fn unpack_ids_mapped_range<T>(
        &self,
        range: Range<u32>,
        output: &mut [T],
        convert: impl Fn(u32) -> T,
    ) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.row_count)?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(FrseError::buffer_too_small(len as u64));
        }
        let mut out_pos = 0usize;
        self.ids
            .for_each_range_chunk(range.start as usize..range.end as usize, |chunk| {
                for (dst, &id) in output[out_pos..out_pos + chunk.len()].iter_mut().zip(chunk) {
                    *dst = convert(id);
                }
                out_pos += chunk.len();
            });
        Ok(())
    }

    /// Visit dictionary IDs in `range` in mini-block-aligned chunks of up to 1024 rows using a
    /// stack buffer (zero heap allocation), short-circuiting if `visit` returns
    /// [`ControlFlow::Break`].
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `self.row_count()`.
    pub fn try_for_each_id_chunk<B>(
        &self,
        range: Range<u32>,
        mut visit: impl FnMut(&[u32]) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, FrseError> {
        const CHUNK_ROWS: usize = 1024;
        const CHUNK_ROWS_U32: u32 = 1024;
        const MINI_BLOCK_ROWS_U32: u32 = 64;
        const MINI_BLOCK_MASK_U32: u32 = MINI_BLOCK_ROWS_U32 - 1;

        FrseError::check_range(&range, self.row_count)?;
        let mut id_chunk = [0u32; CHUNK_ROWS];
        let mut row_offset = range.start;
        while row_offset < range.end {
            // Overflow past `u32::MAX` exceeds `range.end <= u32::MAX`, so clamping to `range.end`
            // is the exact mathematical `min(next_boundary, range.end)`.
            let next_boundary = if (row_offset & MINI_BLOCK_MASK_U32) != 0 {
                (row_offset & !MINI_BLOCK_MASK_U32)
                    .checked_add(MINI_BLOCK_ROWS_U32)
                    .unwrap_or(range.end)
            } else {
                row_offset.checked_add(CHUNK_ROWS_U32).unwrap_or(range.end)
            };
            let chunk_end = next_boundary.min(range.end);
            let chunk_len = (chunk_end - row_offset) as usize;
            self.unpack_ids_range(row_offset..chunk_end, &mut id_chunk[..chunk_len])?;
            if let ControlFlow::Break(value) = visit(&id_chunk[..chunk_len]) {
                return Ok(ControlFlow::Break(value));
            }
            row_offset = chunk_end;
        }
        Ok(ControlFlow::Continue(()))
    }
}

// ================================================================================================
// Internal section views and page handles shared across page submodules
// ================================================================================================

#[inline(always)]
fn page_validity_from(
    bytes: &[u8],
    all_null: bool,
    validity: Option<SectionSpan>,
) -> PageValidity<'_> {
    if all_null {
        PageValidity::AllNull
    } else if let Some(span) = validity {
        PageValidity::Bitmap(span.slice(bytes))
    } else {
        PageValidity::AllValid
    }
}

/// Borrowed `Copy` handle for a `Framed` page (top-level or embedded `DICT_PAGE`).
#[derive(Debug, Clone, Copy)]
pub(super) struct FramedPage<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) layout: FramedLayout,
}

impl<'a> FramedPage<'a> {
    #[inline(always)]
    pub(super) const fn new(bytes: &'a [u8], layout: FramedLayout) -> Self {
        Self { bytes, layout }
    }

    #[inline(always)]
    pub(super) const fn num_rows(self) -> u32 {
        self.layout.header.num_rows
    }

    #[inline(always)]
    pub(super) fn validity(self) -> PageValidity<'a> {
        page_validity_from(
            self.bytes,
            self.layout.header.all_null(),
            self.layout.validity,
        )
    }

    #[inline(always)]
    pub(super) fn slice(self, span: SectionSpan) -> &'a [u8] {
        span.slice(self.bytes)
    }

    #[inline(always)]
    pub(super) fn const_prefix(self) -> &'a [u8] {
        self.layout.const_prefix_slice(self.bytes)
    }

    #[inline(always)]
    pub(super) const fn cp_len(self) -> u32 {
        self.layout.const_prefix_len()
    }

    #[inline(always)]
    pub(super) fn row_lens(self) -> Result<IndexedPackedU32<'a>, FrseError> {
        IndexedPackedU32::open_trusted(self.slice(self.layout.row_lens), self.num_rows())
    }

    #[inline(always)]
    pub(super) fn delta16_prefix_lens(self) -> Result<Option<IndexedPackedU32<'a>>, FrseError> {
        match self.layout.delta16_prefix_lens() {
            Some(span) => Ok(Some(IndexedPackedU32::open_trusted(
                self.slice(span),
                self.num_rows(),
            )?)),
            None => Ok(None),
        }
    }

    #[inline(always)]
    pub(super) fn radix_multi_prefix(self) -> Result<Option<RadixMultiPrefixView<'a>>, FrseError> {
        match self.layout.radix_multi_prefix() {
            Some(span) => Ok(Some(RadixMultiPrefixView::open_trusted(
                self.slice(span),
                self.num_rows(),
            )?)),
            None => Ok(None),
        }
    }

    #[inline(always)]
    pub(super) fn raw_view(self, payload: SectionSpan) -> Result<RawPayloadView<'a>, FrseError> {
        RawPayloadView::open_trusted(self.layout, self.bytes, payload)
    }

    #[inline(always)]
    pub(super) fn symbol_view(
        self,
        payload: SectionSpan,
    ) -> Result<SymbolPayloadView<'a>, FrseError> {
        SymbolPayloadView::open_trusted(self.slice(payload), self.num_rows())
    }

    #[inline(always)]
    pub(super) fn row_lz_view(
        self,
        payload: SectionSpan,
    ) -> Result<RowLzPayloadView<'a>, FrseError> {
        RowLzPayloadView::open_trusted(self.slice(payload), self.num_rows())
    }

    #[inline]
    pub(super) fn with_symbol_table<R>(
        self,
        symbol_table: SectionSpan,
        f: impl FnOnce(&SymbolTable) -> R,
    ) -> R {
        with_page_symbol_table(self.slice(symbol_table), f)
    }

    /// Open `ParsedRadixMeta`, `RadixPayloadView`, optional `RadixMultiPrefixView`, and cached
    /// `RadixExceptions`, invoking `f` with the assembled [`RadixGroupCtx`].
    #[inline]
    pub(super) fn with_radix_ctx<R>(
        self,
        f: impl FnOnce(RadixGroupCtx<'_>) -> R,
    ) -> Result<R, FrseError> {
        let ResidualLayout::Radix {
            mode,
            meta,
            exceptions,
            payload,
        } = self.layout.residuals
        else {
            unreachable!("with_radix_ctx called on non-Radix framed layout");
        };
        let num_rows = self.num_rows();
        let parsed_meta = ParsedRadixMeta::parse(mode, self.slice(meta))?;
        let radix_view = RadixPayloadView::open_trusted(self.slice(payload), num_rows)?;
        let rmp = self.radix_multi_prefix()?;
        let cp = self.const_prefix();
        let validity = self.validity();
        with_page_radix_exceptions(exceptions, self.bytes, num_rows, |exc| {
            let ctx = RadixGroupCtx {
                radix_view,
                meta: &parsed_meta,
                exceptions: exc,
                validity,
                cp,
                rmp,
                row_count: num_rows,
            };
            f(ctx)
        })
    }
}

/// Borrowed `Copy` handle for a `WholeDictionary` page and its embedded `DICT_PAGE`.
#[derive(Debug, Clone, Copy)]
pub(super) struct WholeDictPage<'a> {
    pub(super) page: FrsePage<'a>,
    pub(super) dict_span: SectionSpan,
    pub(super) dict_layout: FramedLayout,
    pub(super) ids_span: SectionSpan,
}

impl<'a> WholeDictPage<'a> {
    #[inline(always)]
    pub(super) const fn dict_count(self) -> u32 {
        self.dict_layout.header.num_rows
    }

    #[inline(always)]
    pub(super) fn dict_page(self) -> FrsePage<'a> {
        self.page.dict_page(self.dict_span, self.dict_layout)
    }

    #[inline(always)]
    pub(super) fn dict_framed(self) -> FramedPage<'a> {
        FramedPage::new(self.dict_span.slice(self.page.bytes), self.dict_layout)
    }

    #[inline(always)]
    pub(super) fn ids_view(self) -> Result<MiniBlockIdsView<'a>, FrseError> {
        MiniBlockIdsView::open_trusted(
            self.ids_span.slice(self.page.bytes),
            self.page.row_count(),
            self.dict_count(),
        )
    }

    #[inline(always)]
    pub(super) fn flat_payload(self) -> (Option<&'a [u8]>, u32) {
        whole_dict_flat_payload(
            self.dict_span,
            self.dict_span.slice(self.page.bytes),
            self.dict_layout,
        )
    }

    #[inline(always)]
    pub(super) fn dict_row_lens(self) -> Result<IndexedPackedU32<'a>, FrseError> {
        self.dict_framed().row_lens()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PageKind<'a> {
    WholeDict(WholeDictPage<'a>),
    Framed(FramedPage<'a>),
}

/// Visit elements of `view` over `range` in 64-element stack-unpacked chunks.
#[inline]
pub(super) fn for_each_packed_range_chunk(
    view: IndexedPackedU32<'_>,
    range: Range<usize>,
    mut visit: impl FnMut(&[u32]),
) {
    let mut row = range.start;
    let mut buf = [0u32; PACKED_GROUP_SIZE];
    while row < range.end {
        let g = row >> 6;
        let lane = row & 63;
        let glen = view.unpack_group(g, &mut buf);
        let take = (glen - lane).min(range.end - row);
        visit(&buf[lane..lane + take]);
        row += take;
    }
}

/// Reusable stack buffers for a 64-row group's `row_lens` and optional Delta16 `prefix_lens`.
pub(super) struct GroupLens {
    pub(super) rlens: [u32; PACKED_GROUP_SIZE],
    pub(super) plens: [u32; PACKED_GROUP_SIZE],
}

impl GroupLens {
    #[inline(always)]
    pub(super) const fn new() -> Self {
        Self {
            rlens: [0u32; PACKED_GROUP_SIZE],
            plens: [0u32; PACKED_GROUP_SIZE],
        }
    }

    #[inline]
    pub(super) fn unpack(
        &mut self,
        g: usize,
        row_lens: IndexedPackedU32<'_>,
        prefix_lens: Option<IndexedPackedU32<'_>>,
    ) -> usize {
        let glen = row_lens.unpack_group(g, &mut self.rlens);
        if let Some(p) = prefix_lens {
            let _ = p.unpack_group(g, &mut self.plens);
        } else {
            self.plens[..glen].fill(0);
        }
        glen
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PageValidity<'a> {
    AllValid,
    AllNull,
    Bitmap(&'a [u8]),
}

impl<'a> PageValidity<'a> {
    #[inline(always)]
    pub(super) fn is_valid(self, row_idx: usize) -> bool {
        match self {
            Self::AllValid => true,
            Self::AllNull => false,
            Self::Bitmap(bitmap) => is_valid_bit(Some(bitmap), row_idx),
        }
    }

    #[inline(always)]
    pub(super) fn word(self, word_index: usize, row_count: usize) -> u64 {
        match self {
            Self::AllValid => validity_word(None, word_index, row_count),
            Self::AllNull => 0,
            Self::Bitmap(bitmap) => validity_word(Some(bitmap), word_index, row_count),
        }
    }

    /// 64-bit validity word for an in-range group `word_index` (`word_index * 64 < end <= row_count`).
    ///
    /// Bits past `row_count` are NOT masked off; callers always intersect with a `start..end`
    /// range mask (`selected_word`), which clears all bits `>= end`.
    #[inline(always)]
    pub(super) fn word_in_range(self, word_index: usize) -> u64 {
        match self {
            Self::AllValid => u64::MAX,
            Self::AllNull => 0,
            Self::Bitmap(bitmap) => validity_word_raw(bitmap, word_index),
        }
    }
}

/// Parsed `[7] RESIDUALS` layout for `ResidualMode::Symbol`:
/// `stream_len: u32 LE` + raw symbol stream + `IndexedPackedU32` `tok_counts`.
#[derive(Debug, Clone, Copy)]
pub(super) struct SymbolPayloadView<'a> {
    pub(super) tok_counts: IndexedPackedU32<'a>,
    pub(super) stream: &'a [u8],
}

impl<'a> SymbolPayloadView<'a> {
    #[inline]
    pub(super) fn open_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        if num_rows == 0 {
            return Ok(Self {
                tok_counts: IndexedPackedU32::open_trusted(&[], 0)?,
                stream: &[],
            });
        }
        if section.len() < size_of::<u32>() {
            return Err(FrseError::Truncated {
                expected: size_of::<u32>() as u64,
                actual: section.len() as u64,
            });
        }
        let stream_len =
            u32::from_le_bytes([section[0], section[1], section[2], section[3]]) as usize;
        let tok_start = size_of::<u32>() + stream_len;
        if section.len() < tok_start {
            return Err(FrseError::Truncated {
                expected: tok_start as u64,
                actual: section.len() as u64,
            });
        }
        let stream = &section[size_of::<u32>()..tok_start];
        let tok_counts = IndexedPackedU32::open_trusted(&section[tok_start..], num_rows)?;
        Ok(Self { tok_counts, stream })
    }

    /// Unpack token counts for 64-row group `g` and fill cumulative token offsets
    /// `tok_offs[0..=glen]`, returning `glen`.
    #[inline]
    pub(super) fn unpack_group_tok_offsets(
        &self,
        g: usize,
        tok_offs: &mut [usize; PACKED_GROUP_SIZE + 1],
    ) -> usize {
        let mut tcnt_buf = [0u32; PACKED_GROUP_SIZE];
        let glen = self.tok_counts.unpack_group(g, &mut tcnt_buf);
        tok_offs[0] = self.tok_counts.group_cum(g) as usize;
        for i in 0..glen {
            tok_offs[i + 1] = tok_offs[i] + tcnt_buf[i] as usize;
        }
        glen
    }
}

/// Maximum prefix entries permitted in a `FLAG_RADIX_MULTI_PREFIX` table (`2..=256`).
pub(super) const RADIX_MULTI_PREFIX_MAX: usize = 256;

/// Zero-copy view over `[5] AUX` when `FLAG_RADIX_MULTI_PREFIX` is set:
/// `[prefix_count: u16 LE (2..=256)][prefix_offsets: [u32 LE; P + 1]][prefix_bytes][MiniBlockIds]`.
#[derive(Debug, Clone, Copy)]
pub(super) struct RadixMultiPrefixView<'a> {
    prefix_count: u16,
    offsets_raw: &'a [u8],
    prefix_bytes: &'a [u8],
    ids: MiniBlockIdsView<'a>,
}

struct RadixMultiPrefixParts<'a> {
    prefix_count: u16,
    offsets_raw: &'a [u8],
    prefix_bytes: &'a [u8],
    ids_slice: &'a [u8],
}

impl<'a> RadixMultiPrefixView<'a> {
    /// Fully validate `[5] AUX` for untrusted wire inputs (monotonic offsets, bounds, and
    /// `MiniBlockIdsView::validate`).
    pub(super) fn validate(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let parts = Self::parse_table(section, true)?;
        let ids =
            MiniBlockIdsView::validate(parts.ids_slice, num_rows, u32::from(parts.prefix_count))?;
        Ok(Self {
            prefix_count: parts.prefix_count,
            offsets_raw: parts.offsets_raw,
            prefix_bytes: parts.prefix_bytes,
            ids,
        })
    }

    /// `O(1)` trusted open for already-validated wire buffers.
    pub(super) fn open_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let parts = Self::parse_table(section, false)?;
        let ids = MiniBlockIdsView::open_trusted(
            parts.ids_slice,
            num_rows,
            u32::from(parts.prefix_count),
        )?;
        Ok(Self {
            prefix_count: parts.prefix_count,
            offsets_raw: parts.offsets_raw,
            prefix_bytes: parts.prefix_bytes,
            ids,
        })
    }

    fn parse_table(
        section: &'a [u8],
        validate_monotonic: bool,
    ) -> Result<RadixMultiPrefixParts<'a>, FrseError> {
        if section.len() < size_of::<u16>() {
            return Err(FrseError::Truncated {
                expected: size_of::<u16>() as u64,
                actual: section.len() as u64,
            });
        }
        let prefix_count = u16::from_le_bytes([section[0], section[1]]);
        let p = usize::from(prefix_count);
        if !(2..=RADIX_MULTI_PREFIX_MAX).contains(&p) {
            return Err(FrseError::CorruptBlock {
                detail: "RadixMultiPrefix prefix_count out of 2..=256 range",
            });
        }
        let offsets_bytes = (p + 1) * size_of::<u32>();
        let offsets_end = size_of::<u16>() + offsets_bytes;
        if section.len() < offsets_end {
            return Err(FrseError::Truncated {
                expected: offsets_end as u64,
                actual: section.len() as u64,
            });
        }
        let offsets_raw = &section[size_of::<u16>()..offsets_end];
        let read_off = |i: usize| -> u32 {
            let pos = i * size_of::<u32>();
            u32::from_le_bytes([
                offsets_raw[pos],
                offsets_raw[pos + 1],
                offsets_raw[pos + 2],
                offsets_raw[pos + 3],
            ])
        };
        let total_prefix_bytes = if validate_monotonic {
            if read_off(0) != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "RadixMultiPrefix offsets[0] must be 0",
                });
            }
            let mut prev = 0u32;
            for i in 1..=p {
                let cur = read_off(i);
                if cur < prev {
                    return Err(FrseError::CorruptBlock {
                        detail: "RadixMultiPrefix prefix offsets are not monotonic",
                    });
                }
                prev = cur;
            }
            prev as usize
        } else {
            read_off(p) as usize
        };
        let bytes_end =
            offsets_end
                .checked_add(total_prefix_bytes)
                .ok_or(FrseError::CorruptBlock {
                    detail: "RadixMultiPrefix prefix bytes length overflow",
                })?;
        if section.len() < bytes_end {
            return Err(FrseError::Truncated {
                expected: bytes_end as u64,
                actual: section.len() as u64,
            });
        }
        Ok(RadixMultiPrefixParts {
            prefix_count,
            offsets_raw,
            prefix_bytes: &section[offsets_end..bytes_end],
            ids_slice: &section[bytes_end..],
        })
    }

    #[inline(always)]
    pub(super) const fn prefix_count(&self) -> usize {
        self.prefix_count as usize
    }

    #[inline(always)]
    fn offset_at(&self, index: usize) -> usize {
        let pos = index * size_of::<u32>();
        u32::from_le_bytes([
            self.offsets_raw[pos],
            self.offsets_raw[pos + 1],
            self.offsets_raw[pos + 2],
            self.offsets_raw[pos + 3],
        ]) as usize
    }

    #[inline(always)]
    pub(super) fn prefix(&self, id: usize) -> &'a [u8] {
        let start = self.offset_at(id);
        let end = self.offset_at(id + 1);
        &self.prefix_bytes[start..end]
    }

    #[inline(always)]
    pub(super) fn prefix_len(&self, id: usize) -> usize {
        self.offset_at(id + 1) - self.offset_at(id)
    }

    /// Return the common byte length if the prefix table is non-empty and every prefix has the
    /// exact same length.
    #[inline]
    pub(super) fn uniform_prefix_len(&self) -> Option<usize> {
        let count = self.prefix_count();
        (count > 0)
            .then(|| self.prefix_len(0))
            .filter(|&p0| (1..count).all(|id| self.prefix_len(id) == p0))
    }

    #[inline(always)]
    pub(super) const fn prefix_bytes_all(&self) -> &'a [u8] {
        self.prefix_bytes
    }

    #[inline(always)]
    pub(super) const fn ids(&self) -> MiniBlockIdsView<'a> {
        self.ids
    }

    #[inline(always)]
    pub(super) fn unpack_ids_group(
        &self,
        group_index: usize,
        out: &mut [u32; PACKED_GROUP_SIZE],
    ) -> usize {
        self.ids.unpack_group(group_index, out)
    }

    /// 256-bit presence mask over all bytes appearing in any prefix entry.
    pub(super) fn byte_mask(&self) -> ByteMask {
        ByteMask::from_slice(self.prefix_bytes)
    }

    #[inline]
    pub(super) fn fill_res_lens(
        &self,
        rlens: &[u32],
        id_buf: &[u32; PACKED_GROUP_SIZE],
        res_lens: &mut [u32; PACKED_GROUP_SIZE],
    ) {
        for (i, &rl) in rlens.iter().enumerate() {
            let plen = self.prefix_len(id_buf[i] as usize);
            res_lens[i] = if rl == 0 {
                0
            } else {
                rl - narrow::<u32, _>(plen)
            };
        }
    }
}

/// Zero-copy view over `[7] RESIDUALS` for `ResidualMode::Raw`, abstracting the optional
/// per-group `u32` offset directory used when `const_prefix` combines with zero-length rows.
#[derive(Debug, Clone, Copy)]
pub(super) struct RawPayloadView<'a> {
    group_offsets: Option<RadixPayloadView<'a>>,
    pub(super) data: &'a [u8],
    cp_len: u32,
}

impl<'a> RawPayloadView<'a> {
    #[inline]
    pub(super) fn open_trusted(
        framed: FramedLayout,
        bytes: &'a [u8],
        payload_span: SectionSpan,
    ) -> Result<Self, FrseError> {
        let section = payload_span.slice(bytes);
        let cp_len = framed.const_prefix.map_or(0u32, |s| s.len);
        if framed.raw_has_group_offsets() {
            let rv = RadixPayloadView::open_trusted(section, framed.header.num_rows)?;
            Ok(Self {
                group_offsets: Some(rv),
                data: rv.payload,
                cp_len,
            })
        } else {
            Ok(Self {
                group_offsets: None,
                data: section,
                cp_len,
            })
        }
    }

    /// Byte offset inside `self.data` where 64-row group `group_index` begins.
    #[inline(always)]
    pub(super) fn group_offset(
        &self,
        group_index: usize,
        lens: IndexedPackedU32<'_>,
        plens: Option<IndexedPackedU32<'_>>,
    ) -> usize {
        if let Some(rv) = self.group_offsets {
            rv.group_packed_offset(group_index)
        } else if self.data.is_empty() {
            // Zero-byte residual section (e.g. every non-empty row equals `const_prefix`): all
            // residual slices are empty regardless of intervening zero-length rows.
            0
        } else {
            let plen_cum = plens.map_or(0u32, |p| p.group_cum(group_index));
            let cp_cum = (group_index * PACKED_GROUP_SIZE) * (self.cp_len as usize);
            (lens.group_cum(group_index) - plen_cum) as usize - cp_cum
        }
    }

    /// Exact residual byte length for a single row given its decoded `row_len` and Delta16 `plen`.
    #[inline(always)]
    pub(super) const fn row_res_len(row_len: u32, cp_len: u32, plen: u32) -> usize {
        if row_len == 0 {
            0
        } else {
            (row_len - cp_len - plen) as usize
        }
    }

    /// Unpack 64-row group `g` lengths into `buf` and fill cumulative raw-residual byte offsets
    /// `raw_offs[0..=glen]`, returning `glen`.
    #[inline]
    pub(super) fn unpack_group_offsets(
        &self,
        g: usize,
        row_lens: IndexedPackedU32<'_>,
        prefix_lens: Option<IndexedPackedU32<'_>>,
        buf: &mut GroupLens,
        raw_offs: &mut [usize; PACKED_GROUP_SIZE + 1],
    ) -> usize {
        let glen = buf.unpack(g, row_lens, prefix_lens);
        raw_offs[0] = self.group_offset(g, row_lens, prefix_lens);
        for i in 0..glen {
            raw_offs[i + 1] =
                raw_offs[i] + Self::row_res_len(buf.rlens[i], self.cp_len, buf.plens[i]);
        }
        glen
    }
}

/// Parsed `[7] RESIDUALS` layout for `Radix` modes:
/// `group_packed_offsets: [u32 LE; G]` (`G = ceil(num_rows / 64)`) + raw packed payload.
#[derive(Debug, Clone, Copy)]
pub(super) struct RadixPayloadView<'a> {
    group_offsets_raw: &'a [u8],
    pub(super) payload: &'a [u8],
}

impl<'a> RadixPayloadView<'a> {
    #[inline]
    pub(super) fn open_trusted(section: &'a [u8], num_rows: u32) -> Result<Self, FrseError> {
        let group_count = (num_rows as usize).div_ceil(PACKED_GROUP_SIZE);
        let dir_bytes = group_count * size_of::<u32>();
        if section.len() < dir_bytes {
            return Err(FrseError::Truncated {
                expected: dir_bytes as u64,
                actual: section.len() as u64,
            });
        }
        Ok(Self {
            group_offsets_raw: &section[..dir_bytes],
            payload: &section[dir_bytes..],
        })
    }

    #[inline(always)]
    pub(super) fn group_packed_offset(&self, group_index: usize) -> usize {
        let off = group_index * size_of::<u32>();
        u32::from_le_bytes([
            self.group_offsets_raw[off],
            self.group_offsets_raw[off + 1],
            self.group_offsets_raw[off + 2],
            self.group_offsets_raw[off + 3],
        ]) as usize
    }
}

/// Parsed `[2] RADIX_META` + optional `[6] EXCEPTIONS`.
pub(super) enum ParsedRadixMeta {
    Nibble16 {
        alphabet: Alphabet16,
    },
    Radix64 {
        alphabet: Alphabet64,
    },
    SkeletonNibble16 {
        alphabet: Alphabet16,
        skeleton: Box<SkeletonTemplate>,
    },
}

impl ParsedRadixMeta {
    pub(super) fn parse(mode: ResidualMode, section: &[u8]) -> Result<Self, FrseError> {
        let mut reader = WireReader::new(section);
        let meta = match mode {
            ResidualMode::Nibble16 => Self::Nibble16 {
                alphabet: Alphabet16::read_wire(&mut reader)?,
            },
            ResidualMode::Radix64 => Self::Radix64 {
                alphabet: Alphabet64::read_wire(&mut reader)?,
            },
            ResidualMode::SkeletonNibble16 => {
                let alphabet = Alphabet16::read_wire(&mut reader)?;
                let skeleton = Box::new(SkeletonTemplate::read_wire(&mut reader)?);
                Self::SkeletonNibble16 { alphabet, skeleton }
            }
            _ => {
                return Err(FrseError::CorruptBlock {
                    detail: "non-radix residual mode in radix metadata parser",
                });
            }
        };
        reader.finish()?;
        Ok(meta)
    }

    #[inline(always)]
    pub(super) fn packed_len_for_clean_row(&self, residual_len: usize) -> usize {
        if residual_len == 0 {
            return 0;
        }
        match self {
            Self::Nibble16 { .. } => residual_len.div_ceil(2),
            Self::Radix64 { .. } => (residual_len * 6).div_ceil(8),
            Self::SkeletonNibble16 { skeleton, .. } => {
                usize::from(skeleton.variable_len()).div_ceil(2)
            }
        }
    }

    /// Early-exit prefix equality check (exact or ASCII-CI) for one clean radix row
    /// (`expected.len() <= res_len`).
    #[inline]
    pub(super) fn clean_row_starts_with_case<const IGNORE_ASCII_CASE: bool>(
        &self,
        packed: &[u8],
        expected: &[u8],
    ) -> bool {
        match self {
            Self::Nibble16 { alphabet } => {
                packed_alphabet_starts_with::<_, IGNORE_ASCII_CASE>(alphabet, packed, expected)
            }
            Self::Radix64 { alphabet } => {
                packed_alphabet_starts_with::<_, IGNORE_ASCII_CASE>(alphabet, packed, expected)
            }
            Self::SkeletonNibble16 { alphabet, skeleton } => {
                let tlen = usize::from(skeleton.total_len());
                expected.len() <= tlen
                    && expected.iter().enumerate().all(|(i, &b)| {
                        byte_eq_case::<IGNORE_ASCII_CASE>(skeleton.byte_at(packed, alphabet, i), b)
                    })
            }
        }
    }

    /// Early-exit suffix equality check (exact or ASCII-CI) for one clean radix row
    /// (`expected.len() <= res_len`).
    #[inline]
    pub(super) fn clean_row_ends_with_case<const IGNORE_ASCII_CASE: bool>(
        &self,
        packed: &[u8],
        res_len: usize,
        expected: &[u8],
    ) -> bool {
        match self {
            Self::Nibble16 { alphabet } => packed_alphabet_ends_with::<_, IGNORE_ASCII_CASE>(
                alphabet, packed, res_len, expected,
            ),
            Self::Radix64 { alphabet } => packed_alphabet_ends_with::<_, IGNORE_ASCII_CASE>(
                alphabet, packed, res_len, expected,
            ),
            Self::SkeletonNibble16 { alphabet, skeleton } => {
                let tlen = usize::from(skeleton.total_len());
                let start = tlen - expected.len();
                expected.iter().enumerate().rev().all(|(i, &b)| {
                    byte_eq_case::<IGNORE_ASCII_CASE>(
                        skeleton.byte_at(packed, alphabet, start + i),
                        b,
                    )
                })
            }
        }
    }

    #[inline]
    pub(super) fn clean_row_cmp_lcp(
        &self,
        packed: &[u8],
        res_len: usize,
        target: &[u8],
    ) -> (Ordering, usize) {
        match self {
            Self::Nibble16 { alphabet } => {
                packed_alphabet_cmp_lcp(alphabet, packed, res_len, target)
            }
            Self::Radix64 { alphabet } => {
                packed_alphabet_cmp_lcp(alphabet, packed, res_len, target)
            }
            Self::SkeletonNibble16 { alphabet, skeleton } => {
                let tlen = usize::from(skeleton.total_len());
                let check = tlen.min(target.len());
                for (i, &tb) in target[..check].iter().enumerate() {
                    let b = skeleton.byte_at(packed, alphabet, i);
                    if b != tb {
                        return (b.cmp(&tb), i);
                    }
                }
                (tlen.cmp(&target.len()), check)
            }
        }
    }
}

/// Access optional `[6] EXCEPTIONS` via a thread-local cache keyed by `(row_count, wire bytes)`
/// (zero heap allocation on repeat queries against the same page).
#[inline]
fn with_page_radix_exceptions<R>(
    span: Option<SectionSpan>,
    bytes: &[u8],
    row_count: u32,
    f: impl FnOnce(Option<&RadixExceptions>) -> R,
) -> Result<R, FrseError> {
    let Some(span) = span else {
        return Ok(f(None));
    };
    let section = span.slice(bytes);
    let cached = PAGE_RADIX_EXCEPTIONS.take();
    let (cached_wire, exceptions) = match cached {
        Some((cached_rows, wire, ex))
            if cached_rows == row_count && !wire.is_empty() && wire.as_slice() == section =>
        {
            (wire, ex)
        }
        other => {
            let mut reader = WireReader::new(section);
            let ex = RadixExceptions::read_wire(&mut reader, row_count as usize)?;
            reader.finish()?;
            let mut wire = other.map_or_else(Vec::new, |(_, w, _)| w);
            wire.clear();
            wire.extend_from_slice(section);
            (wire, ex)
        }
    };
    let result = f(Some(&exceptions));
    PAGE_RADIX_EXCEPTIONS.set(Some((row_count, cached_wire, exceptions)));
    Ok(result)
}

/// Cold cache-miss path for [`with_page_symbol_table`]: reloads `section` into a recycled or
/// newly allocated slot at index 0.
#[cold]
#[inline(never)]
fn reload_page_symbol_table(cache: &mut Vec<SymbolTableCacheEntry>, section: &[u8], tag: u64) {
    let mut entry = if cache.len() < SYMBOL_TABLE_TLS_SLOTS {
        SymbolTableCacheEntry {
            tag: 0,
            wire: Vec::new(),
            table: SymbolTable::empty(),
        }
    } else {
        cache.pop().expect("cache non-empty")
    };
    let mut reader = WireReader::new(section);
    entry
        .table
        .reload_from_wire(&mut reader)
        .expect("trusted or validated SymbolTable wire section");
    entry.tag = tag;
    entry.wire.clear();
    entry.wire.extend_from_slice(section);
    cache.insert(0, entry);
}

/// Unpack `[1] SYMBOL_TABLE` into a reusable 16-slot per-thread LRU `SymbolTable` cache keyed by
/// wire bytes (zero heap allocation and zero reload on repeat queries across up to 16 concurrent
/// columns per worker thread) and run `f(&symbol_table)`.
#[inline]
fn with_page_symbol_table<R>(section: &[u8], f: impl FnOnce(&SymbolTable) -> R) -> R {
    let tag = symbol_section_tag(section);
    let mut cache = PAGE_SYMBOL_TABLE.take();
    let hit_first = cache
        .first()
        .is_some_and(|e| e.tag == tag && e.wire.as_slice() == section);
    if !hit_first {
        if let Some(pos) = cache
            .iter()
            .skip(1)
            .position(|e| e.tag == tag && e.wire.as_slice() == section)
        {
            cache[..=pos + 1].rotate_right(1);
        } else {
            reload_page_symbol_table(&mut cache, section, tag);
        }
    }

    let result = f(&cache[0].table);
    PAGE_SYMBOL_TABLE.set(cache);
    result
}

/// Borrowed context for computing per-row packed spans within a 64-row radix group.
#[derive(Clone, Copy)]
pub(super) struct RadixGroupCtx<'a> {
    pub(super) radix_view: RadixPayloadView<'a>,
    pub(super) meta: &'a ParsedRadixMeta,
    pub(super) exceptions: Option<&'a RadixExceptions>,
    pub(super) validity: PageValidity<'a>,
    pub(super) cp: &'a [u8],
    pub(super) rmp: Option<RadixMultiPrefixView<'a>>,
    pub(super) row_count: u32,
}

impl<'a> RadixGroupCtx<'a> {
    #[inline(always)]
    pub(super) fn cp_len(self) -> u32 {
        narrow(self.cp.len())
    }

    #[inline(always)]
    pub(super) fn row_prefix(self, prefix_id: usize) -> &'a [u8] {
        match self.rmp {
            Some(rmp) => rmp.prefix(prefix_id),
            None => self.cp,
        }
    }

    /// Compute per-row packed `(start, end)` spans for a single 64-row radix group into
    /// `spans[..group_len]`.
    #[inline]
    pub(super) fn compute_group_spans(
        self,
        group_index: usize,
        res_lens: &[u32; PACKED_GROUP_SIZE],
        spans: &mut [(u32, u32); PACKED_GROUP_SIZE],
    ) -> usize {
        let row_count = self.row_count as usize;
        let group_len = group_row_count(row_count, group_index);
        let valid_word = self.validity.word(group_index, row_count);
        let exc_mask = self
            .exceptions
            .map_or(0u64, |ex| ex.group_mask(group_index));
        let clean_mask = valid_word & !exc_mask;
        let mut pos: u32 = narrow(self.radix_view.group_packed_offset(group_index));
        for lane in 0..group_len {
            let rlen = res_lens[lane] as usize;
            if ((clean_mask >> lane) & 1) == 0 || rlen == 0 {
                spans[lane] = (pos, pos);
                continue;
            }
            let plen: u32 = narrow(self.meta.packed_len_for_clean_row(rlen));
            spans[lane] = (pos, pos + plen);
            pos += plen;
        }
        group_len
    }

    /// Decode the first `target.len()` bytes of one radix row (clean or exception) into `target`.
    #[inline]
    pub(super) fn decode_row_prefix(
        self,
        row_id: usize,
        (pstart, pend): (u32, u32),
        target: &mut [u8],
    ) {
        if target.is_empty() {
            return;
        }
        if pstart == pend {
            if let Some(raw_exc) = self.exceptions.and_then(|e| e.get(narrow(row_id))) {
                target.copy_from_slice(&raw_exc[..target.len()]);
            }
            return;
        }
        let packed = &self.radix_view.payload[pstart as usize..pend as usize];
        match self.meta {
            ParsedRadixMeta::Nibble16 { alphabet } => {
                decode_nibble16_scalar(packed, target.len(), alphabet, target);
            }
            ParsedRadixMeta::Radix64 { alphabet } => {
                decode_radix64_scalar(packed, target.len(), alphabet, target);
            }
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                let mut buf = [0u8; 64];
                let tlen = usize::from(skeleton.total_len());
                skeleton.decode_row_scalar(packed, alphabet, &mut buf[..tlen]);
                target.copy_from_slice(&buf[..target.len()]);
            }
        }
    }

    /// Early-exit prefix equality check for one radix row against `expected`
    /// (`expected.len() <= res_len`).
    #[inline]
    pub(super) fn row_starts_with(self, row_id: usize, span: (u32, u32), expected: &[u8]) -> bool {
        self.row_starts_with_case::<false>(row_id, span, expected)
    }

    /// Early-exit prefix equality check (exact or ASCII-CI) for one radix row
    /// (`expected.len() <= res_len`).
    #[inline]
    pub(super) fn row_starts_with_case<const IGNORE_ASCII_CASE: bool>(
        self,
        row_id: usize,
        (pstart, pend): (u32, u32),
        expected: &[u8],
    ) -> bool {
        if expected.is_empty() {
            return true;
        }
        if pstart == pend {
            return self
                .exceptions
                .and_then(|e| e.get(narrow(row_id)))
                .is_some_and(|raw| {
                    raw.len() >= expected.len()
                        && if IGNORE_ASCII_CASE {
                            raw[..expected.len()].eq_ignore_ascii_case(expected)
                        } else {
                            &raw[..expected.len()] == expected
                        }
                });
        }
        let packed = &self.radix_view.payload[pstart as usize..pend as usize];
        self.meta
            .clean_row_starts_with_case::<IGNORE_ASCII_CASE>(packed, expected)
    }

    #[inline]
    pub(super) fn row_lcp_case<const IGNORE_ASCII_CASE: bool>(
        self,
        row_id: usize,
        res_len: usize,
        (pstart, pend): (u32, u32),
        target: &[u8],
    ) -> usize {
        let check = res_len.min(target.len());
        if check == 0 {
            return 0;
        }
        if pstart == pend {
            let raw = self
                .exceptions
                .and_then(|e| e.get(narrow(row_id)))
                .expect("validated non-empty radix exception row");
            return if IGNORE_ASCII_CASE {
                raw[..check]
                    .iter()
                    .zip(target[..check].iter())
                    .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
                    .count()
            } else {
                lcp_len(&raw[..check], &target[..check])
            };
        }
        let packed = &self.radix_view.payload[pstart as usize..pend as usize];
        match self.meta {
            ParsedRadixMeta::Nibble16 { alphabet } => (0..check)
                .take_while(|&i| {
                    byte_eq_case::<IGNORE_ASCII_CASE>(alphabet.byte_at(packed, i), target[i])
                })
                .count(),
            ParsedRadixMeta::Radix64 { alphabet } => (0..check)
                .take_while(|&i| {
                    byte_eq_case::<IGNORE_ASCII_CASE>(alphabet.byte_at(packed, i), target[i])
                })
                .count(),
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => (0..check)
                .take_while(|&i| {
                    byte_eq_case::<IGNORE_ASCII_CASE>(
                        skeleton.byte_at(packed, alphabet, i),
                        target[i],
                    )
                })
                .count(),
        }
    }

    #[inline]
    pub(super) fn row_cmp_lcp(
        self,
        row_id: usize,
        res_len: usize,
        (pstart, pend): (u32, u32),
        target: &[u8],
    ) -> (Ordering, usize) {
        if res_len == 0 {
            return (0usize.cmp(&target.len()), 0);
        }
        if pstart == pend {
            let raw = self
                .exceptions
                .and_then(|e| e.get(narrow(row_id)))
                .expect("validated non-empty radix exception row");
            return slice_cmp_lcp(raw, target);
        }
        let packed = &self.radix_view.payload[pstart as usize..pend as usize];
        self.meta.clean_row_cmp_lcp(packed, res_len, target)
    }
}

/// Reusable stack buffers for unpacking a 64-row radix group (lengths, prefix IDs, residual
/// lengths, and packed payload spans).
pub(super) struct RadixGroupBuf {
    pub(super) lens: GroupLens,
    pub(super) ids: [u32; PACKED_GROUP_SIZE],
    pub(super) res_lens: [u32; PACKED_GROUP_SIZE],
    pub(super) spans: [(u32, u32); PACKED_GROUP_SIZE],
}

impl RadixGroupBuf {
    #[inline(always)]
    pub(super) const fn new() -> Self {
        Self {
            lens: GroupLens::new(),
            ids: [0u32; PACKED_GROUP_SIZE],
            res_lens: [0u32; PACKED_GROUP_SIZE],
            spans: [(0u32, 0u32); PACKED_GROUP_SIZE],
        }
    }

    #[inline]
    pub(super) fn unpack(
        &mut self,
        ctx: RadixGroupCtx<'_>,
        g: usize,
        row_lens: IndexedPackedU32<'_>,
        prefix_lens: Option<IndexedPackedU32<'_>>,
    ) -> usize {
        let glen = self.lens.unpack(g, row_lens, prefix_lens);
        if let Some(rmp) = ctx.rmp {
            let _ = rmp.unpack_ids_group(g, &mut self.ids);
            rmp.fill_res_lens(&self.lens.rlens[..glen], &self.ids, &mut self.res_lens);
        } else if prefix_lens.is_none() && ctx.cp.is_empty() {
            self.res_lens[..glen].copy_from_slice(&self.lens.rlens[..glen]);
        } else {
            let cp_len = ctx.cp_len();
            for i in 0..glen {
                self.res_lens[i] = narrow(RawPayloadView::row_res_len(
                    self.lens.rlens[i],
                    cp_len,
                    self.lens.plens[i],
                ));
            }
        }
        ctx.compute_group_spans(g, &self.res_lens, &mut self.spans);
        glen
    }
}

/// Strict `O(|row|)` backward-skip walk inside a 16-row `Delta16` group (within an already
/// unpacked 64-row group buffer).
///
/// Walks `k` backward from `lane - 1` down to `lane & !15`, invoking `visit_span(k, pk, needed)`
/// only for rows with `body_len[k] > 0` (`rlen_buf[k] > cp_len`) whose suffix supplies body bytes
/// `[pk..needed]` (`0..(needed - pk)` of suffix `k`). Returns `true` if `needed` reaches `0`
/// without early break, or the value broken with.
#[inline]
pub(super) fn delta16_backward_walk(
    rlen_buf: &[u32; PACKED_GROUP_SIZE],
    plen_buf: &[u32; PACKED_GROUP_SIZE],
    cp_len: u32,
    lane: usize,
    mut needed: usize,
    mut visit_span: impl FnMut(usize, usize, usize) -> ControlFlow<bool>,
) -> bool {
    let d16_start = lane & !(DELTA16_GROUP_SIZE - 1);
    let mut k = lane;
    while needed > 0 {
        assert!(k > d16_start, "validated Delta16 leader has plen == 0");
        k -= 1;
        if rlen_buf[k] <= cp_len {
            continue;
        }
        let pk = plen_buf[k] as usize;
        if pk >= needed {
            continue;
        }
        if let ControlFlow::Break(result) = visit_span(k, pk, needed) {
            return result;
        }
        needed = pk;
    }
    true
}

#[inline(always)]
fn byte_eq_case<const IGNORE_ASCII_CASE: bool>(a: u8, b: u8) -> bool {
    if IGNORE_ASCII_CASE {
        a.eq_ignore_ascii_case(&b)
    } else {
        a == b
    }
}

#[inline(always)]
fn packed_alphabet_starts_with<A: PackedAlphabet, const IGNORE_ASCII_CASE: bool>(
    alphabet: &A,
    packed: &[u8],
    expected: &[u8],
) -> bool {
    expected
        .iter()
        .enumerate()
        .all(|(i, &b)| byte_eq_case::<IGNORE_ASCII_CASE>(alphabet.byte_at_index(packed, i), b))
}

#[inline(always)]
fn packed_alphabet_ends_with<A: PackedAlphabet, const IGNORE_ASCII_CASE: bool>(
    alphabet: &A,
    packed: &[u8],
    res_len: usize,
    expected: &[u8],
) -> bool {
    let start = res_len - expected.len();
    expected.iter().enumerate().rev().all(|(i, &b)| {
        byte_eq_case::<IGNORE_ASCII_CASE>(alphabet.byte_at_index(packed, start + i), b)
    })
}

#[inline(always)]
fn packed_alphabet_cmp_lcp<A: PackedAlphabet>(
    alphabet: &A,
    packed: &[u8],
    res_len: usize,
    target: &[u8],
) -> (Ordering, usize) {
    let check = res_len.min(target.len());
    for (i, &tb) in target[..check].iter().enumerate() {
        let b = alphabet.byte_at_index(packed, i);
        if b != tb {
            return (b.cmp(&tb), i);
        }
    }
    (res_len.cmp(&target.len()), check)
}

#[inline]
pub(super) fn slice_cmp_lcp(left: &[u8], right: &[u8]) -> (Ordering, usize) {
    let lcp = lcp_len(left, right);
    (left[lcp..].cmp(&right[lcp..]), lcp)
}

// ================================================================================================
// `O(log D)` sorted-unique binary search over embedded `Framed` `DICT_PAGE` pages
// ================================================================================================

/// Query dispatched through a single `FramedPage` dictionary lookup without duplicating layout
/// dispatch across point, range, and prefix queries.
#[derive(Clone, Copy)]
enum SortedQuery<'a> {
    Point(&'a [u8]),
    Range(Bound<&'a [u8]>, Bound<&'a [u8]>),
    Prefix(&'a [u8]),
}

#[inline(always)]
fn empty_slice_in_bounds(lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    let lower_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => lo.is_empty(),
        Bound::Excluded(_) => false,
    };
    let upper_ok = match upper {
        Bound::Unbounded | Bound::Included(_) => true,
        Bound::Excluded(hi) => !hi.is_empty(),
    };
    lower_ok && upper_ok
}

#[inline(always)]
fn ord_satisfies_upper(ord: Ordering, upper: Bound<&[u8]>) -> bool {
    match upper {
        Bound::Unbounded => true,
        Bound::Included(_) => ord != Ordering::Greater,
        Bound::Excluded(_) => ord == Ordering::Less,
    }
}

#[inline(always)]
fn ord_satisfies_lower(ord: Ordering, lower: Bound<&[u8]>) -> bool {
    match lower {
        Bound::Unbounded => true,
        Bound::Included(_) => ord != Ordering::Less,
        Bound::Excluded(_) => ord == Ordering::Greater,
    }
}

impl FrsePage<'_> {
    /// Binary search a `SORTED_UNIQUE` `Framed` dictionary page for `target`, returning `Ok(id)` on
    /// exact hit or `Err(insert_pos)` (the first index with `entry[id] > target`).
    pub(super) fn sorted_binary_search(self, target: &[u8]) -> Result<Result<u32, u32>, FrseError> {
        let PageKind::Framed(dict) = self.kind() else {
            unreachable!("dict_page is always a Framed layout");
        };
        let count = dict.num_rows();
        if count == 0 {
            return Ok(Err(0));
        }
        let lens = dict.row_lens()?;
        let cp = dict.const_prefix();
        let (start_id, search_target) = if !cp.is_empty() {
            let has_empty_0 = lens.value_at(0) == 0;
            let first_cp = u32::from(has_empty_0);
            if target.is_empty() {
                return Ok(if has_empty_0 { Ok(0) } else { Err(0) });
            }
            let check = target.len().min(cp.len());
            match target[..check].cmp(&cp[..check]) {
                Ordering::Less => return Ok(Err(first_cp)),
                Ordering::Greater => return Ok(Err(count)),
                Ordering::Equal if target.len() < cp.len() => return Ok(Err(first_cp)),
                Ordering::Equal => {}
            }
            (first_cp, &target[cp.len()..])
        } else {
            (0u32, target)
        };
        if start_id >= count {
            return Ok(Err(count));
        }
        if let Some(plens) = dict.delta16_prefix_lens()? {
            // For SORTED_UNIQUE with const_prefix (or plain empty entry at 0), handle `body == b""`
            // at `start_id` in O(1) so `first_body` is the exact group-0 Delta16 leader.
            let is_empty_body = lens.value_at(start_id as usize) == dict.cp_len();
            if search_target.is_empty() {
                return Ok(if is_empty_body {
                    Ok(start_id)
                } else {
                    Err(start_id)
                });
            }
            let first_body = start_id + u32::from(is_empty_body);
            if first_body >= count {
                return Ok(Err(count));
            }
            return dict.sorted_query_delta16(
                lens,
                plens,
                first_body,
                SortedQuery::Point(search_target),
            );
        }
        dict.sorted_query_direct(lens, start_id, SortedQuery::Point(search_target))
    }

    /// Return `true` iff at least one entry in this `SORTED_UNIQUE` `Framed` dictionary page falls
    /// within `(lower, upper)`, using at most a single `O(log D)` search (or `O(1)` when either
    /// bound is unbounded).
    pub(super) fn sorted_range_overlaps(
        self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
    ) -> Result<bool, FrseError> {
        let PageKind::Framed(dict) = self.kind() else {
            unreachable!("dict_page is always a Framed layout");
        };
        let count = dict.num_rows();
        if count == 0 || is_empty_range(lower, upper) {
            return Ok(false);
        }
        if matches!((lower, upper), (Bound::Unbounded, Bound::Unbounded)) {
            return Ok(true);
        }
        let lens = dict.row_lens()?;
        let cp = dict.const_prefix();
        let (start_id, body_lo, body_hi) = if !cp.is_empty() {
            let has_empty_0 = lens.value_at(0) == 0;
            if has_empty_0 && empty_slice_in_bounds(lower, upper) {
                return Ok(true);
            }
            let Some((blo, bhi)) = strip_prefix_from_bounds(cp, lower, upper) else {
                return Ok(false);
            };
            if is_empty_range(blo, bhi) {
                return Ok(false);
            }
            (u32::from(has_empty_0), blo, bhi)
        } else {
            (0u32, lower, upper)
        };
        if start_id >= count {
            return Ok(false);
        }
        if matches!((body_lo, body_hi), (Bound::Unbounded, Bound::Unbounded)) {
            return Ok(true);
        }
        if let Some(plens) = dict.delta16_prefix_lens()? {
            let is_empty_body = lens.value_at(start_id as usize) == dict.cp_len();
            if is_empty_body && empty_slice_in_bounds(body_lo, body_hi) {
                return Ok(true);
            }
            let first_body = start_id + u32::from(is_empty_body);
            if first_body >= count {
                return Ok(false);
            }
            return Ok(dict
                .sorted_query_delta16(
                    lens,
                    plens,
                    first_body,
                    SortedQuery::Range(body_lo, body_hi),
                )?
                .is_ok());
        }
        Ok(dict
            .sorted_query_direct(lens, start_id, SortedQuery::Range(body_lo, body_hi))?
            .is_ok())
    }

    /// Return `true` iff at least one entry in this `SORTED_UNIQUE` `Framed` dictionary page
    /// starts with `prefix`, using a single `O(log D)` search with zero heap allocations.
    pub(super) fn sorted_prefix_overlaps(self, prefix: &[u8]) -> Result<bool, FrseError> {
        let PageKind::Framed(dict) = self.kind() else {
            unreachable!("dict_page is always a Framed layout");
        };
        let count = dict.num_rows();
        if count == 0 {
            return Ok(false);
        }
        if prefix.is_empty() {
            return Ok(true);
        }
        let lens = dict.row_lens()?;
        let cp = dict.const_prefix();
        let (start_id, body_prefix) = if !cp.is_empty() {
            let has_empty_0 = lens.value_at(0) == 0;
            let first_cp = u32::from(has_empty_0);
            if first_cp >= count {
                return Ok(false);
            }
            if prefix.len() <= cp.len() {
                return Ok(cp.starts_with(prefix));
            }
            if !prefix.starts_with(cp) {
                return Ok(false);
            }
            (first_cp, &prefix[cp.len()..])
        } else {
            (0u32, prefix)
        };
        if start_id >= count {
            return Ok(false);
        }
        if body_prefix.is_empty() {
            return Ok(true);
        }
        if let Some(plens) = dict.delta16_prefix_lens()? {
            let is_empty_body = lens.value_at(start_id as usize) == dict.cp_len();
            let first_body = start_id + u32::from(is_empty_body);
            if first_body >= count {
                return Ok(false);
            }
            return Ok(dict
                .sorted_query_delta16(lens, plens, first_body, SortedQuery::Prefix(body_prefix))?
                .is_ok());
        }
        Ok(dict
            .sorted_query_direct(lens, start_id, SortedQuery::Prefix(body_prefix))?
            .is_ok())
    }

    /// First index `i` in `0..=dict_count` with `entry[i] >= target` (strictly sorted unique).
    #[inline]
    pub(super) fn sorted_partition_point_lt(self, target: &[u8]) -> Result<u32, FrseError> {
        Ok(match self.sorted_binary_search(target)? {
            Ok(i) | Err(i) => i,
        })
    }

    /// First index `i` in `0..=dict_count` with `entry[i] > target` (strictly sorted unique).
    #[inline]
    pub(super) fn sorted_partition_point_le(self, target: &[u8]) -> Result<u32, FrseError> {
        Ok(match self.sorted_binary_search(target)? {
            Ok(i) => i + 1,
            Err(i) => i,
        })
    }
}

#[inline(always)]
fn cmp_slice_or_prefix(slice: &[u8], rhs: &[u8], is_prefix: bool) -> Ordering {
    if is_prefix {
        if slice.starts_with(rhs) {
            Ordering::Equal
        } else {
            Ordering::Greater
        }
    } else {
        slice.cmp(rhs)
    }
}

impl FramedPage<'_> {
    fn sorted_query_direct(
        self,
        lens: IndexedPackedU32<'_>,
        start_id: u32,
        query: SortedQuery<'_>,
    ) -> Result<Result<u32, u32>, FrseError> {
        let count = self.num_rows();
        match self.layout.residuals {
            ResidualLayout::Empty => Ok(eval_empty_query(count, query)),
            ResidualLayout::Raw { payload } if self.cp_len() == 0 => {
                if let Some(clen) = lens.constant_value() {
                    let raw = self.slice(payload);
                    let stride = clen as usize;
                    Ok(eval_direct_query(
                        start_id,
                        count,
                        query,
                        |mid, rhs, is_prefix| {
                            let off = (mid as usize) * stride;
                            cmp_slice_or_prefix(&raw[off..off + stride], rhs, is_prefix)
                        },
                    ))
                } else {
                    self.sorted_query_direct_raw(lens, start_id, query, payload)
                }
            }
            ResidualLayout::Raw { payload } => {
                self.sorted_query_direct_raw(lens, start_id, query, payload)
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.sorted_query_direct_symbol(start_id, query, (symbol_table, payload)),
            ResidualLayout::Radix { .. } => self.sorted_query_direct_radix(lens, start_id, query),
            ResidualLayout::RowLz { payload } => {
                let lz_view = self.row_lz_view(payload)?;
                let cp_len = self.cp_len();
                let mut scratch = Vec::new();
                Ok(eval_direct_query(
                    start_id,
                    count,
                    query,
                    |mid, rhs, is_prefix| {
                        let row = mid as usize;
                        let rlen = lens.value_at(row);
                        let res_len = RawPayloadView::row_res_len(rlen, cp_len, 0);
                        scratch.resize(res_len, 0);
                        lz_view.decode_row(row, &mut scratch);
                        cmp_slice_or_prefix(&scratch, rhs, is_prefix)
                    },
                ))
            }
        }
    }

    fn sorted_query_direct_symbol(
        self,
        start_id: u32,
        query: SortedQuery<'_>,
        (symbol_table, payload): (SectionSpan, SectionSpan),
    ) -> Result<Result<u32, u32>, FrseError> {
        let sym_view = self.symbol_view(payload)?;
        let mut cached_g = usize::MAX;
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        Ok(self.with_symbol_table(symbol_table, |table| {
            eval_direct_query(start_id, self.num_rows(), query, |mid, rhs, is_prefix| {
                let row = mid as usize;
                let g = row >> 6;
                let lane = row & 63;
                let range = if g == cached_g {
                    tok_offs[lane]..tok_offs[lane + 1]
                } else if lane == 0 {
                    let start = sym_view.tok_counts.group_cum(g) as usize;
                    let len = sym_view.tok_counts.value_at(row) as usize;
                    start..start + len
                } else {
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                    cached_g = g;
                    tok_offs[lane]..tok_offs[lane + 1]
                };
                if is_prefix {
                    if table.early_exit_starts_with::<false>(sym_view.stream, range, rhs) {
                        Ordering::Equal
                    } else {
                        Ordering::Greater
                    }
                } else {
                    table.early_exit_compare(sym_view.stream, range, rhs)
                }
            })
        }))
    }

    fn sorted_query_direct_radix(
        self,
        lens: IndexedPackedU32<'_>,
        start_id: u32,
        query: SortedQuery<'_>,
    ) -> Result<Result<u32, u32>, FrseError> {
        self.with_radix_ctx(|ctx| {
            let mut cached_g = usize::MAX;
            let mut rbuf = RadixGroupBuf::new();
            eval_direct_query(start_id, self.num_rows(), query, |mid, rhs, is_prefix| {
                let row = mid as usize;
                let g = row >> 6;
                if g != cached_g {
                    let _ = rbuf.unpack(ctx, g, lens, None);
                    cached_g = g;
                }
                let (ord, lcp) = cmp_direct_radix_row(ctx, row, &rbuf, row & 63, rhs);
                if is_prefix {
                    if lcp >= rhs.len() {
                        Ordering::Equal
                    } else {
                        Ordering::Greater
                    }
                } else {
                    ord
                }
            })
        })
    }

    fn sorted_query_direct_raw(
        self,
        lens: IndexedPackedU32<'_>,
        start_id: u32,
        query: SortedQuery<'_>,
        payload: SectionSpan,
    ) -> Result<Result<u32, u32>, FrseError> {
        let raw_view = self.raw_view(payload)?;
        let mut cached_g = usize::MAX;
        let mut gbuf = GroupLens::new();
        let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
        Ok(eval_direct_query(
            start_id,
            self.num_rows(),
            query,
            |mid, rhs, is_prefix| {
                let row = mid as usize;
                let g = row >> 6;
                if g != cached_g {
                    let _ = raw_view.unpack_group_offsets(g, lens, None, &mut gbuf, &mut raw_offs);
                    cached_g = g;
                }
                let lane = row & 63;
                cmp_slice_or_prefix(
                    &raw_view.data[raw_offs[lane]..raw_offs[lane + 1]],
                    rhs,
                    is_prefix,
                )
            },
        ))
    }

    fn sorted_query_delta16(
        self,
        lens: IndexedPackedU32<'_>,
        plens: IndexedPackedU32<'_>,
        first_body: u32,
        query: SortedQuery<'_>,
    ) -> Result<Result<u32, u32>, FrseError> {
        let count = self.num_rows();
        let bounds = first_body..count;
        match self.layout.residuals {
            ResidualLayout::Empty => Ok(match query {
                SortedQuery::Point(_) => Err(count),
                SortedQuery::Range(_, _) | SortedQuery::Prefix(_) => Err(0),
            }),
            ResidualLayout::Raw { payload } => {
                let raw_view = self.raw_view(payload)?;
                let mut cached_g = usize::MAX;
                let mut gbuf = GroupLens::new();
                let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
                Ok(eval_delta16_query(bounds, plens, query, |row, rhs| {
                    let g = row >> 6;
                    if g != cached_g {
                        let _ = raw_view.unpack_group_offsets(
                            g,
                            lens,
                            Some(plens),
                            &mut gbuf,
                            &mut raw_offs,
                        );
                        cached_g = g;
                    }
                    let lane = row & 63;
                    slice_cmp_lcp(&raw_view.data[raw_offs[lane]..raw_offs[lane + 1]], rhs)
                }))
            }
            ResidualLayout::Symbol {
                symbol_table,
                payload,
            } => self.sorted_query_delta16_symbol(bounds, plens, query, (symbol_table, payload)),
            ResidualLayout::Radix { .. } => self.with_radix_ctx(|ctx| {
                let mut cached_g = usize::MAX;
                let mut rbuf = RadixGroupBuf::new();
                eval_delta16_query(bounds, plens, query, |row, rhs| {
                    let g = row >> 6;
                    if g != cached_g {
                        let _ = rbuf.unpack(ctx, g, lens, Some(plens));
                        cached_g = g;
                    }
                    let lane = row & 63;
                    ctx.row_cmp_lcp(row, rbuf.res_lens[lane] as usize, rbuf.spans[lane], rhs)
                })
            }),
            ResidualLayout::RowLz { payload } => {
                let lz_view = self.row_lz_view(payload)?;
                let cp_len = self.cp_len();
                let mut scratch = Vec::new();
                Ok(eval_delta16_query(bounds, plens, query, |row, rhs| {
                    let rlen = lens.value_at(row);
                    let plen = plens.value_at(row);
                    let res_len = RawPayloadView::row_res_len(rlen, cp_len, plen);
                    scratch.resize(res_len, 0);
                    lz_view.decode_row(row, &mut scratch);
                    slice_cmp_lcp(&scratch, rhs)
                }))
            }
        }
    }

    fn sorted_query_delta16_symbol(
        self,
        bounds: Range<u32>,
        plens: IndexedPackedU32<'_>,
        query: SortedQuery<'_>,
        (symbol_table, payload): (SectionSpan, SectionSpan),
    ) -> Result<Result<u32, u32>, FrseError> {
        let sym_view = self.symbol_view(payload)?;
        let mut cached_g = usize::MAX;
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        Ok(self.with_symbol_table(symbol_table, |table| {
            eval_delta16_query(bounds, plens, query, |row, rhs| {
                let g = row >> 6;
                let lane = row & 63;
                let range = if g == cached_g {
                    tok_offs[lane]..tok_offs[lane + 1]
                } else if lane == 0 {
                    // Group-boundary leaders (`0, 64, 128, ...`) resolve in O(1) without unpacking
                    // all 64 token counts of group `g`.
                    let start = sym_view.tok_counts.group_cum(g) as usize;
                    let len = sym_view.tok_counts.value_at(row) as usize;
                    start..start + len
                } else {
                    let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
                    cached_g = g;
                    tok_offs[lane]..tok_offs[lane + 1]
                };
                table.early_exit_compare_lcp(sym_view.stream, range, rhs)
            })
        }))
    }
}

#[inline]
fn eval_empty_query(count: u32, query: SortedQuery<'_>) -> Result<u32, u32> {
    match query {
        SortedQuery::Point(target) => {
            if target.is_empty() {
                Ok(0)
            } else {
                Err(count)
            }
        }
        SortedQuery::Range(lo, hi) => {
            if empty_slice_in_bounds(lo, hi) {
                Ok(0)
            } else {
                Err(0)
            }
        }
        SortedQuery::Prefix(prefix) => {
            if prefix.is_empty() {
                Ok(0)
            } else {
                Err(0)
            }
        }
    }
}

#[inline]
fn eval_direct_query(
    start_id: u32,
    count: u32,
    query: SortedQuery<'_>,
    mut cmp_row: impl FnMut(u32, &[u8], bool) -> Ordering,
) -> Result<u32, u32> {
    match query {
        SortedQuery::Point(target) => {
            bsearch_direct(start_id, count, |mid| cmp_row(mid, target, false))
        }
        SortedQuery::Prefix(prefix) => {
            let hit = match bsearch_direct(start_id, count, |mid| cmp_row(mid, prefix, false)) {
                Ok(_) => true,
                Err(pos) => pos < count && cmp_row(pos, prefix, true) == Ordering::Equal,
            };
            if hit { Ok(0) } else { Err(0) }
        }
        SortedQuery::Range(lower, upper) => {
            let hit = match (lower, upper) {
                (Bound::Unbounded, Bound::Unbounded) => start_id < count,
                (Bound::Unbounded, Bound::Included(hi) | Bound::Excluded(hi)) => {
                    ord_satisfies_upper(cmp_row(start_id, hi, false), upper)
                }
                (Bound::Included(lo) | Bound::Excluded(lo), Bound::Unbounded) => {
                    ord_satisfies_lower(cmp_row(count - 1, lo, false), lower)
                }
                (
                    Bound::Included(lo) | Bound::Excluded(lo),
                    Bound::Included(hi) | Bound::Excluded(hi),
                ) => {
                    let lo_inclusive = matches!(lower, Bound::Included(_));
                    match bsearch_direct(start_id, count, |mid| cmp_row(mid, lo, false)) {
                        Ok(_) if lo_inclusive => true,
                        Ok(i) => {
                            let next = i + 1;
                            next < count && ord_satisfies_upper(cmp_row(next, hi, false), upper)
                        }
                        Err(pos) => {
                            pos < count && ord_satisfies_upper(cmp_row(pos, hi, false), upper)
                        }
                    }
                }
            };
            if hit { Ok(0) } else { Err(0) }
        }
    }
}

#[inline]
fn bsearch_direct(
    start_id: u32,
    count: u32,
    mut cmp_row: impl FnMut(u32) -> Ordering,
) -> Result<u32, u32> {
    let mut lo = start_id;
    let mut hi = count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp_row(mid) {
            Ordering::Equal => return Ok(mid),
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
        }
    }
    Err(lo)
}

#[inline]
fn eval_delta16_query(
    bounds: Range<u32>,
    plens: IndexedPackedU32<'_>,
    query: SortedQuery<'_>,
    cmp_row_lcp: impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> Result<u32, u32> {
    match query {
        SortedQuery::Point(target) => bsearch_delta16(bounds, plens, target, cmp_row_lcp),
        SortedQuery::Prefix(prefix) => {
            if bsearch_delta16_prefix(bounds, plens, prefix, cmp_row_lcp) {
                Ok(0)
            } else {
                Err(0)
            }
        }
        SortedQuery::Range(lower, upper) => {
            if bsearch_delta16_range(bounds, plens, lower, upper, cmp_row_lcp) {
                Ok(0)
            } else {
                Err(0)
            }
        }
    }
}

/// Outcome of binary-searching the `ceil(count / 16)` `Delta16` group leaders for `target`.
enum Delta16LeaderSearch {
    Hit(usize),
    BeforeFirst {
        first_gt_lcp: usize,
    },
    Group {
        cand_group: usize,
        leader_matched: usize,
        first_gt_lcp: usize,
    },
}

#[inline]
fn bsearch_delta16_leaders(
    first_body: usize,
    count: usize,
    target: &[u8],
    cmp_row_lcp: &mut impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> Delta16LeaderSearch {
    let num_groups = count.div_ceil(DELTA16_GROUP_SIZE);
    let mut lo = 0usize;
    let mut hi = num_groups;
    let mut leader_matched = 0usize;
    let mut first_gt_lcp = 0usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let leader = if mid == 0 {
            first_body
        } else {
            mid * DELTA16_GROUP_SIZE
        };
        let (ord, lcp) = cmp_row_lcp(leader, target);
        match ord {
            Ordering::Equal => return Delta16LeaderSearch::Hit(leader),
            Ordering::Less => {
                lo = mid + 1;
                leader_matched = lcp;
            }
            Ordering::Greater => {
                hi = mid;
                first_gt_lcp = lcp;
            }
        }
    }
    if lo == 0 {
        Delta16LeaderSearch::BeforeFirst { first_gt_lcp }
    } else {
        Delta16LeaderSearch::Group {
            cand_group: lo - 1,
            leader_matched,
            first_gt_lcp,
        }
    }
}

/// Binary-search a `SORTED_UNIQUE` `Delta16` page by first binary-searching the `ceil(count / 16)`
/// leaders (`bounds.start` for group 0, `g * 16` for `g >= 1`, each with `plen == 0`) and then
/// LCP-skipping through the winning 16-row group.
#[inline]
fn bsearch_delta16(
    bounds: Range<u32>,
    plens: IndexedPackedU32<'_>,
    target: &[u8],
    mut cmp_row_lcp: impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> Result<u32, u32> {
    let first_body = bounds.start as usize;
    let count = bounds.end as usize;
    let (cand_group, leader_matched) =
        match bsearch_delta16_leaders(first_body, count, target, &mut cmp_row_lcp) {
            Delta16LeaderSearch::Hit(leader) => return Ok(narrow(leader)),
            Delta16LeaderSearch::BeforeFirst { .. } => return Err(bounds.start),
            Delta16LeaderSearch::Group {
                cand_group,
                leader_matched,
                ..
            } => (cand_group, leader_matched),
        };
    let base = if cand_group == 0 {
        first_body
    } else {
        cand_group * DELTA16_GROUP_SIZE
    };
    let group_end = ((cand_group + 1) * DELTA16_GROUP_SIZE).min(count);
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let _ = plens.unpack_group(base >> 6, &mut plen_buf);
    let lane0 = base & 63;
    let mut matched = leader_matched;
    for offset in 1..(group_end - base) {
        let plen = plen_buf[lane0 + offset] as usize;
        if plen > matched {
            continue;
        }
        let (ord, s_lcp) = cmp_row_lcp(base + offset, &target[plen..]);
        match ord {
            Ordering::Equal => return Ok(narrow(base + offset)),
            Ordering::Greater => return Err(narrow(base + offset)),
            Ordering::Less => matched = plen + s_lcp,
        }
    }
    Err(narrow(group_end))
}

/// Single-search prefix existence check on a `SORTED_UNIQUE` `Delta16` page.
#[inline]
fn bsearch_delta16_prefix(
    bounds: Range<u32>,
    plens: IndexedPackedU32<'_>,
    prefix: &[u8],
    mut cmp_row_lcp: impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> bool {
    let first_body = bounds.start as usize;
    let count = bounds.end as usize;
    let (cand_group, leader_matched, first_gt_lcp) =
        match bsearch_delta16_leaders(first_body, count, prefix, &mut cmp_row_lcp) {
            Delta16LeaderSearch::Hit(_) => return true,
            Delta16LeaderSearch::BeforeFirst { first_gt_lcp } => {
                return first_gt_lcp >= prefix.len();
            }
            Delta16LeaderSearch::Group {
                cand_group,
                leader_matched,
                first_gt_lcp,
            } => (cand_group, leader_matched, first_gt_lcp),
        };
    let base = if cand_group == 0 {
        first_body
    } else {
        cand_group * DELTA16_GROUP_SIZE
    };
    let group_end = ((cand_group + 1) * DELTA16_GROUP_SIZE).min(count);
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let _ = plens.unpack_group(base >> 6, &mut plen_buf);
    let lane0 = base & 63;
    let mut matched = leader_matched;
    for offset in 1..(group_end - base) {
        let plen = plen_buf[lane0 + offset] as usize;
        if plen > matched {
            continue;
        }
        let (ord, s_lcp) = cmp_row_lcp(base + offset, &prefix[plen..]);
        match ord {
            Ordering::Equal => return true,
            Ordering::Greater => return plen + s_lcp >= prefix.len(),
            Ordering::Less => matched = plen + s_lcp,
        }
    }
    group_end < count && first_gt_lcp >= prefix.len()
}

#[inline(always)]
fn check_delta_row_against_upper(
    row: usize,
    plen: usize,
    lo_target: &[u8],
    upper: Bound<&[u8]>,
    cmp_row_lcp: &mut impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> bool {
    match upper {
        Bound::Unbounded => true,
        Bound::Included(hi) | Bound::Excluded(hi) => {
            // Invariant: `entry[row][..plen] == lo_target[..plen]` and `lo_target <= hi`, so
            // `plen > lcp_len(lo_target, hi)` implies `entry[row] < hi`.
            if plen > lcp_len(lo_target, hi) {
                true
            } else {
                ord_satisfies_upper(cmp_row_lcp(row, &hi[plen..]).0, upper)
            }
        }
    }
}

#[inline]
fn scan_delta16_group_for_range(
    group: Range<usize>,
    count: usize,
    plens: IndexedPackedU32<'_>,
    leader_matched: usize,
    bounds: ((&[u8], bool), Bound<&[u8]>),
    cmp_row_lcp: &mut impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> bool {
    let base = group.start;
    let group_end = group.end;
    let ((lo_target, lo_inclusive), upper) = bounds;
    let mut plen_buf = [0u32; PACKED_GROUP_SIZE];
    let _ = plens.unpack_group(base >> 6, &mut plen_buf);
    let lane0 = base & 63;
    let mut matched = leader_matched;
    for offset in 1..(group_end - base) {
        let plen = plen_buf[lane0 + offset] as usize;
        if plen > matched {
            continue;
        }
        let (ord, s_lcp) = cmp_row_lcp(base + offset, &lo_target[plen..]);
        match ord {
            Ordering::Equal => {
                if lo_inclusive {
                    return true;
                }
                let next = base + offset + 1;
                if next >= count {
                    return false;
                }
                let next_plen = if next == group_end {
                    0
                } else {
                    plen_buf[lane0 + offset + 1] as usize
                };
                return check_delta_row_against_upper(
                    next,
                    next_plen,
                    lo_target,
                    upper,
                    cmp_row_lcp,
                );
            }
            Ordering::Greater => {
                return check_delta_row_against_upper(
                    base + offset,
                    plen,
                    lo_target,
                    upper,
                    cmp_row_lcp,
                );
            }
            Ordering::Less => matched = plen + s_lcp,
        }
    }
    group_end < count && check_delta_row_against_upper(group_end, 0, lo_target, upper, cmp_row_lcp)
}

/// Single-search range overlap check on a `SORTED_UNIQUE` `Delta16` page (assumes
/// `!is_empty_range(lower, upper)`).
#[inline]
fn bsearch_delta16_range(
    bounds: Range<u32>,
    plens: IndexedPackedU32<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    mut cmp_row_lcp: impl FnMut(usize, &[u8]) -> (Ordering, usize),
) -> bool {
    let first_body = bounds.start as usize;
    let count = bounds.end as usize;
    let (lo_target, lo_inclusive) = match lower {
        Bound::Unbounded => {
            return match upper {
                Bound::Unbounded => true,
                Bound::Included(hi) | Bound::Excluded(hi) => {
                    ord_satisfies_upper(cmp_row_lcp(first_body, hi).0, upper)
                }
            };
        }
        Bound::Included(lo) => (lo, true),
        Bound::Excluded(lo) => (lo, false),
    };
    let (cand_group, leader_matched) =
        match bsearch_delta16_leaders(first_body, count, lo_target, &mut cmp_row_lcp) {
            Delta16LeaderSearch::Hit(leader) => {
                if lo_inclusive {
                    return true;
                }
                let next = leader + 1;
                if next >= count {
                    return false;
                }
                let next_plen = if next % DELTA16_GROUP_SIZE == 0 {
                    0
                } else {
                    plens.value_at(next) as usize
                };
                return check_delta_row_against_upper(
                    next,
                    next_plen,
                    lo_target,
                    upper,
                    &mut cmp_row_lcp,
                );
            }
            Delta16LeaderSearch::BeforeFirst { .. } => {
                return check_delta_row_against_upper(
                    first_body,
                    0,
                    lo_target,
                    upper,
                    &mut cmp_row_lcp,
                );
            }
            Delta16LeaderSearch::Group {
                cand_group,
                leader_matched,
                ..
            } => (cand_group, leader_matched),
        };
    let base = if cand_group == 0 {
        first_body
    } else {
        cand_group * DELTA16_GROUP_SIZE
    };
    let group_end = ((cand_group + 1) * DELTA16_GROUP_SIZE).min(count);
    scan_delta16_group_for_range(
        base..group_end,
        count,
        plens,
        leader_matched,
        ((lo_target, lo_inclusive), upper),
        &mut cmp_row_lcp,
    )
}

#[inline]
fn cmp_direct_radix_row(
    ctx: RadixGroupCtx<'_>,
    row: usize,
    rbuf: &RadixGroupBuf,
    lane: usize,
    target: &[u8],
) -> (Ordering, usize) {
    let res_len = rbuf.res_lens[lane] as usize;
    let span = rbuf.spans[lane];
    let Some(rmp_view) = ctx.rmp else {
        return ctx.row_cmp_lcp(row, res_len, span, target);
    };
    let pref = rmp_view.prefix(rbuf.ids[lane] as usize);
    let lcp = lcp_len(pref, target);
    if lcp < pref.len() {
        let ord = if lcp == target.len() {
            Ordering::Greater
        } else {
            pref[lcp].cmp(&target[lcp])
        };
        (ord, lcp)
    } else {
        let (ord, s_lcp) = ctx.row_cmp_lcp(row, res_len, span, &target[pref.len()..]);
        (ord, pref.len() + s_lcp)
    }
}
