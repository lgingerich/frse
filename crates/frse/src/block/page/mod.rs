//! Zero-copy borrowed [`FrsePage`] and generic buffer-owning [`FrseBuf`] APIs over the 80-byte
//! directory-indexed `FRSE` (`version = 1`) wire format.
//!
//! Submodules:
//! - [`encode`]: Direct encode-to-wire (`FrseCodec::encode`, `FrseCodec::encode_with`).
//! - [`validate`]: Hardened zero-allocation `O(wire_bytes)` canonical validation (`open`).
//! - [`decode`]: [`PageDecoder`] (`all`, `all_into`, `range`, `append_range`, `indices`, `mask`,
//!   `row`, `row_into`).
//! - [`rows`]: [`PageRows`] (`is_valid`, `byte_len`, `byte_lengths`, `eq`, `ne`).
//! - [`prune`]: [`PagePruner`] (strictly `O(1)` / `O(log D)` non-materializing pruning) and
//!   [`FrsePage::compute_min_max`].
//! - [`filter`]: [`PageFilter`] (vectorized 64-bit bitmap filters with selection-mask pushdown,
//!   ASCII case-insensitive mode, and unified `> 16B` `NfaFilter` 16-byte prefilter).

mod decode;
mod encode;
mod filter;
mod prune;
mod rows;
mod validate;

#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::ops::{ControlFlow, Range};

pub use decode::PageDecoder;
pub use encode::{FrseEncoder, SizeEstimate};
pub use filter::PageFilter;
pub use prune::PagePruner;
pub use rows::PageRows;

use super::anchor_view::AnchorView;
use super::layout::{PrefixLayout, SectionSpan, ValidatedLayout};
use super::{AnchorMode, DecodeOptions, ResidualMode};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView, group_row_count};
use crate::codecs::radix::{Alphabet16, Alphabet64, RadixExceptions, SkeletonTemplate};
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_BITS, is_valid_bit, validity_word};
use crate::util::indexed_packed::IndexedPackedU32;
use crate::util::narrow;
use crate::util::wire::{PACKED_GROUP_SIZE, WireReader};

const SYMBOL_TABLE_TLS_SLOTS: usize = 16;

struct SymbolTableCacheEntry {
    wire: Vec<u8>,
    table: SymbolTable,
}

thread_local! {
    /// Small 16-slot per-thread LRU cache of unpacked `SymbolTable`s keyed by `[1] SYMBOL_TABLE`
    /// wire bytes (avoids multi-column thrashing when a worker thread scans several string columns
    /// concurrently; taken/returned via `Cell` so re-entrancy and unwinds stay safe).
    static PAGE_SYMBOL_TABLE: Cell<Vec<SymbolTableCacheEntry>> = const { Cell::new(Vec::new()) };
    /// Reusable per-thread `RadixExceptions` cached by `[6] EXCEPTIONS` wire bytes.
    static PAGE_RADIX_EXCEPTIONS: Cell<Option<(Vec<u8>, RadixExceptions)>> =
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
    /// Open an `FRSE` wire buffer with full canonical validation (`O(wire_bytes)`).
    ///
    /// Enforces `opts.rows_max()`, `opts.decoded_bytes_max()`, optional `opts.require_checksum()`,
    /// trailing CRC32C verification (whenever present), exact section coverage, canonical
    /// `IndexedPackedU32` offsets and sums, `AnchorView` ordering/bounds, `MiniBlockIdsView`
    /// bounds/padding, `SymbolTable`/stream lengths, `Radix`/exception canonicality, and
    /// `all_ascii` consistency so all subsequent operations are panic-free.
    ///
    /// # Errors
    /// Returns [`FrseError`] if any header, directory, checksum, limit, or inner-section invariant
    /// fails.
    pub fn open(bytes: &'a [u8], opts: &DecodeOptions) -> Result<Self, FrseError> {
        validate::open(bytes, opts)
    }

    /// Open an `FRSE` wire block in strict `O(1)` time for integrity-verified storage (such as
    /// Vortex `ByteBuffer`, CRC-verified Parquet pages, or trusted `mmap` files).
    ///
    /// Enforces all 80-byte header and section-directory invariants (magic, version, flags,
    /// bounds, and pairwise section disjointness) with zero heap allocations and zero payload
    /// copies. Call [`Self::verify_checksum`] if you also want hardware CRC32C verification.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidHeader`], [`FrseError::Truncated`], [`FrseError::CorruptBlock`],
    /// or [`FrseError::LimitExceeded`] if the header or section directory is invalid.
    #[inline]
    pub fn open_trusted(bytes: &'a [u8]) -> Result<Self, FrseError> {
        let layout = ValidatedLayout::parse(bytes)?;
        Ok(Self { bytes, layout })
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

    /// Borrow a vectorized compressed-domain bitmap filter view over this page.
    #[inline(always)]
    #[must_use]
    pub const fn filter(&self) -> PageFilter<'a> {
        PageFilter::new(*self)
    }

    /// Borrow a decoding view over this page (`all`, `range`, `indices`, `mask`, `row`).
    #[inline(always)]
    #[must_use]
    pub const fn decode(&self) -> PageDecoder<'a> {
        PageDecoder::new(*self)
    }

    /// Borrow a scalar per-row metadata and predicate view (`is_valid`, `byte_len`, `eq`).
    #[inline(always)]
    #[must_use]
    pub const fn rows(&self) -> PageRows<'a> {
        PageRows::new(*self)
    }

    /// Borrow a strictly `O(1)` / `O(log D)` non-materializing pruning view over this page.
    #[inline(always)]
    #[must_use]
    pub const fn prune(&self) -> PagePruner<'a> {
        PagePruner::new(*self)
    }

    /// Explicitly compute exact `(min, max)` non-null values over this page under unsigned byte
    /// lexicographic order (`None` if the page has zero valid rows).
    #[must_use]
    pub fn compute_min_max(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        prune::compute_min_max(*self)
    }

    /// Borrow a zero-copy [`WholeDictView`] if this page uses [`AnchorMode::WholeDictionary`].
    #[inline]
    #[must_use]
    pub fn whole_dictionary(&self) -> Option<WholeDictView<'a>> {
        match self.layout {
            ValidatedLayout::WholeDictionary {
                header,
                validity,
                symbol_table,
                anchors,
                ids,
            } => {
                let anchor_view = AnchorView::open_trusted(
                    header.anchor_encoding(),
                    anchors.slice(self.bytes),
                    symbol_table.map(|span| span.slice(self.bytes)),
                )
                .ok()?;
                let ids_view = MiniBlockIdsView::open_trusted(
                    ids.slice(self.bytes),
                    header.num_rows,
                    anchor_view.len(),
                )
                .ok()?;
                Some(WholeDictView {
                    anchor_section_offset: anchors.offset as usize,
                    anchor_view,
                    ids: ids_view,
                    validity: validity.map(|span| span.slice(self.bytes)),
                    row_count: header.num_rows,
                })
            }
            ValidatedLayout::Framed { .. } => None,
        }
    }

    #[inline(always)]
    pub(super) fn open_anchors(
        &self,
        encoding: super::layout::AnchorEncoding,
        symbol_table: Option<SectionSpan>,
        anchors: SectionSpan,
    ) -> Result<AnchorView<'a>, FrseError> {
        AnchorView::open_trusted(
            encoding,
            anchors.slice(self.bytes),
            symbol_table.map(|s| s.slice(self.bytes)),
        )
    }

    #[inline(always)]
    pub(super) fn page_validity(&self) -> PageValidity<'a> {
        let header = self.layout.header();
        if header.all_null() {
            PageValidity::AllNull
        } else if let Some(span) = self.layout.validity() {
            PageValidity::Bitmap(span.slice(self.bytes))
        } else {
            PageValidity::AllValid
        }
    }

    #[inline(always)]
    pub(super) fn is_row_valid(&self, row_id: usize) -> bool {
        match self.page_validity() {
            PageValidity::AllValid => true,
            PageValidity::AllNull => false,
            PageValidity::Bitmap(bitmap) => is_valid_bit(Some(bitmap), row_id),
        }
    }
}

/// Generic `'static + Send + Sync` buffer owner backed by any `AsRef<[u8]>` storage (`Vec<u8>`,
/// `Arc<[u8]>`, `bytes::Bytes`, `vortex_buffer::ByteBuffer`, etc.).
///
/// Validates the 80-byte wire layout once at construction time so [`Self::as_page`] is a free
/// `Copy` projection.
#[derive(Debug, Clone)]
pub struct FrseBuf<B: AsRef<[u8]> = Vec<u8>> {
    buf: B,
    layout: ValidatedLayout,
}

impl<B: AsRef<[u8]>> FrseBuf<B> {
    /// Validate a wire buffer in full (`O(wire_bytes)`) and wrap `buf`.
    ///
    /// # Errors
    /// Returns [`FrseError`] if any header, checksum, limit, directory, or inner-section check
    /// fails.
    #[inline]
    pub fn open(buf: B, opts: &DecodeOptions) -> Result<Self, FrseError> {
        let page = FrsePage::open(buf.as_ref(), opts)?;
        let layout = page.layout;
        Ok(Self { buf, layout })
    }

    /// Open an owned or refcounted wire buffer in strict `O(1)` time (for trusted/CRC-verified
    /// storage).
    ///
    /// # Errors
    /// Returns [`FrseError`] if the 80-byte header or section directory is invalid.
    #[inline]
    pub fn open_trusted(buf: B) -> Result<Self, FrseError> {
        let layout = ValidatedLayout::parse(buf.as_ref())?;
        Ok(Self { buf, layout })
    }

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
/// view arrays without copying dictionary bytes.
#[derive(Debug, Clone, Copy)]
pub struct WholeDictView<'a> {
    anchor_section_offset: usize,
    anchor_view: AnchorView<'a>,
    ids: MiniBlockIdsView<'a>,
    validity: Option<&'a [u8]>,
    row_count: u32,
}

impl<'a> WholeDictView<'a> {
    /// Number of unique sorted entries in the dictionary.
    #[inline(always)]
    #[must_use]
    pub const fn dictionary_count(&self) -> u32 {
        self.anchor_view.len()
    }

    /// Byte range of the contiguous flat dictionary byte payload relative to the start of the
    /// enclosing [`FrsePage::wire_bytes`] buffer (`Some` for uncompressed `Flat` dictionaries;
    /// `None` for compact `FrontCoded16` / `SymbolFlat` / `FrontCodedSymbol16` dictionaries).
    #[inline(always)]
    #[must_use]
    pub const fn flat_bytes_range(&self) -> Option<Range<usize>> {
        match self.anchor_view.as_flat() {
            Some(flat) => {
                let rel = flat.flat_bytes_offset_in_section();
                Some(
                    (self.anchor_section_offset + rel.start)
                        ..(self.anchor_section_offset + rel.end),
                )
            }
            None => None,
        }
    }

    /// Contiguous flat byte slice containing all dictionary entries concatenated (`Some` for
    /// uncompressed `Flat` dictionaries; `None` for compact anchor encodings).
    #[inline(always)]
    #[must_use]
    pub const fn dictionary_data(&self) -> Option<&'a [u8]> {
        match self.anchor_view.as_flat() {
            Some(flat) => Some(flat.bytes()),
            None => None,
        }
    }

    /// Cumulative byte offset `index` (`0..=self.dictionary_count()`) into
    /// [`Self::dictionary_data`] for `Flat` dictionaries (`None` for compact anchor encodings).
    ///
    /// # Panics
    /// Panics if `self` is `Flat` and `index > self.dictionary_count()`.
    #[inline(always)]
    #[must_use]
    pub fn dictionary_offset(&self, index: u32) -> Option<u32> {
        self.anchor_view.as_flat().map(|flat| flat.offset(index))
    }

    /// Copy all `dictionary_count() + 1` cumulative byte offsets into `output` (clearing `output`
    /// first) when this dictionary is `Flat`, returning `true` if `Flat` and `false` if compact.
    #[inline]
    pub fn copy_flat_dictionary_offsets(&self, output: &mut Vec<u32>) -> bool {
        let Some(flat) = self.anchor_view.as_flat() else {
            return false;
        };
        let count = flat.len();
        output.clear();
        output.reserve(count as usize + 1);
        for index in 0..=count {
            output.push(flat.offset(index));
        }
        true
    }

    /// Materialize all `dictionary_count()` dictionary entries in a single pass into `data` and
    /// `offsets` (`dictionary_count() + 1` cumulative `u32` byte offsets starting at `0`),
    /// clearing both buffers first. Works for both `Flat` and compact dictionary encodings.
    #[inline]
    pub fn materialize_dict(&self, data: &mut Vec<u8>, offsets: &mut Vec<u32>) {
        self.anchor_view.materialize_all(data, offsets);
    }

    /// Restart group size for lazy per-group dictionary decoding (`16` for `FrontCoded16` and
    /// `FrontCodedSymbol16`, `1` for `Flat` and `SymbolFlat`).
    #[inline(always)]
    #[must_use]
    pub const fn group_size(&self) -> u32 {
        self.anchor_view.group_size()
    }

    /// Decode a single restart group `group_index` into `out_data` and `out_offsets` (clearing
    /// both buffers first, with `out_offsets[0] == 0`).
    ///
    /// For front-coded dictionaries (`group_size() == 16`), decodes up to 16 entries in that
    /// restart group; for flat or symbol-flat dictionaries (`group_size() == 1`), decodes the
    /// single entry `group_index`. Enables lazy per-group dictionary caching in Arrow/Vortex.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `group_index >= ceil(dictionary_count / group_size)`.
    #[inline]
    pub fn decode_group(
        &self,
        group_index: u32,
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.anchor_view
            .decode_group(group_index, out_data, out_offsets)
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
        let mut row = range.start as usize;
        let end = range.end as usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        if buffer_id == 0 {
            while row < end {
                let group_index = row >> 6;
                let lane = row & 63;
                let group_len = self.ids.unpack_group(group_index, &mut group_buf);
                let take = (group_len - lane).min(end - row);
                for &id in &group_buf[lane..lane + take] {
                    out_views.push(dict_views[id as usize]);
                }
                row += take;
            }
        } else {
            let buf_patch = u128::from(buffer_id) << 64;
            while row < end {
                let group_index = row >> 6;
                let lane = row & 63;
                let group_len = self.ids.unpack_group(group_index, &mut group_buf);
                let take = (group_len - lane).min(end - row);
                for &id in &group_buf[lane..lane + take] {
                    let view = dict_views[id as usize];
                    let patched = if (view & 0xffff_ffff) > 12 {
                        view | buf_patch
                    } else {
                        view
                    };
                    out_views.push(patched);
                }
                row += take;
            }
        }
        Ok(())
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
        if dictionary_id >= self.anchor_view.len() {
            return Err(FrseError::id_out_of_bounds(dictionary_id));
        }
        self.anchor_view.entry_into(dictionary_id, buf);
        Ok(())
    }

    /// Visit every `(id, entry)` in ascending ID order.
    #[inline]
    pub fn for_each_entry(&self, visit: impl FnMut(u32, &[u8])) {
        self.anchor_view.for_each_entry(visit);
    }

    /// Borrow dictionary entry `dictionary_id` if this dictionary is `Flat` (`Ok(None)` if compact).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `dictionary_id >= self.dictionary_count()`.
    #[inline]
    pub fn flat_dictionary_entry(&self, dictionary_id: u32) -> Result<Option<&'a [u8]>, FrseError> {
        if dictionary_id >= self.anchor_view.len() {
            return Err(FrseError::id_out_of_bounds(dictionary_id));
        }
        Ok(self
            .anchor_view
            .as_flat()
            .map(|flat| flat.entry(dictionary_id)))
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
        FrseError::check_range(&range, self.row_count)?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(FrseError::buffer_too_small(len as u64));
        }
        let mut row = range.start as usize;
        let end = range.end as usize;
        let mut out_pos = 0usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < end {
            let group_index = row >> 6;
            let lane = row & 63;
            let group_len = self.ids.unpack_group(group_index, &mut group_buf);
            let take = (group_len - lane).min(end - row);
            for (dst, &id) in output[out_pos..out_pos + take]
                .iter_mut()
                .zip(&group_buf[lane..lane + take])
            {
                *dst = narrow(id);
            }
            row += take;
            out_pos += take;
        }
        Ok(())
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
        FrseError::check_range(&range, self.row_count)?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(FrseError::buffer_too_small(len as u64));
        }
        let mut row = range.start as usize;
        let end = range.end as usize;
        let mut out_pos = 0usize;
        let mut group_buf = [0u32; MINI_BLOCK_ROWS];
        while row < end {
            let group_index = row >> 6;
            let lane = row & 63;
            let group_len = self.ids.unpack_group(group_index, &mut group_buf);
            let take = (group_len - lane).min(end - row);
            for (dst, &id) in output[out_pos..out_pos + take]
                .iter_mut()
                .zip(&group_buf[lane..lane + take])
            {
                *dst = narrow(id);
            }
            row += take;
            out_pos += take;
        }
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
            let next_boundary = if (row_offset & MINI_BLOCK_MASK_U32) != 0 {
                (row_offset & !MINI_BLOCK_MASK_U32).saturating_add(MINI_BLOCK_ROWS_U32)
            } else {
                row_offset.saturating_add(CHUNK_ROWS_U32)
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
// Internal section views shared across page submodules
// ================================================================================================

#[derive(Debug, Clone, Copy)]
pub(super) enum PageValidity<'a> {
    AllValid,
    AllNull,
    Bitmap(&'a [u8]),
}

impl<'a> PageValidity<'a> {
    #[inline(always)]
    pub(super) fn word(self, word_index: usize, row_count: usize) -> u64 {
        match self {
            Self::AllValid => validity_word(None, word_index, row_count),
            Self::AllNull => 0,
            Self::Bitmap(bitmap) => validity_word(Some(bitmap), word_index, row_count),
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
}

/// Parsed `[7] RESIDUALS` layout for `Raw` modes:
/// - `Direct` / `Stride8Prefix`: raw residual bytes directly.
/// - `PrefixDictionary`: `group_raw_offsets: [u32 LE; G]` (`G = ceil(num_rows / 64)`) + raw
///   residual bytes, enabling strict `O(1)` (`<= 63` lanes) random access.
#[derive(Debug, Clone, Copy)]
pub(super) struct RawPayloadView<'a> {
    group_offsets_raw: Option<&'a [u8]>,
    pub(super) payload: &'a [u8],
}

impl<'a> RawPayloadView<'a> {
    #[inline]
    pub(super) fn open_trusted(
        prefix_view: FramedPrefixView<'a>,
        section: &'a [u8],
        num_rows: u32,
    ) -> Result<Self, FrseError> {
        if matches!(prefix_view, FramedPrefixView::PrefixDict { .. }) {
            let group_count = (num_rows as usize).div_ceil(PACKED_GROUP_SIZE);
            let dir_bytes = group_count * size_of::<u32>();
            if section.len() < dir_bytes {
                return Err(FrseError::Truncated {
                    expected: dir_bytes as u64,
                    actual: section.len() as u64,
                });
            }
            Ok(Self {
                group_offsets_raw: Some(&section[..dir_bytes]),
                payload: &section[dir_bytes..],
            })
        } else {
            Ok(Self {
                group_offsets_raw: None,
                payload: section,
            })
        }
    }

    #[inline(always)]
    pub(super) fn group_raw_offset(&self, group_index: usize) -> usize {
        let raw = self
            .group_offsets_raw
            .expect("group_raw_offset only valid for PrefixDictionary + Raw");
        let off = group_index * size_of::<u32>();
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize
    }

    /// Strict `O(1)` raw residual byte offset for `row_id` within `self.payload`.
    #[inline]
    pub(super) fn row_offset(
        &self,
        row_lens: IndexedPackedU32<'a>,
        prefix_view: FramedPrefixView<'a>,
        row_id: usize,
    ) -> usize {
        match prefix_view {
            FramedPrefixView::Direct => row_lens.offset_at(row_id) as usize,
            FramedPrefixView::Stride8 { prefix_lens, .. } => {
                (row_lens.offset_at(row_id) - prefix_lens.offset_at(row_id)) as usize
            }
            FramedPrefixView::PrefixDict {
                anchors,
                row_anchors,
            } => {
                let g = row_id >> 6;
                let lane = row_id & 63;
                let mut pos = self.group_raw_offset(g);
                if lane > 0 {
                    let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
                    let _ = row_lens.unpack_group(g, &mut rlen_buf);
                    let base = g * PACKED_GROUP_SIZE;
                    for (i, &rlen) in rlen_buf[..lane].iter().enumerate() {
                        let plen = anchors.entry_len(u32::from(row_anchors[base + i]));
                        pos += (rlen - plen) as usize;
                    }
                }
                pos
            }
        }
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
}

/// Parse optional `[6] EXCEPTIONS` section (used during untrusted validation).
pub(super) fn parse_radix_exceptions(
    span: Option<SectionSpan>,
    bytes: &[u8],
    row_count: usize,
) -> Result<Option<RadixExceptions>, FrseError> {
    let Some(span) = span else {
        return Ok(None);
    };
    let mut reader = WireReader::new(span.slice(bytes));
    let exceptions = RadixExceptions::read_wire(&mut reader, row_count)?;
    reader.finish()?;
    Ok(Some(exceptions))
}

/// Access optional `[6] EXCEPTIONS` via a thread-local cache keyed by wire bytes (zero heap
/// allocation on repeat queries against the same page).
#[inline]
pub(super) fn with_page_radix_exceptions<R>(
    span: Option<SectionSpan>,
    bytes: &[u8],
    row_count: usize,
    f: impl FnOnce(Option<&RadixExceptions>) -> R,
) -> Result<R, FrseError> {
    let Some(span) = span else {
        return Ok(f(None));
    };
    let section = span.slice(bytes);
    let cached = PAGE_RADIX_EXCEPTIONS.take();
    let (mut cached_wire, exceptions) = match cached {
        Some((wire, ex)) if !wire.is_empty() && wire.as_slice() == section => (wire, ex),
        Some((mut wire, _)) => {
            let mut reader = WireReader::new(section);
            let ex = RadixExceptions::read_wire(&mut reader, row_count)?;
            reader.finish()?;
            wire.clear();
            wire.extend_from_slice(section);
            (wire, ex)
        }
        None => {
            let mut reader = WireReader::new(section);
            let ex = RadixExceptions::read_wire(&mut reader, row_count)?;
            reader.finish()?;
            (section.to_vec(), ex)
        }
    };
    let result = f(Some(&exceptions));
    // Re-store in TLS cache for subsequent calls on this page.
    let _ = &mut cached_wire;
    PAGE_RADIX_EXCEPTIONS.set(Some((cached_wire, exceptions)));
    Ok(result)
}

/// Unpack `[1] SYMBOL_TABLE` into a reusable 16-slot per-thread LRU `SymbolTable` cache keyed by
/// wire bytes (zero heap allocation and zero reload on repeat queries across up to 16 concurrent
/// columns per worker thread) and run `f(&symbol_table)`.
#[inline]
pub(crate) fn with_page_symbol_table<R>(section: &[u8], f: impl FnOnce(&SymbolTable) -> R) -> R {
    let mut cache = PAGE_SYMBOL_TABLE.take();
    let hit_idx = cache
        .iter()
        .position(|e| e.wire.len() == section.len() && e.wire.as_slice() == section);

    if let Some(pos) = hit_idx {
        if pos != 0 {
            cache[..=pos].rotate_right(1);
        }
    } else if cache.len() < SYMBOL_TABLE_TLS_SLOTS {
        let mut table = SymbolTable::empty();
        let mut reader = WireReader::new(section);
        table
            .reload_from_wire(&mut reader)
            .expect("trusted or validated SymbolTable wire section");
        cache.insert(
            0,
            SymbolTableCacheEntry {
                wire: section.to_vec(),
                table,
            },
        );
    } else {
        // Reuse the least-recently-used slot's allocations.
        let mut entry = cache.pop().expect("cache non-empty");
        let mut reader = WireReader::new(section);
        entry
            .table
            .reload_from_wire(&mut reader)
            .expect("trusted or validated SymbolTable wire section");
        entry.wire.clear();
        entry.wire.extend_from_slice(section);
        cache.insert(0, entry);
    }

    let result = f(&cache[0].table);
    PAGE_SYMBOL_TABLE.set(cache);
    result
}

/// Hoist an optional `[1] SYMBOL_TABLE` lookup outside a decode loop, invoking `f(Some(table))`
/// when `section` is `Some` and `f(None)` otherwise.
#[inline]
pub(super) fn with_optional_page_symbol_table<R>(
    section: Option<&[u8]>,
    f: impl FnOnce(Option<&SymbolTable>) -> R,
) -> R {
    match section {
        Some(wire) => with_page_symbol_table(wire, |table| f(Some(table))),
        None => f(None),
    }
}

/// Borrowed context for computing per-row packed spans within a 64-row radix group.
#[derive(Clone, Copy)]
pub(super) struct RadixGroupCtx<'a> {
    pub(super) radix_view: RadixPayloadView<'a>,
    pub(super) meta: &'a ParsedRadixMeta,
    pub(super) exceptions: Option<&'a RadixExceptions>,
    pub(super) validity: PageValidity<'a>,
    pub(super) row_count: usize,
}

/// Compute per-row packed `(start, end)` spans for a single 64-row radix group into `spans[..group_len]`.
#[inline]
pub(super) fn compute_radix_group_spans(
    ctx: RadixGroupCtx<'_>,
    group_index: usize,
    res_lens: &[u32; PACKED_GROUP_SIZE],
    spans: &mut [(usize, usize); PACKED_GROUP_SIZE],
) -> usize {
    let group_start = group_index * PACKED_GROUP_SIZE;
    let group_len = group_row_count(ctx.row_count, group_index);
    let valid_word = ctx.validity.word(group_index, ctx.row_count);
    let mut pos = ctx.radix_view.group_packed_offset(group_index);
    for lane in 0..group_len {
        let row_id = group_start + lane;
        let is_valid = ((valid_word >> lane) & 1) != 0;
        let rlen = res_lens[lane] as usize;
        if !is_valid || rlen == 0 {
            spans[lane] = (pos, pos);
            continue;
        }
        if ctx
            .exceptions
            .is_some_and(|ex| ex.get(narrow(row_id)).is_some())
        {
            spans[lane] = (pos, pos);
            continue;
        }
        let plen = ctx.meta.packed_len_for_clean_row(rlen);
        spans[lane] = (pos, pos + plen);
        pos += plen;
    }
    group_len
}

/// Borrowed Stage 1 prefix view for `Framed` pages.
#[derive(Debug, Clone, Copy)]
pub(super) enum FramedPrefixView<'a> {
    Direct,
    Stride8 {
        anchors: AnchorView<'a>,
        prefix_lens: IndexedPackedU32<'a>,
    },
    PrefixDict {
        anchors: super::anchor_view::FlatAnchorView<'a>,
        row_anchors: &'a [u8],
    },
}

/// Reusable per-loop cursor for reading Stage 1 prefixes without re-decoding the same `Stride8`
/// `SymbolFlat` anchor across the 8 rows in its stride group.
///
/// For `Direct`, `PrefixDict`, and `Stride8` with `Flat` anchors, this performs zero allocations
/// and returns a direct borrow from the wire buffer.
pub(super) struct PrefixCursor {
    cached_anchor_id: u32,
    scratch: Vec<u8>,
}

impl PrefixCursor {
    #[inline(always)]
    pub(super) const fn new() -> Self {
        Self {
            cached_anchor_id: u32::MAX,
            scratch: Vec::new(),
        }
    }

    #[inline(always)]
    pub(super) fn row_prefix<'b, 'a: 'b>(
        &'b mut self,
        prefix_view: FramedPrefixView<'a>,
        row_id: usize,
        plen: usize,
        sym_table: Option<&SymbolTable>,
    ) -> &'b [u8] {
        match prefix_view {
            FramedPrefixView::Direct => &[],
            FramedPrefixView::PrefixDict {
                anchors,
                row_anchors,
            } => anchors.entry(u32::from(row_anchors[row_id])),
            FramedPrefixView::Stride8 { anchors, .. } => {
                let anchor_id = narrow::<u32, _>(row_id >> 3);
                if let Some(flat) = anchors.as_flat() {
                    return &flat.entry(anchor_id)[..plen];
                }
                if anchor_id != self.cached_anchor_id {
                    match sym_table {
                        Some(table) => {
                            anchors.entry_into_with_table(anchor_id, table, &mut self.scratch);
                        }
                        None => anchors.entry_into(anchor_id, &mut self.scratch),
                    }
                    self.cached_anchor_id = anchor_id;
                }
                &self.scratch[..plen]
            }
        }
    }
}

impl<'a> FramedPrefixView<'a> {
    #[inline]
    pub(super) fn open_trusted(
        prefix: Option<PrefixLayout>,
        bytes: &'a [u8],
        num_rows: u32,
    ) -> Self {
        match prefix {
            None => Self::Direct,
            Some(PrefixLayout::Stride8Prefix {
                anchors,
                prefix_lens,
                symbol_table,
            }) => {
                let encoding = if symbol_table.is_some() {
                    super::layout::AnchorEncoding::SymbolFlat
                } else {
                    super::layout::AnchorEncoding::Flat
                };
                Self::Stride8 {
                    anchors: AnchorView::open_trusted(
                        encoding,
                        anchors.slice(bytes),
                        symbol_table.map(|s| s.slice(bytes)),
                    )
                    .expect("trusted or validated Stride8 anchors"),
                    prefix_lens: IndexedPackedU32::open_trusted(prefix_lens.slice(bytes), num_rows)
                        .expect("trusted or validated Stride8 prefix_lens"),
                }
            }
            Some(PrefixLayout::PrefixDictionary {
                anchors,
                row_anchors,
            }) => Self::PrefixDict {
                anchors: super::anchor_view::FlatAnchorView::open_trusted(anchors.slice(bytes))
                    .expect("trusted or validated PrefixDictionary anchors"),
                row_anchors: row_anchors.slice(bytes),
            },
        }
    }

    #[inline(always)]
    pub(super) const fn symbol_table_wire(&self) -> Option<&'a [u8]> {
        match *self {
            Self::Stride8 { anchors, .. } => anchors.symbol_table_wire(),
            Self::Direct | Self::PrefixDict { .. } => None,
        }
    }

    #[inline(always)]
    pub(super) fn row_prefix_len(&self, row_id: usize) -> usize {
        match *self {
            Self::Direct => 0,
            Self::Stride8 { prefix_lens, .. } => prefix_lens.value_at(row_id) as usize,
            Self::PrefixDict {
                anchors,
                row_anchors,
            } => anchors.entry_len(u32::from(row_anchors[row_id])) as usize,
        }
    }

    /// Unpack prefix lengths for 64-row group `group_index` into `out[..group_len]`.
    #[inline]
    pub(super) fn unpack_group_prefix_lens(
        &self,
        group_index: usize,
        group_len: usize,
        out: &mut [u32; PACKED_GROUP_SIZE],
    ) {
        match *self {
            Self::Direct => out[..group_len].fill(0),
            Self::Stride8 { prefix_lens, .. } => {
                let _ = prefix_lens.unpack_group(group_index, out);
            }
            Self::PrefixDict {
                anchors,
                row_anchors,
            } => {
                let base = group_index * PACKED_GROUP_SIZE;
                for lane in 0..group_len {
                    out[lane] = anchors.entry_len(u32::from(row_anchors[base + lane]));
                }
            }
        }
    }
}

/// Number of `u64` bitmap words needed for `row_count` rows.
#[inline(always)]
pub(super) const fn bitmap_words(row_count: usize) -> usize {
    row_count.div_ceil(BITMAP_WORD_BITS)
}
