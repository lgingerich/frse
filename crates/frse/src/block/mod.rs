//! Core FRSE columnar string block ([`FrseCodec`], [`FrseBlock`], [`FrseBlockRef`]) orchestrating
//! 1-hop anchor framing, uniform residual coding, wire serialization, SIMD decoding, and
//! compressed-domain queries.
//!
//! Submodules:
//! - [`radix_residual`]: Unified bounded-alphabet SIMD radix residual family (`SkeletonNibble16`,
//!   `Nibble16`, `Radix64`).
//! - [`encode`]: Two-stage block encoder (`select`, Stage 1 `anchor`, Stage 2 `residual`).
//! - [`wire`]: Exact `FRSE` serialization (`WireSink`), CRC32C integrity, and hardened untrusted
//!   deserialization.
//! - [`block_ref`]: Zero-copy borrowed [`FrseBlockRef`] view with `O(1) + O(|dictionary|)`
//!   trusted / checksummed loading.
//! - [`decode`]: 4-quarter ILP `fearless_simd` batch decoders, columnar flat-buffer targets,
//!   range/take late materialization, and strict `O(1)` random access.
//! - [`query`]: Scalar predicates, vectorized bitmap filters with selection-mask pushdown,
//!   block-level zone-map/alphabet pruning, and batch hashing.

mod block_ref;
mod decode;
mod encode;
mod query;
mod radix_residual;
mod views;
mod wire;

use radix_residual::{PackedResidual, RadixResidual, SkeletonResidual};

use std::cmp::Ordering;
use std::marker::PhantomData;
use std::ops::{Bound, ControlFlow, Range};
use std::sync::{Arc, OnceLock};

pub use block_ref::FrseBlockRef;
pub use views::{BlockDecoder, BlockFilter, RowQueries};
pub use wire::DecodeOptions;

use crate::codecs::mini_block::{
    GroupKind, MINI_BLOCK_ROW_MASK, MINI_BLOCK_ROW_SHIFT, MINI_BLOCK_ROWS, MiniBlockIds,
    dispatch_u8_width, group_row_count,
};
use crate::codecs::radix::RadixExceptions;
use crate::codecs::symbol::{SymbolTable, SymbolWidth};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::bitmap::{is_valid_bit, word_tail_mask};
use crate::util::input::{ColumnOffset, FlatRows, OffsetSlice, SliceRows, ViewRows, erase_offsets};
use crate::util::narrow;

pub(super) const WIRE_MAGIC: [u8; 4] = *b"FRSE";
pub(super) const WIRE_VERSION: u8 = 1;
/// Fixed length of the `FRSE` v1 wire header:
/// `magic (4) + version (1) + flags (1) + ext_flags (1) + row_count (4)`.
pub(super) const WIRE_HEADER_BYTES: usize = WIRE_MAGIC.len() + 1 + 1 + 1 + size_of::<u32>();
/// Length of the optional trailing little-endian Castagnoli CRC32C checksum (`u32`).
pub(super) const WIRE_CHECKSUM_BYTES: usize = size_of::<u32>();
/// Minimum byte length of a valid checksummed wire block
/// (`WIRE_HEADER_BYTES + WIRE_CHECKSUM_BYTES`).
pub(super) const WIRE_CHECKSUMMED_BYTES_MIN: usize = WIRE_HEADER_BYTES + WIRE_CHECKSUM_BYTES;

/// `ext_flags` bit 0: block carries an Arrow-compatible LSB-first validity bitmap
/// (`null_count > 0`).
pub(super) const EXT_HAS_NULLS: u8 = 0x01;
/// `ext_flags` bit 1: block carries a trailing 4-byte little-endian CRC32C checksum.
pub(super) const EXT_HAS_CHECKSUM: u8 = 0x02;
/// `ext_flags` bit 2: `WholeDictionary` `AnchorTable` wire payload is front-coded (`lcp_lens` +
/// adjacent-prefix-stripped suffixes, optionally `SymbolTable`-compressed).
pub(super) const EXT_ANCHOR_FRONT_CODED: u8 = 0x04;
/// `ext_flags` bit 3: every valid (non-null) row in this block consists solely of ASCII bytes
/// (`<= 0x7F`; vacuously `true` for empty and all-`NULL` blocks).
pub(super) const EXT_ALL_ASCII: u8 = 0x08;
pub(super) const EXT_KNOWN_MASK: u8 =
    EXT_HAS_NULLS | EXT_HAS_CHECKSUM | EXT_ANCHOR_FRONT_CODED | EXT_ALL_ASCII;

const _: () = assert!(WIRE_HEADER_BYTES == 11);
const _: () = assert!(WIRE_CHECKSUM_BYTES == 4);
const _: () = assert!(WIRE_CHECKSUMMED_BYTES_MIN == WIRE_HEADER_BYTES + WIRE_CHECKSUM_BYTES);
const _: () = assert!((EXT_HAS_NULLS & EXT_HAS_CHECKSUM) == 0);
const _: () = assert!(((EXT_HAS_NULLS | EXT_HAS_CHECKSUM) & EXT_ANCHOR_FRONT_CODED) == 0);
const _: () =
    assert!(((EXT_HAS_NULLS | EXT_HAS_CHECKSUM | EXT_ANCHOR_FRONT_CODED) & EXT_ALL_ASCII) == 0);

/// Rows per `Stride8Prefix` anchor group: row `r` uses anchor `r >> STRIDE8_ROW_SHIFT`.
const STRIDE8_ROWS: usize = 8;
const STRIDE8_ROW_SHIFT: u32 = 3;
const _: () = assert!(STRIDE8_ROWS == 1 << STRIDE8_ROW_SHIFT);

/// Most mined prefixes a `PrefixDictionary` anchor table holds. Rows store their anchor id in one
/// byte and anchor `0` is the empty prefix, so at most `u8::MAX` mined prefixes fit.
const PREFIX_DICTIONARY_PREFIXES_MAX: usize = 255;
const _: () = assert!(PREFIX_DICTIONARY_PREFIXES_MAX <= u8::MAX as usize);

/// Top-level configurable codec entry point (core API).
///
/// `FrseCodec::default()` uses zero-config defaults ([`CodecConfig::default`]).
///
/// - Use [`Self::encode`] for non-nullable `&[&[u8]]` slices.
/// - Use [`Self::encode_with`] with [`EncodeInput`] for Arrow/DuckDB flat offset buffers or SQL
///   `NULL` validity bitmaps.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let codec = FrseCodec::default();
/// let block = codec.encode(&[b"alpha".as_slice(), b"beta"])?;
/// assert_eq!(block.row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct FrseCodec {
    config: CodecConfig,
}

/// Borrowed row input for [`FrseCodec::encode_with`]: a slice of byte slices, an Arrow/DuckDB-style
/// flat byte buffer with monotonic offsets, or 16-byte German-string views with backing buffers,
/// plus an optional LSB-first SQL `NULL` validity bitmap (`1` = valid, `0` = `NULL`).
///
/// ```
/// use frse::{EncodeInput, FrseCodec};
///
/// let codec = FrseCodec::default();
/// let data = b"alphabeta";
/// let offsets: [u32; 3] = [0, 5, 9];
/// let block = codec.encode_with(EncodeInput::offsets(data, &offsets))?;
/// assert_eq!(block.row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EncodeInput<'a> {
    source: EncodeSource<'a>,
    validity: Option<&'a [u8]>,
    validity_bit_offset: u64,
}

#[derive(Debug, Clone, Copy)]
enum EncodeSource<'a> {
    Slices(&'a [&'a [u8]]),
    Offsets {
        data: &'a [u8],
        byte_offsets: OffsetSlice<'a>,
    },
    Views {
        views: &'a [[u8; 16]],
        buffers: &'a [&'a [u8]],
    },
}

impl<'a> EncodeInput<'a> {
    /// Construct an input from a slice of byte slices (`&[&[u8]]`).
    #[inline]
    #[must_use]
    pub const fn slices(rows: &'a [&'a [u8]]) -> Self {
        Self {
            source: EncodeSource::Slices(rows),
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Construct a zero-copy input from a flat byte buffer and monotonic offset array (`i32` for
    /// Arrow `Utf8`, `u32` for compact buffers, `i64` for Arrow `LargeUtf8`).
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    #[inline]
    #[must_use]
    pub fn offsets<O: ColumnOffset>(data: &'a [u8], byte_offsets: &'a [O]) -> Self {
        Self {
            source: EncodeSource::Offsets {
                data,
                byte_offsets: erase_offsets(byte_offsets),
            },
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Construct a zero-copy input from 16-byte German-string views (Apache Arrow / Vortex / DuckDB
    /// `StringView` / `BinaryView` layout) and their backing data `buffers`.
    ///
    /// Each 16-byte view begins with a little-endian `u32` byte length `len`:
    /// - `len <= 12`: bytes are stored inline at `view[4..4 + len]`.
    /// - `len > 12`: `view[8..12]` is the little-endian `u32` buffer index into `buffers` and
    ///   `view[12..16]` is the little-endian `u32` byte offset, referencing
    ///   `&buffers[buffer_index][offset..offset + len]`.
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    #[inline]
    #[must_use]
    pub const fn views(views: &'a [[u8; 16]], buffers: &'a [&'a [u8]]) -> Self {
        Self {
            source: EncodeSource::Views { views, buffers },
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Attach an Arrow-compatible LSB-first validity bitmap (`1` = valid, `0` = `NULL`).
    #[inline]
    #[must_use]
    pub const fn with_validity(mut self, validity: &'a [u8]) -> Self {
        self.validity = Some(validity);
        self.validity_bit_offset = 0;
        self
    }

    /// Attach an Arrow-compatible LSB-first validity bitmap starting at `bit_offset` bits into
    /// `validity` (`1` = valid, `0` = `NULL`), avoiding an intermediate copy for sliced bitmaps
    /// whose start is not byte-aligned.
    #[inline]
    #[must_use]
    pub const fn with_validity_at(mut self, validity: &'a [u8], bit_offset: u64) -> Self {
        self.validity = Some(validity);
        self.validity_bit_offset = bit_offset;
        self
    }
}

impl FrseCodec {
    /// Create a codec with explicit [`CodecConfig`].
    #[must_use]
    pub const fn with_config(config: CodecConfig) -> Self {
        Self { config }
    }

    /// Return the active [`CodecConfig`].
    #[must_use]
    pub const fn config(&self) -> CodecConfig {
        self.config
    }

    /// Encode a non-nullable slice of string rows using this codec's configuration.
    ///
    /// For nullable inputs or flat-buffer offset arrays, use [`Self::encode_with`].
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `rows.len()` exceeds
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or valid uncompressed bytes exceed
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode(&self, rows: &[&[u8]]) -> Result<FrseBlock, FrseError> {
        self.encode_with(EncodeInput::slices(rows))
    }

    /// Encode `input` (slices, flat offset buffer, or 16-byte German-string views, with optional
    /// SQL `NULL` validity bitmap).
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets are negative, non-monotonic, or out of
    /// bounds of `data`, if any valid out-of-line view references an out-of-bounds buffer or range,
    /// or if `validity` is shorter than `ceil(row_count / 8)` bytes; returns
    /// [`FrseError::LimitExceeded`] if block dimensions exceed
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode_with(&self, input: EncodeInput<'_>) -> Result<FrseBlock, FrseError> {
        match input.source {
            EncodeSource::Slices(rows) => {
                let rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                Ok(FrseBlock::encode_source(rows_source, &self.config))
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(FrseBlock::encode_source(rows_source, &self.config))
                }
                OffsetSlice::U32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(FrseBlock::encode_source(rows_source, &self.config))
                }
                OffsetSlice::I64(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(FrseBlock::encode_source(rows_source, &self.config))
                }
            },
            EncodeSource::Views { views, buffers } => {
                let rows_source =
                    ViewRows::new_at(views, buffers, input.validity, input.validity_bit_offset)?;
                Ok(FrseBlock::encode_source(rows_source, &self.config))
            }
        }
    }
}

/// A self-describing compressed columnar string block (core API).
///
/// Provides strict `O(1)` random access (`<= 1` anchor hop), optional SQL `NULL` validity bitmaps,
/// optional CRC32C integrity checksums, lazily cached zone-map statistics, and exact
/// compressed-domain query execution.
///
/// Serialize with [`Self::to_bytes`] and deserialize with [`Self::from_bytes`] (or use
/// [`FrseBlockRef`] for zero-copy cold-page inspection). Operations are grouped into three
/// borrowed views plus direct zone-map pruning methods (`value_min`, `value_max`,
/// `might_contain*`):
/// - [`Self::decode`] → [`BlockDecoder`]: bulk, range, gather (`indices`), and `O(1)` row decoding.
/// - [`Self::filter`] → [`BlockFilter`]: vectorized 64-bit bitmap filters (`=`, `!=`, `<`, `<=`,
///   `>`, `>=`, `BETWEEN`, `IN`, `LIKE`, `ILIKE`, `IS [NOT] NULL`, `predicate`).
/// - [`Self::rows`] → [`RowQueries`]: `O(1)` / early-exit per-row predicates, comparisons, and
///   custom batch hashing.
///
/// For zero-expansion dictionary export on `WholeDictionary` blocks, see
/// [`Self::as_whole_dictionary`].
///
/// # Errors
///
/// Every method taking a `row_id` (or `left_row_id` / `right_row_id`) returns
/// [`FrseError::IdOutOfBounds`] if it is `>= self.row_count()`. No caller-supplied id or buffer
/// makes these methods panic.
#[derive(Debug)]
pub struct FrseBlock {
    pub(super) row_count: u32,
    /// Optional Arrow-compatible LSB-first validity bitmap (`None` iff `null_count == 0`).
    pub(super) validity: Option<Vec<u8>>,
    /// Number of `NULL` rows (`0` iff `validity.is_none()`).
    pub(super) null_count: u32,
    /// Whether this block emits a trailing CRC32C checksum on the wire (`EXT_HAS_CHECKSUM`).
    pub(super) has_checksum: bool,
    /// Whether every valid (non-null) row in this block consists solely of ASCII bytes
    /// (`EXT_ALL_ASCII`; vacuously `true` for empty and all-`NULL` blocks).
    pub(super) all_ascii: bool,
    /// Lazily populated exact `(min, max)` over non-null rows (`None` iff
    /// `row_count == 0 || null_count == row_count`).
    pub(super) zone_map: OnceLock<Option<ZoneMapCache>>,
    /// Block-level symbol dictionary shared by compressed anchors and/or `ResidualData::Symbol`.
    pub(super) symbol_table: Option<Arc<SymbolTable>>,
    pub(super) data: BlockData,
    /// Lazily cached exact serialized wire byte count (`== self.to_bytes().len()`).
    pub(super) wire_len: OnceLock<u64>,
}

impl Clone for FrseBlock {
    fn clone(&self) -> Self {
        let zone_map = self
            .zone_map
            .get()
            .map_or_else(OnceLock::new, |cached| OnceLock::from(cached.clone()));
        let wire_len = self
            .wire_len
            .get()
            .copied()
            .map_or_else(OnceLock::new, OnceLock::from);
        Self {
            row_count: self.row_count,
            validity: self.validity.clone(),
            null_count: self.null_count,
            has_checksum: self.has_checksum,
            all_ascii: self.all_ascii,
            zone_map,
            symbol_table: self.symbol_table.clone(),
            data: self.data.clone(),
            wire_len,
        }
    }
}

impl FrseBlock {
    /// Exact total compressed bytes on the wire (`== self.to_bytes().len()`).
    #[inline]
    #[must_use]
    pub fn compressed_bytes(&self) -> u64 {
        *self.wire_len.get_or_init(|| self.compute_wire_len())
    }

    /// Number of rows stored in this block (including any `NULL` rows).
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Returns `true` if the block contains zero rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// Total uncompressed string payload size in bytes across all valid (non-null) rows.
    #[inline]
    #[must_use]
    pub fn total_raw_bytes(&self) -> u32 {
        match &self.data {
            BlockData::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => {
                let offsets = Self::whole_dict_group_out_offsets(
                    anchors.get(),
                    ids,
                    group_out_offsets,
                    self.row_count as usize,
                );
                offsets.last().copied().unwrap_or(0)
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => row_out_offsets[self.row_count as usize],
        }
    }

    /// Lazily compute (or return cached) per-group output byte offsets (`group_count + 1`) for a
    /// `WholeDictionary` block.
    #[inline]
    pub(super) fn whole_dict_group_out_offsets<'a>(
        anchors: &AnchorTable<Sorted>,
        ids: &MiniBlockIds,
        group_out_offsets: &'a OnceLock<Vec<u32>>,
        row_count: usize,
    ) -> &'a [u32] {
        group_out_offsets
            .get_or_init(|| compute_whole_dictionary_group_out_offsets(anchors, ids, row_count))
    }

    /// Returns `true` iff this block contains at least one `NULL` row.
    #[inline]
    #[must_use]
    pub const fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    /// Number of `NULL` rows in this block (`0` for non-nullable blocks).
    #[inline]
    #[must_use]
    pub const fn null_count(&self) -> u32 {
        self.null_count
    }

    /// Number of non-null rows in this block (`row_count() - null_count()`).
    #[inline]
    #[must_use]
    pub const fn valid_count(&self) -> u32 {
        self.row_count - self.null_count
    }

    /// Returns `true` iff `row_id` is non-null (`O(1)`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_valid(&self, row_id: u32) -> Result<bool, FrseError> {
        if row_id >= self.row_count {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        Ok(is_valid_bit(self.validity.as_deref(), row_id as usize))
    }

    /// Returns `true` iff `row_id` is `NULL` (`O(1)`).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_null(&self, row_id: u32) -> Result<bool, FrseError> {
        Ok(!self.is_valid(row_id)?)
    }

    /// Borrow the Arrow-compatible LSB-first validity bitmap (`None` when `null_count() == 0`).
    #[inline]
    #[must_use]
    pub fn validity_bitmap(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }

    /// Returns `true` if this block emits/carries a wire-level CRC32C integrity checksum.
    #[inline]
    #[must_use]
    pub const fn has_checksum(&self) -> bool {
        self.has_checksum
    }

    /// Returns `true` iff every valid (non-null) row in this block consists solely of ASCII bytes
    /// (`<= 0x7F`; vacuously `true` for empty and all-`NULL` blocks).
    #[inline]
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        self.all_ascii
    }

    /// Fixed per-block wire overhead in bytes (header, optional checksum, inline symbol table, and
    /// radix alphabet/skeleton metadata) that does not grow with the number of rows.
    #[must_use]
    pub fn fixed_overhead_bytes(&self) -> u64 {
        let mut fixed = WIRE_HEADER_BYTES
            + if self.has_checksum {
                WIRE_CHECKSUM_BYTES
            } else {
                0
            }
            + self
                .symbol_table
                .as_deref()
                .map_or(0, SymbolTable::wire_len);
        if let BlockData::Framed {
            residuals: ResidualData::Radix(radix),
            ..
        } = &self.data
        {
            use crate::util::wire::WireSink;
            let mut sink = crate::util::wire::CountingSink::default();
            match radix {
                RadixResidual::SkeletonNibble16(SkeletonResidual {
                    alphabet, skeleton, ..
                }) => {
                    alphabet.write_wire(&mut sink);
                    skeleton.write_wire(&mut sink);
                }
                RadixResidual::Nibble16(PackedResidual { alphabet, .. }) => {
                    alphabet.write_wire(&mut sink);
                }
                RadixResidual::Radix64(PackedResidual { alphabet, .. }) => {
                    alphabet.write_wire(&mut sink);
                }
            }
            fixed = fixed.saturating_add(crate::util::u64_to_usize(sink.written_bytes()));
        }
        fixed as u64
    }

    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        match &self.data {
            BlockData::WholeDictionary { .. } => AnchorMode::WholeDictionary,
            BlockData::Framed { prefix, .. } => match prefix {
                Some(prefix_frame) => prefix_frame.mode(),
                None => AnchorMode::Direct,
            },
        }
    }

    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        match &self.data {
            BlockData::WholeDictionary { .. } => ResidualMode::Empty,
            BlockData::Framed { residuals, .. } => residuals.mode(),
        }
    }

    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn radix_exception_count(&self) -> u32 {
        match &self.data {
            BlockData::WholeDictionary { .. } => 0,
            BlockData::Framed { residuals, .. } => {
                residuals.exceptions().map_or(0, |e| narrow(e.len()))
            }
        }
    }

    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn symbol_width(&self) -> SymbolWidth {
        self.symbol_table
            .as_deref()
            .map_or(SymbolWidth::U8, |symbol_table| symbol_table.width())
    }

    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn symbol_count(&self) -> u16 {
        self.symbol_table
            .as_deref()
            .map_or(0, |symbol_table| symbol_table.symbol_count())
    }

    /// Number of dictionary entries when this block uses [`AnchorMode::WholeDictionary`], without
    /// materializing deferred anchors.
    #[inline]
    #[must_use]
    pub const fn whole_dictionary_count(&self) -> Option<usize> {
        match &self.data {
            BlockData::WholeDictionary { anchors, .. } => Some(anchors.count()),
            BlockData::Framed { .. } => None,
        }
    }

    /// Zero-copy dictionary export handle when this block uses [`AnchorMode::WholeDictionary`].
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
    #[inline]
    #[must_use]
    pub fn as_whole_dictionary(&self) -> Option<WholeDictionaryExport<'_>> {
        let BlockData::WholeDictionary { anchors, ids, .. } = &self.data else {
            return None;
        };
        let anchors = anchors.get();
        if self.row_count > 0 {
            assert!(
                anchors.count() > 0,
                "every row maps to an anchor id, so a block with rows has at least one anchor"
            );
        }
        Some(WholeDictionaryExport {
            dictionary_data: anchors.raw_data_slice(),
            dictionary_offsets: &anchors.byte_offsets,
            ids,
            row_count: self.row_count,
            validity: self.validity.as_deref(),
        })
    }

    /// Return a [`BlockDecoder`] view for bulk, range, late-materialization `indices`, and `O(1)`
    /// single-row decoding.
    #[inline]
    #[must_use]
    pub const fn decode(&self) -> BlockDecoder<'_> {
        BlockDecoder::new(self)
    }

    /// Return a [`BlockFilter`] view for compressed-domain 64-bit bitmap filters.
    #[inline]
    #[must_use]
    pub const fn filter(&self) -> BlockFilter<'_> {
        BlockFilter::new(self)
    }

    /// Return a [`RowQueries`] view for scalar single-row predicates, row comparisons, and
    /// hashing.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> RowQueries<'_> {
        RowQueries::new(self)
    }

    /// Lazily cached lexicographic minimum across all non-null rows (`None` if empty/all-`NULL`).
    #[must_use]
    pub fn value_min(&self) -> Option<&[u8]> {
        self.value_min_impl()
    }

    /// Lazily cached lexicographic maximum across all non-null rows (`None` if empty/all-`NULL`).
    #[must_use]
    pub fn value_max(&self) -> Option<&[u8]> {
        self.value_max_impl()
    }

    /// Zero-false-negative block-level point pruning (`= needle`).
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        self.might_contain_impl(needle)
    }

    /// Zero-false-negative block-level range pruning (`lower..upper`).
    #[must_use]
    pub fn might_contain_range(&self, lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
        self.might_contain_range_impl(lower, upper)
    }

    /// Zero-false-negative block-level prefix pruning (`LIKE 'prefix%'`).
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        self.might_contain_prefix_impl(prefix)
    }

    /// Zero-false-negative block-level substring pruning (`LIKE '%needle%'`).
    #[must_use]
    pub fn might_contain_substring(&self, needle: &[u8]) -> bool {
        self.might_contain_substring_impl(needle)
    }

    /// Zero-false-negative block-level SQL `LIKE` pruning (`%`, `_`, `\` escape).
    #[must_use]
    pub fn might_contain_like(&self, pattern: &[u8]) -> bool {
        self.might_contain_like_impl(pattern)
    }
}

#[doc(hidden)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResidualMode {
    /// Zero-length residuals (`WholeDictionary`, empty block, or all-empty residuals).
    Empty = 0,
    /// Fixed-length delimiter skeleton template + 4-bit nibble-packed variable positions.
    SkeletonNibble16 = 1,
    /// 4-bit nibble-packed 16-character alphabet (`|Σ| <= 16`, 2.0x).
    Nibble16 = 2,
    /// 6-bit packed 64-character alphabet (`|Σ| <= 64`, 1.33x, Base64/Base62/ULID/JWT).
    Radix64 = 3,
    /// Zero-escape phrase dictionary codes (`SymbolWidth::U8` or `SymbolWidth::U12`).
    Symbol = 4,
    /// Uncompressed literal bytes.
    Raw = 5,
}

impl ResidualMode {
    #[inline]
    pub(super) fn from_tag(tag: u8) -> Result<Self, FrseError> {
        match tag {
            0 => Ok(Self::Empty),
            1 => Ok(Self::SkeletonNibble16),
            2 => Ok(Self::Nibble16),
            3 => Ok(Self::Radix64),
            4 => Ok(Self::Symbol),
            5 => Ok(Self::Raw),
            _ => Err(FrseError::InvalidTag {
                field: "ResidualMode",
                tag,
            }),
        }
    }
}

#[doc(hidden)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AnchorMode {
    /// Whole-value dictionary (lexicographically sorted, optionally compressed anchor table +
    /// `O(1)` 64-row RLE/bit-packed IDs).
    WholeDictionary = 0,
    /// Stride-8 local prefix frame (every 8th row is an anchor; others share prefix + residual).
    Stride8Prefix = 1,
    /// Global prefix dictionary (up to 255 frequent shared prefixes + anchor `0 = ""`, 1B/row).
    PrefixDictionary = 2,
    /// Identity frame (no prefix anchors; direct uniform residual coding).
    Direct = 3,
}

impl AnchorMode {
    #[inline]
    pub(super) fn from_tag(tag: u8) -> Result<Self, FrseError> {
        match tag {
            0 => Ok(Self::WholeDictionary),
            1 => Ok(Self::Stride8Prefix),
            2 => Ok(Self::PrefixDictionary),
            3 => Ok(Self::Direct),
            _ => Err(FrseError::InvalidTag {
                field: "AnchorMode",
                tag,
            }),
        }
    }
}

/// Zero-copy dictionary export handle for [`AnchorMode::WholeDictionary`] blocks (lower-level API).
///
/// Dictionary entries are guaranteed to be strictly sorted in unsigned byte lexicographic order.
/// Allows columnar query engines (Arrow `DictionaryArray<UInt32Type>`, DuckDB, Velox) to
/// consume the deduplicated dictionary values directly without materializing expanded row strings
/// and unpack compact `u32` row IDs on demand.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let rows: Vec<&[u8]> = vec![b"US"; 64];
/// let block = FrseCodec::default().encode(&rows)?;
/// if let Some(export) = block.as_whole_dictionary() {
///     assert_eq!(export.dictionary_count(), 1);
///     assert_eq!(export.value(0)?, b"US");
///     let mut ids = vec![0u32; export.row_count() as usize];
///     export.unpack_ids(&mut ids)?;
///     assert!(ids.iter().all(|&id| id == 0));
/// }
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct WholeDictionaryExport<'a> {
    dictionary_data: &'a [u8],
    dictionary_offsets: &'a [u32],
    ids: &'a MiniBlockIds,
    row_count: u32,
    validity: Option<&'a [u8]>,
}

impl<'a> WholeDictionaryExport<'a> {
    /// Contiguous UTF-8 / binary dictionary values buffer (exact unpadded length).
    #[inline]
    #[must_use]
    pub const fn dictionary_data(&self) -> &'a [u8] {
        self.dictionary_data
    }

    /// Prefix-sum byte offsets into [`Self::dictionary_data`] (`dictionary_count() + 1` entries).
    #[inline]
    #[must_use]
    pub const fn dictionary_offsets(&self) -> &'a [u32] {
        self.dictionary_offsets
    }

    /// Number of distinct dictionary entries.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
    #[inline]
    #[must_use]
    pub fn dictionary_count(&self) -> u32 {
        let count = self
            .dictionary_offsets
            .len()
            .checked_sub(1)
            .expect("anchor offsets are a prefix-sum array that starts with offsets[0]");
        narrow(count)
    }

    /// Borrow dictionary entry `dictionary_id`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `dictionary_id >= self.dictionary_count()`.
    #[inline]
    pub fn value(&self, dictionary_id: u32) -> Result<&'a [u8], FrseError> {
        if dictionary_id >= self.dictionary_count() {
            return Err(FrseError::id_out_of_bounds(dictionary_id));
        }
        let dictionary_index = dictionary_id as usize;
        let start = self.dictionary_offsets[dictionary_index] as usize;
        let end = self.dictionary_offsets[dictionary_index + 1] as usize;
        Ok(&self.dictionary_data[start..end])
    }

    /// Total number of rows in the block.
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> u32 {
        self.row_count
    }

    /// Optional Arrow-compatible LSB-first validity bitmap (`None` when non-nullable).
    #[inline]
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
        Ok(self.ids.get(row_id as usize))
    }

    /// Unpack all `row_count` dictionary IDs into `output` (`output.len() >= row_count`).
    ///
    /// # Errors
    /// Returns [`FrseError::BufferTooSmall`] if `output.len() < self.row_count()`.
    pub fn unpack_ids(&self, output: &mut [u32]) -> Result<(), FrseError> {
        self.unpack_ids_range(0..self.row_count, output)
    }

    /// Unpack dictionary IDs for `range` into `output` (`output.len() >= range.len()`).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is reversed or ends past
    /// `self.row_count()`, and [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input (a bad range or buffer returns an error).
    pub fn unpack_ids_range(&self, range: Range<u32>, output: &mut [u32]) -> Result<(), FrseError> {
        FrseError::check_range(&range, self.row_count)?;
        let len = (range.end - range.start) as usize;
        if output.len() < len {
            return Err(FrseError::buffer_too_small(len as u64));
        }
        if len == 0 {
            return Ok(());
        }
        let dst = &mut output[..len];
        match self.ids.bit_width() {
            0 => dst.fill(0),
            1 => self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                self.ids
                    .unpack_group_u32_const::<1>(group_index, count, buf);
            }),
            bw @ 2..=8 => {
                dispatch_u8_width!(bw, WIDTH => {
                    self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                        self.ids
                            .unpack_group_u32_const::<WIDTH>(group_index, count, buf);
                    });
                });
            }
            _ => self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                self.ids.unpack_group(group_index, count, buf);
            }),
        }
        Ok(())
    }

    /// Unpack dictionary IDs for `range` directly into `u8` `output` (`output.len() >= range.len()`),
    /// bypassing any `u32` staging buffer.
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `self.dictionary_count() > 256` or the block's ID
    /// bit-width exceeds 8, [`FrseError::RangeOutOfBounds`] if `range` is reversed or ends past
    /// `self.row_count()`, and [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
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
        if len == 0 {
            return Ok(());
        }
        let dst = &mut output[..len];
        match self.ids.bit_width() {
            0 => dst.fill(0),
            1 => self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                self.ids.unpack_group_u8_const::<1>(group_index, count, buf);
            }),
            bw @ 2..=8 => {
                dispatch_u8_width!(bw, WIDTH => {
                    self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                        self.ids
                            .unpack_group_u8_const::<WIDTH>(group_index, count, buf);
                    });
                });
            }
            _ => unreachable!("bit_width <= 8 checked above"),
        }
        Ok(())
    }

    /// Unpack dictionary IDs for `range` directly into `u16` `output`
    /// (`output.len() >= range.len()`).
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `self.dictionary_count() > 65536` or the block's ID
    /// bit-width exceeds 16, [`FrseError::RangeOutOfBounds`] if `range` is reversed or ends past
    /// `self.row_count()`, and [`FrseError::BufferTooSmall`] if `output.len() < range.len()`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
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
        if len == 0 {
            return Ok(());
        }
        let dst = &mut output[..len];
        match self.ids.bit_width() {
            0 => dst.fill(0),
            1 => self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                self.ids
                    .unpack_group_u16_const::<1>(group_index, count, buf);
            }),
            bw @ 2..=8 => {
                dispatch_u8_width!(bw, WIDTH => {
                    self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                        self.ids
                            .unpack_group_u16_const::<WIDTH>(group_index, count, buf);
                    });
                });
            }
            _ => self.unpack_ids_range_loop(range, dst, |group_index, count, buf| {
                self.ids.unpack_group_u16(group_index, count, buf);
            }),
        }
        Ok(())
    }

    /// Visit dictionary IDs in `range` in mini-block-aligned chunks of up to 1024 rows using a
    /// stack buffer (zero heap allocation), short-circuiting if `visit` returns
    /// [`ControlFlow::Break`].
    ///
    /// Aligns the first chunk to a 64-row mini-block boundary so every subsequent chunk starts at
    /// lane 0 and unpacks full groups directly into the chunk buffer.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is reversed or ends past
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
        const _: () = assert!(CHUNK_ROWS == CHUNK_ROWS_U32 as usize);
        const _: () = assert!(MINI_BLOCK_ROWS == MINI_BLOCK_ROWS_U32 as usize);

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

    #[inline(always)]
    fn unpack_ids_range_loop<T: Copy + Default + TryFrom<u32>>(
        &self,
        range: Range<u32>,
        output: &mut [T],
        mut unpack_packed: impl FnMut(usize, usize, &mut [T; MINI_BLOCK_ROWS]),
    ) {
        let row_count = self.row_count as usize;
        let range_end = range.end as usize;
        let mut row_offset = range.start as usize;
        let mut out_offset = 0usize;
        while row_offset < range_end {
            let group_index = row_offset >> MINI_BLOCK_ROW_SHIFT;
            let lane = row_offset & MINI_BLOCK_ROW_MASK;
            let group_len =
                (row_count - (group_index << MINI_BLOCK_ROW_SHIFT)).min(MINI_BLOCK_ROWS);
            let take = (group_len - lane).min(range_end - row_offset);
            assert!(
                take > 0,
                "row_offset < range_end <= row_count leaves rows in this group, so the loop \
                 progresses"
            );
            self.unpack_ids_range_group(
                group_index,
                group_len,
                lane,
                &mut output[out_offset..out_offset + take],
                &mut unpack_packed,
            );
            row_offset += take;
            out_offset += take;
        }
        assert_eq!(
            out_offset,
            output.len(),
            "the group walk writes exactly one id per requested row"
        );
    }

    /// Unpacks the `out.len()` ids of group `group_index` (`group_len` rows) starting at `lane`.
    /// A whole group unpacks straight into `out`; a partial one goes through a stack buffer.
    #[inline(always)]
    fn unpack_ids_range_group<T: Copy + Default + TryFrom<u32>>(
        &self,
        group_index: usize,
        group_len: usize,
        lane: usize,
        out: &mut [T],
        unpack_packed: &mut impl FnMut(usize, usize, &mut [T; MINI_BLOCK_ROWS]),
    ) {
        assert!(
            group_len <= MINI_BLOCK_ROWS,
            "a mini-block group holds at most MINI_BLOCK_ROWS rows"
        );
        assert!(
            lane + out.len() <= group_len,
            "unpack_ids_range takes rows from inside this group only"
        );
        match self.ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                out.fill(narrow::<T, u32>(constant_id));
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let base = narrow::<T, u32>(base_id);
                let mut exception_buf = [T::default(); MINI_BLOCK_ROWS];
                let exception_count = exception_mask.count_ones() as usize;
                unpack_packed(group_index, exception_count, &mut exception_buf);
                let scatter = |dst: &mut [T]| {
                    dst.fill(base);
                    let mut mask = exception_mask;
                    let mut exception_index = 0usize;
                    while mask != 0 {
                        let exception_lane = mask.trailing_zeros() as usize;
                        dst[exception_lane] = exception_buf[exception_index];
                        exception_index += 1;
                        mask &= mask - 1;
                    }
                };
                if lane == 0
                    && let Some(chunk) = out.first_chunk_mut::<MINI_BLOCK_ROWS>()
                {
                    scatter(chunk);
                } else {
                    let mut group_buffer = [T::default(); MINI_BLOCK_ROWS];
                    scatter(&mut group_buffer[..group_len]);
                    out.copy_from_slice(&group_buffer[lane..lane + out.len()]);
                }
            }
            GroupKind::Packed => {
                if lane == 0
                    && let Some(chunk) = out.first_chunk_mut::<MINI_BLOCK_ROWS>()
                {
                    unpack_packed(group_index, MINI_BLOCK_ROWS, chunk);
                } else {
                    let mut group_buffer = [T::default(); MINI_BLOCK_ROWS];
                    unpack_packed(group_index, group_len, &mut group_buffer);
                    out.copy_from_slice(&group_buffer[lane..lane + out.len()]);
                }
            }
        }
    }
}

/// Type-state marker for an [`AnchorTable`] whose entries have no ordering guarantee
/// (`Stride8Prefix`, `PrefixDictionary`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Unsorted;

/// Type-state marker for an [`AnchorTable`] whose entries are guaranteed to be in strict unsigned
/// byte lexicographic order (`WholeDictionary`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Sorted;

/// How an [`AnchorTable`] is represented on the wire, with optional cached buffers from
/// `encode()`.
///
/// Deserialized blocks always leave the cached `Option<Vec<u8>>` fields `None` so the read path
/// never retains a duplicate copy of the dictionary in RAM; `to_bytes()` recomputes them on
/// demand if a deserialized block is re-serialized.
#[derive(Debug, Clone)]
pub(super) enum AnchorWireState {
    /// Stored uncompressed on the wire.
    Raw,
    /// `Symbol`-compressed on the wire (`Some` caches bytes from `encode()`).
    Compressed(Option<Vec<u8>>),
    /// Adjacent-LCP front-coded `WholeDictionary` (`EXT_ANCHOR_FRONT_CODED`).
    FrontCoded {
        wire_compressed: bool,
        cached_lcp: Option<Vec<u8>>,
        cached_compressed: Option<Vec<u8>>,
    },
}

/// Materialized anchor table (`+64B` padded for SIMD loads) plus wire-representation metadata.
///
/// Parameterized by ordering state `S` ([`Unsorted`] for prefix frames, [`Sorted`] for
/// `WholeDictionary`), so binary search, partition point, and front-coding are only callable on
/// strictly sorted tables.
#[derive(Debug)]
pub(super) struct AnchorTable<S = Unsorted> {
    /// Materialized anchor bytes (padded `+64B`).
    pub(super) data: Vec<u8>,
    /// Prefix-sum byte offsets (`anchor_count + 1`).
    pub(super) byte_offsets: Vec<u32>,
    /// Wire representation (and optional encode-time cache).
    pub(super) wire_state: AnchorWireState,
    /// Maximum byte length of any anchor in this table.
    pub(super) len_max: u32,
    order: PhantomData<S>,
}

impl<S> Clone for AnchorTable<S> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            byte_offsets: self.byte_offsets.clone(),
            wire_state: self.wire_state.clone(),
            len_max: self.len_max,
            order: PhantomData,
        }
    }
}

impl AnchorTable<Unsorted> {
    pub(super) const fn new_unsorted(
        data: Vec<u8>,
        byte_offsets: Vec<u32>,
        wire_state: AnchorWireState,
        len_max: u32,
    ) -> Self {
        Self {
            data,
            byte_offsets,
            wire_state,
            len_max,
            order: PhantomData,
        }
    }
}

impl AnchorTable<Sorted> {
    pub(super) const fn new_sorted(
        data: Vec<u8>,
        byte_offsets: Vec<u32>,
        wire_state: AnchorWireState,
        len_max: u32,
    ) -> Self {
        Self {
            data,
            byte_offsets,
            wire_state,
            len_max,
            order: PhantomData,
        }
    }

    #[inline(always)]
    pub(super) const fn is_front_coded(&self) -> bool {
        matches!(self.wire_state, AnchorWireState::FrontCoded { .. })
    }

    /// Binary-search a strictly sorted [`AnchorTable`] (`WholeDictionary`) for `needle`.
    #[inline]
    pub(super) fn binary_search(&self, needle: &[u8]) -> Result<usize, usize> {
        let mut low = 0usize;
        let mut high = self.count();
        while low < high {
            let mid = low + (high - low) / 2;
            match self.slice(mid).cmp(needle) {
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid,
                Ordering::Equal => return Ok(mid),
            }
        }
        Err(low)
    }

    /// Return the first index in `0..=self.count()` for which `pred(anchor)` is `false` on a
    /// strictly sorted [`AnchorTable`] (`WholeDictionary`).
    #[inline]
    pub(super) fn partition_point(&self, mut pred: impl FnMut(&[u8]) -> bool) -> usize {
        let mut low = 0usize;
        let mut high = self.count();
        while low < high {
            let mid = low + (high - low) / 2;
            if pred(self.slice(mid)) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        low
    }
}

impl<S> AnchorTable<S> {
    #[inline(always)]
    pub(super) fn count(&self) -> usize {
        self.byte_offsets
            .len()
            .checked_sub(1)
            .expect("anchor offsets are a prefix-sum array that starts with offsets[0]")
    }

    #[inline(always)]
    pub(super) fn len_of(&self, anchor_id: usize) -> usize {
        (self.byte_offsets[anchor_id + 1] - self.byte_offsets[anchor_id]) as usize
    }

    #[inline(always)]
    pub(super) fn slice(&self, anchor_id: usize) -> &[u8] {
        let start = self.byte_offsets[anchor_id] as usize;
        let end = self.byte_offsets[anchor_id + 1] as usize;
        &self.data[start..end]
    }

    #[inline(always)]
    pub(super) const fn is_wire_compressed(&self) -> bool {
        matches!(
            self.wire_state,
            AnchorWireState::Compressed(_)
                | AnchorWireState::FrontCoded {
                    wire_compressed: true,
                    ..
                }
        )
    }

    /// Total uncompressed anchor bytes (`offsets[count]`).
    #[inline(always)]
    pub(super) fn raw_data_len(&self) -> usize {
        *self
            .byte_offsets
            .last()
            .expect("anchor offsets are a prefix-sum array that starts with offsets[0]")
            as usize
    }

    #[inline(always)]
    pub(super) fn raw_data_slice(&self) -> &[u8] {
        &self.data[..self.raw_data_len()]
    }
}

/// Deferred wire payload for a lazily decoded `WholeDictionary` [`AnchorTable<Sorted>`].
#[derive(Debug, Clone)]
pub(super) struct DeferredAnchorWire {
    /// Exact serialized anchor-table wire bytes (`anchor_count` + `PackedU32` lengths + optional
    /// front-coded LCP stream + `u32` payload len + payload bytes).
    pub(super) wire_bytes: Box<[u8]>,
    pub(super) anchor_front_coded: bool,
    pub(super) anchor_wire_compressed: bool,
    /// Block `SymbolTable` handle when `anchor_wire_compressed` is `true`.
    pub(super) symbol_table: Option<Arc<SymbolTable>>,
}

/// Lazily materialized `WholeDictionary` [`AnchorTable<Sorted>`].
///
/// Eagerly populated by `encode()` and untrusted [`FrseBlock::from_bytes`]. On
/// [`FrseBlock::from_bytes_trusted`] under the default `decoded_bytes_max` ceiling, records the
/// `O(1)` framing metadata (`anchor_count`, `first_anchor_is_empty`) and retains the exact raw
/// anchor wire slice so metadata queries, `to_bytes()`, `eq(b"")` / `ne(b"")` / empty-bound
/// filters, and `prune().might_contain(b"")` run without decompressing or rebuilding the anchor
/// table; other operations materialize `AnchorTable<Sorted>` once into `OnceLock` on demand.
#[derive(Debug)]
pub(super) struct LazyAnchorTable {
    anchor_count: u32,
    first_anchor_is_empty: bool,
    materialized: OnceLock<Arc<AnchorTable<Sorted>>>,
    deferred: Option<DeferredAnchorWire>,
}

impl Clone for LazyAnchorTable {
    fn clone(&self) -> Self {
        let materialized = self
            .materialized
            .get()
            .map_or_else(OnceLock::new, |cached| OnceLock::from(Arc::clone(cached)));
        Self {
            anchor_count: self.anchor_count,
            first_anchor_is_empty: self.first_anchor_is_empty,
            materialized,
            deferred: self.deferred.clone(),
        }
    }
}

impl LazyAnchorTable {
    pub(super) fn from_eager(table: AnchorTable<Sorted>) -> Self {
        let count = table.count();
        let first_anchor_is_empty = count > 0 && table.len_of(0) == 0;
        Self {
            anchor_count: narrow(count),
            first_anchor_is_empty,
            materialized: OnceLock::from(Arc::new(table)),
            deferred: None,
        }
    }

    pub(super) const fn from_deferred(
        anchor_count: u32,
        first_anchor_is_empty: bool,
        deferred: DeferredAnchorWire,
    ) -> Self {
        Self {
            anchor_count,
            first_anchor_is_empty,
            materialized: OnceLock::new(),
            deferred: Some(deferred),
        }
    }

    #[inline(always)]
    pub(super) const fn count(&self) -> usize {
        self.anchor_count as usize
    }

    #[inline(always)]
    pub(super) const fn first_anchor_is_empty(&self) -> bool {
        self.first_anchor_is_empty
    }

    #[inline(always)]
    pub(super) fn is_wire_compressed(&self) -> bool {
        self.deferred.as_ref().map_or_else(
            || self.get().is_wire_compressed(),
            |deferred| deferred.anchor_wire_compressed,
        )
    }

    #[inline(always)]
    pub(super) fn is_front_coded(&self) -> bool {
        self.deferred.as_ref().map_or_else(
            || self.get().is_front_coded(),
            |deferred| deferred.anchor_front_coded,
        )
    }

    #[inline(always)]
    pub(super) fn deferred_wire_bytes(&self) -> Option<&[u8]> {
        self.deferred
            .as_ref()
            .map(|deferred| deferred.wire_bytes.as_ref())
    }

    /// Borrow the already-materialized [`AnchorTable<Sorted>`] without decoding deferred wire
    /// bytes.
    #[inline(always)]
    pub(super) fn get_if_materialized(&self) -> Option<&AnchorTable<Sorted>> {
        self.materialized.get().map(Arc::as_ref)
    }

    /// Borrow the deferred wire payload when this table was lazily loaded.
    #[inline(always)]
    pub(super) fn deferred_wire(&self) -> Option<&DeferredAnchorWire> {
        self.deferred.as_ref()
    }

    /// Borrow the materialized [`AnchorTable<Sorted>`], decoding deferred wire bytes once on
    /// demand.
    #[inline]
    pub(super) fn get(&self) -> &AnchorTable<Sorted> {
        self.get_arc_ref().as_ref()
    }

    #[inline]
    fn get_arc_ref(&self) -> &Arc<AnchorTable<Sorted>> {
        self.materialized.get_or_init(|| {
            let deferred = self
                .deferred
                .as_ref()
                .expect("unmaterialized LazyAnchorTable always carries deferred wire bytes");
            Arc::new(
                wire::decode_deferred_sorted_anchor_table(deferred)
                    .expect("trusted WholeDictionary anchor wire bytes must decode cleanly"),
            )
        })
    }

    #[cfg(test)]
    pub(super) fn is_materialized(&self) -> bool {
        self.materialized.get().is_some()
    }

    #[cfg(test)]
    pub(super) fn get_mut_eager(&mut self) -> &mut AnchorTable<Sorted> {
        assert!(
            self.deferred.is_none(),
            "test helper only mutates eagerly constructed AnchorTable"
        );
        let arc = self
            .materialized
            .get_mut()
            .expect("eager LazyAnchorTable is always materialized");
        Arc::get_mut(arc).expect("test helper requires exclusive ownership of AnchorTable")
    }
}

/// Prefix indexing strategy inside a [`PrefixFrame`].
#[derive(Debug, Clone)]
pub(super) enum PrefixIndex {
    /// Local stride-8 anchor (`anchor_id = row >> 3`) with variable per-row prefix length.
    Stride8 { prefix_lens: Vec<u16> },
    /// Global prefix dictionary (`anchor_id = row_anchors[row]`, exact full-anchor match;
    /// anchor `0` is always the empty prefix `""`).
    Dictionary { row_anchors: Vec<u8> },
}

/// Unified 1-hop prefix frame shared by `Stride8Prefix` and `PrefixDictionary`.
#[derive(Debug, Clone)]
pub(super) struct PrefixFrame {
    pub(super) anchors: AnchorTable,
    pub(super) index: PrefixIndex,
}

impl PrefixFrame {
    #[inline(always)]
    pub(super) const fn mode(&self) -> AnchorMode {
        match self.index {
            PrefixIndex::Stride8 { .. } => AnchorMode::Stride8Prefix,
            PrefixIndex::Dictionary { .. } => AnchorMode::PrefixDictionary,
        }
    }

    #[inline(always)]
    pub(super) fn anchor_id(&self, row_id: usize) -> usize {
        match &self.index {
            PrefixIndex::Stride8 { .. } => row_id >> STRIDE8_ROW_SHIFT,
            PrefixIndex::Dictionary { row_anchors } => usize::from(row_anchors[row_id]),
        }
    }

    #[inline(always)]
    pub(super) fn prefix_len(&self, row_id: usize) -> usize {
        match &self.index {
            PrefixIndex::Stride8 { prefix_lens } => usize::from(prefix_lens[row_id]),
            PrefixIndex::Dictionary { row_anchors } => {
                self.anchors.len_of(usize::from(row_anchors[row_id]))
            }
        }
    }

    #[inline(always)]
    pub(super) fn prefix_slice(&self, row_id: usize) -> &[u8] {
        self.prefix_and_len(row_id).0
    }

    /// `row_id`'s prefix bytes and their length, from one prefix lookup.
    #[inline(always)]
    pub(super) fn prefix_and_len(&self, row_id: usize) -> (&[u8], usize) {
        let (anchor_offset, prefix_len) = self.anchor_offset_and_len(row_id);
        (
            &self.anchors.data[anchor_offset..anchor_offset + prefix_len],
            prefix_len,
        )
    }

    /// Byte offset of `row_id`'s prefix inside `anchors.data`, and the prefix length.
    #[inline(always)]
    pub(super) fn anchor_offset_and_len(&self, row_id: usize) -> (usize, usize) {
        match &self.index {
            PrefixIndex::Stride8 { prefix_lens } => (
                self.anchors.byte_offsets[row_id >> STRIDE8_ROW_SHIFT] as usize,
                usize::from(prefix_lens[row_id]),
            ),
            PrefixIndex::Dictionary { row_anchors } => {
                let anchor_id = usize::from(row_anchors[row_id]);
                let anchor_offset = self.anchors.byte_offsets[anchor_id] as usize;
                (
                    anchor_offset,
                    self.anchors.byte_offsets[anchor_id + 1] as usize - anchor_offset,
                )
            }
        }
    }
}

/// Exact byte length of `row_id` from a framed block's prefix-sum `row_out_offsets`.
#[inline(always)]
pub(super) fn row_len(row_out_offsets: &[u32], row_id: usize) -> usize {
    (row_out_offsets[row_id + 1] - row_out_offsets[row_id]) as usize
}

/// Byte span `(start, end)` of `row_id` inside `ResidualData::Raw::payload`.
///
/// For `Direct + Raw`, `offsets` is `None` and `row_out_offsets` is reused directly.
#[inline(always)]
pub(super) fn raw_row_span(
    byte_offsets: Option<&[u32]>,
    row_out_offsets: &[u32],
    row_id: usize,
) -> (usize, usize) {
    let active_offsets = byte_offsets.unwrap_or(row_out_offsets);
    (
        active_offsets[row_id] as usize,
        active_offsets[row_id + 1] as usize,
    )
}

/// Byte span `(start, end)` of `row_id` inside `ResidualData::SkeletonNibble16::payload`.
///
/// For clean non-nullable skeleton blocks (`exceptions.is_none()` and no NULLs), `offsets` is
/// `None` and every row has constant packed stride
/// `skeleton_packed_len = ceil(skeleton.variable_len / 2)`.
#[inline(always)]
pub(super) fn skeleton_row_span(
    byte_offsets: Option<&[u32]>,
    skeleton_packed_len: usize,
    row_id: usize,
) -> (usize, usize) {
    match byte_offsets {
        Some(row_offsets) => (
            row_offsets[row_id] as usize,
            row_offsets[row_id + 1] as usize,
        ),
        None => {
            let packed_start = row_id * skeleton_packed_len;
            (packed_start, packed_start + skeleton_packed_len)
        }
    }
}

/// Typed uniform block-level residual payload grouped into 3 families (+ `Empty`):
/// - [`Self::Radix`]: Bounded-alphabet SIMD bit-packing (`SkeletonNibble16`, `Nibble16`,
///   `Radix64`).
/// - [`Self::Symbol`]: Zero-escape phrase dictionary codes (`U8` / `U12`).
/// - [`Self::Raw`]: Uncompressed literal bytes.
#[derive(Debug, Clone)]
pub(super) enum ResidualData {
    Empty,
    Radix(RadixResidual),
    Symbol {
        symbol_table: Arc<SymbolTable>,
        token_offsets: Vec<u32>,
        /// Compressed symbol stream (padded `+32B` for SIMD loads).
        payload: Vec<u8>,
    },
    Raw {
        /// `None` when `Direct` (reuses `BlockData::Framed::row_out_offsets`).
        byte_offsets: Option<Vec<u32>>,
        /// Raw literal bytes (padded `+32B`).
        payload: Vec<u8>,
    },
}

impl ResidualData {
    #[inline(always)]
    pub(super) const fn mode(&self) -> ResidualMode {
        match self {
            Self::Empty => ResidualMode::Empty,
            Self::Radix(radix) => radix.mode(),
            Self::Symbol { .. } => ResidualMode::Symbol,
            Self::Raw { .. } => ResidualMode::Raw,
        }
    }

    #[inline(always)]
    pub(super) fn exceptions(&self) -> Option<&RadixExceptions> {
        match self {
            Self::Radix(radix) => radix.exceptions(),
            Self::Empty | Self::Symbol { .. } | Self::Raw { .. } => None,
        }
    }
}

/// Compact cached exact `(min, max)` zone-map bounds over non-null rows.
///
/// For `WholeDictionary` and `Direct + Raw`, stores lightweight indices/spans into existing block
/// buffers (zero extra byte allocations); for other modes stores exact shrunk owned bytes.
#[derive(Debug, Clone)]
pub(super) enum ZoneMapCache {
    /// Anchor ids of the smallest and largest valid values.
    WholeDictionaryAnchors { id_min: u32, id_max: u32 },
    /// Raw-payload byte spans of the smallest and largest valid values.
    RawSpans { min: Range<u32>, max: Range<u32> },
    /// Copies of the smallest and largest valid values.
    Owned { min: Vec<u8>, max: Vec<u8> },
}

/// Typed internal block storage eliminating mode-specific Option/empty-Vec clutter.
#[derive(Debug)]
pub(super) enum BlockData {
    WholeDictionary {
        anchors: LazyAnchorTable,
        ids: MiniBlockIds,
        /// Byte offset at the start of each 64-row mini-block (`group_count + 1`), enabling
        /// `O(wire_len)` deserialization memory and 4-quarter ILP decode. Populated eagerly on
        /// encode and untrusted `from_bytes`, and lazily on demand for trusted loads.
        group_out_offsets: OnceLock<Vec<u32>>,
    },
    Framed {
        prefix: Option<PrefixFrame>,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
    },
}

impl BlockData {
    /// Returns `true` iff every byte that can be emitted by decoding this block's compressed
    /// payload is ASCII (`<= 0x7F`), checked in `O(compressed_bytes)` with zero decompression.
    pub(super) fn payload_is_ascii(&self, row_count: usize) -> bool {
        match self {
            Self::WholeDictionary { anchors, .. } => anchors.get().raw_data_slice().is_ascii(),
            Self::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if let Some(frame) = prefix
                    && !frame.anchors.raw_data_slice().is_ascii()
                {
                    return false;
                }
                match residuals {
                    ResidualData::Empty => true,
                    ResidualData::Raw {
                        byte_offsets,
                        payload,
                    } => {
                        let raw_len =
                            byte_offsets.as_deref().unwrap_or(row_out_offsets)[row_count] as usize;
                        payload[..raw_len].is_ascii()
                    }
                    ResidualData::Symbol { symbol_table, .. } => symbol_table.is_ascii(),
                    ResidualData::Radix(radix) => match radix {
                        RadixResidual::SkeletonNibble16(SkeletonResidual {
                            alphabet,
                            skeleton,
                            exceptions,
                            ..
                        }) => {
                            alphabet.is_ascii()
                                && skeleton.is_ascii()
                                && exceptions.as_deref().is_none_or(RadixExceptions::is_ascii)
                        }
                        RadixResidual::Nibble16(PackedResidual {
                            alphabet,
                            exceptions,
                            ..
                        }) => {
                            alphabet.is_ascii()
                                && exceptions.as_deref().is_none_or(RadixExceptions::is_ascii)
                        }
                        RadixResidual::Radix64(PackedResidual {
                            alphabet,
                            exceptions,
                            ..
                        }) => {
                            alphabet.is_ascii()
                                && exceptions.as_deref().is_none_or(RadixExceptions::is_ascii)
                        }
                    },
                }
            }
        }
    }
}

impl Clone for BlockData {
    fn clone(&self) -> Self {
        match self {
            Self::WholeDictionary {
                anchors,
                ids,
                group_out_offsets,
            } => Self::WholeDictionary {
                anchors: anchors.clone(),
                ids: ids.clone(),
                group_out_offsets: group_out_offsets
                    .get()
                    .map_or_else(OnceLock::new, |cached| OnceLock::from(cached.clone())),
            },
            Self::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => Self::Framed {
                prefix: prefix.clone(),
                row_out_offsets: row_out_offsets.clone(),
                residuals: residuals.clone(),
            },
        }
    }
}

/// Compute prefix-sum decoded byte offsets per 64-row mini-block group (`group_count + 1` entries)
/// for a `WholeDictionary` block.
fn compute_whole_dictionary_group_out_offsets(
    anchors: &AnchorTable<Sorted>,
    ids: &MiniBlockIds,
    row_count: usize,
) -> Vec<u32> {
    let anchor_offsets = &anchors.byte_offsets;
    let anchor_len = |anchor_id: u32| {
        anchor_offsets[anchor_id as usize + 1] - anchor_offsets[anchor_id as usize]
    };
    match ids.bit_width() {
        0 => compute_whole_dictionary_constant_offsets(
            ids.group_count(),
            row_count,
            if ids.group_count() == 0 {
                0
            } else {
                anchor_len(0)
            },
        ),
        1 => {
            let (len0, len1) = (anchor_len(0), anchor_len(1));
            compute_whole_dictionary_group_out_offsets_loop(
                anchor_offsets,
                ids,
                row_count,
                |group_index, count, _| {
                    let ones =
                        (ids.packed_u1_word(group_index) & word_tail_mask(count)).count_ones();
                    ones * len1 + (narrow::<u32, _>(count) - ones) * len0
                },
            )
        }
        bw @ 2..=8 => {
            let mut len_lut = [0u32; 256];
            for (slot, pair) in len_lut[..anchors.count()]
                .iter_mut()
                .zip(anchor_offsets.windows(2))
            {
                *slot = pair[1] - pair[0];
            }
            let mut u8_buf = [0u8; MINI_BLOCK_ROWS];
            dispatch_u8_width!(bw, WIDTH => {
                compute_whole_dictionary_group_out_offsets_loop(
                    anchor_offsets,
                    ids,
                    row_count,
                    |group_index, count, _| {
                        sum_packed_group_len_u8::<WIDTH>(
                            ids, &len_lut, group_index, count, &mut u8_buf,
                        )
                    },
                )
            })
        }
        _ => compute_whole_dictionary_group_out_offsets_loop(
            anchor_offsets,
            ids,
            row_count,
            |group_index, count, group_buf| {
                ids.unpack_group(group_index, count, group_buf);
                group_buf[..count]
                    .iter()
                    .map(|&id| anchor_offsets[id as usize + 1] - anchor_offsets[id as usize])
                    .sum()
            },
        ),
    }
}

fn compute_whole_dictionary_constant_offsets(
    group_count: usize,
    row_count: usize,
    len0: u32,
) -> Vec<u32> {
    let mut offsets = Vec::with_capacity(group_count + 1);
    offsets.push(0u32);
    let mut running = 0u32;
    for group_index in 0..group_count {
        running += len0 * narrow::<u32, _>(group_row_count(row_count, group_index));
        offsets.push(running);
    }
    offsets
}

#[inline(always)]
fn sum_packed_group_len_u8<const WIDTH: usize>(
    ids: &MiniBlockIds,
    len_lut: &[u32; 256],
    group_index: usize,
    count: usize,
    u8_buf: &mut [u8; MINI_BLOCK_ROWS],
) -> u32 {
    let packed: &[u8] = if WIDTH == 8 {
        ids.packed_u8_group(group_index, count)
    } else {
        ids.unpack_group_u8_const::<WIDTH>(group_index, count, u8_buf);
        &u8_buf[..count]
    };
    let mut sum = 0u32;
    for &anchor_id in packed {
        sum += len_lut[usize::from(anchor_id)];
    }
    sum
}

#[inline(always)]
fn compute_whole_dictionary_group_out_offsets_loop(
    anchor_offsets: &[u32],
    ids: &MiniBlockIds,
    row_count: usize,
    mut sum_packed: impl FnMut(usize, usize, &mut [u32; MINI_BLOCK_ROWS]) -> u32,
) -> Vec<u32> {
    let group_count = ids.group_count();
    let mut offsets = Vec::with_capacity(group_count + 1);
    offsets.push(0u32);
    let anchor_len = |anchor_id: u32| {
        anchor_offsets[anchor_id as usize + 1] - anchor_offsets[anchor_id as usize]
    };
    let mut running = 0u32;
    let mut group_buf = [0u32; MINI_BLOCK_ROWS];
    for group_index in 0..group_count {
        let count = group_row_count(row_count, group_index);
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                running += anchor_len(constant_id) * narrow::<u32, _>(count);
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let exception_count = exception_mask.count_ones() as usize;
                running += anchor_len(base_id) * narrow::<u32, _>(count - exception_count);
                ids.unpack_sparse_exceptions(group_index, exception_count, &mut group_buf);
                for &anchor_id in &group_buf[..exception_count] {
                    running += anchor_len(anchor_id);
                }
            }
            GroupKind::Packed => {
                running += sum_packed(group_index, count, &mut group_buf);
            }
        }
        offsets.push(running);
    }
    assert_eq!(
        offsets.len(),
        group_count + 1,
        "a leading 0 plus one end offset per mini-block group"
    );
    offsets
}
