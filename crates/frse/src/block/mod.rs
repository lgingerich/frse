//! Core FRSE columnar string page ([`FrseCodec`], [`FrseBuf`], [`FrsePage`]) orchestrating
//! Stage 1 framing (`WholeDictionary`, `Delta16`, `Direct`), uniform Stage 2 residual coding,
//! compact `16 + 4*k`-byte directory-indexed wire serialization, SIMD decoding, and
//! compressed-domain queries.
//!
//! Submodules:
//! - [`layout`]: Compact `16 + 4*k`-byte `FRSE` (`version = 1`) wire header, section directory,
//!   [`DecodeOptions`], and `Copy` layout state machine.
//! - [`shared_dict`]: Byte-serializable `"FRSD"` v1 [`FrseSharedDict`] for cross-page symbol-table
//!   amortization without container coupling.
//! - [`wire_cost`]: Single-source-of-truth wire-length formulas shared across planner and emitters.
//! - [`encode`]: Two-stage block encoder (`select`, Stage 1 `anchor`, Stage 2 `residual`).
//! - [`page`]: Zero-copy [`FrsePage`], generic buffer owner [`FrseBuf`], [`PageDecoder`],
//!   [`PageFilter`], [`PagePruner`], [`PageRows`], and [`WholeDictView`].
//! - [`like`]: Shared SQL `LIKE` / `ILIKE` pattern parser and matcher.

mod encode;
mod layout;
mod like;
mod page;
mod shared_dict;
pub(in crate::block) mod wire_cost;

pub use layout::DecodeOptions;
pub use page::{
    FrseBuf, FrseEncoder, FrsePage, PageDecoder, PageFilter, PagePruner, PageRows, SizeEstimate,
    WholeDictView,
};
pub use shared_dict::FrseSharedDict;

use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::input::{ColumnOffset, OffsetSlice, erase_offsets};

pub(super) const WIRE_MAGIC: [u8; 4] = *b"FRSE";
pub(super) const WIRE_VERSION: u8 = 1;

/// Rows per in-stream `Delta16` restart group (`16` rows, dividing `PACKED_GROUP_SIZE = 64`
/// evenly into 4 independent quarters).
pub(super) const DELTA16_GROUP_SIZE: usize = 16;
const _: () = assert!(crate::util::wire::PACKED_GROUP_SIZE.is_multiple_of(DELTA16_GROUP_SIZE));

/// Top-level configurable codec entry point (core API).
///
/// `FrseCodec::default()` uses zero-config defaults ([`CodecConfig::default`]).
///
/// - Use [`Self::encode`] for non-nullable `&[&[u8]]` slices.
/// - Use [`Self::encode_with`] with [`EncodeInput`] for Arrow/DuckDB flat offset buffers,
///   16-byte German-string views, or SQL `NULL` validity bitmaps.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let codec = FrseCodec::default();
/// let buf = codec.encode(&[b"alpha".as_slice(), b"beta"])?;
/// assert_eq!(buf.as_page().row_count(), 2);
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
/// let buf = codec.encode_with(EncodeInput::offsets(data, &offsets))?;
/// assert_eq!(buf.as_page().row_count(), 2);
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
}

#[doc(hidden)]
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResidualMode {
    /// Zero-length residuals (`WholeDictionary`, empty block, or all-empty residuals).
    Empty = 0,
    /// Uncompressed literal bytes.
    Raw = 1,
    /// Zero-escape phrase dictionary codes (`SymbolWidth::U8` or `SymbolWidth::U12`).
    Symbol = 2,
    /// Fixed-length delimiter skeleton template + 4-bit nibble-packed variable positions.
    SkeletonNibble16 = 3,
    /// 4-bit nibble-packed 16-character alphabet (`|Σ| <= 16`, 2.0x).
    Nibble16 = 4,
    /// 6-bit packed 64-character alphabet (`|Σ| <= 64`, 1.33x, Base64/Base62/ULID/JWT).
    Radix64 = 5,
    /// Strict-`O(1)`-random-access preset-dictionary intra-row LZ77 (`LZ4` sequences per row).
    RowLz = 6,
}

impl ResidualMode {
    #[inline]
    pub(super) fn from_tag(tag: u8) -> Result<Self, FrseError> {
        match tag {
            0 => Ok(Self::Empty),
            1 => Ok(Self::Raw),
            2 => Ok(Self::Symbol),
            3 => Ok(Self::SkeletonNibble16),
            4 => Ok(Self::Nibble16),
            5 => Ok(Self::Radix64),
            6 => Ok(Self::RowLz),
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
    /// Whole-value dictionary (recursive sorted-unique framed dictionary page + `O(1)` 64-row
    /// RLE/bit-packed `MiniBlockIds`).
    WholeDictionary = 0,
    /// In-stream 16-row front-coded prefix delta frame (`plen = lcp(prev, row)` + suffix coded
    /// directly in Stage 2 residuals).
    Delta16 = 1,
    /// Identity frame (no prefix delta; direct uniform residual coding).
    Direct = 2,
}
