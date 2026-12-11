//! Core FRSE columnar string page ([`FrseCodec`], [`FrseBuf`], [`FrsePage`]) orchestrating
//! 1-hop anchor framing, uniform residual coding, 80-byte directory-indexed wire serialization,
//! SIMD decoding, and compressed-domain queries.
//!
//! Submodules:
//! - [`layout`]: 80-byte `FRSE` (`version = 1`) wire header, section directory, [`DecodeOptions`],
//!   and `Copy` layout state machine.
//! - [`anchor_view`]: Zero-copy borrowed anchor table views (`Flat`, `FrontCoded16`,
//!   `SymbolFlat`, `FrontCodedSymbol16`).
//! - [`encode`]: Two-stage block encoder (`select`, Stage 1 `anchor`, Stage 2 `residual`).
//! - [`page`]: Zero-copy [`FrsePage`], generic buffer owner [`FrseBuf`], [`PageDecoder`],
//!   [`PageFilter`], [`PagePruner`], [`PageRows`], and [`WholeDictView`].
//! - [`radix_residual`]: Bounded-alphabet SIMD radix residual structs (`SkeletonNibble16`,
//!   `Nibble16`, `Radix64`).
//! - [`query`]: Shared SQL `LIKE` / `ILIKE` pattern parser and matcher.

mod anchor_view;
mod encode;
mod layout;
mod page;
mod query;
mod radix_residual;
pub(crate) mod wire_cost;

use std::sync::Arc;

pub use layout::DecodeOptions;
pub use page::{
    FrseBuf, FrseEncoder, FrsePage, PageDecoder, PageFilter, PagePruner, PageRows, SizeEstimate,
    WholeDictView,
};

use radix_residual::{PackedResidual, RadixResidual, SkeletonResidual};

use crate::codecs::symbol::SymbolTable;
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::input::{ColumnOffset, OffsetSlice, erase_offsets};

pub(super) const WIRE_MAGIC: [u8; 4] = *b"FRSE";
pub(super) const WIRE_VERSION: u8 = 1;

/// Rows per `Stride8Prefix` anchor group: row `r` uses anchor `r >> 3`.
const STRIDE8_ROWS: usize = 8;

/// Most mined prefixes a `PrefixDictionary` anchor table holds. Rows store their anchor id in one
/// byte and anchor `0` is the empty prefix, so at most `u8::MAX` mined prefixes fit.
const PREFIX_DICTIONARY_PREFIXES_MAX: usize = 255;
const _: () = assert!(PREFIX_DICTIONARY_PREFIXES_MAX <= u8::MAX as usize);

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

/// Typed uniform block-level residual payload produced by Stage 2 encoding before wire emission.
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
        /// `None` when `Direct` (reuses row lengths directly).
        byte_offsets: Option<Vec<u32>>,
        /// Raw literal bytes (padded `+32B`).
        payload: Vec<u8>,
    },
}
