//! 80-byte `FRSE` (`version = 1`) zero-copy wire header, section directory, and `Copy`
//! [`ValidatedLayout`] state machine.
//!
//! # Wire Layout
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────┐
//! │ 0..16   Fixed Header (16 bytes, little-endian)                              │
//! │  0..4   magic: [u8; 4]        = "FRSE"                                      │
//! │  4..5   version: u8           = 1                                           │
//! │  5..6   reserved: u8          = 0                                           │
//! │  6..8   flags: u16 LE         (bit layout below)                            │
//! │  8..12  num_rows: u32 LE      total row count (including NULLs)             │
//! │ 12..16  total_raw_bytes: u32  uncompressed valid byte total (O(1) lookup)   │
//! ├─────────────────────────────────────────────────────────────────────────────┤
//! │ flags: u16 bit layout                                                       │
//! │   bits  0..=1  anchor_mode   (0=WholeDict, 1=Stride8, 2=PrefixDict, 3=Dir)  │
//! │   bits  2..=4  residual_mode (0=Empty, 1=Raw, 2=Symbol, 3=Skel, 4=Nib, 5=64)│
//! │   bit   5      FLAG_HAS_NULLS      (1 = at least one NULL row)              │
//! │   bit   6      FLAG_ALL_NULL       (1 = every row NULL; [0] VALIDITY empty) │
//! │   bit   7      FLAG_HAS_EXCEPTIONS (1 = [6] EXCEPTIONS present, radix only) │
//! │   bit   8      FLAG_ALL_ASCII      (1 = all valid bytes <= 0x7F)            │
//! │   bit   9      FLAG_HAS_CHECKSUM       (1 = trailing 4B LE CRC32C present)  │
//! │   bit  10      FLAG_ANCHOR_FRONT_CODED (1 = FrontCoded16 anchor restart)    │
//! │   bit  11      FLAG_ANCHOR_SYMBOL      (1 = Symbol-encoded anchors)         │
//! │   bits 12..=15 reserved                (must be 0)                          │
//! ├─────────────────────────────────────────────────────────────────────────────┤
//! │ 16..80  Section Directory (8 fixed slots × 8 bytes = 64 bytes)              │
//! │         Each slot is (offset: u32 LE, len: u32 LE); (0, 0) = absent.        │
//! │  16..24 [0] VALIDITY      Raw Arrow LSB-first bitmap (O(1) zero-copy)       │
//! │  24..32 [1] SYMBOL_TABLE  Compact SymbolTable (U8 or U12)                   │
//! │  32..40 [2] RADIX_META    Alphabet16/64 + optional SkeletonTemplate         │
//! │  40..48 [3] ANCHOR_TABLE  AnchorView (Flat/FrontCoded16/Symbol/FC+Symbol)   │
//! │  48..56 [4] ROW_LENS      IndexedPackedU32 (decoded byte lengths)           │
//! │  56..64 [5] AUX_IDS       MiniBlockIds v2 / prefix_lens / row_anchors       │
//! │  64..72 [6] EXCEPTIONS    RadixExceptions PFOR sidecar                      │
//! │  72..80 [7] RESIDUALS     Per-group offsets + unpadded residual payload     │
//! ├─────────────────────────────────────────────────────────────────────────────┤
//! │ 80..body_len      Disjoint, non-overlapping section payloads                │
//! │ body_len..+4      Optional trailing 4-byte LE Castagnoli CRC32C over        │
//! │                   bytes[0..body_len] when FLAG_HAS_CHECKSUM is set          │
//! └─────────────────────────────────────────────────────────────────────────────┘
//! ```

use std::ops::Range;

use super::{AnchorMode, ResidualMode, WIRE_MAGIC, WIRE_VERSION};
use crate::config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX};
use crate::errors::FrseError;
use crate::util::crc32c::crc32c;
use crate::util::{narrow, u64_to_usize};

/// Options controlling validated deserialization ([`FrsePage::open`](crate::FrsePage::open)
/// and [`FrseBuf::open`](crate::FrseBuf::open)).
///
/// Configures caller-enforced row and decoded-byte ceilings (defaulting to [`BLOCK_ROWS_MAX`] and
/// [`BLOCK_UNCOMPRESSED_BYTES_MAX`]), plus whether a trailing CRC32C checksum is required. Supply
/// tighter limits when reading untrusted wire buffers so high-ratio decompression bombs are
/// rejected during parsing with [`FrseError::LimitExceeded`] before large output buffers are
/// allocated.
///
/// ```
/// use frse::{DecodeOptions, FrseCodec, FrsePage};
///
/// let rows: Vec<&[u8]> = vec![b"alpha", b"beta"];
/// let buf = FrseCodec::default().encode(&rows)?;
///
/// let options = DecodeOptions::new()
///     .with_rows_max(1 << 20)
///     .with_decoded_bytes_max(64 << 20);
/// let page = FrsePage::open(buf.as_bytes(), &options)?;
/// assert_eq!(page.row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct DecodeOptions {
    pub(crate) rows_max: u32,
    pub(crate) decoded_bytes_max: u32,
    pub(crate) require_checksum: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeOptions {
    /// Construct default read options (wire-format ceilings [`BLOCK_ROWS_MAX`] and
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`], checksum verified when present).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows_max: BLOCK_ROWS_MAX,
            decoded_bytes_max: BLOCK_UNCOMPRESSED_BYTES_MAX,
            require_checksum: false,
        }
    }

    /// Set the maximum row count permitted while validating a block.
    #[inline]
    #[must_use]
    pub const fn with_rows_max(mut self, rows_max: u32) -> Self {
        self.rows_max = rows_max;
        self
    }

    /// Set the maximum total uncompressed byte size permitted while validating a block.
    #[inline]
    #[must_use]
    pub const fn with_decoded_bytes_max(mut self, decoded_bytes_max: u32) -> Self {
        self.decoded_bytes_max = decoded_bytes_max;
        self
    }

    /// Require a trailing CRC32C checksum (default `false`; checksums are always verified when
    /// present in the block header).
    #[inline]
    #[must_use]
    pub const fn with_require_checksum(mut self, require_checksum: bool) -> Self {
        self.require_checksum = require_checksum;
        self
    }

    /// Maximum permitted row count.
    #[inline]
    #[must_use]
    pub const fn rows_max(&self) -> u32 {
        self.rows_max
    }

    /// Maximum permitted total uncompressed payload bytes.
    #[inline]
    #[must_use]
    pub const fn decoded_bytes_max(&self) -> u32 {
        self.decoded_bytes_max
    }

    /// Whether a trailing CRC32C checksum is required.
    #[inline]
    #[must_use]
    pub const fn require_checksum(&self) -> bool {
        self.require_checksum
    }
}

/// Maximum serialized byte length of a single zero-copy `FRSE` wire block (`u32::MAX`, 4 GiB),
/// ensuring all directory offsets and lengths fit in `u32`.
pub(crate) const BLOCK_WIRE_BYTES_MAX: u32 = u32::MAX;

/// Fixed byte length of the `FRSE` header (`0..16`).
pub(crate) const WIRE_HEADER_LEN: usize = 16;

/// Number of fixed section directory slots.
pub(crate) const SECTION_SLOTS: usize = 8;

/// Fixed byte length of the section directory (`16..80`).
pub(crate) const SECTION_DIR_LEN: usize = SECTION_SLOTS * 8;

/// Combined byte length of the fixed header and section directory (`80` bytes).
pub(crate) const HEADER_AND_DIR_BYTES: usize = WIRE_HEADER_LEN + SECTION_DIR_LEN;

/// Byte length of the optional trailing CRC32C checksum.
pub(crate) const CHECKSUM_BYTES: usize = size_of::<u32>();

const _: () = assert!(HEADER_AND_DIR_BYTES == 80);

/// Section directory slot indices.
pub(crate) const SLOT_VALIDITY: usize = 0;
pub(crate) const SLOT_SYMBOL_TABLE: usize = 1;
pub(crate) const SLOT_RADIX_META: usize = 2;
pub(crate) const SLOT_ANCHOR_TABLE: usize = 3;
pub(crate) const SLOT_ROW_LENS: usize = 4;
pub(crate) const SLOT_AUX_IDS: usize = 5;
pub(crate) const SLOT_EXCEPTIONS: usize = 6;
pub(crate) const SLOT_RESIDUALS: usize = 7;

/// Header `flags: u16` bit layout.
pub(crate) const FLAG_ANCHOR_MASK: u16 = 0x0003;
pub(crate) const FLAG_RESIDUAL_SHIFT: u32 = 2;
pub(crate) const FLAG_RESIDUAL_MASK: u16 = 0x0007 << FLAG_RESIDUAL_SHIFT;
pub(crate) const FLAG_HAS_NULLS: u16 = 1 << 5;
pub(crate) const FLAG_ALL_NULL: u16 = 1 << 6;
pub(crate) const FLAG_HAS_EXCEPTIONS: u16 = 1 << 7;
pub(crate) const FLAG_ALL_ASCII: u16 = 1 << 8;
pub(crate) const FLAG_HAS_CHECKSUM: u16 = 1 << 9;
pub(crate) const FLAG_ANCHOR_FRONT_CODED: u16 = 1 << 10;
pub(crate) const FLAG_ANCHOR_SYMBOL: u16 = 1 << 11;
pub(crate) const FLAG_RESERVED_MASK: u16 = !0x0FFF;

/// Physical wire representation of `[3] ANCHOR_TABLE`, selected by bits 10..=11 of
/// [`BlockHeader::flags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnchorEncoding {
    /// Uncompressed flat offsets + concatenated bytes (`00`).
    Flat,
    /// 16-entry restart-group front-coded anchors (`01`).
    FrontCoded16,
    /// Per-entry Symbol-encoded anchors with `IndexedPackedU32` token counts (`10`).
    SymbolFlat,
    /// 16-entry front-coded restart groups compressed with Symbol encoding (`11`).
    FrontCodedSymbol16,
}

/// Byte span of one section inside the wire buffer (`(0, 0)` = absent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SectionSpan {
    pub(crate) offset: u32,
    pub(crate) len: u32,
}

impl SectionSpan {
    pub(crate) const EMPTY: Self = Self { offset: 0, len: 0 };

    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn range(self) -> Range<usize> {
        let start = self.offset as usize;
        start..start + (self.len as usize)
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn slice(self, bytes: &[u8]) -> &[u8] {
        &bytes[self.range()]
    }
}

/// Parsed 16-byte `FRSE` block header (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockHeader {
    pub(crate) anchor_mode: AnchorMode,
    pub(crate) residual_mode: ResidualMode,
    pub(crate) flags: u16,
    pub(crate) num_rows: u32,
    pub(crate) total_raw_bytes: u32,
}

impl BlockHeader {
    /// Construct a `BlockHeader` from its modes, boolean flag bits (`FLAG_HAS_NULLS`,
    /// `FLAG_ALL_NULL`, `FLAG_HAS_EXCEPTIONS`, `FLAG_ALL_ASCII`, `FLAG_HAS_CHECKSUM`), row count,
    /// and total uncompressed byte count.
    #[inline]
    #[must_use]
    pub(crate) const fn new(
        anchor_mode: AnchorMode,
        residual_mode: ResidualMode,
        extra_flags: u16,
        num_rows: u32,
        total_raw_bytes: u32,
    ) -> Self {
        let mode_bits = (anchor_mode as u16) | ((residual_mode as u16) << FLAG_RESIDUAL_SHIFT);
        let flags = mode_bits | (extra_flags & !(FLAG_ANCHOR_MASK | FLAG_RESIDUAL_MASK));
        Self {
            anchor_mode,
            residual_mode,
            flags,
            num_rows,
            total_raw_bytes,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_nulls(self) -> bool {
        (self.flags & FLAG_HAS_NULLS) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn all_null(self) -> bool {
        (self.flags & FLAG_ALL_NULL) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_exceptions(self) -> bool {
        (self.flags & FLAG_HAS_EXCEPTIONS) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn all_ascii(self) -> bool {
        (self.flags & FLAG_ALL_ASCII) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_checksum(self) -> bool {
        (self.flags & FLAG_HAS_CHECKSUM) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn anchor_front_coded(self) -> bool {
        (self.flags & FLAG_ANCHOR_FRONT_CODED) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn anchor_symbol(self) -> bool {
        (self.flags & FLAG_ANCHOR_SYMBOL) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn anchor_encoding(self) -> AnchorEncoding {
        match (self.anchor_front_coded(), self.anchor_symbol()) {
            (false, false) => AnchorEncoding::Flat,
            (true, false) => AnchorEncoding::FrontCoded16,
            (false, true) => AnchorEncoding::SymbolFlat,
            (true, true) => AnchorEncoding::FrontCodedSymbol16,
        }
    }

    /// Encode this header and its 8-slot section directory into an 80-byte buffer.
    pub(crate) fn write_header_and_dir(
        self,
        dir: &[SectionSpan; SECTION_SLOTS],
        out: &mut [u8; HEADER_AND_DIR_BYTES],
    ) {
        out[0..4].copy_from_slice(&WIRE_MAGIC);
        out[4] = WIRE_VERSION;
        out[5] = 0;
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.num_rows.to_le_bytes());
        out[12..16].copy_from_slice(&self.total_raw_bytes.to_le_bytes());
        for (slot, span) in dir.iter().enumerate() {
            let pos = WIRE_HEADER_LEN + slot * 8;
            out[pos..pos + 4].copy_from_slice(&span.offset.to_le_bytes());
            out[pos + 4..pos + 8].copy_from_slice(&span.len.to_le_bytes());
        }
    }
}

/// Stage 1 prefix framing section layout for `Framed` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefixLayout {
    Stride8Prefix {
        anchors: SectionSpan,
        prefix_lens: SectionSpan,
        symbol_table: Option<SectionSpan>,
    },
    PrefixDictionary {
        anchors: SectionSpan,
        row_anchors: SectionSpan,
    },
}

/// Stage 2 residual section layout for `Framed` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResidualLayout {
    Empty,
    Raw {
        payload: SectionSpan,
    },
    Symbol {
        symbol_table: SectionSpan,
        payload: SectionSpan,
    },
    Radix {
        mode: ResidualMode,
        meta: SectionSpan,
        exceptions: Option<SectionSpan>,
        payload: SectionSpan,
    },
}

/// `O(1)`-validated, `Copy`, offset-only physical layout of an `FRSE` (`version = 1`) block.
///
/// Enforces all header, flag, slot presence/absence, bounds, and non-overlap invariants at open
/// time so downstream views never inspect raw `[SectionSpan; 8]` slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValidatedLayout {
    WholeDictionary {
        header: BlockHeader,
        validity: Option<SectionSpan>,
        symbol_table: Option<SectionSpan>,
        anchors: SectionSpan,
        ids: SectionSpan,
    },
    Framed {
        header: BlockHeader,
        validity: Option<SectionSpan>,
        prefix: Option<PrefixLayout>,
        row_lens: SectionSpan,
        residuals: ResidualLayout,
    },
}

impl ValidatedLayout {
    /// Parse and validate the 80-byte `FRSE` header + section directory in strict `O(1)` time.
    ///
    /// Does not compute CRC32C or inspect inner section payloads (see [`Self::verify_checksum`]
    /// for CRC32C verification).
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, FrseError> {
        if bytes.len() > BLOCK_WIRE_BYTES_MAX as usize {
            return Err(FrseError::LimitExceeded {
                detail: "wire block exceeds 4 GiB limit",
            });
        }
        if bytes.len() < HEADER_AND_DIR_BYTES {
            return Err(FrseError::Truncated {
                expected: HEADER_AND_DIR_BYTES as u64,
                actual: bytes.len() as u64,
            });
        }
        let header = parse_header(bytes)?;
        let body_len = if header.has_checksum() {
            let min_len = HEADER_AND_DIR_BYTES + CHECKSUM_BYTES;
            if bytes.len() < min_len {
                return Err(FrseError::Truncated {
                    expected: min_len as u64,
                    actual: bytes.len() as u64,
                });
            }
            bytes.len() - CHECKSUM_BYTES
        } else {
            bytes.len()
        };
        let dir = parse_and_validate_dir(bytes, narrow(body_len))?;
        build_validated_layout(header, &dir)
    }

    /// Verify the trailing CRC32C checksum over `bytes` (caller must have checked
    /// `header.has_checksum()` and `bytes.len() >= HEADER_AND_DIR_BYTES + CHECKSUM_BYTES`).
    pub(crate) fn verify_checksum(bytes: &[u8]) -> Result<(), FrseError> {
        let body_len = bytes.len() - CHECKSUM_BYTES;
        let expected = u32::from_le_bytes([
            bytes[body_len],
            bytes[body_len + 1],
            bytes[body_len + 2],
            bytes[body_len + 3],
        ]);
        let actual = crc32c(&bytes[..body_len]);
        if actual != expected {
            return Err(FrseError::ChecksumMismatch { expected, actual });
        }
        Ok(())
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn header(self) -> BlockHeader {
        match self {
            Self::WholeDictionary { header, .. } | Self::Framed { header, .. } => header,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn validity(self) -> Option<SectionSpan> {
        match self {
            Self::WholeDictionary { validity, .. } | Self::Framed { validity, .. } => validity,
        }
    }

    /// Fixed per-block wire overhead in bytes (header/directory, optional checksum, symbol table,
    /// and radix alphabet/skeleton metadata) that does not grow with the number of rows.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn fixed_overhead_bytes(self) -> usize {
        let checksum = if self.header().has_checksum() {
            CHECKSUM_BYTES
        } else {
            0
        };
        let tables = match self {
            Self::WholeDictionary { symbol_table, .. } => match symbol_table {
                Some(span) => span.len as usize,
                None => 0,
            },
            Self::Framed {
                prefix, residuals, ..
            } => {
                let prefix_sym = match prefix {
                    Some(PrefixLayout::Stride8Prefix {
                        symbol_table: Some(span),
                        ..
                    }) => span.len as usize,
                    _ => 0,
                };
                let (res_sym, radix_meta) = match residuals {
                    ResidualLayout::Symbol { symbol_table, .. } => (symbol_table.len as usize, 0),
                    ResidualLayout::Radix { meta, .. } => (0, meta.len as usize),
                    ResidualLayout::Empty | ResidualLayout::Raw { .. } => (0, 0),
                };
                // Stride8Prefix and ResidualLayout::Symbol share the single `[1] SYMBOL_TABLE` slot
                // when both use Symbol encoding, so take the max rather than double-counting.
                let sym = if prefix_sym > res_sym {
                    prefix_sym
                } else {
                    res_sym
                };
                sym + radix_meta
            }
        };
        HEADER_AND_DIR_BYTES + checksum + tables
    }

    /// Total byte length across all present section spans in this layout.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn total_section_bytes(self) -> u64 {
        let val = match self.validity() {
            Some(span) => span.len as u64,
            None => 0,
        };
        match self {
            Self::WholeDictionary {
                symbol_table,
                anchors,
                ids,
                ..
            } => {
                let sym = match symbol_table {
                    Some(span) => span.len as u64,
                    None => 0,
                };
                val + sym + (anchors.len as u64) + (ids.len as u64)
            }
            Self::Framed {
                prefix,
                row_lens,
                residuals,
                ..
            } => {
                let pfx_sym = match prefix {
                    Some(PrefixLayout::Stride8Prefix {
                        symbol_table: Some(span),
                        ..
                    }) if !matches!(residuals, ResidualLayout::Symbol { .. }) => span.len as u64,
                    _ => 0,
                };
                let pfx = match prefix {
                    None => 0,
                    Some(
                        PrefixLayout::Stride8Prefix {
                            anchors,
                            prefix_lens: aux,
                            ..
                        }
                        | PrefixLayout::PrefixDictionary {
                            anchors,
                            row_anchors: aux,
                        },
                    ) => (anchors.len as u64) + (aux.len as u64),
                };
                let res = match residuals {
                    ResidualLayout::Empty => 0,
                    ResidualLayout::Raw { payload } => payload.len as u64,
                    ResidualLayout::Symbol {
                        symbol_table,
                        payload,
                    } => (symbol_table.len as u64) + (payload.len as u64),
                    ResidualLayout::Radix {
                        meta,
                        exceptions,
                        payload,
                        ..
                    } => {
                        let exc = match exceptions {
                            Some(span) => span.len as u64,
                            None => 0,
                        };
                        (meta.len as u64) + exc + (payload.len as u64)
                    }
                };
                val + pfx_sym + pfx + (row_lens.len as u64) + res
            }
        }
    }
}

#[inline]
const fn is_radix_mode(mode: ResidualMode) -> bool {
    matches!(
        mode,
        ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64
    )
}

fn parse_header(bytes: &[u8]) -> Result<BlockHeader, FrseError> {
    if bytes[0..4] != WIRE_MAGIC || bytes[4] != WIRE_VERSION || bytes[5] != 0 {
        return Err(FrseError::InvalidHeader);
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if (flags & FLAG_RESERVED_MASK) != 0 {
        return Err(FrseError::InvalidHeader);
    }
    let anchor_mode = AnchorMode::from_tag(narrow(flags & FLAG_ANCHOR_MASK))?;
    let residual_mode =
        ResidualMode::from_tag(narrow((flags & FLAG_RESIDUAL_MASK) >> FLAG_RESIDUAL_SHIFT))?;
    let num_rows = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let total_raw_bytes = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let header = BlockHeader {
        anchor_mode,
        residual_mode,
        flags,
        num_rows,
        total_raw_bytes,
    };

    if header.all_null() && !header.has_nulls() {
        return Err(FrseError::InvalidHeader);
    }
    if num_rows == 0 && (header.has_nulls() || header.all_null() || total_raw_bytes != 0) {
        return Err(FrseError::InvalidHeader);
    }
    if header.all_null() && (total_raw_bytes != 0 || !header.all_ascii()) {
        return Err(FrseError::InvalidHeader);
    }
    if header.has_exceptions() && !is_radix_mode(residual_mode) {
        return Err(FrseError::InvalidHeader);
    }
    if anchor_mode == AnchorMode::WholeDictionary && residual_mode != ResidualMode::Empty {
        return Err(FrseError::InvalidHeader);
    }
    if header.anchor_front_coded() && anchor_mode != AnchorMode::WholeDictionary {
        return Err(FrseError::InvalidHeader);
    }
    if header.anchor_symbol()
        && !matches!(
            anchor_mode,
            AnchorMode::WholeDictionary | AnchorMode::Stride8Prefix
        )
    {
        return Err(FrseError::InvalidHeader);
    }
    Ok(header)
}

fn parse_and_validate_dir(
    bytes: &[u8],
    body_len: u32,
) -> Result<[SectionSpan; SECTION_SLOTS], FrseError> {
    let mut dir = [SectionSpan::EMPTY; SECTION_SLOTS];
    let header_end = narrow::<u32, _>(HEADER_AND_DIR_BYTES);
    for (slot, dst) in dir.iter_mut().enumerate() {
        let pos = WIRE_HEADER_LEN + slot * 8;
        let offset =
            u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        if len == 0 {
            if offset != 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "absent section slot must have zero offset",
                });
            }
        } else {
            if offset < header_end {
                return Err(FrseError::CorruptBlock {
                    detail: "section offset overlaps header or directory",
                });
            }
            let Some(end) = offset.checked_add(len) else {
                return Err(FrseError::CorruptBlock {
                    detail: "section span offset + len overflow",
                });
            };
            if end > body_len {
                return Err(FrseError::Truncated {
                    expected: u64::from(end),
                    actual: u64::from(body_len),
                });
            }
        }
        *dst = SectionSpan { offset, len };
    }

    // Pairwise disjointness check over at most 8 present slots (at most 28 comparisons, O(1)).
    for i in 0..SECTION_SLOTS {
        let a = dir[i];
        if a.is_empty() {
            continue;
        }
        let a_end = a.offset + a.len;
        for b in &dir[i + 1..] {
            if b.is_empty() {
                continue;
            }
            let b_end = b.offset + b.len;
            if a.offset < b_end && b.offset < a_end {
                return Err(FrseError::CorruptBlock {
                    detail: "overlapping section spans in directory",
                });
            }
        }
    }
    Ok(dir)
}

#[inline]
fn require_absent(span: SectionSpan, detail: &'static str) -> Result<(), FrseError> {
    if !span.is_empty() {
        return Err(FrseError::CorruptBlock { detail });
    }
    Ok(())
}

#[inline]
fn require_present(span: SectionSpan, detail: &'static str) -> Result<SectionSpan, FrseError> {
    if span.is_empty() {
        return Err(FrseError::CorruptBlock { detail });
    }
    Ok(span)
}

fn validate_validity_slot(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<Option<SectionSpan>, FrseError> {
    if header.has_nulls() && !header.all_null() {
        let span = require_present(dir[SLOT_VALIDITY], "missing validity bitmap section")?;
        let expected_len = (header.num_rows as usize).div_ceil(8);
        if span.len as usize != expected_len {
            return Err(FrseError::CorruptBlock {
                detail: "validity section length does not match row count",
            });
        }
        Ok(Some(span))
    } else {
        require_absent(
            dir[SLOT_VALIDITY],
            "unexpected validity section without partial nulls",
        )?;
        Ok(None)
    }
}

fn validate_whole_dictionary_layout(
    header: BlockHeader,
    validity: Option<SectionSpan>,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ValidatedLayout, FrseError> {
    if header.num_rows == 0 || header.all_null() {
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary cannot be empty or all-null",
        });
    }
    let symbol_table = if header.anchor_symbol() {
        Some(require_present(
            dir[SLOT_SYMBOL_TABLE],
            "WholeDictionary with FLAG_ANCHOR_SYMBOL missing symbol table section",
        )?)
    } else {
        require_absent(
            dir[SLOT_SYMBOL_TABLE],
            "WholeDictionary cannot contain symbol table section without FLAG_ANCHOR_SYMBOL",
        )?;
        None
    };
    require_absent(
        dir[SLOT_RADIX_META],
        "WholeDictionary cannot contain radix metadata section",
    )?;
    require_absent(
        dir[SLOT_ROW_LENS],
        "WholeDictionary cannot contain row_lens section",
    )?;
    require_absent(
        dir[SLOT_EXCEPTIONS],
        "WholeDictionary cannot contain exceptions section",
    )?;
    require_absent(
        dir[SLOT_RESIDUALS],
        "WholeDictionary cannot contain residuals section",
    )?;
    let anchors = require_present(
        dir[SLOT_ANCHOR_TABLE],
        "WholeDictionary missing anchor table section",
    )?;
    let ids = require_present(dir[SLOT_AUX_IDS], "WholeDictionary missing aux_ids section")?;
    Ok(ValidatedLayout::WholeDictionary {
        header,
        validity,
        symbol_table,
        anchors,
        ids,
    })
}

fn validate_prefix_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<Option<PrefixLayout>, FrseError> {
    match header.anchor_mode {
        AnchorMode::Direct => {
            require_absent(
                dir[SLOT_ANCHOR_TABLE],
                "Direct block cannot contain anchor table section",
            )?;
            require_absent(
                dir[SLOT_AUX_IDS],
                "Direct block cannot contain aux_ids section",
            )?;
            Ok(None)
        }
        AnchorMode::Stride8Prefix => {
            if header.num_rows == 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "empty block cannot use Stride8Prefix mode",
                });
            }
            let anchors = require_present(
                dir[SLOT_ANCHOR_TABLE],
                "Stride8Prefix missing anchor table section",
            )?;
            let prefix_lens = require_present(
                dir[SLOT_AUX_IDS],
                "Stride8Prefix missing prefix_lens section",
            )?;
            let symbol_table = if header.anchor_symbol() {
                Some(require_present(
                    dir[SLOT_SYMBOL_TABLE],
                    "Stride8Prefix with FLAG_ANCHOR_SYMBOL missing symbol table section",
                )?)
            } else {
                None
            };
            Ok(Some(PrefixLayout::Stride8Prefix {
                anchors,
                prefix_lens,
                symbol_table,
            }))
        }
        AnchorMode::PrefixDictionary => {
            if header.num_rows == 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "empty block cannot use PrefixDictionary mode",
                });
            }
            let anchors = require_present(
                dir[SLOT_ANCHOR_TABLE],
                "PrefixDictionary missing anchor table section",
            )?;
            let row_anchors = require_present(
                dir[SLOT_AUX_IDS],
                "PrefixDictionary missing row_anchors section",
            )?;
            Ok(Some(PrefixLayout::PrefixDictionary {
                anchors,
                row_anchors,
            }))
        }
        AnchorMode::WholeDictionary => unreachable!("handled above"),
    }
}

fn build_validated_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ValidatedLayout, FrseError> {
    let validity = validate_validity_slot(header, dir)?;
    if header.anchor_mode == AnchorMode::WholeDictionary {
        return validate_whole_dictionary_layout(header, validity, dir);
    }
    let prefix = validate_prefix_layout(header, dir)?;
    let row_lens = if header.num_rows == 0 {
        require_absent(
            dir[SLOT_ROW_LENS],
            "empty block cannot contain row_lens section",
        )?;
        SectionSpan::EMPTY
    } else {
        require_present(dir[SLOT_ROW_LENS], "framed block missing row_lens section")?
    };
    let residuals = validate_residual_layout(header, dir)?;
    Ok(ValidatedLayout::Framed {
        header,
        validity,
        prefix,
        row_lens,
        residuals,
    })
}

fn validate_symbol_residual_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ResidualLayout, FrseError> {
    require_absent(
        dir[SLOT_RADIX_META],
        "Symbol residual cannot contain radix metadata",
    )?;
    require_absent(
        dir[SLOT_EXCEPTIONS],
        "Symbol residual cannot contain exceptions",
    )?;
    let symbol_table = require_present(
        dir[SLOT_SYMBOL_TABLE],
        "Symbol residual missing symbol table section",
    )?;
    let payload = if header.num_rows == 0 {
        require_absent(
            dir[SLOT_RESIDUALS],
            "empty Symbol block cannot contain payload",
        )?;
        SectionSpan::EMPTY
    } else {
        require_present(
            dir[SLOT_RESIDUALS],
            "Symbol residual missing payload section",
        )?
    };
    Ok(ResidualLayout::Symbol {
        symbol_table,
        payload,
    })
}

fn validate_residual_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ResidualLayout, FrseError> {
    match header.residual_mode {
        ResidualMode::Empty => {
            if !header.anchor_symbol() {
                require_absent(
                    dir[SLOT_SYMBOL_TABLE],
                    "Empty residual cannot contain symbol table without FLAG_ANCHOR_SYMBOL",
                )?;
            }
            for slot in [SLOT_RADIX_META, SLOT_EXCEPTIONS, SLOT_RESIDUALS] {
                require_absent(dir[slot], "Empty residual cannot contain residual sections")?;
            }
            Ok(ResidualLayout::Empty)
        }
        ResidualMode::Raw => {
            if !header.anchor_symbol() {
                require_absent(
                    dir[SLOT_SYMBOL_TABLE],
                    "Raw residual cannot contain symbol table without FLAG_ANCHOR_SYMBOL",
                )?;
            }
            for slot in [SLOT_RADIX_META, SLOT_EXCEPTIONS] {
                require_absent(dir[slot], "Raw residual cannot contain codec metadata")?;
            }
            Ok(ResidualLayout::Raw {
                payload: dir[SLOT_RESIDUALS],
            })
        }
        ResidualMode::Symbol => validate_symbol_residual_layout(header, dir),
        mode
        @ (ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64) => {
            if !header.anchor_symbol() {
                require_absent(
                    dir[SLOT_SYMBOL_TABLE],
                    "Radix residual cannot contain symbol table without FLAG_ANCHOR_SYMBOL",
                )?;
            }
            let meta = require_present(dir[SLOT_RADIX_META], "Radix residual missing metadata")?;
            let exceptions = if header.has_exceptions() {
                Some(require_present(
                    dir[SLOT_EXCEPTIONS],
                    "missing exceptions section",
                )?)
            } else {
                require_absent(dir[SLOT_EXCEPTIONS], "unexpected exceptions section")?;
                None
            };
            Ok(ResidualLayout::Radix {
                mode,
                meta,
                exceptions,
                payload: dir[SLOT_RESIDUALS],
            })
        }
    }
}

/// LIFO rollback snapshot of a [`WireBlockBuilder`]'s output length and section directory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BuilderCheckpoint {
    buf_len: u64,
    dir: [SectionSpan; SECTION_SLOTS],
}

/// Incremental builder for an 80-byte-header `FRSE` (`version = 1`) wire block writing directly
/// into a caller-supplied `Vec<u8>`.
pub(crate) struct WireBlockBuilder<'a> {
    buf: &'a mut Vec<u8>,
    dir: [SectionSpan; SECTION_SLOTS],
}

impl<'a> WireBlockBuilder<'a> {
    /// Clear `out` and reserve the 80-byte header + directory prefix at the start of `out`
    /// without shrinking `out`'s existing capacity.
    #[must_use]
    pub(crate) fn new_in(out: &'a mut Vec<u8>, capacity_hint: usize) -> Self {
        out.clear();
        let target_cap = HEADER_AND_DIR_BYTES.max(capacity_hint);
        if out.capacity() < target_cap {
            out.reserve(target_cap);
        }
        out.resize(HEADER_AND_DIR_BYTES, 0);
        Self {
            buf: out,
            dir: [SectionSpan::EMPTY; SECTION_SLOTS],
        }
    }

    /// Capture a LIFO checkpoint of the builder's current buffer length and section directory.
    #[inline]
    #[must_use]
    pub(crate) fn checkpoint(&self) -> BuilderCheckpoint {
        BuilderCheckpoint {
            buf_len: narrow(self.buf.len()),
            dir: self.dir,
        }
    }

    /// Roll back to `cp`, truncating the output buffer (while retaining capacity) and restoring
    /// the section directory.
    #[inline]
    pub(crate) fn rollback(&mut self, cp: BuilderCheckpoint) {
        let len = u64_to_usize(cp.buf_len);
        assert!(
            len <= self.buf.len(),
            "checkpoint rollback target must not exceed current buffer length"
        );
        self.buf.truncate(len);
        self.dir = cp.dir;
    }

    /// Start writing directly into `slot`, asserting that `slot` is in bounds and empty, and
    /// returning the starting byte offset in [`Self::buf_mut`].
    #[inline]
    #[must_use]
    pub(crate) fn begin_section(&mut self, slot: usize) -> usize {
        assert!(slot < SECTION_SLOTS, "section slot out of range");
        assert!(
            self.dir[slot].is_empty(),
            "section slot {slot} already populated"
        );
        self.buf.len()
    }

    /// Direct mutable access to the underlying wire buffer for zero-copy section emission.
    #[inline]
    pub(crate) fn buf_mut(&mut self) -> &mut Vec<u8> {
        self.buf
    }

    /// Finalize a direct-written section in `slot` starting at `start`, checking `u32` bounds and
    /// recording its [`SectionSpan`] (or leaving `(0, 0)` if zero bytes were written).
    pub(crate) fn finish_section(&mut self, slot: usize, start: usize) -> Result<(), FrseError> {
        assert!(slot < SECTION_SLOTS, "section slot out of range");
        assert!(
            self.dir[slot].is_empty(),
            "section slot {slot} already populated"
        );
        assert!(
            start <= self.buf.len(),
            "section start must not exceed buffer length"
        );
        let written = self.buf.len() - start;
        if written == 0 {
            return Ok(());
        }
        let offset = u32::try_from(start).map_err(|_| FrseError::LimitExceeded {
            detail: "wire block exceeds 4 GiB limit",
        })?;
        let len = u32::try_from(written).map_err(|_| FrseError::LimitExceeded {
            detail: "wire section exceeds 4 GiB limit",
        })?;
        if offset.checked_add(len).is_none() {
            return Err(FrseError::LimitExceeded {
                detail: "wire block exceeds 4 GiB limit",
            });
        }
        self.dir[slot] = SectionSpan { offset, len };
        Ok(())
    }

    /// Append a non-empty section payload to `slot` (or record `(0, 0)` if `payload` is empty).
    pub(crate) fn push_section(&mut self, slot: usize, payload: &[u8]) -> Result<(), FrseError> {
        assert!(slot < SECTION_SLOTS, "section slot out of range");
        assert!(
            self.dir[slot].is_empty(),
            "section slot {slot} already populated"
        );
        if payload.is_empty() {
            return Ok(());
        }
        let offset = u32::try_from(self.buf.len()).map_err(|_| FrseError::LimitExceeded {
            detail: "wire block exceeds 4 GiB limit",
        })?;
        let len = u32::try_from(payload.len()).map_err(|_| FrseError::LimitExceeded {
            detail: "wire section exceeds 4 GiB limit",
        })?;
        if offset.checked_add(len).is_none() {
            return Err(FrseError::LimitExceeded {
                detail: "wire block exceeds 4 GiB limit",
            });
        }
        self.buf.extend_from_slice(payload);
        self.dir[slot] = SectionSpan { offset, len };
        Ok(())
    }

    /// Patch the 80-byte header + directory and append a trailing CRC32C if `header.has_checksum()`
    /// is set.
    pub(crate) fn finish(self, header: BlockHeader) -> Result<(), FrseError> {
        let final_len = self.buf.len()
            + if header.has_checksum() {
                CHECKSUM_BYTES
            } else {
                0
            };
        if final_len > BLOCK_WIRE_BYTES_MAX as usize {
            return Err(FrseError::LimitExceeded {
                detail: "wire block exceeds 4 GiB limit",
            });
        }
        let mut header_bytes = [0u8; HEADER_AND_DIR_BYTES];
        header.write_header_and_dir(&self.dir, &mut header_bytes);
        self.buf[..HEADER_AND_DIR_BYTES].copy_from_slice(&header_bytes);
        if header.has_checksum() {
            let sum = crc32c(self.buf);
            self.buf.extend_from_slice(&sum.to_le_bytes());
        }
        Ok(())
    }
}

#[cfg(test)]
impl WireBlockBuilder<'_> {
    fn build_vec(
        capacity_hint: usize,
        header: BlockHeader,
        populate: impl FnOnce(&mut WireBlockBuilder<'_>) -> Result<(), FrseError>,
    ) -> Result<Vec<u8>, FrseError> {
        let mut out = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut out, capacity_hint);
        populate(&mut builder)?;
        builder.finish(header)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_whole_dictionary_layout_and_checksum() {
        let hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_HAS_NULLS | FLAG_ALL_ASCII | FLAG_HAS_CHECKSUM,
            10,
            42,
        );
        let wire = WireBlockBuilder::build_vec(128, hdr, |builder| {
            builder.push_section(SLOT_VALIDITY, &[0xFF, 0x03])?;
            builder.push_section(SLOT_ANCHOR_TABLE, b"anchors")?;
            builder.push_section(SLOT_AUX_IDS, b"ids!")
        })
        .expect("finish");
        let layout = ValidatedLayout::parse(&wire).expect("parse");
        ValidatedLayout::verify_checksum(&wire).expect("verify_checksum");
        match layout {
            ValidatedLayout::WholeDictionary {
                header,
                validity,
                symbol_table,
                anchors,
                ids,
            } => {
                assert_eq!(header, hdr);
                assert!(symbol_table.is_none());
                assert_eq!(validity.expect("validity").slice(&wire), &[0xFF, 0x03]);
                assert_eq!(anchors.slice(&wire), b"anchors");
                assert_eq!(ids.slice(&wire), b"ids!");
            }
            ValidatedLayout::Framed { .. } => panic!("expected WholeDictionary"),
        }

        let mut bad_crc = wire.clone();
        bad_crc[80] ^= 1;
        assert!(matches!(
            ValidatedLayout::verify_checksum(&bad_crc),
            Err(FrseError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn roundtrip_framed_and_empty_layouts() {
        let hdr = BlockHeader::new(
            AnchorMode::Stride8Prefix,
            ResidualMode::Radix64,
            FLAG_HAS_EXCEPTIONS | FLAG_ALL_ASCII,
            64,
            512,
        );
        let wire = WireBlockBuilder::build_vec(128, hdr, |builder| {
            for (slot, data) in [
                (SLOT_RADIX_META, b"alpha64".as_slice()),
                (SLOT_ANCHOR_TABLE, b"prefixes"),
                (SLOT_ROW_LENS, b"lens"),
                (SLOT_AUX_IDS, b"plens"),
                (SLOT_EXCEPTIONS, b"exc"),
                (SLOT_RESIDUALS, b"res"),
            ] {
                builder.push_section(slot, data)?;
            }
            Ok(())
        })
        .expect("finish");
        let layout = ValidatedLayout::parse(&wire).expect("parse");
        match layout {
            ValidatedLayout::Framed {
                header,
                validity,
                prefix,
                row_lens,
                residuals,
            } => {
                assert_eq!(header, hdr);
                assert!(validity.is_none());
                assert!(matches!(prefix, Some(PrefixLayout::Stride8Prefix { .. })));
                assert_eq!(row_lens.slice(&wire), b"lens");
                assert!(matches!(
                    residuals,
                    ResidualLayout::Radix {
                        mode: ResidualMode::Radix64,
                        exceptions: Some(_),
                        ..
                    }
                ));
            }
            ValidatedLayout::WholeDictionary { .. } => panic!("expected Framed"),
        }
        assert!(matches!(
            crate::FrsePage::open_trusted(&wire)
                .expect("open_trusted")
                .verify_checksum(),
            Err(FrseError::MissingChecksum)
        ));

        let empty_hdr = BlockHeader::new(
            AnchorMode::Direct,
            ResidualMode::Empty,
            FLAG_ALL_ASCII,
            0,
            0,
        );
        let empty_wire =
            WireBlockBuilder::build_vec(80, empty_hdr, |_| Ok(())).expect("finish empty");
        assert_eq!(empty_wire.len(), HEADER_AND_DIR_BYTES);
        let empty_layout = ValidatedLayout::parse(&empty_wire).expect("parse empty");
        assert!(matches!(
            empty_layout,
            ValidatedLayout::Framed {
                prefix: None,
                residuals: ResidualLayout::Empty,
                ..
            }
        ));
    }

    #[test]
    fn rejects_invalid_headers_and_illegal_flag_combinations() {
        assert!(matches!(
            ValidatedLayout::parse(&[0u8; 79]),
            Err(FrseError::Truncated {
                expected: 80,
                actual: 79
            })
        ));

        let mut buf = [0u8; 80];
        buf[0..4].copy_from_slice(b"XXXX");
        assert!(matches!(
            ValidatedLayout::parse(&buf),
            Err(FrseError::InvalidHeader)
        ));

        buf[0..4].copy_from_slice(&WIRE_MAGIC);
        buf[4] = 2;
        assert!(matches!(
            ValidatedLayout::parse(&buf),
            Err(FrseError::InvalidHeader)
        ));

        buf[4] = WIRE_VERSION;
        buf[5] = 1;
        assert!(matches!(
            ValidatedLayout::parse(&buf),
            Err(FrseError::InvalidHeader)
        ));

        buf[5] = 0;
        buf[6..8].copy_from_slice(&(1u16 << 12).to_le_bytes());
        assert!(matches!(
            ValidatedLayout::parse(&buf),
            Err(FrseError::InvalidHeader)
        ));
    }

    #[test]
    fn rejects_illegal_anchor_compression_flag_combinations() {
        for mode in [AnchorMode::Direct, AnchorMode::PrefixDictionary] {
            for flag in [
                FLAG_ANCHOR_FRONT_CODED,
                FLAG_ANCHOR_SYMBOL,
                FLAG_ANCHOR_FRONT_CODED | FLAG_ANCHOR_SYMBOL,
            ] {
                let hdr = BlockHeader::new(mode, ResidualMode::Raw, flag, 10, 10);
                let wire = WireBlockBuilder::build_vec(80, hdr, |_| Ok(())).expect("finish");
                assert!(matches!(
                    ValidatedLayout::parse(&wire),
                    Err(FrseError::InvalidHeader)
                ));
            }
        }
        let bad_s8 = BlockHeader::new(
            AnchorMode::Stride8Prefix,
            ResidualMode::Raw,
            FLAG_ANCHOR_FRONT_CODED,
            10,
            10,
        );
        let s8_wire = WireBlockBuilder::build_vec(80, bad_s8, |_| Ok(())).expect("finish");
        assert!(matches!(
            ValidatedLayout::parse(&s8_wire),
            Err(FrseError::InvalidHeader)
        ));

        let bad_wd = BlockHeader::new(AnchorMode::WholeDictionary, ResidualMode::Raw, 0, 10, 10);
        let wd_wire = WireBlockBuilder::build_vec(80, bad_wd, |_| Ok(())).expect("finish");
        assert!(matches!(
            ValidatedLayout::parse(&wd_wire),
            Err(FrseError::InvalidHeader)
        ));

        let bad_exc = BlockHeader::new(
            AnchorMode::Direct,
            ResidualMode::Symbol,
            FLAG_HAS_EXCEPTIONS,
            10,
            10,
        );
        let exc_wire = WireBlockBuilder::build_vec(80, bad_exc, |_| Ok(())).expect("finish");
        assert!(matches!(
            ValidatedLayout::parse(&exc_wire),
            Err(FrseError::InvalidHeader)
        ));
    }

    #[test]
    fn rejects_overlapping_and_misplaced_directory_sections() {
        let mut dir = [SectionSpan::EMPTY; SECTION_SLOTS];
        dir[SLOT_ANCHOR_TABLE] = SectionSpan { offset: 80, len: 8 };
        dir[SLOT_AUX_IDS] = SectionSpan { offset: 84, len: 8 };
        let hdr = BlockHeader::new(AnchorMode::WholeDictionary, ResidualMode::Empty, 0, 10, 10);
        let mut wire = vec![0u8; 92];
        let mut header_bytes = [0u8; HEADER_AND_DIR_BYTES];

        hdr.write_header_and_dir(&dir, &mut header_bytes);
        wire[..80].copy_from_slice(&header_bytes);
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "overlapping section spans in directory"
            })
        ));

        dir[SLOT_ANCHOR_TABLE] = SectionSpan { offset: 79, len: 4 };
        dir[SLOT_AUX_IDS] = SectionSpan { offset: 84, len: 4 };
        hdr.write_header_and_dir(&dir, &mut header_bytes);
        wire[..80].copy_from_slice(&header_bytes);
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "section offset overlaps header or directory"
            })
        ));

        dir[SLOT_ANCHOR_TABLE] = SectionSpan { offset: 80, len: 4 };
        dir[SLOT_AUX_IDS] = SectionSpan { offset: 84, len: 4 };
        dir[SLOT_RESIDUALS] = SectionSpan { offset: 88, len: 0 };
        hdr.write_header_and_dir(&dir, &mut header_bytes);
        wire[..80].copy_from_slice(&header_bytes);
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "absent section slot must have zero offset"
            })
        ));

        dir[SLOT_RESIDUALS] = SectionSpan { offset: 88, len: 4 };
        hdr.write_header_and_dir(&dir, &mut header_bytes);
        wire[..80].copy_from_slice(&header_bytes);
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "WholeDictionary cannot contain residuals section"
            })
        ));
    }

    #[test]
    fn rejects_empty_or_all_null_whole_dictionary() {
        let mut dir = [SectionSpan::EMPTY; SECTION_SLOTS];
        dir[SLOT_ANCHOR_TABLE] = SectionSpan { offset: 80, len: 8 };
        dir[SLOT_AUX_IDS] = SectionSpan { offset: 88, len: 4 };
        let mut wire = vec![0u8; 92];
        let mut header_bytes = [0u8; HEADER_AND_DIR_BYTES];

        // Empty WholeDictionary (num_rows == 0).
        let empty_hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_ALL_ASCII,
            0,
            0,
        );
        empty_hdr.write_header_and_dir(&dir, &mut header_bytes);
        wire[..80].copy_from_slice(&header_bytes);
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "WholeDictionary cannot be empty or all-null"
            })
        ));

        // All-NULL WholeDictionary (num_rows > 0, FLAG_HAS_NULLS | FLAG_ALL_NULL).
        let all_null_hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_HAS_NULLS | FLAG_ALL_NULL | FLAG_ALL_ASCII,
            10,
            0,
        );
        all_null_hdr.write_header_and_dir(&dir, &mut header_bytes);
        wire[..80].copy_from_slice(&header_bytes);
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "WholeDictionary cannot be empty or all-null"
            })
        ));
    }

    #[test]
    fn anchor_compression_flags_and_shared_symbol_table_accounting() {
        // WholeDictionary + FLAG_ANCHOR_SYMBOL requires SLOT_SYMBOL_TABLE.
        let hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_ANCHOR_FRONT_CODED | FLAG_ANCHOR_SYMBOL | FLAG_ALL_ASCII,
            16,
            128,
        );
        let wire = WireBlockBuilder::build_vec(128, hdr, |builder| {
            builder.push_section(SLOT_SYMBOL_TABLE, b"symtab")?;
            builder.push_section(SLOT_ANCHOR_TABLE, b"anchors")?;
            builder.push_section(SLOT_AUX_IDS, b"ids")
        })
        .expect("finish");
        let layout = ValidatedLayout::parse(&wire).expect("parse");
        assert_eq!(
            layout.header().anchor_encoding(),
            AnchorEncoding::FrontCodedSymbol16
        );
        assert_eq!(layout.total_section_bytes(), 6 + 7 + 3);

        // Missing SLOT_SYMBOL_TABLE when FLAG_ANCHOR_SYMBOL is set must fail.
        let bad_wire = WireBlockBuilder::build_vec(128, hdr, |bad_builder| {
            bad_builder.push_section(SLOT_ANCHOR_TABLE, b"anchors")?;
            bad_builder.push_section(SLOT_AUX_IDS, b"ids")
        })
        .expect("finish");
        assert!(matches!(
            ValidatedLayout::parse(&bad_wire),
            Err(FrseError::CorruptBlock { .. })
        ));

        // Stride8Prefix + FLAG_ANCHOR_SYMBOL + ResidualMode::Symbol shares SLOT_SYMBOL_TABLE
        // without double-counting in total_section_bytes().
        let s8_hdr = BlockHeader::new(
            AnchorMode::Stride8Prefix,
            ResidualMode::Symbol,
            FLAG_ANCHOR_SYMBOL | FLAG_ALL_ASCII,
            32,
            256,
        );
        let s8_wire = WireBlockBuilder::build_vec(128, s8_hdr, |s8_builder| {
            s8_builder.push_section(SLOT_SYMBOL_TABLE, b"sharedsym")?;
            s8_builder.push_section(SLOT_ANCHOR_TABLE, b"s8anc")?;
            s8_builder.push_section(SLOT_ROW_LENS, b"rlens")?;
            s8_builder.push_section(SLOT_AUX_IDS, b"plens")?;
            s8_builder.push_section(SLOT_RESIDUALS, b"res")
        })
        .expect("finish");
        let s8_layout = ValidatedLayout::parse(&s8_wire).expect("parse");
        assert_eq!(s8_layout.total_section_bytes(), 9 + 5 + 5 + 5 + 3);
    }

    #[test]
    fn builder_direct_sections_and_checkpoint_rollback() {
        let mut out = Vec::with_capacity(256);
        let initial_cap = out.capacity();
        let mut builder = WireBlockBuilder::new_in(&mut out, 128);

        let lens_start = builder.begin_section(SLOT_ROW_LENS);
        builder.buf_mut().extend_from_slice(b"rowlens");
        builder
            .finish_section(SLOT_ROW_LENS, lens_start)
            .expect("row_lens");

        // Empty direct section records (0, 0) cleanly.
        let empty_start = builder.begin_section(SLOT_EXCEPTIONS);
        builder
            .finish_section(SLOT_EXCEPTIONS, empty_start)
            .expect("empty exceptions");
        assert!(builder.dir[SLOT_EXCEPTIONS].is_empty());

        // Write speculative Symbol sections, then roll back via checkpoint.
        let cp = builder.checkpoint();
        let sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
        builder.buf_mut().extend_from_slice(b"speculative_symtab");
        builder
            .finish_section(SLOT_SYMBOL_TABLE, sym_start)
            .expect("symtab");
        let res_start = builder.begin_section(SLOT_RESIDUALS);
        builder
            .buf_mut()
            .extend_from_slice(b"speculative_symbol_payload");
        builder
            .finish_section(SLOT_RESIDUALS, res_start)
            .expect("sym residuals");

        builder.rollback(cp);
        assert!(builder.dir[SLOT_SYMBOL_TABLE].is_empty());
        assert!(builder.dir[SLOT_RESIDUALS].is_empty());
        assert_eq!(builder.buf_mut().len(), HEADER_AND_DIR_BYTES + 7);
        assert!(builder.buf_mut().capacity() >= initial_cap);

        // Emit winning Raw payload directly into SLOT_RESIDUALS.
        let raw_start = builder.begin_section(SLOT_RESIDUALS);
        builder.buf_mut().extend_from_slice(b"rawbytes");
        builder
            .finish_section(SLOT_RESIDUALS, raw_start)
            .expect("raw residuals");

        let hdr = BlockHeader::new(AnchorMode::Direct, ResidualMode::Raw, FLAG_ALL_ASCII, 2, 8);
        builder.finish(hdr).expect("finish");

        let layout = ValidatedLayout::parse(&out).expect("parse");
        match layout {
            ValidatedLayout::Framed {
                row_lens,
                residuals: ResidualLayout::Raw { payload },
                ..
            } => {
                assert_eq!(row_lens.slice(&out), b"rowlens");
                assert_eq!(payload.slice(&out), b"rawbytes");
            }
            _ => panic!("expected Direct + Raw framed layout"),
        }
    }
}
