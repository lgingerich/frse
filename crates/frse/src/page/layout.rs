//! Compact `16 + 4*k`-byte `FRSE` (`version = 1`) zero-copy wire header, bitmask section
//! directory, and `Copy` [`ValidatedLayout`] state machine.
//!
//! # Wire Layout
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────────────────────┐
//! │ 0..16   Fixed Header (16 bytes, little-endian)                              │
//! │  0..4   magic: [u8; 4]        = "FRSE"                                      │
//! │  4..5   version: u8           = 1                                           │
//! │  5..6   section_mask: u8      bit i set iff slot i is present (len > 0)     │
//! │  6..8   flags: u16 LE         (bit layout below)                            │
//! │  8..12  num_rows: u32 LE      total row count (including NULLs)             │
//! │ 12..16  total_raw_bytes: u32  uncompressed valid byte total (O(1) lookup)   │
//! ├─────────────────────────────────────────────────────────────────────────────┤
//! │ flags: u16 bit layout                                                       │
//! │   bit   0      FLAG_IS_WHOLE_DICT            (1 = WholeDictionary wrapper)  │
//! │   bit   1      FLAG_PREFIX_DELTA16           (0 = Direct, 1 = Delta16)      │
//! │   bits  2..=4  residual_mode                 (0=Empty, 1=Raw, 2=Symbol,     │
//! │                                               3=Skel16, 4=Nib16, 5=Radix64, │
//! │                                               6=RowLz)                      │
//! │   bit   5      FLAG_HAS_NULLS                (1 = at least one NULL row)    │
//! │   bit   6      FLAG_ALL_NULL                 (1 = every row NULL)           │
//! │   bit   7      FLAG_HAS_EXCEPTIONS           (1 = [6] EXCEPTIONS, Radix)    │
//! │   bit   8      FLAG_ALL_ASCII                (1 = all valid bytes <= 0x7F)  │
//! │   bit   9      FLAG_HAS_CHECKSUM             (1 = trailing 4B LE CRC32C)    │
//! │   bit   10     FLAG_HAS_CONST_PREFIX         (1 = [3] CONST_PREFIX, Framed) │
//! │   bit   11     FLAG_SORTED_UNIQUE            (1 = strictly sorted, Framed)  │
//! │   bit   12     FLAG_CONSTANT                 (1 = zero-ID constant page)    │
//! │   bit   13     FLAG_CONST_PREFIX_ALLOWS_EMPTY (only with HAS_CONST_PREFIX)  │
//! │   bit   14     FLAG_FOLDED_VALIDITY          (1 = per-64-row folded bitmap) │
//! │   bit   15     FLAG_LEX_SORTED_SYMS          (1 = lex-sorted SymbolTable)   │
//! ├─────────────────────────────────────────────────────────────────────────────┤
//! │ 16..16+4*k  Compact Section Directory (k = popcount(section_mask) <= 8)     │
//! │             [len: u32 LE; k] in ascending slot order; every present len > 0 │
//! │             Payloads follow contiguously in ascending slot order.           │
//! │                                                                             │
//! │   Common:      [0] VALIDITY        Arrow LSB-first or folded 64-row bitmap  │
//! │   Constant:    [3] CONST_PREFIX    Constant value bytes (when non-empty)    │
//! │   WholeDict:   [1] DICT_PAGE       Embedded Framed FrsePage (depth <= 1)    │
//! │                [2] DICT_IDS        MiniBlockIds                             │
//! │                [3..=7]             forbidden                                │
//! │   Framed:      [1] SYMBOL_TABLE    Compact SymbolTable (U8 or U12)          │
//! │                [2] RADIX_META      Alphabet16/64 + optional Skeleton        │
//! │                [3] CONST_PREFIX    Constant prefix bytes (when bit 10 set)  │
//! │                [4] ROW_LENS        IndexedPackedU32 (decoded row lengths)   │
//! │                [5] AUX             Delta16 prefix_lens                      │
//! │                [6] EXCEPTIONS      RadixExceptions PFOR sidecar             │
//! │                [7] RESIDUALS       Residual payload                         │
//! ├─────────────────────────────────────────────────────────────────────────────┤
//! │ body_len..+4  Optional trailing 4-byte LE Castagnoli CRC32C over            │
//! │               bytes[0..body_len] when FLAG_HAS_CHECKSUM is set              │
//! └─────────────────────────────────────────────────────────────────────────────┘
//! ```

use std::ops::Range;

use crate::config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX};
use crate::errors::FrseError;
use crate::util::{narrow, u64_to_usize};

const WIRE_MAGIC: [u8; 4] = *b"FRSE";
const WIRE_VERSION: u8 = 1;

/// Rows per in-stream `Delta16` restart group (`16` rows, dividing `PACKED_GROUP_SIZE = 64`
/// evenly into 4 independent quarters).
pub(super) const DELTA16_GROUP_SIZE: usize = 16;
const _: () = assert!(crate::util::wire::PACKED_GROUP_SIZE.is_multiple_of(DELTA16_GROUP_SIZE));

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
    fn from_tag(tag: u8) -> Result<Self, FrseError> {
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
    pub(super) rows_max: u32,
    pub(super) decoded_bytes_max: u32,
    pub(super) require_checksum: bool,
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
const BLOCK_WIRE_BYTES_MAX: u32 = u32::MAX;

/// Fixed byte length of the `FRSE` header (`0..16`).
pub(super) const WIRE_HEADER_LEN: usize = 16;

/// Number of section directory slots (`section_mask: u8` has 8 bits).
pub(super) const SECTION_SLOTS: usize = 8;

/// Byte length per present section directory entry (`len: u32 LE`).
pub(super) const SECTION_DIR_ENTRY_BYTES: usize = size_of::<u32>();

/// Byte length of the optional trailing CRC32C checksum.
pub(super) const CHECKSUM_BYTES: usize = size_of::<u32>();

const _: () = assert!(WIRE_HEADER_LEN == 16);
const _: () = assert!(SECTION_SLOTS == 8);

/// Common validity slot index (`0`).
pub(super) const SLOT_VALIDITY: usize = 0;

/// WholeDictionary-specific slot indices (`IS_WHOLE_DICT == 1`).
pub(super) const SLOT_DICT_PAGE: usize = 1;
pub(super) const SLOT_DICT_IDS: usize = 2;

/// Framed-specific slot indices (`IS_WHOLE_DICT == 0`).
pub(super) const SLOT_SYMBOL_TABLE: usize = 1;
pub(super) const SLOT_RADIX_META: usize = 2;
pub(super) const SLOT_CONST_PREFIX: usize = 3;
pub(super) const SLOT_ROW_LENS: usize = 4;
pub(super) const SLOT_AUX: usize = 5;
pub(super) const SLOT_EXCEPTIONS: usize = 6;
pub(super) const SLOT_RESIDUALS: usize = 7;

/// Header `flags: u16` bit layout.
pub(super) const FLAG_IS_WHOLE_DICT: u16 = 1 << 0;
pub(super) const FLAG_PREFIX_DELTA16: u16 = 1 << 1;
const FLAG_RESIDUAL_SHIFT: u32 = 2;
const FLAG_RESIDUAL_MASK: u16 = 0x0007 << FLAG_RESIDUAL_SHIFT;
pub(super) const FLAG_HAS_NULLS: u16 = 1 << 5;
pub(super) const FLAG_ALL_NULL: u16 = 1 << 6;
pub(super) const FLAG_HAS_EXCEPTIONS: u16 = 1 << 7;
pub(super) const FLAG_ALL_ASCII: u16 = 1 << 8;
pub(super) const FLAG_HAS_CHECKSUM: u16 = 1 << 9;
pub(super) const FLAG_HAS_CONST_PREFIX: u16 = 1 << 10;
pub(super) const FLAG_SORTED_UNIQUE: u16 = 1 << 11;
pub(super) const FLAG_CONSTANT: u16 = 1 << 12;
pub(super) const FLAG_CONST_PREFIX_ALLOWS_EMPTY: u16 = 1 << 13;
pub(super) const FLAG_FOLDED_VALIDITY: u16 = 1 << 14;
pub(super) const FLAG_LEX_SORTED_SYMS: u16 = 1 << 15;
const FLAG_MODE_MASK: u16 = FLAG_IS_WHOLE_DICT | FLAG_PREFIX_DELTA16 | FLAG_RESIDUAL_MASK;

/// Exact byte length of the `16 + 4*k` header and compact directory for `section_count` present
/// sections (`0..=8`).
#[inline(always)]
#[must_use]
pub(super) const fn header_and_dir_bytes(section_count: usize) -> usize {
    assert!(
        section_count <= SECTION_SLOTS,
        "section_mask holds at most 8 slots"
    );
    WIRE_HEADER_LEN + section_count * SECTION_DIR_ENTRY_BYTES
}

/// Byte span of one section inside the wire buffer (`(0, 0)` = absent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SectionSpan {
    pub(super) offset: u32,
    pub(super) len: u32,
}

impl SectionSpan {
    pub(super) const EMPTY: Self = Self { offset: 0, len: 0 };

    #[inline(always)]
    #[must_use]
    pub(super) const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn opt_len(span: Option<Self>) -> u32 {
        match span {
            Some(s) => s.len,
            None => 0,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn range(self) -> Range<usize> {
        let start = self.offset as usize;
        start..start + (self.len as usize)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn slice(self, bytes: &[u8]) -> &[u8] {
        &bytes[self.range()]
    }
}

/// Parsed 16-byte `FRSE` block header (`Copy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockHeader {
    pub(super) section_mask: u8,
    pub(super) anchor_mode: AnchorMode,
    pub(super) residual_mode: ResidualMode,
    pub(super) flags: u16,
    pub(super) num_rows: u32,
    pub(super) total_raw_bytes: u32,
}

impl BlockHeader {
    /// Construct a `BlockHeader` from its modes, boolean flag bits (`FLAG_HAS_NULLS`,
    /// `FLAG_ALL_NULL`, `FLAG_HAS_EXCEPTIONS`, `FLAG_ALL_ASCII`, `FLAG_HAS_CHECKSUM`,
    /// `FLAG_HAS_CONST_PREFIX`, `FLAG_SORTED_UNIQUE`,
    /// `FLAG_CONST_PREFIX_ALLOWS_EMPTY`), row count, and total uncompressed byte count.
    ///
    /// `section_mask` is populated automatically by [`WireBlockBuilder::finish`].
    #[inline]
    #[must_use]
    pub(super) const fn new(
        anchor_mode: AnchorMode,
        residual_mode: ResidualMode,
        extra_flags: u16,
        num_rows: u32,
        total_raw_bytes: u32,
    ) -> Self {
        let anchor_bits = match anchor_mode {
            AnchorMode::WholeDictionary => FLAG_IS_WHOLE_DICT,
            AnchorMode::Delta16 => FLAG_PREFIX_DELTA16,
            AnchorMode::Direct => 0,
        };
        let mode_bits = anchor_bits | ((residual_mode as u16) << FLAG_RESIDUAL_SHIFT);
        let flags = mode_bits | (extra_flags & !FLAG_MODE_MASK);
        Self {
            section_mask: 0,
            anchor_mode,
            residual_mode,
            flags,
            num_rows,
            total_raw_bytes,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn header_and_dir_bytes(self) -> usize {
        header_and_dir_bytes(self.section_mask.count_ones() as usize)
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn has_nulls(self) -> bool {
        (self.flags & FLAG_HAS_NULLS) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn all_null(self) -> bool {
        (self.flags & FLAG_ALL_NULL) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn has_exceptions(self) -> bool {
        (self.flags & FLAG_HAS_EXCEPTIONS) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn all_ascii(self) -> bool {
        (self.flags & FLAG_ALL_ASCII) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn has_checksum(self) -> bool {
        (self.flags & FLAG_HAS_CHECKSUM) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn checksum_bytes(self) -> usize {
        if self.has_checksum() {
            CHECKSUM_BYTES
        } else {
            0
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn has_const_prefix(self) -> bool {
        (self.flags & FLAG_HAS_CONST_PREFIX) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn sorted_unique(self) -> bool {
        (self.flags & FLAG_SORTED_UNIQUE) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn const_prefix_allows_empty(self) -> bool {
        (self.flags & FLAG_CONST_PREFIX_ALLOWS_EMPTY) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn is_constant(self) -> bool {
        (self.flags & FLAG_CONSTANT) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn folded_validity(self) -> bool {
        (self.flags & FLAG_FOLDED_VALIDITY) != 0
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn lex_sorted_syms(self) -> bool {
        (self.flags & FLAG_LEX_SORTED_SYMS) != 0
    }

    /// Encode this header and its compact section-length directory into `out[..header_and_dir_bytes]`.
    fn write_header_and_dir(self, dir: &[SectionSpan; SECTION_SLOTS], out: &mut [u8]) {
        let hdr_len = self.header_and_dir_bytes();
        assert_eq!(
            out.len(),
            hdr_len,
            "destination slice must match compact header + directory byte length"
        );
        out[0..4].copy_from_slice(&WIRE_MAGIC);
        out[4] = WIRE_VERSION;
        out[5] = self.section_mask;
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.num_rows.to_le_bytes());
        out[12..16].copy_from_slice(&self.total_raw_bytes.to_le_bytes());
        let mut pos = WIRE_HEADER_LEN;
        for (slot, span) in dir.iter().enumerate() {
            if (self.section_mask & (1u8 << slot)) != 0 {
                assert!(
                    !span.is_empty(),
                    "every bit set in section_mask must correspond to a non-empty section"
                );
                out[pos..pos + 4].copy_from_slice(&span.len.to_le_bytes());
                pos += 4;
            }
        }
        assert_eq!(pos, hdr_len, "directory entries must fill reserved header");
    }
}

/// Stage 2 residual section layout for `Framed` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResidualLayout {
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
    RowLz {
        payload: SectionSpan,
    },
}

/// `O(1)`-validated, `Copy` physical layout of a non-recursive `Framed` block (`Direct` or
/// `Delta16`), used both for top-level framed blocks and for a `WholeDictionary`'s embedded
/// `DICT_PAGE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FramedLayout {
    pub(super) header: BlockHeader,
    pub(super) validity: Option<SectionSpan>,
    pub(super) const_prefix: Option<SectionSpan>,
    pub(super) delta16_prefix_lens: Option<SectionSpan>,
    pub(super) row_lens: SectionSpan,
    pub(super) residuals: ResidualLayout,
}

impl FramedLayout {
    /// `Delta16` prefix-length `IndexedPackedU32` span when `AnchorMode::Delta16`.
    #[inline(always)]
    #[must_use]
    pub(super) const fn delta16_prefix_lens(self) -> Option<SectionSpan> {
        self.delta16_prefix_lens
    }

    /// Constant prefix byte slice (empty when `FLAG_HAS_CONST_PREFIX` is unset).
    #[inline(always)]
    #[must_use]
    pub(super) fn const_prefix_slice(self, bytes: &[u8]) -> &[u8] {
        match self.const_prefix {
            Some(span) => span.slice(bytes),
            None => &[],
        }
    }

    /// Constant prefix length in bytes (`0` when `FLAG_HAS_CONST_PREFIX` is unset).
    #[inline(always)]
    #[must_use]
    pub(super) const fn const_prefix_len(self) -> u32 {
        SectionSpan::opt_len(self.const_prefix)
    }

    /// Whether a `ResidualMode::Raw` payload is prefixed with a `4 * ceil(num_rows / 64)`-byte
    /// per-group `u32` offset directory (`O(1)` random access when `const_prefix` combines with
    /// zero-length NULL/empty rows).
    #[inline(always)]
    #[must_use]
    pub(super) const fn raw_has_group_offsets(self) -> bool {
        match self.residuals {
            ResidualLayout::Raw { payload } => {
                self.header.has_const_prefix()
                    && (self.header.has_nulls() || self.header.const_prefix_allows_empty())
                    && !payload.is_empty()
            }
            ResidualLayout::Empty
            | ResidualLayout::Symbol { .. }
            | ResidualLayout::Radix { .. }
            | ResidualLayout::RowLz { .. } => false,
        }
    }

    /// Fixed per-block wire overhead in bytes (header/directory, optional checksum, constant
    /// prefix, symbol table, and radix alphabet/skeleton metadata).
    #[inline(always)]
    #[must_use]
    pub(super) const fn fixed_overhead_bytes(self) -> usize {
        let tables = match self.residuals {
            ResidualLayout::Symbol { symbol_table, .. } => symbol_table.len as usize,
            ResidualLayout::Radix { meta, .. } => meta.len as usize,
            ResidualLayout::Empty | ResidualLayout::Raw { .. } | ResidualLayout::RowLz { .. } => 0,
        };
        self.header.header_and_dir_bytes()
            + self.header.checksum_bytes()
            + (SectionSpan::opt_len(self.const_prefix) as usize)
            + tables
    }

    /// Total byte length across all present section spans in this framed layout.
    #[inline(always)]
    #[must_use]
    pub(super) const fn total_section_bytes(self) -> u64 {
        let aux = SectionSpan::opt_len(self.delta16_prefix_lens) as u64;
        let res = match self.residuals {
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
                (meta.len as u64) + (SectionSpan::opt_len(exceptions) as u64) + (payload.len as u64)
            }
            ResidualLayout::RowLz { payload } => payload.len as u64,
        };
        (SectionSpan::opt_len(self.validity) as u64)
            + (SectionSpan::opt_len(self.const_prefix) as u64)
            + aux
            + (self.row_lens.len as u64)
            + res
    }
}

/// `O(1)`-validated, `Copy`, offset-only physical layout of an `FRSE` (`version = 1`) block.
///
/// Enforces all header, flag, slot presence/absence, contiguous bounds, and `WholeDictionary`
/// recursion-depth (`<= 1`) invariants at open time so downstream views never inspect raw section
/// directories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValidatedLayout {
    WholeDictionary {
        header: BlockHeader,
        validity: Option<SectionSpan>,
        dict_page: SectionSpan,
        dict_layout: FramedLayout,
        ids: SectionSpan,
    },
    /// Zero-ID constant page (`FLAG_CONSTANT`): every valid row equals `value` (`[3] CONST_PREFIX`),
    /// every NULL row (from optional `[0] VALIDITY`) is `NULL`.
    Constant {
        header: BlockHeader,
        validity: Option<SectionSpan>,
        value: SectionSpan,
    },
    Framed(FramedLayout),
}

impl ValidatedLayout {
    /// Parse and validate the compact `16 + 4*k`-byte `FRSE` header + section directory (plus an
    /// embedded `FramedLayout` when `FLAG_IS_WHOLE_DICT` is set) in strict `O(1)` time.
    ///
    /// Does not compute CRC32C or inspect inner section payloads (see [`Self::verify_checksum`]
    /// and [`Self::parse_verified`] for CRC32C verification).
    pub(super) fn parse(bytes: &[u8]) -> Result<Self, FrseError> {
        let (header, dir) = parse_header_and_dir(bytes)?;
        Self::finish_parse(bytes, header, &dir)
    }

    /// Parse the outer header and directory, verify the trailing CRC32C checksum (before parsing
    /// any embedded `WholeDictionary` `DICT_PAGE` bytes so payload corruption reports
    /// [`FrseError::ChecksumMismatch`]), and finish validating the layout.
    pub(super) fn parse_verified(bytes: &[u8], require_checksum: bool) -> Result<Self, FrseError> {
        let (header, dir) = parse_header_and_dir(bytes)?;
        if header.has_checksum() {
            Self::verify_checksum(bytes)?;
        } else if require_checksum {
            return Err(FrseError::MissingChecksum);
        }
        Self::finish_parse(bytes, header, &dir)
    }

    fn finish_parse(
        bytes: &[u8],
        header: BlockHeader,
        dir: &[SectionSpan; SECTION_SLOTS],
    ) -> Result<Self, FrseError> {
        let validity = validate_validity_slot(bytes, header, dir)?;
        if header.is_constant() {
            require_absent_slots(
                dir,
                &[
                    SLOT_SYMBOL_TABLE,
                    SLOT_RADIX_META,
                    SLOT_ROW_LENS,
                    SLOT_AUX,
                    SLOT_EXCEPTIONS,
                    SLOT_RESIDUALS,
                ],
                "Constant page may only contain VALIDITY and CONST_PREFIX sections",
            )?;
            let value = require_present(dir[SLOT_CONST_PREFIX], "Constant page missing value")?;
            let max_bytes = u64::from(header.num_rows) * u64::from(value.len);
            if header.total_raw_bytes == 0
                || u64::from(header.total_raw_bytes) > max_bytes
                || !header.total_raw_bytes.is_multiple_of(value.len)
                || (!header.has_nulls() && u64::from(header.total_raw_bytes) != max_bytes)
            {
                return Err(FrseError::CorruptBlock {
                    detail: "Constant page total_raw_bytes inconsistent with row count and value length",
                });
            }
            return Ok(Self::Constant {
                header,
                validity,
                value,
            });
        }
        if header.anchor_mode == AnchorMode::WholeDictionary {
            return validate_whole_dictionary_layout(bytes, header, validity, dir);
        }
        Ok(Self::Framed(build_framed_layout(header, validity, dir)?))
    }

    /// Verify the trailing CRC32C checksum over `bytes` (caller must have checked
    /// `header.has_checksum()` and `bytes.len() >= header.header_and_dir_bytes() + CHECKSUM_BYTES`).
    pub(super) fn verify_checksum(bytes: &[u8]) -> Result<(), FrseError> {
        let body_len = bytes.len() - CHECKSUM_BYTES;
        let expected = u32::from_le_bytes([
            bytes[body_len],
            bytes[body_len + 1],
            bytes[body_len + 2],
            bytes[body_len + 3],
        ]);
        let actual = ::crc32c::crc32c(&bytes[..body_len]);
        if actual != expected {
            return Err(FrseError::ChecksumMismatch { expected, actual });
        }
        Ok(())
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn header(self) -> BlockHeader {
        match self {
            Self::WholeDictionary { header, .. } | Self::Constant { header, .. } => header,
            Self::Framed(layout) => layout.header,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn validity(self) -> Option<SectionSpan> {
        match self {
            Self::WholeDictionary { validity, .. } | Self::Constant { validity, .. } => validity,
            Self::Framed(layout) => layout.validity,
        }
    }

    /// Fixed per-block wire overhead in bytes (header/directory, optional checksum, constant
    /// prefix, symbol table, and radix alphabet/skeleton metadata) that does not grow with row
    /// count.
    #[inline(always)]
    #[must_use]
    pub(super) const fn fixed_overhead_bytes(self) -> usize {
        match self {
            Self::WholeDictionary {
                header,
                dict_layout,
                ..
            } => {
                header.header_and_dir_bytes()
                    + header.checksum_bytes()
                    + dict_layout.fixed_overhead_bytes()
            }
            Self::Constant { header, value, .. } => {
                header.header_and_dir_bytes() + header.checksum_bytes() + value.len as usize
            }
            Self::Framed(layout) => layout.fixed_overhead_bytes(),
        }
    }

    /// Total byte length across all present section spans in this layout.
    #[inline(always)]
    #[must_use]
    pub(super) const fn total_section_bytes(self) -> u64 {
        match self {
            Self::WholeDictionary {
                validity,
                dict_page,
                ids,
                ..
            } => {
                (SectionSpan::opt_len(validity) as u64) + (dict_page.len as u64) + (ids.len as u64)
            }
            Self::Constant {
                validity, value, ..
            } => (SectionSpan::opt_len(validity) as u64) + (value.len as u64),
            Self::Framed(layout) => layout.total_section_bytes(),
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

fn parse_header_and_dir(
    bytes: &[u8],
) -> Result<(BlockHeader, [SectionSpan; SECTION_SLOTS]), FrseError> {
    if bytes.len() > BLOCK_WIRE_BYTES_MAX as usize {
        return Err(FrseError::LimitExceeded {
            detail: "wire block exceeds 4 GiB limit",
        });
    }
    if bytes.len() < WIRE_HEADER_LEN {
        return Err(FrseError::Truncated {
            expected: WIRE_HEADER_LEN as u64,
            actual: bytes.len() as u64,
        });
    }
    let header = parse_header(bytes)?;
    let hdr_dir_len = header.header_and_dir_bytes();
    let checksum_len = header.checksum_bytes();
    let min_len = hdr_dir_len + checksum_len;
    if bytes.len() < min_len {
        return Err(FrseError::Truncated {
            expected: min_len as u64,
            actual: bytes.len() as u64,
        });
    }
    let body_len: u32 = narrow(bytes.len() - checksum_len);
    let dir = parse_and_validate_dir(bytes, header.section_mask, narrow(hdr_dir_len), body_len)?;
    Ok((header, dir))
}

fn parse_header(bytes: &[u8]) -> Result<BlockHeader, FrseError> {
    if bytes[0..4] != WIRE_MAGIC || bytes[4] != WIRE_VERSION {
        return Err(FrseError::InvalidHeader);
    }
    let section_mask = bytes[5];
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let is_whole_dict = (flags & FLAG_IS_WHOLE_DICT) != 0;
    let prefix_delta16 = (flags & FLAG_PREFIX_DELTA16) != 0;
    if is_whole_dict && prefix_delta16 {
        return Err(FrseError::InvalidHeader);
    }
    let anchor_mode = if is_whole_dict {
        AnchorMode::WholeDictionary
    } else if prefix_delta16 {
        AnchorMode::Delta16
    } else {
        AnchorMode::Direct
    };
    let residual_mode =
        ResidualMode::from_tag(narrow((flags & FLAG_RESIDUAL_MASK) >> FLAG_RESIDUAL_SHIFT))?;
    let num_rows = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let total_raw_bytes = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let header = BlockHeader {
        section_mask,
        anchor_mode,
        residual_mode,
        flags,
        num_rows,
        total_raw_bytes,
    };
    validate_header_invariants(header)?;
    Ok(header)
}

fn validate_constant_header(header: BlockHeader) -> Result<(), FrseError> {
    if header.num_rows == 0
        || header.all_null()
        || header.anchor_mode != AnchorMode::Direct
        || header.residual_mode != ResidualMode::Empty
        || !header.has_const_prefix()
        || header.sorted_unique()
        || header.const_prefix_allows_empty()
        || header.has_exceptions()
        || header.lex_sorted_syms()
    {
        return Err(FrseError::InvalidHeader);
    }
    Ok(())
}

fn validate_header_invariants(header: BlockHeader) -> Result<(), FrseError> {
    let residual_mode = header.residual_mode;
    if header.all_null() && !header.has_nulls() {
        return Err(FrseError::InvalidHeader);
    }
    if header.num_rows == 0
        && (header.has_nulls()
            || header.all_null()
            || header.total_raw_bytes != 0
            || !header.all_ascii()
            || residual_mode != ResidualMode::Empty)
    {
        return Err(FrseError::InvalidHeader);
    }
    if header.all_null()
        && (header.total_raw_bytes != 0
            || !header.all_ascii()
            || residual_mode != ResidualMode::Empty)
    {
        return Err(FrseError::InvalidHeader);
    }
    if header.has_exceptions() && !is_radix_mode(residual_mode) {
        return Err(FrseError::InvalidHeader);
    }
    if header.folded_validity() && (!header.has_nulls() || header.all_null()) {
        return Err(FrseError::InvalidHeader);
    }
    if header.lex_sorted_syms() && residual_mode != ResidualMode::Symbol {
        return Err(FrseError::InvalidHeader);
    }
    if header.const_prefix_allows_empty() && !header.has_const_prefix() {
        return Err(FrseError::InvalidHeader);
    }
    if header.is_constant() {
        return validate_constant_header(header);
    }
    match header.anchor_mode {
        AnchorMode::WholeDictionary => {
            if residual_mode != ResidualMode::Empty
                || header.has_const_prefix()
                || header.sorted_unique()
                || header.const_prefix_allows_empty()
            {
                return Err(FrseError::InvalidHeader);
            }
        }
        AnchorMode::Direct | AnchorMode::Delta16 => {
            let is_delta16 = header.anchor_mode == AnchorMode::Delta16;
            if is_delta16 && residual_mode == ResidualMode::Empty {
                return Err(FrseError::InvalidHeader);
            }
            if header.has_const_prefix() && residual_mode == ResidualMode::Empty {
                return Err(FrseError::InvalidHeader);
            }
            if header.sorted_unique() && header.has_nulls() {
                return Err(FrseError::InvalidHeader);
            }
        }
    }
    Ok(())
}

fn parse_and_validate_dir(
    bytes: &[u8],
    section_mask: u8,
    hdr_dir_len: u32,
    body_len: u32,
) -> Result<[SectionSpan; SECTION_SLOTS], FrseError> {
    let mut dir = [SectionSpan::EMPTY; SECTION_SLOTS];
    let mut dir_pos = WIRE_HEADER_LEN;
    let mut cursor = hdr_dir_len;
    for (slot, dst) in dir.iter_mut().enumerate() {
        if (section_mask & (1u8 << slot)) == 0 {
            continue;
        }
        let len = u32::from_le_bytes([
            bytes[dir_pos],
            bytes[dir_pos + 1],
            bytes[dir_pos + 2],
            bytes[dir_pos + 3],
        ]);
        dir_pos += 4;
        if len == 0 {
            return Err(FrseError::CorruptBlock {
                detail: "present section slot must have non-zero length",
            });
        }
        let Some(end) = cursor.checked_add(len) else {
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
        *dst = SectionSpan {
            offset: cursor,
            len,
        };
        cursor = end;
    }
    if cursor < body_len {
        return Err(FrseError::TrailingBytes {
            remaining: u64::from(body_len - cursor),
        });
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
fn require_absent_slots(
    dir: &[SectionSpan; SECTION_SLOTS],
    slots: &[usize],
    detail: &'static str,
) -> Result<(), FrseError> {
    for &slot in slots {
        require_absent(dir[slot], detail)?;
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

#[inline]
fn require_slot_if(
    present: bool,
    span: SectionSpan,
    missing: &'static str,
    unexpected: &'static str,
) -> Result<Option<SectionSpan>, FrseError> {
    if present {
        Ok(Some(require_present(span, missing)?))
    } else {
        require_absent(span, unexpected)?;
        Ok(None)
    }
}

#[inline]
fn require_nonempty_rows_slot(
    num_rows: u32,
    span: SectionSpan,
    empty_detail: &'static str,
    missing_detail: &'static str,
) -> Result<SectionSpan, FrseError> {
    if num_rows == 0 {
        require_absent(span, empty_detail)?;
        Ok(SectionSpan::EMPTY)
    } else {
        require_present(span, missing_detail)
    }
}

fn validate_validity_slot(
    bytes: &[u8],
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<Option<SectionSpan>, FrseError> {
    let validity = require_slot_if(
        header.has_nulls() && !header.all_null(),
        dir[SLOT_VALIDITY],
        "missing validity bitmap section",
        "unexpected validity section without partial nulls",
    )?;
    if let Some(span) = validity {
        if header.folded_validity() {
            let _ = crate::util::bitmap::FoldedValidityView::open_trusted(
                span.slice(bytes),
                header.num_rows,
            )?;
        } else if span.len as usize != (header.num_rows as usize).div_ceil(8) {
            return Err(FrseError::CorruptBlock {
                detail: "validity section length does not match row count",
            });
        }
    }
    Ok(validity)
}

fn validate_whole_dictionary_layout(
    bytes: &[u8],
    header: BlockHeader,
    validity: Option<SectionSpan>,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ValidatedLayout, FrseError> {
    if header.num_rows == 0 || header.all_null() {
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary cannot be empty or all-null",
        });
    }
    for &span in &dir[3..] {
        require_absent(
            span,
            "WholeDictionary cannot contain framed section slots 3..=7",
        )?;
    }
    let dict_page = require_present(
        dir[SLOT_DICT_PAGE],
        "WholeDictionary missing embedded dict_page section",
    )?;
    let ids = require_present(
        dir[SLOT_DICT_IDS],
        "WholeDictionary missing dict_ids section",
    )?;

    let dict_bytes = dict_page.slice(bytes);
    let (dict_header, dict_dir) = parse_header_and_dir(dict_bytes)?;
    if dict_header.anchor_mode == AnchorMode::WholeDictionary {
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary dict_page cannot be nested WholeDictionary",
        });
    }
    if dict_header.has_nulls() || dict_header.all_null() || dict_header.has_checksum() {
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary dict_page cannot have nulls or checksum",
        });
    }
    if !dict_header.sorted_unique() || dict_header.num_rows == 0 {
        return Err(FrseError::CorruptBlock {
            detail: "WholeDictionary dict_page must be non-empty and FLAG_SORTED_UNIQUE",
        });
    }
    let dict_validity = validate_validity_slot(dict_bytes, dict_header, &dict_dir)?;
    let dict_layout = build_framed_layout(dict_header, dict_validity, &dict_dir)?;

    Ok(ValidatedLayout::WholeDictionary {
        header,
        validity,
        dict_page,
        dict_layout,
        ids,
    })
}

fn build_framed_layout(
    header: BlockHeader,
    validity: Option<SectionSpan>,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<FramedLayout, FrseError> {
    let empty_or_all_null = header.num_rows == 0 || header.all_null();
    if header.has_const_prefix() && empty_or_all_null {
        return Err(FrseError::CorruptBlock {
            detail: "empty or all-null block cannot carry const_prefix",
        });
    }
    let const_prefix = require_slot_if(
        header.has_const_prefix(),
        dir[SLOT_CONST_PREFIX],
        "FLAG_HAS_CONST_PREFIX missing const_prefix section",
        "unexpected const_prefix section without FLAG_HAS_CONST_PREFIX",
    )?;

    let delta16_prefix_lens = match header.anchor_mode {
        AnchorMode::Direct => {
            require_absent(dir[SLOT_AUX], "Direct block cannot contain aux section")?;
            None
        }
        AnchorMode::Delta16 => {
            if empty_or_all_null {
                return Err(FrseError::CorruptBlock {
                    detail: "empty or all-null block cannot use Delta16 mode",
                });
            }
            Some(require_present(
                dir[SLOT_AUX],
                "Delta16 missing prefix_lens aux section",
            )?)
        }
        AnchorMode::WholeDictionary => unreachable!("WholeDictionary handled before framed"),
    };

    let row_lens = require_nonempty_rows_slot(
        header.num_rows,
        dir[SLOT_ROW_LENS],
        "empty block cannot contain row_lens section",
        "framed block missing row_lens section",
    )?;
    let residuals = validate_residual_layout(header, dir)?;
    Ok(FramedLayout {
        header,
        validity,
        const_prefix,
        delta16_prefix_lens,
        row_lens,
        residuals,
    })
}

fn validate_residual_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ResidualLayout, FrseError> {
    match header.residual_mode {
        ResidualMode::Empty => {
            require_absent_slots(
                dir,
                &[
                    SLOT_SYMBOL_TABLE,
                    SLOT_RADIX_META,
                    SLOT_EXCEPTIONS,
                    SLOT_RESIDUALS,
                ],
                "Empty residual cannot contain residual sections",
            )?;
            Ok(ResidualLayout::Empty)
        }
        ResidualMode::Raw => {
            require_absent_slots(
                dir,
                &[SLOT_SYMBOL_TABLE, SLOT_RADIX_META, SLOT_EXCEPTIONS],
                "Raw residual cannot contain codec metadata",
            )?;
            if header.num_rows == 0 {
                require_absent(
                    dir[SLOT_RESIDUALS],
                    "empty Raw block cannot contain residual payload",
                )?;
            }
            Ok(ResidualLayout::Raw {
                payload: dir[SLOT_RESIDUALS],
            })
        }
        ResidualMode::Symbol => validate_symbol_residual_layout(header, dir),
        ResidualMode::Radix64 | ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16 => {
            validate_radix_residual_layout(header, dir)
        }
        ResidualMode::RowLz => {
            require_absent_slots(
                dir,
                &[SLOT_SYMBOL_TABLE, SLOT_RADIX_META, SLOT_EXCEPTIONS],
                "RowLz residual cannot contain symbol table, radix metadata, or exceptions",
            )?;
            let payload = require_nonempty_rows_slot(
                header.num_rows,
                dir[SLOT_RESIDUALS],
                "empty RowLz block cannot contain payload",
                "RowLz residual missing payload section",
            )?;
            Ok(ResidualLayout::RowLz { payload })
        }
    }
}

fn validate_symbol_residual_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ResidualLayout, FrseError> {
    require_absent_slots(
        dir,
        &[SLOT_RADIX_META, SLOT_EXCEPTIONS],
        "Symbol residual cannot contain radix metadata or exceptions",
    )?;
    let symbol_table = require_present(
        dir[SLOT_SYMBOL_TABLE],
        "Symbol residual missing symbol table section",
    )?;
    let payload = require_nonempty_rows_slot(
        header.num_rows,
        dir[SLOT_RESIDUALS],
        "empty Symbol block cannot contain payload",
        "Symbol residual missing payload section",
    )?;
    Ok(ResidualLayout::Symbol {
        symbol_table,
        payload,
    })
}

fn validate_radix_residual_layout(
    header: BlockHeader,
    dir: &[SectionSpan; SECTION_SLOTS],
) -> Result<ResidualLayout, FrseError> {
    require_absent(
        dir[SLOT_SYMBOL_TABLE],
        "Radix residual cannot contain symbol table",
    )?;
    let meta = require_present(dir[SLOT_RADIX_META], "Radix residual missing metadata")?;
    let exceptions = require_slot_if(
        header.has_exceptions(),
        dir[SLOT_EXCEPTIONS],
        "missing exceptions section",
        "unexpected exceptions section",
    )?;
    let payload = require_nonempty_rows_slot(
        header.num_rows,
        dir[SLOT_RESIDUALS],
        "empty Radix block cannot contain payload",
        "Radix residual missing payload section",
    )?;
    Ok(ResidualLayout::Radix {
        mode: header.residual_mode,
        meta,
        exceptions,
        payload,
    })
}

/// LIFO rollback snapshot of a [`WireBlockBuilder`]'s output length, section directory, and write
/// order.
#[derive(Debug, Clone, Copy)]
pub(super) struct BuilderCheckpoint {
    buf_len: u64,
    dir: [SectionSpan; SECTION_SLOTS],
    write_order: [u8; SECTION_SLOTS],
    order_len: u8,
}

/// Incremental builder for a compact `16 + 4*k`-byte `FRSE` (`version = 1`) wire block writing
/// directly into a caller-supplied `Vec<u8>`.
///
/// Supports both top-level encoding ([`Self::new_in`]) and zero-copy embedded sub-page encoding
/// ([`Self::new_appending`]). Sections may be written in any order; [`Self::finish`] restores
/// canonical ascending slot order in place and compacts any directory slack.
pub(super) struct WireBlockBuilder<'a> {
    buf: &'a mut Vec<u8>,
    base_offset: u64,
    reserved_header_bytes: u8,
    dir: [SectionSpan; SECTION_SLOTS],
    write_order: [u8; SECTION_SLOTS],
    order_len: u8,
}

/// Typestate guard for writing directly into one wire section of a [`WireBlockBuilder`].
///
/// Mutably borrows the builder so sections cannot interleave, captures `(slot, start)` so callers
/// cannot mismatch them, and truncates any uncommitted bytes on `Drop` if early-returned before
/// [`Self::finish`].
#[must_use = "call finish() to commit the section; dropping truncates uncommitted bytes"]
pub(super) struct SectionWriter<'b, 'a> {
    builder: &'b mut WireBlockBuilder<'a>,
    slot: u8,
    start: u64,
    committed: bool,
}

impl SectionWriter<'_, '_> {
    /// Starting byte offset of this section inside the underlying wire buffer.
    #[inline(always)]
    #[must_use]
    pub(super) fn start(&self) -> usize {
        u64_to_usize(self.start)
    }

    /// Number of bytes written to this section so far.
    #[inline(always)]
    #[must_use]
    pub(super) fn len(&self) -> usize {
        self.builder.buf.len() - self.start()
    }

    /// Direct mutable access to the underlying wire buffer for zero-copy section emission.
    #[inline(always)]
    pub(super) fn buf_mut(&mut self) -> &mut Vec<u8> {
        self.builder.buf
    }

    /// Finalize this section, checking `u32` bounds and recording its [`SectionSpan`] (or leaving
    /// `(0, 0)` if zero bytes were written).
    pub(super) fn finish(mut self) -> Result<(), FrseError> {
        let slot = usize::from(self.slot);
        let start = self.start();
        let base = u64_to_usize(self.builder.base_offset);
        assert!(
            start >= base + usize::from(self.builder.reserved_header_bytes)
                && start <= self.builder.buf.len(),
            "section start must lie within active payload range"
        );
        let written = self.builder.buf.len() - start;
        if written == 0 {
            self.committed = true;
            return Ok(());
        }
        let rel_start = start - base;
        let offset = u32::try_from(rel_start).map_err(|_| FrseError::LimitExceeded {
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
        self.builder.dir[slot] = SectionSpan { offset, len };
        self.builder.write_order[usize::from(self.builder.order_len)] = self.slot;
        self.builder.order_len += 1;
        self.committed = true;
        Ok(())
    }
}

impl Drop for SectionWriter<'_, '_> {
    #[inline]
    fn drop(&mut self) {
        if !self.committed {
            self.builder.buf.truncate(u64_to_usize(self.start));
        }
    }
}

impl<'a> WireBlockBuilder<'a> {
    /// Clear `out` and reserve the header + `expected_slots` directory prefix at the start of
    /// `out` without shrinking `out`'s existing capacity.
    #[must_use]
    pub(super) fn new_in(
        out: &'a mut Vec<u8>,
        capacity_hint: usize,
        expected_slots: usize,
    ) -> Self {
        out.clear();
        Self::new_appending(out, capacity_hint, expected_slots)
    }

    /// Append a new wire block directly at `out.len()` (used to emit `WholeDictionary`'s
    /// embedded `dict_page` directly into the outer page buffer with zero intermediate copy).
    #[must_use]
    pub(super) fn new_appending(
        out: &'a mut Vec<u8>,
        capacity_hint: usize,
        expected_slots: usize,
    ) -> Self {
        assert!(
            expected_slots <= SECTION_SLOTS,
            "expected_slots must be <= SECTION_SLOTS"
        );
        let reserved = header_and_dir_bytes(expected_slots);
        let base = out.len();
        let target_additional = reserved.max(capacity_hint);
        if out.capacity() - base < target_additional {
            out.reserve(target_additional);
        }
        out.resize(base + reserved, 0);
        Self {
            buf: out,
            base_offset: narrow(base),
            reserved_header_bytes: narrow(reserved),
            dir: [SectionSpan::EMPTY; SECTION_SLOTS],
            write_order: [0u8; SECTION_SLOTS],
            order_len: 0,
        }
    }

    /// Capture a LIFO checkpoint of the builder's current buffer length, directory, and write
    /// order.
    #[inline]
    #[must_use]
    pub(super) fn checkpoint(&self) -> BuilderCheckpoint {
        BuilderCheckpoint {
            buf_len: narrow(self.buf.len()),
            dir: self.dir,
            write_order: self.write_order,
            order_len: self.order_len,
        }
    }

    /// Roll back to `cp`, truncating the output buffer (while retaining capacity) and restoring
    /// the section directory and write order.
    #[inline]
    pub(super) fn rollback(&mut self, cp: BuilderCheckpoint) {
        let len = u64_to_usize(cp.buf_len);
        assert!(
            len <= self.buf.len(),
            "checkpoint rollback target must not exceed current buffer length"
        );
        self.buf.truncate(len);
        self.dir = cp.dir;
        self.write_order = cp.write_order;
        self.order_len = cp.order_len;
    }

    /// Read-only view of the underlying wire buffer (e.g. to snapshot a committed section).
    #[inline(always)]
    #[must_use]
    pub(super) fn buf(&self) -> &[u8] {
        self.buf
    }

    /// Start writing directly into `slot`, returning a [`SectionWriter`] typestate guard that
    /// commits on [`SectionWriter::finish`] and truncates uncommitted bytes if dropped early.
    #[inline]
    pub(super) fn start_section(&mut self, slot: usize) -> SectionWriter<'_, 'a> {
        assert!(slot < SECTION_SLOTS, "section slot out of range");
        assert!(
            self.dir[slot].is_empty(),
            "section slot {slot} already populated"
        );
        let start = self.buf.len() as u64;
        SectionWriter {
            builder: self,
            slot: narrow(slot),
            start,
            committed: false,
        }
    }

    /// Append a non-empty section payload to `slot` (or record `(0, 0)` if `payload` is empty).
    pub(super) fn push_section(&mut self, slot: usize, payload: &[u8]) -> Result<(), FrseError> {
        let mut sec = self.start_section(slot);
        sec.buf_mut().extend_from_slice(payload);
        sec.finish()
    }

    /// Reorder any out-of-order sections into canonical ascending slot order in place, compact
    /// directory header slack, write the `16 + 4*k` header + directory, and append a trailing
    /// CRC32C if `header.has_checksum()` is set.
    pub(super) fn finish(self, mut header: BlockHeader) -> Result<(), FrseError> {
        let base = u64_to_usize(self.base_offset);
        let reserved = usize::from(self.reserved_header_bytes);
        let count = usize::from(self.order_len);

        // 1. Canonicalize section payload order in place (no-op when already ascending).
        let section_mask = canonicalize_sections_in_place(
            &mut self.buf[base + reserved..],
            &self.dir,
            self.write_order,
            count,
        );

        // 2. Align payload start to the exact `16 + 4 * popcount(section_mask)` boundary.
        let actual_header_bytes = header_and_dir_bytes(count);
        let old_end = self.buf.len();
        if actual_header_bytes < reserved {
            let slack = reserved - actual_header_bytes;
            self.buf
                .copy_within(base + reserved..old_end, base + actual_header_bytes);
            self.buf.truncate(old_end - slack);
        } else if actual_header_bytes > reserved {
            let extra = actual_header_bytes - reserved;
            self.buf.resize(old_end + extra, 0);
            self.buf
                .copy_within(base + reserved..old_end, base + actual_header_bytes);
        }

        // 3. Enforce 4 GiB wire ceiling and write compact header + directory.
        let block_len = (self.buf.len() - base) + header.checksum_bytes();
        if block_len > BLOCK_WIRE_BYTES_MAX as usize {
            return Err(FrseError::LimitExceeded {
                detail: "wire block exceeds 4 GiB limit",
            });
        }
        header.section_mask = section_mask;
        header.write_header_and_dir(&self.dir, &mut self.buf[base..base + actual_header_bytes]);
        if header.has_checksum() {
            let sum = ::crc32c::crc32c(&self.buf[base..]);
            self.buf.extend_from_slice(&sum.to_le_bytes());
        }
        Ok(())
    }
}

fn canonicalize_sections_in_place(
    payload: &mut [u8],
    dir: &[SectionSpan; SECTION_SLOTS],
    mut order: [u8; SECTION_SLOTS],
    count: usize,
) -> u8 {
    assert!(
        count <= SECTION_SLOTS,
        "section count cannot exceed SECTION_SLOTS"
    );
    let mut lens = [0usize; SECTION_SLOTS];
    let mut section_mask = 0u8;
    let mut already_sorted = true;
    let mut total_bytes = 0usize;
    for i in 0..count {
        let slot = usize::from(order[i]);
        section_mask |= 1u8 << slot;
        let section_len_bytes = dir[slot].len as usize;
        lens[i] = section_len_bytes;
        total_bytes += section_len_bytes;
        if i > 0 && order[i] <= order[i - 1] {
            already_sorted = false;
        }
    }
    assert_eq!(
        total_bytes,
        payload.len(),
        "present sections must partition the wire payload contiguously"
    );
    if !already_sorted {
        let mut byte_offset_i = lens[0];
        for i in 1..count {
            let slot_i = order[i];
            let section_len_bytes = lens[i];
            let mut j = 0usize;
            let mut byte_offset_j = 0usize;
            while j < i && order[j] < slot_i {
                byte_offset_j += lens[j];
                j += 1;
            }
            if j < i {
                payload[byte_offset_j..byte_offset_i + section_len_bytes]
                    .rotate_right(section_len_bytes);
                order[j..=i].rotate_right(1);
                lens[j..=i].rotate_right(1);
            }
            byte_offset_i += section_len_bytes;
        }
        assert_eq!(
            byte_offset_i,
            payload.len(),
            "canonicalized sections must partition the wire payload contiguously"
        );
    }
    section_mask
}

#[cfg(test)]
impl WireBlockBuilder<'_> {
    fn build_vec(
        capacity_hint: usize,
        header: BlockHeader,
        populate: impl FnOnce(&mut WireBlockBuilder<'_>) -> Result<(), FrseError>,
    ) -> Result<Vec<u8>, FrseError> {
        let mut out = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut out, capacity_hint, SECTION_SLOTS);
        populate(&mut builder)?;
        builder.finish(header)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_dict_page(num_entries: u32, raw_bytes: &[u8]) -> Vec<u8> {
        let hdr = BlockHeader::new(
            AnchorMode::Direct,
            ResidualMode::Raw,
            FLAG_ALL_ASCII | FLAG_SORTED_UNIQUE,
            num_entries,
            narrow(raw_bytes.len()),
        );
        WireBlockBuilder::build_vec(64, hdr, |b| {
            b.push_section(SLOT_ROW_LENS, b"rlens")?;
            b.push_section(SLOT_RESIDUALS, raw_bytes)
        })
        .expect("build dict_page")
    }

    #[test]
    fn roundtrip_whole_dictionary_layout_and_checksum() {
        let dict_page_wire = build_minimal_dict_page(2, b"alphabeta");
        let hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_HAS_NULLS | FLAG_ALL_ASCII | FLAG_HAS_CHECKSUM,
            10,
            42,
        );
        let wire = WireBlockBuilder::build_vec(128, hdr, |builder| {
            builder.push_section(SLOT_VALIDITY, &[0xFF, 0x03])?;
            builder.push_section(SLOT_DICT_PAGE, &dict_page_wire)?;
            builder.push_section(SLOT_DICT_IDS, b"ids!")
        })
        .expect("finish");
        // Compact header: 16 + 4*3 = 28 B + 2 + dict_page_wire.len() + 4 + 4 CRC.
        assert_eq!(wire.len(), 28 + 2 + dict_page_wire.len() + 4 + 4);
        let layout = ValidatedLayout::parse(&wire).expect("parse");
        ValidatedLayout::verify_checksum(&wire).expect("verify_checksum");
        match layout {
            ValidatedLayout::WholeDictionary {
                header,
                validity,
                dict_page,
                dict_layout,
                ids,
            } => {
                assert_eq!(header.anchor_mode, AnchorMode::WholeDictionary);
                assert_eq!(header.residual_mode, ResidualMode::Empty);
                assert_eq!(header.section_mask, 0b0000_0111);
                assert_eq!(header.num_rows, 10);
                assert_eq!(header.total_raw_bytes, 42);
                assert_eq!(validity.expect("validity").slice(&wire), &[0xFF, 0x03]);
                assert_eq!(dict_page.slice(&wire), dict_page_wire.as_slice());
                assert_eq!(dict_layout.header.num_rows, 2);
                assert!(dict_layout.header.sorted_unique());
                assert_eq!(ids.slice(&wire), b"ids!");
            }
            ValidatedLayout::Framed(_) | ValidatedLayout::Constant { .. } => {
                panic!("expected WholeDictionary")
            }
        }

        let mut bad_crc = wire.clone();
        bad_crc[28] ^= 1;
        assert!(matches!(
            ValidatedLayout::verify_checksum(&bad_crc),
            Err(FrseError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn roundtrip_framed_delta16_const_prefix_layout() {
        let hdr = BlockHeader::new(
            AnchorMode::Delta16,
            ResidualMode::Radix64,
            FLAG_HAS_EXCEPTIONS
                | FLAG_ALL_ASCII
                | FLAG_HAS_CONST_PREFIX
                | FLAG_CONST_PREFIX_ALLOWS_EMPTY,
            64,
            512,
        );
        // Deliberately write sections out of order to test in-place ascending-slot compaction.
        let wire = WireBlockBuilder::build_vec(128, hdr, |builder| {
            builder.push_section(SLOT_RESIDUALS, b"res")?;
            builder.push_section(SLOT_AUX, b"plens")?;
            builder.push_section(SLOT_ROW_LENS, b"lens")?;
            builder.push_section(SLOT_CONST_PREFIX, b"https://")?;
            builder.push_section(SLOT_EXCEPTIONS, b"exc")?;
            builder.push_section(SLOT_RADIX_META, b"alpha64")
        })
        .expect("finish");
        let ValidatedLayout::Framed(framed) = ValidatedLayout::parse(&wire).expect("parse") else {
            panic!("expected Framed");
        };
        assert_eq!(framed.header.anchor_mode, AnchorMode::Delta16);
        assert_eq!(framed.header.residual_mode, ResidualMode::Radix64);
        assert!(framed.header.const_prefix_allows_empty());
        assert!(framed.validity.is_none());
        assert_eq!(
            framed.const_prefix.expect("const_prefix").slice(&wire),
            b"https://"
        );
        assert_eq!(
            framed.delta16_prefix_lens().expect("plens").slice(&wire),
            b"plens"
        );
        assert_eq!(framed.row_lens.slice(&wire), b"lens");
        assert!(matches!(
            framed.residuals,
            ResidualLayout::Radix {
                mode: ResidualMode::Radix64,
                meta,
                exceptions: Some(exc),
                payload,
            } if meta.slice(&wire) == b"alpha64"
                && exc.slice(&wire) == b"exc"
                && payload.slice(&wire) == b"res"
        ));
    }

    #[test]
    fn roundtrip_framed_empty_layout() {
        // Empty block is exactly 16 bytes (section_mask = 0).
        let empty_hdr = BlockHeader::new(
            AnchorMode::Direct,
            ResidualMode::Empty,
            FLAG_ALL_ASCII,
            0,
            0,
        );
        let empty_wire =
            WireBlockBuilder::build_vec(16, empty_hdr, |_| Ok(())).expect("finish empty");
        assert_eq!(empty_wire.len(), WIRE_HEADER_LEN);
        assert!(matches!(
            ValidatedLayout::parse(&empty_wire).expect("parse empty"),
            ValidatedLayout::Framed(FramedLayout {
                delta16_prefix_lens: None,
                const_prefix: None,
                residuals: ResidualLayout::Empty,
                ..
            })
        ));
    }

    #[test]
    fn rejects_invalid_header_bytes() {
        assert!(matches!(
            ValidatedLayout::parse(&[0u8; 15]),
            Err(FrseError::Truncated {
                expected: 16,
                actual: 15
            })
        ));

        let mut buf = [0u8; 16];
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

        // Reserved flag bits (12, 14..=15) and IS_WHOLE_DICT | PREFIX_DELTA16 must fail.
        buf[4] = WIRE_VERSION;
        for bad_flags in [
            1u16 << 12,
            1u16 << 14,
            1u16 << 15,
            FLAG_IS_WHOLE_DICT | FLAG_PREFIX_DELTA16,
        ] {
            buf[6..8].copy_from_slice(&bad_flags.to_le_bytes());
            assert!(matches!(
                ValidatedLayout::parse(&buf),
                Err(FrseError::InvalidHeader)
            ));
        }
    }

    #[test]
    fn rejects_illegal_header_flag_combinations() {
        let illegal = [
            BlockHeader::new(AnchorMode::Delta16, ResidualMode::Empty, 0, 10, 0),
            BlockHeader::new(AnchorMode::WholeDictionary, ResidualMode::Raw, 0, 10, 10),
            BlockHeader::new(
                AnchorMode::Direct,
                ResidualMode::Symbol,
                FLAG_HAS_EXCEPTIONS,
                10,
                10,
            ),
            BlockHeader::new(
                AnchorMode::Direct,
                ResidualMode::Raw,
                FLAG_CONST_PREFIX_ALLOWS_EMPTY,
                10,
                10,
            ),
            BlockHeader::new(
                AnchorMode::Direct,
                ResidualMode::Empty,
                FLAG_HAS_CONST_PREFIX,
                10,
                0,
            ),
        ];
        for bad in illegal {
            let w = WireBlockBuilder::build_vec(32, bad, |_| Ok(())).expect("finish");
            assert!(matches!(
                ValidatedLayout::parse(&w),
                Err(FrseError::InvalidHeader)
            ));
        }
    }

    #[test]
    fn rejects_empty_without_all_ascii_and_non_empty_residuals_on_empty_or_all_null() {
        let all_null = FLAG_HAS_NULLS | FLAG_ALL_NULL | FLAG_ALL_ASCII;
        let illegal = [
            BlockHeader::new(AnchorMode::Direct, ResidualMode::Empty, 0, 0, 0),
            BlockHeader::new(AnchorMode::Direct, ResidualMode::Raw, FLAG_ALL_ASCII, 0, 0),
            BlockHeader::new(
                AnchorMode::Direct,
                ResidualMode::Symbol,
                FLAG_ALL_ASCII,
                0,
                0,
            ),
            BlockHeader::new(
                AnchorMode::Direct,
                ResidualMode::RowLz,
                FLAG_ALL_ASCII,
                0,
                0,
            ),
            BlockHeader::new(
                AnchorMode::Direct,
                ResidualMode::Nibble16,
                FLAG_ALL_ASCII,
                0,
                0,
            ),
            BlockHeader::new(AnchorMode::Direct, ResidualMode::Raw, all_null, 4, 0),
            BlockHeader::new(AnchorMode::Direct, ResidualMode::Symbol, all_null, 4, 0),
            BlockHeader::new(AnchorMode::Direct, ResidualMode::RowLz, all_null, 4, 0),
            BlockHeader::new(AnchorMode::Direct, ResidualMode::Radix64, all_null, 4, 0),
        ];
        for bad in illegal {
            let w = WireBlockBuilder::build_vec(32, bad, |_| Ok(())).expect("finish");
            assert!(matches!(
                ValidatedLayout::parse(&w),
                Err(FrseError::InvalidHeader)
            ));
        }
    }

    #[test]
    fn rejects_zero_len_sections_trailing_bytes_and_nested_whole_dict() {
        // Present section with length 0 must be rejected.
        let mut zero_len = vec![0u8; 20];
        zero_len[0..4].copy_from_slice(&WIRE_MAGIC);
        zero_len[4] = WIRE_VERSION;
        zero_len[5] = 1u8 << SLOT_ROW_LENS;
        zero_len[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            ValidatedLayout::parse(&zero_len),
            Err(FrseError::CorruptBlock {
                detail: "present section slot must have non-zero length"
            })
        ));

        // Trailing bytes past contiguous section payloads must be rejected.
        let empty_hdr = BlockHeader::new(
            AnchorMode::Direct,
            ResidualMode::Empty,
            FLAG_ALL_ASCII,
            0,
            0,
        );
        let mut with_trailing =
            WireBlockBuilder::build_vec(16, empty_hdr, |_| Ok(())).expect("finish");
        with_trailing.push(0xAA);
        assert!(matches!(
            ValidatedLayout::parse(&with_trailing),
            Err(FrseError::TrailingBytes { remaining: 1 })
        ));

        // Nested WholeDictionary inside SLOT_DICT_PAGE must be rejected (recursion depth <= 1).
        let inner_dict = build_minimal_dict_page(1, b"x");
        let mid_wd_hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_ALL_ASCII,
            1,
            1,
        );
        let mid_wd = WireBlockBuilder::build_vec(64, mid_wd_hdr, |b| {
            b.push_section(SLOT_DICT_PAGE, &inner_dict)?;
            b.push_section(SLOT_DICT_IDS, b"id")
        })
        .expect("mid wd");
        let outer_wd = WireBlockBuilder::build_vec(128, mid_wd_hdr, |b| {
            b.push_section(SLOT_DICT_PAGE, &mid_wd)?;
            b.push_section(SLOT_DICT_IDS, b"id")
        })
        .expect("outer wd");
        assert!(matches!(
            ValidatedLayout::parse(&outer_wd),
            Err(FrseError::CorruptBlock {
                detail: "WholeDictionary dict_page cannot be nested WholeDictionary"
            })
        ));
    }

    #[test]
    fn rejects_empty_or_all_null_whole_dictionary() {
        let dict_page = build_minimal_dict_page(1, b"a");
        let empty_hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_ALL_ASCII,
            0,
            0,
        );
        let wire = WireBlockBuilder::build_vec(64, empty_hdr, |b| {
            b.push_section(SLOT_DICT_PAGE, &dict_page)?;
            b.push_section(SLOT_DICT_IDS, b"id")
        })
        .expect("finish");
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock {
                detail: "WholeDictionary cannot be empty or all-null"
            })
        ));

        let all_null_hdr = BlockHeader::new(
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
            FLAG_HAS_NULLS | FLAG_ALL_NULL | FLAG_ALL_ASCII,
            10,
            0,
        );
        let all_null_wire = WireBlockBuilder::build_vec(64, all_null_hdr, |b| {
            b.push_section(SLOT_DICT_PAGE, &dict_page)?;
            b.push_section(SLOT_DICT_IDS, b"id")
        })
        .expect("finish");
        assert!(matches!(
            ValidatedLayout::parse(&all_null_wire),
            Err(FrseError::CorruptBlock {
                detail: "WholeDictionary cannot be empty or all-null"
            })
        ));
    }

    #[test]
    fn builder_appending_and_checkpoint_rollback() {
        let mut out = Vec::with_capacity(256);
        let initial_cap = out.capacity();
        // Deliberately under-reserve expected_slots = 1 to exercise expansion as well as compaction.
        let mut builder = WireBlockBuilder::new_in(&mut out, 128, 1);

        let mut lens = builder.start_section(SLOT_ROW_LENS);
        lens.buf_mut().extend_from_slice(b"rowlens");
        lens.finish().expect("row_lens");

        let empty = builder.start_section(SLOT_EXCEPTIONS);
        empty.finish().expect("empty exceptions");
        assert!(builder.dir[SLOT_EXCEPTIONS].is_empty());

        // Dropping an uncommitted SectionWriter must truncate its uncommitted bytes automatically.
        let len_before = builder.buf.len();
        {
            let mut aborted = builder.start_section(SLOT_RESIDUALS);
            aborted.buf_mut().extend_from_slice(b"uncommitted_tail");
        }
        assert_eq!(builder.buf.len(), len_before);
        assert!(builder.dir[SLOT_RESIDUALS].is_empty());

        let cp = builder.checkpoint();
        builder
            .push_section(SLOT_SYMBOL_TABLE, b"speculative_symtab")
            .expect("symtab");
        builder
            .push_section(SLOT_RESIDUALS, b"speculative_symbol_payload")
            .expect("sym residuals");
        builder.rollback(cp);
        assert!(builder.dir[SLOT_SYMBOL_TABLE].is_empty());
        assert!(builder.dir[SLOT_RESIDUALS].is_empty());
        assert_eq!(builder.order_len, 1);
        assert!(builder.buf.capacity() >= initial_cap);

        builder
            .push_section(SLOT_RESIDUALS, b"rawbytes")
            .expect("raw residuals");
        let hdr = BlockHeader::new(AnchorMode::Direct, ResidualMode::Raw, FLAG_ALL_ASCII, 2, 8);
        builder.finish(hdr).expect("finish");

        // 16 + 4*2 = 24 B header+dir + 7 + 8 = 39 B total.
        assert_eq!(out.len(), 24 + 7 + 8);
        let layout = ValidatedLayout::parse(&out).expect("parse");
        match layout {
            ValidatedLayout::Framed(FramedLayout {
                row_lens,
                residuals: ResidualLayout::Raw { payload },
                ..
            }) => {
                assert_eq!(row_lens.slice(&out), b"rowlens");
                assert_eq!(payload.slice(&out), b"rawbytes");
            }
            _ => panic!("expected Direct + Raw framed layout"),
        }
    }

    #[test]
    fn builder_new_appending_nests_dict_page_in_whole_dictionary() {
        let mut outer = Vec::new();
        let mut outer_b = WireBlockBuilder::new_in(&mut outer, 128, 2);
        let mut dict_sec = outer_b.start_section(SLOT_DICT_PAGE);
        {
            let mut inner_b = WireBlockBuilder::new_appending(dict_sec.buf_mut(), 32, 2);
            inner_b.push_section(SLOT_ROW_LENS, b"rl").expect("rl");
            inner_b
                .push_section(SLOT_RESIDUALS, b"hello")
                .expect("hello");
            inner_b
                .finish(BlockHeader::new(
                    AnchorMode::Direct,
                    ResidualMode::Raw,
                    FLAG_ALL_ASCII | FLAG_SORTED_UNIQUE,
                    1,
                    5,
                ))
                .expect("finish inner");
        }
        dict_sec.finish().expect("finish dict_page");
        outer_b.push_section(SLOT_DICT_IDS, b"ids").expect("ids");
        outer_b
            .finish(BlockHeader::new(
                AnchorMode::WholeDictionary,
                ResidualMode::Empty,
                FLAG_ALL_ASCII,
                4,
                20,
            ))
            .expect("finish outer");

        let parsed = ValidatedLayout::parse(&outer).expect("parse nested");
        assert!(matches!(parsed, ValidatedLayout::WholeDictionary { .. }));
    }

    #[test]
    fn rejects_synthetic_u32_max_header_and_section_overflows() {
        // 1. Section length = u32::MAX overflows `cursor.checked_add(len)`.
        let mut wire = Vec::new();
        wire.extend_from_slice(&WIRE_MAGIC);
        wire.push(WIRE_VERSION);
        wire.push(1u8 << SLOT_RESIDUALS);
        wire.extend_from_slice(&((ResidualMode::Raw as u16) << FLAG_RESIDUAL_SHIFT).to_le_bytes());
        wire.extend_from_slice(&1u32.to_le_bytes());
        wire.extend_from_slice(&1u32.to_le_bytes());
        wire.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            ValidatedLayout::parse(&wire),
            Err(FrseError::CorruptBlock { .. })
        ));

        // 2. Constant page with num_rows = u32::MAX and total_raw_bytes = u32::MAX whose value
        //    length does not divide total_raw_bytes -> rejected without allocation.
        let mut cwire = Vec::new();
        cwire.extend_from_slice(&WIRE_MAGIC);
        cwire.push(WIRE_VERSION);
        cwire.push(1u8 << SLOT_CONST_PREFIX);
        let cflags = FLAG_CONSTANT | FLAG_HAS_CONST_PREFIX | FLAG_ALL_ASCII;
        cwire.extend_from_slice(&cflags.to_le_bytes());
        cwire.extend_from_slice(&u32::MAX.to_le_bytes());
        cwire.extend_from_slice(&u32::MAX.to_le_bytes());
        cwire.extend_from_slice(&2u32.to_le_bytes()); // len = 2 bytes ("ab")
        cwire.extend_from_slice(b"ab");
        assert!(matches!(
            ValidatedLayout::parse(&cwire),
            Err(FrseError::CorruptBlock { .. })
        ));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(10)]
    fn validated_layout_parse_never_panics_and_bounds_spans() {
        let bytes: [u8; 24] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        let slice = &bytes[..len];
        if let Ok(layout) = ValidatedLayout::parse(slice) {
            assert!(layout.total_section_bytes() <= len as u64);
            if let Some(v) = layout.validity() {
                assert!((v.offset as usize) + (v.len as usize) <= len);
            }
        }
    }
}
