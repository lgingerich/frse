//! Exact `FRSE` wire serialization (`WireSink`), CRC32C integrity verification, and hardened
//! untrusted deserialization.
//!
//! Single-source-of-truth serialization: [`FrseBlock::write_wire_body`] drives both
//! [`FrseBlock::to_bytes`] (`Vec<u8>`) and [`FrseBlock::compute_wire_len`] ([`CountingSink`]),
//! guaranteeing `compressed_bytes() == to_bytes().len()` by construction.

use std::sync::{Arc, OnceLock};

use super::{
    AnchorMode, AnchorTable, BlockData, EXT_ANCHOR_FRONT_CODED, EXT_HAS_CHECKSUM, EXT_HAS_NULLS,
    EXT_KNOWN_MASK, FrseBlock, PREFIX_DICTIONARY_PREFIXES_MAX, PackedResidual, PrefixFrame,
    PrefixIndex, RadixResidual, ResidualData, ResidualMode, STRIDE8_ROW_SHIFT, STRIDE8_ROWS,
    SkeletonResidual, WIRE_CHECKSUM_BYTES, WIRE_CHECKSUMMED_BYTES_MIN, WIRE_HEADER_BYTES,
    WIRE_MAGIC, WIRE_VERSION, row_len, skeleton_row_span,
};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::codecs::radix::{Alphabet16, Alphabet64, RadixExceptions, SkeletonTemplate};
use crate::codecs::symbol::{SeedDictionary, SymbolTable};
use crate::config::{DECODE_BUFFER_PADDING, DecodeLimits, RESIDUAL_PADDING_BYTES};
use crate::errors::CodecError;
use crate::util::bitmap::{BYTE_BIT_MASK, is_valid_bit, validity_word};
use crate::util::crc32c::crc32c;
use crate::util::wire::{
    BorrowedPackedU32, CountingSink, WireReader, WireSink, read_packed_u16_slice,
    read_packed_u32_lens, read_packed_u32_slice_with_raw, write_packed_u16_slice,
    write_packed_u32_lens,
};
use crate::util::{narrow, u64_to_usize};

/// Options controlling [`FrseBlock::from_bytes`] and [`FrseBlockRef`](crate::FrseBlockRef)
/// deserialization.
///
/// Bundles an optional external [`SeedDictionary`] with caller-enforced [`DecodeLimits`].
///
/// ```
/// use frse::{DecodeLimits, FrseBlock, FrseCodec, ReadOptions};
///
/// let rows: Vec<&[u8]> = vec![b"alpha", b"beta"];
/// let wire = FrseCodec::default().encode(&rows)?.to_bytes();
///
/// let opts = ReadOptions::default()
///     .with_limits(DecodeLimits::default().with_decoded_bytes_max(64 << 20));
/// let block = FrseBlock::from_bytes(&wire, &opts)?;
/// assert_eq!(block.row_count(), 2);
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadOptions<'a> {
    pub(crate) external_seed: Option<&'a SeedDictionary>,
    pub(crate) limits: DecodeLimits,
}

impl<'a> ReadOptions<'a> {
    /// Construct default read options (no external seed, wire-format [`DecodeLimits`]).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            external_seed: None,
            limits: DecodeLimits::new(),
        }
    }

    /// Supply an external [`SeedDictionary`] required to deserialize blocks encoded with that seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: &'a SeedDictionary) -> Self {
        self.external_seed = Some(seed);
        self
    }

    /// Supply an optional external [`SeedDictionary`].
    #[inline]
    #[must_use]
    pub const fn with_optional_seed(mut self, seed: Option<&'a SeedDictionary>) -> Self {
        self.external_seed = seed;
        self
    }

    /// Set the [`DecodeLimits`] enforced during deserialization.
    #[inline]
    #[must_use]
    pub const fn with_limits(mut self, limits: DecodeLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Convenience setter for [`DecodeLimits::with_rows_max`].
    #[inline]
    #[must_use]
    pub const fn with_rows_max(mut self, rows_max: u32) -> Self {
        self.limits = self.limits.with_rows_max(rows_max);
        self
    }

    /// Convenience setter for [`DecodeLimits::with_decoded_bytes_max`].
    #[inline]
    #[must_use]
    pub const fn with_decoded_bytes_max(mut self, decoded_bytes_max: u32) -> Self {
        self.limits = self.limits.with_decoded_bytes_max(decoded_bytes_max);
        self
    }

    /// Configured external [`SeedDictionary`], if any.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> Option<&'a SeedDictionary> {
        self.external_seed
    }

    /// Configured [`DecodeLimits`].
    #[inline]
    #[must_use]
    pub const fn limits(&self) -> DecodeLimits {
        self.limits
    }
}

/// Decoded `FRSE` 1-byte header flags.
///
/// Header layout (11 bytes):
/// - `0..4`: magic (`b"FRSE"`)
/// - `4`: wire format version (`WIRE_VERSION = 1`)
/// - `5`: `flags` byte (below)
/// - `6`: `ext_flags` byte (`0x01` = `HAS_NULLS`, `0x02` = `HAS_CHECKSUM`, `0x04` = `ANCHOR_FRONT_CODED`; bits `3..=7` reserved)
/// - `7..11`: `num_rows` (`u32` little-endian)
///
/// `flags` bit layout:
/// - `0..=1`: [`AnchorMode`] (`0 = WholeDictionary`, `1 = Stride8Prefix`, `2 = PrefixDictionary`, `3 = Direct`)
/// - `2`: `anchor_wire_compressed`
/// - `3`: `uses_external_seed`
/// - `4..=6`: [`ResidualMode`] (`0..=5`)
/// - `7`: `has_exceptions` (PFOR sparse exception table; valid only for radix residual modes)
#[derive(Debug, Clone, Copy)]
pub(super) struct HeaderFlags {
    pub(super) anchor_mode: AnchorMode,
    pub(super) anchor_wire_compressed: bool,
    pub(super) uses_external_seed: bool,
    pub(super) residual_mode: ResidualMode,
    pub(super) has_exceptions: bool,
}

impl HeaderFlags {
    #[inline]
    pub(super) fn encode(self) -> u8 {
        (self.anchor_mode as u8)
            | (u8::from(self.anchor_wire_compressed) << 2)
            | (u8::from(self.uses_external_seed) << 3)
            | ((self.residual_mode as u8) << 4)
            | (u8::from(self.has_exceptions) << 7)
    }

    pub(super) fn decode(byte: u8) -> Result<Self, CodecError> {
        let anchor_mode = AnchorMode::from_tag(byte & 0x03)?;
        let anchor_wire_compressed = ((byte >> 2) & 1) != 0;
        let uses_external_seed = ((byte >> 3) & 1) != 0;
        let residual_mode = ResidualMode::from_tag((byte >> 4) & 0x07)?;
        let has_exceptions = (byte & 0x80) != 0;

        if has_exceptions
            && !matches!(
                residual_mode,
                ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64
            )
        {
            return Err(CodecError::InvalidHeader);
        }
        if anchor_mode == AnchorMode::Direct && anchor_wire_compressed {
            return Err(CodecError::CorruptBlock {
                detail: "Direct block cannot have compressed anchor payload",
            });
        }
        if anchor_mode == AnchorMode::WholeDictionary && residual_mode != ResidualMode::Empty {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDictionary block must have Empty residual mode",
            });
        }
        if uses_external_seed && !anchor_wire_compressed && residual_mode != ResidualMode::Symbol {
            return Err(CodecError::CorruptBlock {
                detail: "external seed flag set on block that does not use SymbolTable",
            });
        }
        Ok(Self {
            anchor_mode,
            anchor_wire_compressed,
            uses_external_seed,
            residual_mode,
            has_exceptions,
        })
    }

    #[inline]
    pub(super) const fn needs_symbol_table(self) -> bool {
        self.anchor_wire_compressed || matches!(self.residual_mode, ResidualMode::Symbol)
    }
}

/// Decoded and verified 11-byte `FRSE` block header plus CRC32C-stripped body slice.
#[derive(Debug, Clone, Copy)]
pub(super) struct ParsedHeader<'a> {
    pub(super) flags: HeaderFlags,
    pub(super) num_rows: u32,
    pub(super) has_nulls: bool,
    pub(super) has_checksum: bool,
    pub(super) anchor_front_coded: bool,
    /// Slice covering the entire block *excluding* any trailing 4-byte CRC32C checksum.
    pub(super) body: &'a [u8],
}

/// Parse the 11-byte `FRSE` header and strip any trailing 4-byte checksum slice without verifying
/// CRC32C.
pub(super) fn parse_header(buf: &[u8]) -> Result<ParsedHeader<'_>, CodecError> {
    if buf.len() < WIRE_HEADER_BYTES || buf[0..4] != WIRE_MAGIC {
        return Err(CodecError::InvalidHeader);
    }
    if buf[4] != WIRE_VERSION {
        return Err(CodecError::InvalidHeader);
    }
    let flags = HeaderFlags::decode(buf[5])?;
    let ext_flags = buf[6];
    if (ext_flags & !EXT_KNOWN_MASK) != 0 {
        return Err(CodecError::InvalidHeader);
    }
    let num_rows = u32::from_le_bytes([buf[7], buf[8], buf[9], buf[10]]);
    let has_nulls = (ext_flags & EXT_HAS_NULLS) != 0;
    let has_checksum = (ext_flags & EXT_HAS_CHECKSUM) != 0;
    let anchor_front_coded = (ext_flags & EXT_ANCHOR_FRONT_CODED) != 0;
    if anchor_front_coded && flags.anchor_mode != AnchorMode::WholeDictionary {
        return Err(CodecError::CorruptBlock {
            detail: "EXT_ANCHOR_FRONT_CODED flag is only valid for WholeDictionary blocks",
        });
    }

    let body = if has_checksum {
        if buf.len() < WIRE_CHECKSUMMED_BYTES_MIN {
            return Err(CodecError::Truncated {
                expected: WIRE_CHECKSUMMED_BYTES_MIN as u64,
                actual: buf.len() as u64,
            });
        }
        &buf[..buf.len() - WIRE_CHECKSUM_BYTES]
    } else {
        buf
    };

    Ok(ParsedHeader {
        flags,
        num_rows,
        has_nulls,
        has_checksum,
        anchor_front_coded,
        body,
    })
}

/// Parse the 11-byte `FRSE` header and verify any trailing CRC32C checksum.
pub(super) fn parse_header_and_verify_checksum(buf: &[u8]) -> Result<ParsedHeader<'_>, CodecError> {
    let header = parse_header(buf)?;
    if header.has_checksum {
        let split = header.body.len();
        let expected =
            u32::from_le_bytes([buf[split], buf[split + 1], buf[split + 2], buf[split + 3]]);
        let actual = crc32c(header.body);
        if actual != expected {
            return Err(CodecError::ChecksumMismatch { expected, actual });
        }
    }
    Ok(header)
}

/// Validate and count nulls in a borrowed canonical validity bitmap slice.
pub(super) fn validate_borrowed_validity(raw: &[u8], num_rows: usize) -> Result<usize, CodecError> {
    assert_eq!(
        raw.len(),
        num_rows.div_ceil(8),
        "callers borrow exactly ceil(num_rows / 8) validity bytes"
    );
    if num_rows == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "EXT_HAS_NULLS flag set on empty block",
        });
    }
    let tail_bits = num_rows & BYTE_BIT_MASK;
    if tail_bits != 0 {
        let last_byte = raw[raw.len() - 1];
        if (last_byte >> tail_bits) != 0 {
            return Err(CodecError::CorruptBlock {
                detail: "non-zero trailing padding bits in validity bitmap",
            });
        }
    }
    let valid_ones: usize = raw.iter().map(|byte| byte.count_ones() as usize).sum();
    let null_count = num_rows - valid_ones;
    if null_count == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "EXT_HAS_NULLS flag set on block with zero NULL rows",
        });
    }
    Ok(null_count)
}

/// Verify the optional CRC32C integrity checksum of a raw `FRSE` block buffer without
/// deserializing it.
///
/// Returns `Ok(true)` if the block carries a checksum and it matches, `Ok(false)` if the block
/// was encoded without a checksum (`CodecConfig::checksum == false`), or an error on invalid
/// header, truncation, or [`CodecError::ChecksumMismatch`].
pub fn verify_block_checksum(bytes: &[u8]) -> Result<bool, CodecError> {
    let header = parse_header_and_verify_checksum(bytes)?;
    Ok(header.has_checksum)
}

impl FrseBlock {
    /// Serialize this block into an exact, self-contained `FRSE` wire byte vector.
    ///
    /// Guaranteed invariant: `self.to_bytes().len() == self.compressed_bytes()`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(u64_to_usize(self.wire_len));
        self.write_wire_body(&mut out);
        if self.has_checksum {
            let checksum = crc32c(&out);
            out.extend_from_slice(&checksum.to_le_bytes());
        }
        assert_eq!(
            out.len() as u64,
            self.wire_len,
            "to_bytes and compressed_bytes run the same write_wire_body"
        );
        out
    }

    pub(super) fn compute_wire_len(&self) -> u64 {
        let mut sink = CountingSink::default();
        self.write_wire_body(&mut sink);
        sink.written_bytes()
            + if self.has_checksum {
                WIRE_CHECKSUM_BYTES as u64
            } else {
                0
            }
    }

    fn write_wire_body(&self, out: &mut impl WireSink) {
        let (anchor_wire_compressed, has_exceptions) = match &self.data {
            BlockData::WholeDictionary { anchors, .. } => (anchors.is_wire_compressed(), false),
            BlockData::Framed {
                prefix, residuals, ..
            } => (
                prefix
                    .as_ref()
                    .is_some_and(|frame| frame.anchors.is_wire_compressed()),
                residuals.exceptions().is_some(),
            ),
        };
        let flags = HeaderFlags {
            anchor_mode: self.anchor_mode(),
            anchor_wire_compressed,
            uses_external_seed: self.external_seed_fingerprint.is_some(),
            residual_mode: self.residual_mode(),
            has_exceptions,
        };
        let mut ext_flags = 0u8;
        if self.validity.is_some() {
            ext_flags |= EXT_HAS_NULLS;
        }
        if self.has_checksum {
            ext_flags |= EXT_HAS_CHECKSUM;
        }
        if matches!(
            &self.data,
            BlockData::WholeDictionary { anchors, .. } if anchors.is_front_coded()
        ) {
            ext_flags |= EXT_ANCHOR_FRONT_CODED;
        }

        out.extend_bytes(&WIRE_MAGIC);
        out.push_byte(WIRE_VERSION);
        out.push_byte(flags.encode());
        out.push_byte(ext_flags);
        out.write_u32_le(self.num_rows);

        // 0. Optional validity bitmap (`ceil(num_rows / 8)` bytes, Arrow LSB-first).
        if let Some(validity_bytes) = &self.validity {
            out.extend_bytes(validity_bytes);
        }

        // 1. Symbol dictionary (external 16B u128 fingerprint or inline SymbolTable when needed).
        if let Some(fingerprint) = self.external_seed_fingerprint {
            out.write_u128_le(fingerprint);
        } else if flags.needs_symbol_table() {
            self.symbol_table
                .as_ref()
                .expect("a block whose modes need a symbol table is always built with one")
                .write_wire(out);
        }

        // 2. Residual metadata (`Alphabet16` / `SkeletonTemplate` / `Alphabet64`).
        if let BlockData::Framed {
            residuals: ResidualData::Radix(radix),
            ..
        } = &self.data
        {
            match radix {
                RadixResidual::SkeletonNibble16(SkeletonResidual {
                    alphabet, skeleton, ..
                }) => {
                    alphabet.write_wire(out);
                    skeleton.write_wire(out);
                }
                RadixResidual::Nibble16(PackedResidual { alphabet, .. }) => {
                    alphabet.write_wire(out)
                }
                RadixResidual::Radix64(PackedResidual { alphabet, .. }) => alphabet.write_wire(out),
            }
        }

        // 3. Anchor table + block payload.
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                write_anchor_table(anchors, out);
                ids.write_wire(out);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if let Some(frame) = prefix {
                    write_anchor_table(&frame.anchors, out);
                }
                write_packed_u32_lens(row_out_offsets, out);
                if let Some(frame) = prefix {
                    match &frame.index {
                        PrefixIndex::Stride8 { prefix_lens } => {
                            write_packed_u16_slice(prefix_lens, out);
                        }
                        PrefixIndex::Dictionary { row_anchors } => {
                            out.extend_bytes(row_anchors);
                        }
                    }
                }
                write_residuals_wire(residuals, row_out_offsets, self.num_rows as usize, out);
            }
        }
    }

    /// Deserialize and structurally validate a [`FrseBlock`] from `FRSE` wire bytes produced by
    /// [`FrseBlock::to_bytes`].
    ///
    /// Returns a typed [`CodecError`] on any truncated, corrupted, checksum-mismatched,
    /// inconsistent, trailing, seed-mismatched, limit-exceeded, or non-canonical input without
    /// panicking. Per-row metadata and `MiniBlockIds` allocations scale with the input wire size
    /// (including for `WholeDictionary` blocks with huge constant runs), while materialized anchor
    /// tables (including front-coded `WholeDictionary` dictionaries, which can expand
    /// super-linearly relative to `bytes.len()`) and decoded row payloads are strictly bounded
    /// before allocation by caller-supplied [`DecodeLimits`] in `options`.
    pub fn from_bytes(bytes: &[u8], options: &ReadOptions<'_>) -> Result<Self, CodecError> {
        let header = parse_header_and_verify_checksum(bytes)?;
        let flags = header.flags;
        let limits = options.limits;
        if header.num_rows > limits.rows_max {
            return Err(CodecError::LimitExceeded {
                detail: "num_rows exceeds DecodeLimits::rows_max",
            });
        }
        let num_rows = header.num_rows as usize;
        let decoded_bytes_max = limits.decoded_bytes_max as usize;

        let mut reader = WireReader::new(header.body);
        let _header_bytes = reader.read_bytes(WIRE_HEADER_BYTES)?;

        // 0. Optional validity bitmap.
        let (validity, null_count) = if header.has_nulls {
            let raw_validity = reader.read_bytes(num_rows.div_ceil(8))?;
            let count = validate_borrowed_validity(raw_validity, num_rows)?;
            (Some(raw_validity.to_vec()), count)
        } else {
            (None, 0)
        };
        assert!(
            null_count <= num_rows,
            "the validity bitmap holds one bit per row"
        );
        let validity_ref = validity.as_deref();

        // 1. Symbol dictionary or external 128-bit seed verification.
        let (symbol_table, external_seed_fingerprint) =
            read_symbol_table_or_seed(&mut reader, flags, options.external_seed)?;

        // 2. Residual metadata.
        let radix_header = RadixWireHeader::read_wire(&mut reader, flags.residual_mode)?;

        // 3. Anchor table (`WholeDictionary` / `Stride8Prefix` / `PrefixDictionary`).
        let anchors = if flags.anchor_mode != AnchorMode::Direct {
            Some(read_anchor_table(
                &mut reader,
                flags.anchor_mode,
                num_rows,
                flags.anchor_wire_compressed,
                header.anchor_front_coded,
                decoded_bytes_max,
                symbol_table.as_deref(),
            )?)
        } else {
            None
        };

        // 4a. WholeDictionary path: O(wire_len) memory via `group_out_offsets` (no per-row arrays).
        if flags.anchor_mode == AnchorMode::WholeDictionary {
            let Some(anchors) = anchors else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing WholeDictionary anchor table",
                });
            };
            let (ids, group_out_offsets, total_raw_bytes) = read_whole_dictionary_body(
                reader,
                &anchors,
                num_rows,
                validity_ref,
                decoded_bytes_max,
            )?;
            let block = Self {
                num_rows: header.num_rows,
                total_raw_bytes,
                validity,
                null_count: narrow(null_count),
                has_checksum: header.has_checksum,
                zone_map: OnceLock::new(),
                symbol_table,
                external_seed_fingerprint,
                data: BlockData::WholeDictionary {
                    anchors,
                    ids,
                    group_out_offsets,
                },
                wire_len: bytes.len() as u64,
            };
            // Debug-only: `compute_wire_len` re-walks the whole block (O(wire bytes)), which
            // would double the cost of every parse. `to_bytes` asserts the write-side pair.
            debug_assert_eq!(block.compute_wire_len(), bytes.len() as u64);
            return Ok(block);
        }

        // 4b. Framed path (`Stride8Prefix`, `PrefixDictionary`, or `Direct`).
        let (data, total_raw_bytes) = read_framed_body(
            reader,
            header,
            anchors,
            validity_ref,
            symbol_table.as_ref(),
            radix_header,
            decoded_bytes_max,
        )?;
        let block = Self {
            num_rows: header.num_rows,
            total_raw_bytes,
            validity,
            null_count: narrow(null_count),
            has_checksum: header.has_checksum,
            zone_map: OnceLock::new(),
            symbol_table,
            external_seed_fingerprint,
            data,
            wire_len: bytes.len() as u64,
        };
        // Debug-only: `compute_wire_len` re-walks the whole block (O(wire bytes)), which would
        // double the cost of every parse. `to_bytes` asserts the write-side pair.
        debug_assert_eq!(block.compute_wire_len(), bytes.len() as u64);
        Ok(block)
    }
}

/// Mutually exclusive radix residual metadata parsed from the block header section before the
/// residual stream itself is read.
enum RadixWireHeader {
    None,
    Nibble16(Box<Alphabet16>),
    SkeletonNibble16 {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
    },
    Radix64(Box<Alphabet64>),
}

impl RadixWireHeader {
    fn read_wire(reader: &mut WireReader<'_>, mode: ResidualMode) -> Result<Self, CodecError> {
        match mode {
            ResidualMode::Nibble16 => Ok(Self::Nibble16(Box::new(Alphabet16::read_wire(reader)?))),
            ResidualMode::SkeletonNibble16 => {
                let alphabet = Box::new(Alphabet16::read_wire(reader)?);
                let skeleton = Box::new(SkeletonTemplate::read_wire(reader)?);
                Ok(Self::SkeletonNibble16 { alphabet, skeleton })
            }
            ResidualMode::Radix64 => Ok(Self::Radix64(Box::new(Alphabet64::read_wire(reader)?))),
            ResidualMode::Empty | ResidualMode::Symbol | ResidualMode::Raw => Ok(Self::None),
        }
    }
}

/// Borrowed framed block row layout passed through residual deserialization and validation.
#[derive(Clone, Copy)]
struct FramedLayout<'a> {
    num_rows: u32,
    validity: Option<&'a [u8]>,
    row_out_offsets: &'a [u32],
    prefix: Option<&'a PrefixFrame>,
}

impl FramedLayout<'_> {
    #[inline(always)]
    const fn num_rows(&self) -> usize {
        self.num_rows as usize
    }

    #[inline(always)]
    fn residual_len(&self, row_idx: usize) -> usize {
        let prefix_len = self.prefix.map_or(0, |frame| frame.prefix_len(row_idx));
        let total_len = row_len(self.row_out_offsets, row_idx);
        assert!(
            prefix_len <= total_len,
            "read_prefix_frame rejects a prefix longer than its row"
        );
        total_len - prefix_len
    }
}

fn read_framed_body(
    mut reader: WireReader<'_>,
    header: ParsedHeader<'_>,
    anchors: Option<AnchorTable>,
    validity_ref: Option<&[u8]>,
    symbol_table: Option<&Arc<SymbolTable>>,
    radix_header: RadixWireHeader,
    decoded_bytes_max: usize,
) -> Result<(BlockData, u32), CodecError> {
    let flags = header.flags;
    let num_rows = header.num_rows as usize;
    let row_out_offsets = read_packed_u32_lens(&mut reader, num_rows)?;
    let total_raw_bytes = row_out_offsets[num_rows];
    if total_raw_bytes as usize > decoded_bytes_max {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds DecodeLimits::decoded_bytes_max",
        });
    }
    if let Some(validity_bytes) = validity_ref {
        for row_idx in 0..num_rows {
            if !is_valid_bit(Some(validity_bytes), row_idx)
                && row_len(&row_out_offsets, row_idx) != 0
            {
                return Err(CodecError::CorruptBlock {
                    detail: "NULL row has non-zero uncompressed length",
                });
            }
        }
    }
    let prefix = read_prefix_frame(
        &mut reader,
        flags.anchor_mode,
        anchors,
        num_rows,
        validity_ref,
        &row_out_offsets,
    )?;
    let layout = FramedLayout {
        num_rows: narrow(num_rows),
        validity: validity_ref,
        row_out_offsets: &row_out_offsets,
        prefix: prefix.as_ref(),
    };
    let residuals = read_residuals(&mut reader, flags, layout, symbol_table, radix_header)?;
    reader.finish()?;
    Ok((
        BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        },
        total_raw_bytes,
    ))
}

fn write_residuals_wire(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    num_rows: usize,
    out: &mut impl WireSink,
) {
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            write_packed_u32_lens(token_offsets, out);
            let raw_len = symbol_table.payload_byte_len(token_offsets[num_rows] as usize);
            out.write_u32_le(narrow(raw_len));
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::Radix(radix) => {
            if let Some(exc) = radix.exceptions() {
                exc.write_wire(out);
            }
            let (raw_len, payload) = match radix {
                RadixResidual::SkeletonNibble16(SkeletonResidual {
                    skeleton,
                    offsets,
                    payload,
                    ..
                }) => {
                    let raw_len = match offsets {
                        Some(row_offsets) => row_offsets[num_rows] as usize,
                        None => num_rows * usize::from(skeleton.variable_len).div_ceil(2),
                    };
                    (raw_len, payload.as_slice())
                }
                RadixResidual::Nibble16(PackedResidual {
                    offsets, payload, ..
                })
                | RadixResidual::Radix64(PackedResidual {
                    offsets, payload, ..
                }) => (offsets[num_rows] as usize, payload.as_slice()),
            };
            out.write_u32_le(narrow(raw_len));
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::Raw { offsets, payload } => {
            let raw_len = offsets
                .as_deref()
                .map_or(row_out_offsets[num_rows], |row_offsets| {
                    row_offsets[num_rows]
                }) as usize;
            out.write_u32_le(narrow(raw_len));
            out.extend_bytes(&payload[..raw_len]);
        }
    }
}

fn read_symbol_table_or_seed(
    reader: &mut WireReader<'_>,
    flags: HeaderFlags,
    external_seed: Option<&SeedDictionary>,
) -> Result<(Option<Arc<SymbolTable>>, Option<u128>), CodecError> {
    if flags.uses_external_seed {
        let expected_fingerprint = reader.read_u128_le()?;
        let Some(seed) = external_seed else {
            return Err(CodecError::MissingExternalSeed);
        };
        if seed.fingerprint() != expected_fingerprint {
            return Err(CodecError::SeedMismatch {
                expected: expected_fingerprint,
                actual: seed.fingerprint(),
            });
        }
        Ok((
            Some(Arc::clone(&seed.symbol_table)),
            Some(expected_fingerprint),
        ))
    } else if flags.needs_symbol_table() {
        let symbol_table = SymbolTable::read_wire(reader)?;
        if symbol_table.symbol_count == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "SymbolTable required by header flags is empty",
            });
        }
        Ok((Some(Arc::new(symbol_table)), None))
    } else {
        Ok((None, None))
    }
}

fn read_whole_dictionary_body(
    mut reader: WireReader<'_>,
    anchors: &AnchorTable,
    num_rows: usize,
    validity_ref: Option<&[u8]>,
    decoded_bytes_max: usize,
) -> Result<(MiniBlockIds, Vec<u32>, u32), CodecError> {
    let anchor_count = anchors.count();
    let ids = MiniBlockIds::read_wire(&mut reader, num_rows, anchor_count)?;
    reader.finish()?;

    let group_count = ids.group_count();
    let group_cap = group_count.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "WholeDictionary group count overflow",
    })?;
    let mut group_out_offsets = Vec::with_capacity(group_cap);
    group_out_offsets.push(0u32);
    let mut running_total = 0u32;
    let mut group_buf = [0u32; MINI_BLOCK_ROWS];
    for group_idx in 0..group_count {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let valid_mask = validity_word(validity_ref, group_idx, num_rows);
        let all_valid_mask = if count == MINI_BLOCK_ROWS {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) => {
                let anchor_len =
                    anchors.offsets[const_id as usize + 1] - anchors.offsets[const_id as usize];
                if valid_mask != all_valid_mask && anchor_len != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "WholeDictionary NULL row points to non-empty anchor",
                    });
                }
                let group_bytes =
                    anchor_len
                        .checked_mul(narrow(count))
                        .ok_or(CodecError::CorruptBlock {
                            detail: "WholeDictionary total uncompressed length overflow",
                        })?;
                running_total =
                    running_total
                        .checked_add(group_bytes)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "WholeDictionary total uncompressed length overflow",
                        })?;
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let base_len =
                    anchors.offsets[base_id as usize + 1] - anchors.offsets[base_id as usize];
                let null_mask = all_valid_mask & !valid_mask;
                if (null_mask & !exception_mask) != 0 && base_len != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "WholeDictionary NULL row points to non-empty anchor",
                    });
                }
                let exc_count = exception_mask.count_ones() as usize;
                let base_bytes = base_len.checked_mul(narrow(count - exc_count)).ok_or(
                    CodecError::CorruptBlock {
                        detail: "WholeDictionary total uncompressed length overflow",
                    },
                )?;
                running_total =
                    running_total
                        .checked_add(base_bytes)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "WholeDictionary total uncompressed length overflow",
                        })?;
                ids.unpack_sparse_exceptions(group_idx, exc_count, &mut group_buf);
                let mut mask = exception_mask;
                let mut exc_idx = 0usize;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    let anchor_id = group_buf[exc_idx];
                    let anchor_len = anchors.offsets[anchor_id as usize + 1]
                        - anchors.offsets[anchor_id as usize];
                    if ((valid_mask >> lane) & 1) == 0 && anchor_len != 0 {
                        return Err(CodecError::CorruptBlock {
                            detail: "WholeDictionary NULL row points to non-empty anchor",
                        });
                    }
                    running_total =
                        running_total
                            .checked_add(anchor_len)
                            .ok_or(CodecError::CorruptBlock {
                                detail: "WholeDictionary total uncompressed length overflow",
                            })?;
                    exc_idx += 1;
                    mask &= mask - 1;
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(group_idx, count, &mut group_buf);
                for (lane, &anchor_id) in group_buf.iter().enumerate().take(count) {
                    let anchor_len = anchors.offsets[anchor_id as usize + 1]
                        - anchors.offsets[anchor_id as usize];
                    if ((valid_mask >> lane) & 1) == 0 && anchor_len != 0 {
                        return Err(CodecError::CorruptBlock {
                            detail: "WholeDictionary NULL row points to non-empty anchor",
                        });
                    }
                    running_total =
                        running_total
                            .checked_add(anchor_len)
                            .ok_or(CodecError::CorruptBlock {
                                detail: "WholeDictionary total uncompressed length overflow",
                            })?;
                }
            }
        }
        if (running_total as usize) > decoded_bytes_max {
            return Err(CodecError::LimitExceeded {
                detail: "decoded size exceeds DecodeLimits::decoded_bytes_max",
            });
        }
        group_out_offsets.push(running_total);
    }
    Ok((ids, group_out_offsets, running_total))
}

fn read_prefix_frame(
    reader: &mut WireReader<'_>,
    anchor_mode: AnchorMode,
    anchors: Option<AnchorTable>,
    num_rows: usize,
    validity_ref: Option<&[u8]>,
    row_out_offsets: &[u32],
) -> Result<Option<PrefixFrame>, CodecError> {
    match anchor_mode {
        AnchorMode::Stride8Prefix => {
            let Some(anchors) = anchors else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing Stride8Prefix anchor table",
                });
            };
            let prefix_lens = read_packed_u16_slice(reader, num_rows)?;
            for (row_idx, &raw_prefix_len) in prefix_lens.iter().enumerate() {
                let prefix_len = usize::from(raw_prefix_len);
                let anchor_len = anchors.len_of(row_idx >> STRIDE8_ROW_SHIFT);
                if prefix_len > row_len(row_out_offsets, row_idx) || prefix_len > anchor_len {
                    return Err(CodecError::CorruptBlock {
                        detail: "Stride8Prefix row prefix length exceeds row or anchor length",
                    });
                }
            }
            Ok(Some(PrefixFrame {
                anchors,
                index: PrefixIndex::Stride8 { prefix_lens },
            }))
        }
        AnchorMode::PrefixDictionary => {
            let Some(anchors) = anchors else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing PrefixDictionary anchor table",
                });
            };
            let row_anchors = reader.read_bytes(num_rows)?.to_vec();
            let anchor_count = anchors.count();
            for (row_idx, &raw_anchor_id) in row_anchors.iter().enumerate() {
                let anchor_id = usize::from(raw_anchor_id);
                if anchor_id >= anchor_count {
                    return Err(CodecError::CorruptBlock {
                        detail: "PrefixDictionary row anchor ID out of bounds",
                    });
                }
                if !is_valid_bit(validity_ref, row_idx) && anchor_id != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "PrefixDictionary NULL row must reference anchor 0",
                    });
                }
                if anchors.len_of(anchor_id) > row_len(row_out_offsets, row_idx) {
                    return Err(CodecError::CorruptBlock {
                        detail: "PrefixDictionary row prefix length exceeds row length",
                    });
                }
            }
            Ok(Some(PrefixFrame {
                anchors,
                index: PrefixIndex::Dictionary { row_anchors },
            }))
        }
        AnchorMode::Direct => Ok(None),
        AnchorMode::WholeDictionary => {
            unreachable!("from_bytes takes the WholeDictionary path before reading a prefix frame")
        }
    }
}

fn write_anchor_table(anchors: &AnchorTable, out: &mut impl WireSink) {
    let count = anchors.count();
    out.write_u32_le(narrow(count));
    write_packed_u32_lens(&anchors.offsets, out);
    if let Some(lcp_wire) = &anchors.front_coded_lcp_wire {
        out.extend_bytes(lcp_wire);
        if let Some(compressed) = &anchors.wire_compressed {
            out.write_u32_le(narrow(compressed.len()));
            out.extend_bytes(compressed);
        } else {
            // The LCP stream was produced by the encoder (or validated by the wire reader), so
            // failing to re-read it is a programmer error, not bad input.
            const LCP_VALID: &str = "front-coded LCP stream was produced or validated in-crate";
            // `D` anchors have `D - 1` adjacent LCPs; an empty table has none.
            let lcp_count = count.saturating_sub(1);
            let mut lcp_reader = WireReader::new(lcp_wire);
            let lcps =
                BorrowedPackedU32::borrow(&mut lcp_reader, narrow(lcp_count)).expect(LCP_VALID);
            let total_lcp = lcps.sum().expect(LCP_VALID) as usize;
            let raw_anchor_bytes = anchors.offsets[count] as usize;
            let suffix_bytes = raw_anchor_bytes - total_lcp;
            out.write_u32_le(narrow(suffix_bytes));
            if out.is_counting() {
                out.skip_bytes(suffix_bytes);
            } else if count > 0 {
                out.extend_bytes(anchors.slice(0));
                let mut anchor_idx = 1usize;
                lcps.for_each_group(|group| {
                    for &shared in group {
                        out.extend_bytes(&anchors.slice(anchor_idx)[shared as usize..]);
                        anchor_idx += 1;
                    }
                })
                .expect(LCP_VALID);
                assert_eq!(
                    anchor_idx, count,
                    "front-coding writes one suffix per anchor"
                );
            }
        }
        return;
    }
    let wire = anchors.raw_wire_bytes();
    out.write_u32_le(narrow(wire.len()));
    out.extend_bytes(wire);
}

/// Validate that `WholeDictionary` anchors are strictly sorted in unsigned byte lexicographic
/// order (proving uniqueness and enabling `O(log D)` queries) and compute `max_len` in zero
/// auxiliary memory.
fn validate_whole_dictionary_sorted(
    data: &[u8],
    offsets: &[u32],
    anchor_count: usize,
) -> Result<usize, CodecError> {
    if anchor_count == 0 {
        return Ok(0);
    }
    let anchor_slice =
        |idx: usize| -> &[u8] { &data[offsets[idx] as usize..offsets[idx + 1] as usize] };
    let mut prev = anchor_slice(0);
    let mut max_len = prev.len();
    for anchor_id in 1..anchor_count {
        let current = anchor_slice(anchor_id);
        if prev >= current {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDictionary anchor table is not strictly sorted",
            });
        }
        max_len = max_len.max(current.len());
        prev = current;
    }
    Ok(max_len)
}

/// Reconstruct a flat [`AnchorTable`] from front-coded `WholeDictionary` wire bytes in a single
/// linear pass, enforcing `decoded_bytes_max` before allocation and verifying canonical strict
/// lexicographic ordering + exact LCP lengths in `O(1)` per anchor.
fn read_front_coded_anchor_table(
    reader: &mut WireReader<'_>,
    anchor_count: usize,
    offsets: Vec<u32>,
    wire_compressed: bool,
    decoded_bytes_max: usize,
    symbol_table: Option<&SymbolTable>,
) -> Result<AnchorTable, CodecError> {
    assert!(
        anchor_count >= 2,
        "read_anchor_table rejects front-coded tables with fewer than 2 anchors"
    );
    assert_eq!(
        offsets.len(),
        anchor_count + 1,
        "anchor offsets hold a leading 0 plus one end per anchor"
    );
    let raw_anchor_bytes = offsets[anchor_count] as usize;
    if raw_anchor_bytes > decoded_bytes_max {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds DecodeLimits::decoded_bytes_max",
        });
    }
    let (lcp_lens, lcp_raw_wire) = read_packed_u32_slice_with_raw(reader, anchor_count - 1)?;
    let mut total_suffix_bytes = offsets[1] as usize;
    for anchor_id in 1..anchor_count {
        let prev_len = (offsets[anchor_id] - offsets[anchor_id - 1]) as usize;
        let cur_len = (offsets[anchor_id + 1] - offsets[anchor_id]) as usize;
        let shared = lcp_lens[anchor_id - 1] as usize;
        if shared > prev_len || shared > cur_len {
            return Err(CodecError::CorruptBlock {
                detail: "front-coded anchor LCP exceeds anchor length",
            });
        }
        total_suffix_bytes =
            total_suffix_bytes
                .checked_add(cur_len - shared)
                .ok_or(CodecError::CorruptBlock {
                    detail: "front-coded anchor suffix length overflow",
                })?;
    }

    let wire_len = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wire_len)?;

    let mut decoded_suffixes = Vec::new();
    let (suffix_src, wire_compressed_buf) = if wire_compressed {
        let Some(symbol_table) = symbol_table else {
            return Err(CodecError::CorruptBlock {
                detail: "compressed anchor payload missing SymbolTable",
            });
        };
        if (total_suffix_bytes as u64) > symbol_table.decoded_bytes_max(wire_len) {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        let suf_padded = total_suffix_bytes
            .checked_add(DECODE_BUFFER_PADDING as usize)
            .ok_or(CodecError::CorruptBlock {
                detail: "anchor table length overflow",
            })?;
        decoded_suffixes.resize(suf_padded, 0);
        symbol_table.decode_checked(raw_wire, total_suffix_bytes, &mut decoded_suffixes)?;
        (
            &decoded_suffixes[..total_suffix_bytes],
            Some(raw_wire.to_vec()),
        )
    } else {
        if wire_len != total_suffix_bytes {
            return Err(CodecError::CorruptBlock {
                detail: "uncompressed anchor payload length mismatch",
            });
        }
        (raw_wire, None)
    };

    let padded = raw_anchor_bytes
        .checked_add(DECODE_BUFFER_PADDING as usize)
        .ok_or(CodecError::CorruptBlock {
            detail: "anchor table length overflow",
        })?;
    let mut data = vec![0u8; padded];

    let len0 = offsets[1] as usize;
    data[..len0].copy_from_slice(&suffix_src[..len0]);
    let mut suf_pos = len0;
    let mut max_len = len0;

    for anchor_id in 1..anchor_count {
        let prev_start = offsets[anchor_id - 1] as usize;
        let prev_end = offsets[anchor_id] as usize;
        let cur_start = prev_end;
        let cur_end = offsets[anchor_id + 1] as usize;
        let prev_len = prev_end - prev_start;
        let cur_len = cur_end - cur_start;
        let shared = lcp_lens[anchor_id - 1] as usize;
        let suf_len = cur_len - shared;
        let suf = &suffix_src[suf_pos..suf_pos + suf_len];
        suf_pos += suf_len;

        // Canonical strict order check in O(1):
        // - If `suf_len == 0`, then `cur <= prev` (duplicate or shorter prefix).
        // - If `shared < prev_len`, then `prev[shared] < suf[0]` simultaneously proves `prev < cur`
        //   and proves `shared` is the exact longest common prefix (rejecting forged shorter LCPs).
        if suf_len == 0 || (shared < prev_len && data[prev_start + shared] >= suf[0]) {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDictionary anchor table is not canonically strictly sorted",
            });
        }

        data.copy_within(prev_start..prev_start + shared, cur_start);
        data[cur_start + shared..cur_end].copy_from_slice(suf);
        max_len = max_len.max(cur_len);
    }

    let front_coded_lcp_wire = lcp_raw_wire.to_vec();

    Ok(AnchorTable {
        data,
        offsets,
        hashes: OnceLock::new(),
        wire_compressed: wire_compressed_buf,
        front_coded_lcp_wire: Some(front_coded_lcp_wire),
        max_len: narrow(max_len),
    })
}

pub(super) fn read_anchor_table(
    reader: &mut WireReader<'_>,
    anchor_mode: AnchorMode,
    num_rows: usize,
    wire_compressed: bool,
    front_coded: bool,
    decoded_bytes_max: usize,
    symbol_table: Option<&SymbolTable>,
) -> Result<AnchorTable, CodecError> {
    let anchor_count = reader.read_u32_le()? as usize;
    // Validate structural anchor counts BEFORE reading offsets or allocating/decompressing data.
    match anchor_mode {
        AnchorMode::WholeDictionary => {
            if num_rows > 0 && anchor_count == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDictionary block has rows but zero anchors",
                });
            }
            if front_coded && anchor_count < 2 {
                return Err(CodecError::CorruptBlock {
                    detail: "front-coded anchor table requires at least 2 anchors",
                });
            }
        }
        AnchorMode::Stride8Prefix => {
            if anchor_count != num_rows.div_ceil(STRIDE8_ROWS) {
                return Err(CodecError::CorruptBlock {
                    detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
                });
            }
        }
        AnchorMode::PrefixDictionary => {
            if anchor_count == 0 || anchor_count > PREFIX_DICTIONARY_PREFIXES_MAX + 1 {
                return Err(CodecError::CorruptBlock {
                    detail: "PrefixDictionary anchor count must be in 1..=256",
                });
            }
        }
        AnchorMode::Direct => unreachable!("from_bytes reads no anchor table for Direct blocks"),
    }

    let offsets = read_packed_u32_lens(reader, anchor_count)?;
    if anchor_mode == AnchorMode::PrefixDictionary && offsets[1] != 0 {
        return Err(CodecError::CorruptBlock {
            detail: "PrefixDictionary anchor 0 must be the empty prefix",
        });
    }
    if front_coded {
        return read_front_coded_anchor_table(
            reader,
            anchor_count,
            offsets,
            wire_compressed,
            decoded_bytes_max,
            symbol_table,
        );
    }

    let wire_len = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wire_len)?;
    let raw_anchor_bytes = offsets[anchor_count] as usize;
    if raw_anchor_bytes > decoded_bytes_max {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds DecodeLimits::decoded_bytes_max",
        });
    }

    let (data, wire_compressed_buf) = if wire_compressed {
        let Some(symbol_table) = symbol_table else {
            return Err(CodecError::CorruptBlock {
                detail: "compressed anchor payload missing SymbolTable",
            });
        };
        if (raw_anchor_bytes as u64) > symbol_table.decoded_bytes_max(wire_len) {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        let padded = raw_anchor_bytes
            .checked_add(DECODE_BUFFER_PADDING as usize)
            .ok_or(CodecError::CorruptBlock {
                detail: "anchor table length overflow",
            })?;
        let mut buf = vec![0u8; padded];
        symbol_table.decode_checked(raw_wire, raw_anchor_bytes, &mut buf)?;
        (buf, Some(raw_wire.to_vec()))
    } else {
        if wire_len != raw_anchor_bytes {
            return Err(CodecError::CorruptBlock {
                detail: "uncompressed anchor payload length mismatch",
            });
        }
        let padded = raw_anchor_bytes
            .checked_add(DECODE_BUFFER_PADDING as usize)
            .ok_or(CodecError::CorruptBlock {
                detail: "anchor table length overflow",
            })?;
        let mut buf = Vec::with_capacity(padded);
        buf.extend_from_slice(raw_wire);
        buf.resize(padded, 0);
        (buf, None)
    };

    let max_len = if anchor_mode == AnchorMode::WholeDictionary {
        validate_whole_dictionary_sorted(&data, &offsets, anchor_count)?
    } else {
        // An anchor table with no anchors has a longest anchor of 0 bytes.
        offsets
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) as usize)
            .max()
            .unwrap_or(0)
    };

    Ok(AnchorTable {
        data,
        offsets,
        hashes: OnceLock::new(),
        wire_compressed: wire_compressed_buf,
        front_coded_lcp_wire: None,
        max_len: narrow(max_len),
    })
}

/// Lockstep O(1)-per-row helper advancing `exception_cursor` over sorted
/// `RadixExceptions::row_ids`.
#[inline]
fn next_exception_idx(
    exceptions: Option<&RadixExceptions>,
    exception_cursor: &mut usize,
    row_idx: usize,
) -> Option<usize> {
    let exc_table = exceptions?;
    if *exception_cursor < exc_table.row_ids.len()
        && exc_table.row_ids[*exception_cursor] as usize == row_idx
    {
        let current = *exception_cursor;
        *exception_cursor += 1;
        Some(current)
    } else {
        None
    }
}

/// Accumulate per-row packed byte offsets for radix residual modes (`Nibble16`, dirty/nullable
/// `SkeletonNibble16`, `Radix64`), skipping NULL rows (0 packed bytes) and validating each PFOR
/// exception row's byte length inline.
fn accumulate_radix_offsets(
    num_rows: usize,
    validity: Option<&[u8]>,
    exceptions: Option<&RadixExceptions>,
    residual_len: impl Fn(usize) -> usize,
    mut row_packed_len: impl FnMut(usize) -> Result<u32, CodecError>,
) -> Result<(Vec<u32>, usize), CodecError> {
    let offsets_cap = num_rows.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "residual offset count overflow",
    })?;
    let mut offsets = Vec::with_capacity(offsets_cap);
    offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut exception_cursor = 0usize;
    for row_idx in 0..num_rows {
        let is_valid = is_valid_bit(validity, row_idx);
        if let Some(exc_table) = exceptions
            && let Some(exc_idx) =
                next_exception_idx(Some(exc_table), &mut exception_cursor, row_idx)
        {
            if !is_valid {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception cannot reference a NULL row",
                });
            }
            if exc_table.len_of(exc_idx) != residual_len(row_idx) {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception byte length does not match row residual length",
                });
            }
            offsets.push(running_offset);
            continue;
        }
        if !is_valid {
            offsets.push(running_offset);
            continue;
        }
        let packed_len = row_packed_len(row_idx)?;
        running_offset =
            running_offset
                .checked_add(packed_len)
                .ok_or(CodecError::CorruptBlock {
                    detail: "residual payload offset overflow",
                })?;
        offsets.push(running_offset);
    }
    Ok((offsets, running_offset as usize))
}

/// Validate every non-null, non-exception row slice in a radix residual payload against `is_valid`.
fn validate_radix_rows(
    num_rows: usize,
    validity: Option<&[u8]>,
    exceptions: Option<&RadixExceptions>,
    raw_payload: &[u8],
    row_span: impl Fn(usize) -> (usize, usize),
    is_valid_row: impl Fn(usize, &[u8]) -> bool,
    detail: &'static str,
) -> Result<(), CodecError> {
    let mut exception_cursor = 0usize;
    for row_idx in 0..num_rows {
        if next_exception_idx(exceptions, &mut exception_cursor, row_idx).is_some() {
            continue;
        }
        if !is_valid_bit(validity, row_idx) {
            continue;
        }
        let (packed_start, packed_end) = row_span(row_idx);
        if !is_valid_row(row_idx, &raw_payload[packed_start..packed_end]) {
            return Err(CodecError::CorruptBlock { detail });
        }
    }
    Ok(())
}

/// Copy `raw_payload` into a `+RESIDUAL_PADDING_BYTES` zero-padded buffer for SIMD loads.
#[inline]
fn copy_padded_payload(raw_payload: &[u8]) -> Vec<u8> {
    // Cannot overflow: callers pass a payload whose length was read as a `u32`, and `usize` is
    // 64-bit (`config.rs`).
    let padded_len = raw_payload.len() + RESIDUAL_PADDING_BYTES;
    let mut payload = Vec::with_capacity(padded_len);
    payload.extend_from_slice(raw_payload);
    payload.resize(padded_len, 0);
    payload
}

fn read_residual_offsets_and_len(
    reader: &mut WireReader<'_>,
    mode: ResidualMode,
    layout: FramedLayout<'_>,
    exceptions: Option<&RadixExceptions>,
    symbol_table: Option<&Arc<SymbolTable>>,
    radix_header: &RadixWireHeader,
) -> Result<(Option<Vec<u32>>, usize), CodecError> {
    let residual_len = |row_idx: usize| layout.residual_len(row_idx);
    match mode {
        ResidualMode::Symbol => {
            let Some(symbol_table) = symbol_table else {
                return Err(CodecError::CorruptBlock {
                    detail: "Symbol residual mode present without symbol dictionary",
                });
            };
            let offsets = read_packed_u32_lens(reader, layout.num_rows())?;
            let expected =
                symbol_table.checked_payload_byte_len(offsets[layout.num_rows()] as usize)?;
            Ok((Some(offsets), expected))
        }
        ResidualMode::Nibble16 => {
            let (offsets, expected) = accumulate_radix_offsets(
                layout.num_rows(),
                layout.validity,
                exceptions,
                residual_len,
                |row_idx| Ok(narrow::<u32, _>(residual_len(row_idx)).div_ceil(2)),
            )?;
            Ok((Some(offsets), expected))
        }
        ResidualMode::SkeletonNibble16 => {
            let RadixWireHeader::SkeletonNibble16 { skeleton, .. } = radix_header else {
                unreachable!("SkeletonNibble16 always parses SkeletonTemplate header")
            };
            if skeleton.variable_len == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "skeleton template has zero variable positions",
                });
            }
            let skeleton_packed_len = usize::from(skeleton.variable_len).div_ceil(2);
            let total_len = usize::from(skeleton.total_len);
            if exceptions.is_none() && layout.validity.is_none() {
                for row_idx in 0..layout.num_rows() {
                    if residual_len(row_idx) != total_len {
                        return Err(CodecError::CorruptBlock {
                            detail: "SkeletonNibble16 residual length mismatch",
                        });
                    }
                }
                let expected = layout.num_rows().checked_mul(skeleton_packed_len).ok_or(
                    CodecError::CorruptBlock {
                        detail: "residual payload offset overflow",
                    },
                )?;
                Ok((None, expected))
            } else {
                let packed_len_u32: u32 = narrow(skeleton_packed_len);
                let (offsets, expected) = accumulate_radix_offsets(
                    layout.num_rows(),
                    layout.validity,
                    exceptions,
                    residual_len,
                    |row_idx| {
                        if residual_len(row_idx) != total_len {
                            return Err(CodecError::CorruptBlock {
                                detail: "SkeletonNibble16 residual length mismatch",
                            });
                        }
                        Ok(packed_len_u32)
                    },
                )?;
                Ok((Some(offsets), expected))
            }
        }
        ResidualMode::Radix64 => {
            let (offsets, expected) = accumulate_radix_offsets(
                layout.num_rows(),
                layout.validity,
                exceptions,
                residual_len,
                |row_idx| {
                    let bits = (residual_len(row_idx) as u64) * 6;
                    u32::try_from(bits.div_ceil(8)).map_err(|_| CodecError::CorruptBlock {
                        detail: "residual payload offset overflow",
                    })
                },
            )?;
            Ok((Some(offsets), expected))
        }
        ResidualMode::Raw => {
            if layout.prefix.is_none() {
                Ok((None, layout.row_out_offsets[layout.num_rows()] as usize))
            } else {
                let (offsets, expected) = accumulate_radix_offsets(
                    layout.num_rows(),
                    layout.validity,
                    None,
                    residual_len,
                    |row_idx| Ok(narrow(residual_len(row_idx))),
                )?;
                Ok((Some(offsets), expected))
            }
        }
        ResidualMode::Empty => {
            unreachable!("read_residuals returns ResidualData::Empty before reading offsets")
        }
    }
}

fn read_residuals(
    reader: &mut WireReader<'_>,
    flags: HeaderFlags,
    layout: FramedLayout<'_>,
    symbol_table: Option<&Arc<SymbolTable>>,
    radix_header: RadixWireHeader,
) -> Result<ResidualData, CodecError> {
    if flags.residual_mode == ResidualMode::Empty {
        for row_idx in 0..layout.num_rows() {
            if layout.residual_len(row_idx) != 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "Empty residual mode has non-zero residual length",
                });
            }
        }
        return Ok(ResidualData::Empty);
    }

    let exceptions = if flags.has_exceptions {
        Some(Box::new(RadixExceptions::read_wire(
            reader,
            layout.num_rows(),
        )?))
    } else {
        None
    };

    let (offsets_opt, expected_payload_len) = read_residual_offsets_and_len(
        reader,
        flags.residual_mode,
        layout,
        exceptions.as_deref(),
        symbol_table,
        &radix_header,
    )?;

    let payload_len = reader.read_u32_le()? as usize;
    if expected_payload_len != payload_len {
        return Err(CodecError::CorruptBlock {
            detail: "residual payload length does not match sum of row payload lengths",
        });
    }
    let raw_payload = reader.read_bytes(payload_len)?;

    build_validated_residuals(
        flags.residual_mode,
        layout,
        exceptions,
        offsets_opt,
        raw_payload,
        symbol_table,
        radix_header,
    )
}

fn build_validated_residuals(
    mode: ResidualMode,
    layout: FramedLayout<'_>,
    exceptions: Option<Box<RadixExceptions>>,
    offsets_opt: Option<Vec<u32>>,
    raw_payload: &[u8],
    symbol_table: Option<&Arc<SymbolTable>>,
    radix_header: RadixWireHeader,
) -> Result<ResidualData, CodecError> {
    let residual_len = |row_idx: usize| layout.residual_len(row_idx);
    match mode {
        ResidualMode::Symbol => {
            let Some(symbol_table) = symbol_table else {
                return Err(CodecError::CorruptBlock {
                    detail: "Symbol residual mode present without symbol dictionary",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!("read_residual_offsets_and_len always returns this mode's row offsets")
            };
            symbol_table.validate_rows_stream(
                raw_payload,
                &offsets,
                layout.num_rows(),
                residual_len,
            )?;
            Ok(ResidualData::Symbol {
                symbol_table: Arc::clone(symbol_table),
                token_offsets: offsets,
                payload: copy_padded_payload(raw_payload),
            })
        }
        ResidualMode::Nibble16 => {
            let RadixWireHeader::Nibble16(alphabet) = radix_header else {
                unreachable!("Nibble16 always parses Alphabet16 header")
            };
            let Some(offsets) = offsets_opt else {
                unreachable!("read_residual_offsets_and_len always returns this mode's row offsets")
            };
            let digits = alphabet.digits();
            validate_radix_rows(
                layout.num_rows(),
                layout.validity,
                exceptions.as_deref(),
                raw_payload,
                |row_idx| (offsets[row_idx] as usize, offsets[row_idx + 1] as usize),
                |row_idx, compressed| {
                    alphabet.is_canonical(compressed, residual_len(row_idx), digits)
                },
                "Nibble16 payload has out-of-alphabet digit or non-zero padding",
            )?;
            Ok(ResidualData::Radix(RadixResidual::Nibble16(
                PackedResidual {
                    alphabet,
                    offsets,
                    payload: copy_padded_payload(raw_payload),
                    exceptions,
                },
            )))
        }
        ResidualMode::SkeletonNibble16 => {
            let RadixWireHeader::SkeletonNibble16 { alphabet, skeleton } = radix_header else {
                unreachable!("SkeletonNibble16 always parses SkeletonTemplate header")
            };
            let digits = alphabet.digits();
            let variable_len = usize::from(skeleton.variable_len);
            let skeleton_packed_len = variable_len.div_ceil(2);
            validate_radix_rows(
                layout.num_rows(),
                layout.validity,
                exceptions.as_deref(),
                raw_payload,
                |row_idx| skeleton_row_span(offsets_opt.as_deref(), skeleton_packed_len, row_idx),
                |_, compressed| alphabet.is_canonical(compressed, variable_len, digits),
                "SkeletonNibble16 payload has out-of-alphabet digit or non-zero padding",
            )?;
            Ok(ResidualData::Radix(RadixResidual::SkeletonNibble16(
                SkeletonResidual {
                    alphabet,
                    skeleton,
                    offsets: offsets_opt,
                    payload: copy_padded_payload(raw_payload),
                    exceptions,
                },
            )))
        }
        ResidualMode::Radix64 => {
            let RadixWireHeader::Radix64(alphabet) = radix_header else {
                unreachable!("Radix64 always parses Alphabet64 header")
            };
            let Some(offsets) = offsets_opt else {
                unreachable!("read_residual_offsets_and_len always returns this mode's row offsets")
            };
            let digits = alphabet.digits();
            validate_radix_rows(
                layout.num_rows(),
                layout.validity,
                exceptions.as_deref(),
                raw_payload,
                |row_idx| (offsets[row_idx] as usize, offsets[row_idx + 1] as usize),
                |row_idx, compressed| {
                    alphabet.is_canonical(compressed, residual_len(row_idx), digits)
                },
                "Radix64 payload has out-of-alphabet digit or non-zero padding",
            )?;
            Ok(ResidualData::Radix(RadixResidual::Radix64(
                PackedResidual {
                    alphabet,
                    offsets,
                    payload: copy_padded_payload(raw_payload),
                    exceptions,
                },
            )))
        }
        ResidualMode::Raw => Ok(ResidualData::Raw {
            offsets: offsets_opt,
            payload: copy_padded_payload(raw_payload),
        }),
        ResidualMode::Empty => {
            unreachable!("read_residuals returns ResidualData::Empty before reading offsets")
        }
    }
}
