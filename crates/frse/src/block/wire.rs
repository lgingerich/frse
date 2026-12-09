//! Exact `FRSE` wire serialization (`WireSink`), CRC32C integrity verification, and hardened
//! untrusted deserialization.
//!
//! Single-source-of-truth serialization: [`FrseBlock::write_wire_body`] drives both
//! [`FrseBlock::to_bytes`] (`Vec<u8>`) and [`FrseBlock::compute_wire_len`] ([`CountingSink`]),
//! guaranteeing `compressed_bytes() == to_bytes().len()` by construction.

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::{Arc, OnceLock};

use super::{
    AnchorMode, AnchorTable, AnchorWireState, BlockData, DeferredAnchorWire,
    EXT_ANCHOR_FRONT_CODED, EXT_HAS_CHECKSUM, EXT_HAS_NULLS, EXT_KNOWN_MASK, FrseBlock,
    LazyAnchorTable, PREFIX_DICTIONARY_PREFIXES_MAX, PackedResidual, PrefixFrame, PrefixIndex,
    RadixResidual, ResidualData, ResidualMode, STRIDE8_ROW_SHIFT, STRIDE8_ROWS, SkeletonResidual,
    Sorted, Unsorted, WIRE_CHECKSUM_BYTES, WIRE_CHECKSUMMED_BYTES_MIN, WIRE_HEADER_BYTES,
    WIRE_MAGIC, WIRE_VERSION, row_len, skeleton_row_span,
};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds, group_row_count};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, PackedAlphabet, RadixExceptions, SkeletonTemplate,
};
use crate::codecs::symbol::{SeedDictionary, SymbolEncoder, SymbolTable};
use crate::config::{
    BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX, DECODE_BUFFER_PADDING, RESIDUAL_PADDING_BYTES,
};
use crate::errors::CodecError;
use crate::util::bitmap::{
    is_valid_bit, read_validity_wire, validity_word, word_tail_mask, write_validity_wire,
};
use crate::util::bytes::lcp_len;
use crate::util::crc32c::crc32c;
use crate::util::scratch::with_query_scratch;
use crate::util::wire::{
    BorrowedPackedU32, CountingSink, WireReader, WireSink, read_packed_u16_slice,
    read_packed_u32_into, read_packed_u32_lens, write_packed_u16_slice, write_packed_u32_lens,
    write_packed_u32_slice,
};
use crate::util::{narrow, u64_to_usize};

/// Options controlling [`FrseBlock::from_bytes`] and [`FrseBlockRef`](crate::FrseBlockRef)
/// deserialization.
///
/// Bundles an optional external [`SeedDictionary`] with caller-enforced row and decoded-byte
/// ceilings (defaulting to [`BLOCK_ROWS_MAX`] and [`BLOCK_UNCOMPRESSED_BYTES_MAX`]). Supply
/// tighter limits when reading untrusted wire buffers so high-ratio decompression bombs are
/// rejected during parsing with [`CodecError::LimitExceeded`] before large output buffers are
/// allocated.
///
/// ```
/// use frse::{FrseBlock, FrseCodec, ReadOptions};
///
/// let rows: Vec<&[u8]> = vec![b"alpha", b"beta"];
/// let wire = FrseCodec::default().encode(&rows)?.to_bytes();
///
/// let options = ReadOptions::new()
///     .with_rows_max(1 << 20)
///     .with_decoded_bytes_max(64 << 20);
/// let block = FrseBlock::from_bytes(&wire, &options)?;
/// assert_eq!(block.row_count(), 2);
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ReadOptions<'a> {
    pub(crate) external_seed: Option<&'a SeedDictionary>,
    pub(crate) rows_max: u32,
    pub(crate) decoded_bytes_max: u32,
}

impl Default for ReadOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> ReadOptions<'a> {
    /// Construct default read options (no external seed, wire-format ceilings
    /// [`BLOCK_ROWS_MAX`] and [`BLOCK_UNCOMPRESSED_BYTES_MAX`]).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            external_seed: None,
            rows_max: BLOCK_ROWS_MAX,
            decoded_bytes_max: BLOCK_UNCOMPRESSED_BYTES_MAX,
        }
    }

    /// Supply an external [`SeedDictionary`] required to deserialize blocks encoded with that seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: &'a SeedDictionary) -> Self {
        self.external_seed = Some(seed);
        self
    }

    /// Set the maximum row count permitted while deserializing a block.
    #[inline]
    #[must_use]
    pub const fn with_rows_max(mut self, rows_max: u32) -> Self {
        self.rows_max = rows_max;
        self
    }

    /// Set the maximum total uncompressed byte size permitted while deserializing a block.
    #[inline]
    #[must_use]
    pub const fn with_decoded_bytes_max(mut self, decoded_bytes_max: u32) -> Self {
        self.decoded_bytes_max = decoded_bytes_max;
        self
    }

    /// Configured external [`SeedDictionary`], if any.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> Option<&'a SeedDictionary> {
        self.external_seed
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
}

/// Decoded `FRSE` 1-byte header flags.
///
/// Header layout (11 bytes):
/// - `0..4`: magic (`b"FRSE"`)
/// - `4`: wire format version (`WIRE_VERSION = 1`)
/// - `5`: `flags` byte (below)
/// - `6`: `ext_flags` byte (`0x01` = `EXT_HAS_NULLS`, `0x02` = `EXT_HAS_CHECKSUM`,
///   `0x04` = `EXT_ANCHOR_FRONT_CODED`; bits `3..=7` reserved)
/// - `7..11`: `row_count` (`u32` little-endian)
///
/// `flags` bit layout:
/// - `0..=1`: [`AnchorMode`] (`0 = WholeDictionary`, `1 = Stride8Prefix`, `2 = PrefixDictionary`,
///   `3 = Direct`)
/// - `2`: `anchor_wire_compressed`
/// - `3`: `uses_external_seed`
/// - `4..=6`: [`ResidualMode`] (`0..=5`)
/// - `7`: `has_exceptions` (PFOR sparse exception table; valid only for radix residual modes).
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
        // Writer-side pairs of the rejects in `decode`: a block never emits flags its reader
        // refuses.
        if self.has_exceptions {
            assert!(
                matches!(
                    self.residual_mode,
                    ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64
                ),
                "only radix residuals carry a PFOR exception table"
            );
        }
        if self.anchor_mode == AnchorMode::Direct {
            assert!(
                !self.anchor_wire_compressed,
                "a Direct block has no anchor table to compress"
            );
        }
        if self.anchor_mode == AnchorMode::WholeDictionary {
            assert_eq!(
                self.residual_mode,
                ResidualMode::Empty,
                "a WholeDictionary row is its anchor, so it has no residual"
            );
        }
        if self.uses_external_seed {
            assert!(
                self.needs_symbol_table(),
                "an external seed only stands in for a SymbolTable the block uses"
            );
        }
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
        let flags = Self {
            anchor_mode,
            anchor_wire_compressed,
            uses_external_seed,
            residual_mode,
            has_exceptions,
        };

        // Only radix residuals carry PFOR exceptions.
        let radix_residual = matches!(
            residual_mode,
            ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64
        );
        if has_exceptions && !radix_residual {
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
        if uses_external_seed && !flags.needs_symbol_table() {
            return Err(CodecError::CorruptBlock {
                detail: "external seed flag set on block that does not use SymbolTable",
            });
        }
        Ok(flags)
    }

    #[inline]
    pub(super) const fn needs_symbol_table(self) -> bool {
        self.anchor_wire_compressed || matches!(self.residual_mode, ResidualMode::Symbol)
    }
}

/// Type-state marker for a [`ParsedHeader`] whose trailing CRC32C checksum has not yet been
/// verified.
#[derive(Debug, Clone, Copy)]
pub(super) struct Unverified;

/// Type-state marker for a [`ParsedHeader`] whose trailing CRC32C checksum (if present, or
/// required) has been verified.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChecksumVerified;

/// Type-state marker for a [`ParsedHeader`] explicitly marked as integrity-trusted by the caller
/// (e.g. page-cache verified storage pages in `FrseBlockRef::from_bytes_trusted`).
#[derive(Debug, Clone, Copy)]
pub(super) struct Trusted;

/// Marker trait for header states allowed into borrowed page parsing (`ChecksumVerified` or
/// `Trusted`, never `Unverified`).
pub(super) trait IntegrityChecked {
    /// Whether the caller vouches for page integrity (`Trusted`), allowing deserialization to
    /// skip redundant per-row validation passes and use fast SIMD anchor decoding.
    const IS_TRUSTED: bool;
}
impl IntegrityChecked for ChecksumVerified {
    const IS_TRUSTED: bool = false;
}
impl IntegrityChecked for Trusted {
    const IS_TRUSTED: bool = true;
}

/// Decoded 11-byte `FRSE` block header plus CRC32C-stripped body slice, parameterized by
/// integrity-verification state `S` ([`Unverified`], [`ChecksumVerified`], or [`Trusted`]).
#[derive(Debug, Clone, Copy)]
pub(super) struct ParsedHeader<'a, S> {
    pub(super) flags: HeaderFlags,
    pub(super) row_count: u32,
    pub(super) has_nulls: bool,
    trailing_checksum: Option<u32>,
    pub(super) anchor_front_coded: bool,
    /// Slice covering the entire block *excluding* any trailing 4-byte CRC32C checksum.
    pub(super) body: &'a [u8],
    integrity: PhantomData<S>,
}

impl<S> ParsedHeader<'_, S> {
    #[inline]
    pub(super) const fn has_checksum(&self) -> bool {
        self.trailing_checksum.is_some()
    }
}

impl<'a> ParsedHeader<'a, Unverified> {
    /// Parse the 11-byte `FRSE` header and strip any trailing 4-byte checksum slice without
    /// verifying CRC32C.
    pub(super) fn parse(buffer: &'a [u8]) -> Result<Self, CodecError> {
        if buffer.len() < WIRE_HEADER_BYTES {
            return Err(CodecError::InvalidHeader);
        }
        if buffer[0..4] != WIRE_MAGIC {
            return Err(CodecError::InvalidHeader);
        }
        if buffer[4] != WIRE_VERSION {
            return Err(CodecError::InvalidHeader);
        }
        let flags = HeaderFlags::decode(buffer[5])?;
        let ext_flags = buffer[6];
        if (ext_flags & !EXT_KNOWN_MASK) != 0 {
            return Err(CodecError::InvalidHeader);
        }
        let row_count = u32::from_le_bytes([buffer[7], buffer[8], buffer[9], buffer[10]]);
        let has_nulls = (ext_flags & EXT_HAS_NULLS) != 0;
        let has_checksum = (ext_flags & EXT_HAS_CHECKSUM) != 0;
        let anchor_front_coded = (ext_flags & EXT_ANCHOR_FRONT_CODED) != 0;
        validate_ext_flags(flags, anchor_front_coded)?;

        let (body, trailing_checksum) = if has_checksum {
            if buffer.len() < WIRE_CHECKSUMMED_BYTES_MIN {
                return Err(CodecError::Truncated {
                    expected: WIRE_CHECKSUMMED_BYTES_MIN as u64,
                    actual: buffer.len() as u64,
                });
            }
            let split = buffer.len() - WIRE_CHECKSUM_BYTES;
            let expected = u32::from_le_bytes([
                buffer[split],
                buffer[split + 1],
                buffer[split + 2],
                buffer[split + 3],
            ]);
            (&buffer[..split], Some(expected))
        } else {
            (buffer, None)
        };
        assert!(
            body.len() >= WIRE_HEADER_BYTES,
            "the length checks above keep the whole header inside the body"
        );

        Ok(Self {
            flags,
            row_count,
            has_nulls,
            trailing_checksum,
            anchor_front_coded,
            body,
            integrity: PhantomData,
        })
    }

    /// Verify the trailing CRC32C checksum if `EXT_HAS_CHECKSUM` is set.
    pub(super) fn verify_checksum_if_present(
        self,
    ) -> Result<ParsedHeader<'a, ChecksumVerified>, CodecError> {
        if let Some(expected) = self.trailing_checksum {
            let actual = crc32c(self.body);
            if actual != expected {
                return Err(CodecError::ChecksumMismatch { expected, actual });
            }
        }
        Ok(ParsedHeader {
            flags: self.flags,
            row_count: self.row_count,
            has_nulls: self.has_nulls,
            trailing_checksum: self.trailing_checksum,
            anchor_front_coded: self.anchor_front_coded,
            body: self.body,
            integrity: PhantomData,
        })
    }

    /// Require and verify the trailing CRC32C checksum (`EXT_HAS_CHECKSUM`).
    pub(super) fn verify_required_checksum(
        self,
    ) -> Result<ParsedHeader<'a, ChecksumVerified>, CodecError> {
        if self.trailing_checksum.is_none() {
            return Err(CodecError::MissingChecksum);
        }
        self.verify_checksum_if_present()
    }

    /// Explicitly mark this header as integrity-trusted without verifying CRC32C.
    #[inline]
    pub(super) const fn assume_trusted(self) -> ParsedHeader<'a, Trusted> {
        ParsedHeader {
            flags: self.flags,
            row_count: self.row_count,
            has_nulls: self.has_nulls,
            trailing_checksum: self.trailing_checksum,
            anchor_front_coded: self.anchor_front_coded,
            body: self.body,
            integrity: PhantomData,
        }
    }
}

/// Validate interactions between `ext_flags` (`EXT_ANCHOR_FRONT_CODED`) and primary header `flags`.
fn validate_ext_flags(flags: HeaderFlags, anchor_front_coded: bool) -> Result<(), CodecError> {
    if anchor_front_coded && flags.anchor_mode != AnchorMode::WholeDictionary {
        return Err(CodecError::CorruptBlock {
            detail: "EXT_ANCHOR_FRONT_CODED flag is only valid for WholeDictionary blocks",
        });
    }
    Ok(())
}

/// Verify the optional CRC32C integrity checksum of a raw `FRSE` block buffer without
/// deserializing it (lower-level API).
///
/// Returns `Ok(true)` if the block carries a checksum and it matches, or `Ok(false)` if the block
/// was encoded without a checksum ([`CodecConfig::with_checksum`](crate::CodecConfig::with_checksum)
/// set to `false`).
///
/// # Errors
/// Returns [`CodecError::InvalidHeader`], [`CodecError::Truncated`], or
/// [`CodecError::ChecksumMismatch`] if the header is invalid or the checksum fails.
pub fn verify_block_checksum(bytes: &[u8]) -> Result<bool, CodecError> {
    let header = ParsedHeader::parse(bytes)?.verify_checksum_if_present()?;
    Ok(header.has_checksum())
}

impl FrseBlock {
    /// Serialize this block into an exact, self-contained `FRSE` wire byte vector.
    ///
    /// Guaranteed invariant: `self.to_bytes().len() == self.compressed_bytes()`.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let initial_cap = self
            .wire_len
            .get()
            .copied()
            .map_or_else(|| self.estimate_wire_capacity(), u64_to_usize);
        let mut out = Vec::with_capacity(initial_cap);
        self.write_wire_body(&mut out);
        if self.has_checksum {
            let checksum = crc32c(&out);
            out.extend_from_slice(&checksum.to_le_bytes());
        }
        let actual_len = out.len() as u64;
        let cached_len = *self.wire_len.get_or_init(|| actual_len);
        assert_eq!(
            actual_len, cached_len,
            "to_bytes and compressed_bytes run the same write_wire_body"
        );
        out
    }

    /// `O(1)` wire byte estimate: returns exact cached `wire_len` when known, otherwise the
    /// in-memory wire capacity estimate without walking the block through a `CountingSink`.
    #[inline]
    #[must_use]
    pub(crate) fn estimated_compressed_bytes(&self) -> u64 {
        self.wire_len
            .get()
            .copied()
            .unwrap_or_else(|| self.estimate_wire_capacity() as u64)
    }

    /// `O(1)` lower-bound capacity hint for `to_bytes()` when `wire_len` is not yet cached,
    /// avoiding ~15–20 geometric `Vec` reallocations on freshly encoded blocks.
    fn estimate_wire_capacity(&self) -> usize {
        let mut cap = WIRE_HEADER_BYTES
            + self.validity.as_ref().map_or(0, |v| v.len() + 1)
            + if self.has_checksum {
                WIRE_CHECKSUM_BYTES
            } else {
                0
            };
        if self.external_seed_fingerprint.is_some() {
            cap = cap.saturating_add(16);
        } else if let Some(ref table) = self.symbol_table {
            cap = cap.saturating_add(table.wire_len());
        }
        let row_count = self.row_count as usize;
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let anchor_hint = anchors
                    .deferred_wire_bytes()
                    .map_or_else(|| anchor_wire_capacity_hint(anchors.get()), <[u8]>::len);
                cap = cap
                    .saturating_add(anchor_hint)
                    .saturating_add(ids.wire_len());
            }
            BlockData::Framed {
                prefix, residuals, ..
            } => {
                // Packed row lengths + optional prefix table + residual payload.
                cap = cap.saturating_add(row_count);
                if let Some(frame) = prefix {
                    cap = cap.saturating_add(anchor_wire_capacity_hint(&frame.anchors));
                    match &frame.index {
                        PrefixIndex::Stride8 { .. } => cap = cap.saturating_add(row_count),
                        PrefixIndex::Dictionary { row_anchors } => {
                            cap = cap.saturating_add(row_anchors.len());
                        }
                    }
                }
                match residuals {
                    ResidualData::Empty => {}
                    ResidualData::Raw { payload, .. } => {
                        cap = cap.saturating_add(payload.len());
                    }
                    ResidualData::Symbol { payload, .. } => {
                        cap = cap.saturating_add(payload.len()).saturating_add(row_count);
                    }
                    ResidualData::Radix(radix) => {
                        let payload_len = match radix {
                            RadixResidual::Nibble16(r) => r.payload.len(),
                            RadixResidual::Radix64(r) => r.payload.len(),
                            RadixResidual::SkeletonNibble16(r) => r.payload.len(),
                        };
                        cap = cap.saturating_add(payload_len).saturating_add(64);
                    }
                }
            }
        }
        cap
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
        let flags = self.write_wire_body_flags();
        out.extend_bytes(&WIRE_MAGIC);
        out.push_byte(WIRE_VERSION);
        out.push_byte(flags.encode());
        out.push_byte(self.write_wire_body_ext_flags());
        out.write_u32_le(self.row_count);

        // 0. Optional compact/tagged validity bitmap (`EXT_HAS_NULLS`).
        if let Some(validity_bytes) = &self.validity {
            write_validity_wire(validity_bytes, self.row_count as usize, out);
        }

        // 1. Symbol dictionary (external 16B u128 fingerprint or inline SymbolTable when needed).
        if let Some(fingerprint) = self.external_seed_fingerprint {
            out.write_u128_le(fingerprint);
        } else if flags.needs_symbol_table() {
            self.symbol_table
                .as_ref()
                .expect("a block whose modes need a symbol table is always built with one")
                .write_wire(out);
        } else {
            // Neither stage uses a symbol table: the section is absent.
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
        self.write_wire_body_payload(out);
    }

    /// The header's mode and flag byte, derived from the block's contents.
    fn write_wire_body_flags(&self) -> HeaderFlags {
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
        HeaderFlags {
            anchor_mode: self.anchor_mode(),
            anchor_wire_compressed,
            uses_external_seed: self.external_seed_fingerprint.is_some(),
            residual_mode: self.residual_mode(),
            has_exceptions,
        }
    }

    /// The header's `ext_flags` byte (`EXT_HAS_NULLS`, `EXT_HAS_CHECKSUM`,
    /// `EXT_ANCHOR_FRONT_CODED`).
    fn write_wire_body_ext_flags(&self) -> u8 {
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
        ext_flags
    }

    /// Section 3: the anchor table, then the mini-block ids (`WholeDictionary`) or the row
    /// lengths, prefix index, and residual stream (framed blocks).
    fn write_wire_body_payload(&self, out: &mut impl WireSink) {
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                if let Some(wire_bytes) = anchors.deferred_wire_bytes() {
                    out.extend_bytes(wire_bytes);
                } else {
                    write_anchor_table(anchors.get(), self.symbol_table.as_ref(), out);
                }
                ids.write_wire(out);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if let Some(frame) = prefix {
                    write_anchor_table(&frame.anchors, self.symbol_table.as_ref(), out);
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
                write_residuals_wire(residuals, row_out_offsets, self.row_count as usize, out);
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
    /// before allocation by caller-supplied limits in `options` ([`ReadOptions::rows_max`] and
    /// [`ReadOptions::decoded_bytes_max`]).
    pub fn from_bytes(bytes: &[u8], options: &ReadOptions<'_>) -> Result<Self, CodecError> {
        let header = ParsedHeader::parse(bytes)?.verify_checksum_if_present()?;
        Self::from_verified_header(bytes, header, options)
    }

    /// Deserialize a [`FrseBlock`] from trusted `FRSE` wire bytes (for example, storage pages
    /// already integrity-verified by a container or page cache such as Parquet or Vortex).
    ///
    /// Skips trailing CRC32C verification, uses fast SIMD anchor decoding without per-token
    /// validation, skips redundant front-coded order checks and `Symbol` residual stream
    /// validation, and—for `WholeDictionary` blocks under the default `decoded_bytes_max`
    /// ceiling—defers anchor-table decompression/reconstruction (recording only `O(1)` framing
    /// metadata so `eq(b"")` / `ne(b"")` / empty-bound filters, `prune().might_contain(b"")`, and
    /// `to_bytes()` run without decoding anchors) and loads `MiniBlockIds` in `O(num_groups)` time
    /// without unpacking per-row IDs or eagerly computing `group_out_offsets` / `total_raw_bytes`
    /// (those are computed lazily on demand).
    ///
    /// For untrusted inputs, always use [`Self::from_bytes`].
    pub fn from_bytes_trusted(bytes: &[u8], options: &ReadOptions<'_>) -> Result<Self, CodecError> {
        let header = ParsedHeader::parse(bytes)?.assume_trusted();
        Self::from_verified_header(bytes, header, options)
    }

    /// Deserialize a [`FrseBlock`] from a header whose integrity has already been verified (or
    /// explicitly trusted by [`Self::from_bytes_trusted`] /
    /// [`FrseBlockRef::from_bytes_trusted`](crate::FrseBlockRef::from_bytes_trusted)),
    /// avoiding a redundant CRC32C pass when materializing a [`FrseBlockRef`](crate::FrseBlockRef).
    pub(super) fn from_verified_header<S: IntegrityChecked + Copy>(
        bytes: &[u8],
        header: ParsedHeader<'_, S>,
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let flags = header.flags;
        if header.row_count > options.rows_max {
            return Err(CodecError::LimitExceeded {
                detail: "num_rows exceeds ReadOptions::rows_max",
            });
        }
        let row_count = header.row_count as usize;
        let decoded_bytes_max = options.decoded_bytes_max as usize;

        let mut reader = WireReader::new(header.body);
        let _header_bytes = reader.read_bytes(WIRE_HEADER_BYTES)?;

        // 0. Optional validity bitmap.
        let (validity, null_count) =
            read_validity(&mut reader, header.has_nulls, row_count, !S::IS_TRUSTED)?;
        let validity_ref = validity.as_deref();

        // 1. Symbol dictionary or external 128-bit seed verification.
        let (symbol_table, external_seed_fingerprint) =
            read_symbol_table_or_seed(&mut reader, flags, options.external_seed)?;

        // 2. Residual metadata.
        let radix_header = RadixWireHeader::read_wire(&mut reader, flags.residual_mode)?;

        // 3 & 4. Anchor table + block body.
        let data = if flags.anchor_mode == AnchorMode::WholeDictionary {
            // 4a. WholeDictionary path: strictly sorted anchors + O(wire_len) memory via
            // `group_out_offsets` (no per-row arrays).
            read_whole_dictionary_section(
                reader,
                &header,
                symbol_table.as_ref(),
                validity_ref,
                decoded_bytes_max,
            )?
        } else {
            // 4b. Framed path (`Stride8Prefix`, `PrefixDictionary`, or `Direct`).
            let anchors = if flags.anchor_mode == AnchorMode::Direct {
                None
            } else {
                Some(read_unsorted_anchor_table(
                    &mut reader,
                    &header,
                    decoded_bytes_max,
                    symbol_table.as_deref(),
                )?)
            };
            let codecs = ResidualCodecs {
                symbol_table: symbol_table.as_ref(),
                radix_header,
            };
            read_framed_body(
                reader,
                header,
                anchors,
                validity_ref,
                codecs,
                decoded_bytes_max,
            )?
        };
        let block = Self {
            row_count: header.row_count,
            validity,
            null_count: narrow(null_count),
            has_checksum: header.has_checksum(),
            zone_map: OnceLock::new(),
            symbol_table,
            external_seed_fingerprint,
            data,
            wire_len: OnceLock::from(bytes.len() as u64),
        };
        block.assert_matches_header(bytes[5], bytes[6]);
        // Debug-only: `compute_wire_len` re-walks the whole block (O(wire bytes)), which would
        // double the cost of every parse. `to_bytes` asserts the write-side pair.
        debug_assert_eq!(block.compute_wire_len(), bytes.len() as u64);
        Ok(block)
    }

    /// Post-parse invariants of [`Self::from_bytes`]: the block re-derives the header flag bytes
    /// (`flags_byte`, `ext_flags_byte`) it was read from, so [`Self::to_bytes`] reproduces them.
    fn assert_matches_header(&self, flags_byte: u8, ext_flags_byte: u8) {
        let flags = self.write_wire_body_flags();
        assert_eq!(
            flags.encode(),
            flags_byte,
            "the parsed block's modes and payloads match its header flags"
        );
        assert_eq!(
            self.write_wire_body_ext_flags(),
            ext_flags_byte,
            "parse_header rejects unknown ext bits, and the parsed block keeps the known ones"
        );
        assert_eq!(
            self.symbol_table.is_some(),
            flags.needs_symbol_table(),
            "a symbol table is read (own or seeded) iff the header modes need one"
        );
        assert_eq!(
            self.validity.is_some(),
            self.null_count > 0,
            "validate_borrowed_validity rejects a bitmap with no NULL rows"
        );
    }
}

/// Read the optional validity bitmap: an owned copy of it and the number of NULL rows (`0`
/// without one).
fn read_validity(
    reader: &mut WireReader<'_>,
    has_nulls: bool,
    row_count: usize,
    verify_canonical: bool,
) -> Result<(Option<Vec<u8>>, usize), CodecError> {
    if !has_nulls {
        return Ok((None, 0));
    }
    let (bitmap, null_count) = read_validity_wire(reader, row_count, verify_canonical)?;
    assert!(
        null_count <= row_count,
        "the validity bitmap holds one bit per row"
    );
    Ok((Some(bitmap), null_count))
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

/// Validate and skip a radix residual wire header (`Alphabet16` / `SkeletonTemplate` /
/// `Alphabet64`) without allocating decoded lookup tables.
pub(super) fn skip_radix_wire_header(
    reader: &mut WireReader<'_>,
    mode: ResidualMode,
) -> Result<(), CodecError> {
    match mode {
        ResidualMode::Nibble16 => {
            let _ = Alphabet16::read_wire_mask(reader)?;
        }
        ResidualMode::SkeletonNibble16 => {
            let _ = Alphabet16::read_wire_mask(reader)?;
            SkeletonTemplate::skip_wire(reader)?;
        }
        ResidualMode::Radix64 => {
            let _ = Alphabet64::read_wire_mask(reader)?;
        }
        ResidualMode::Empty | ResidualMode::Symbol | ResidualMode::Raw => {}
    }
    Ok(())
}

/// Residual codec metadata parsed ahead of the framed body: the block's symbol dictionary (own or
/// external seed) and its radix alphabet/template header.
struct ResidualCodecs<'a> {
    symbol_table: Option<&'a Arc<SymbolTable>>,
    radix_header: RadixWireHeader,
}

/// Borrowed framed block row layout passed through residual deserialization and validation.
#[derive(Clone, Copy)]
struct FramedLayout<'a> {
    row_count: u32,
    validity: Option<&'a [u8]>,
    row_out_offsets: &'a [u32],
    prefix: Option<&'a PrefixFrame>,
}

impl FramedLayout<'_> {
    #[inline(always)]
    const fn row_count(&self) -> usize {
        self.row_count as usize
    }

    #[inline(always)]
    fn residual_len(&self, row_index: usize) -> usize {
        let prefix_len = self.prefix.map_or(0, |frame| frame.prefix_len(row_index));
        let total_len = row_len(self.row_out_offsets, row_index);
        assert!(
            prefix_len <= total_len,
            "read_prefix_frame rejects a prefix longer than its row"
        );
        total_len - prefix_len
    }
}

fn read_framed_body<S: IntegrityChecked>(
    mut reader: WireReader<'_>,
    header: ParsedHeader<'_, S>,
    anchors: Option<AnchorTable>,
    validity_ref: Option<&[u8]>,
    codecs: ResidualCodecs<'_>,
    decoded_bytes_max: usize,
) -> Result<BlockData, CodecError> {
    let row_count = header.row_count as usize;
    let row_out_offsets = read_packed_u32_lens(&mut reader, row_count)?;
    assert_eq!(
        row_out_offsets.len(),
        row_count + 1,
        "read_packed_u32_lens returns a leading 0 plus one end offset per row"
    );
    let total_raw_bytes = row_out_offsets[row_count];
    if total_raw_bytes as usize > decoded_bytes_max {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds ReadOptions::decoded_bytes_max",
        });
    }
    let prefix = read_prefix_frame::<S>(
        &mut reader,
        header.flags.anchor_mode,
        anchors,
        row_count,
        validity_ref,
        &row_out_offsets,
    )?;
    assert_eq!(
        prefix.is_some(),
        header.flags.anchor_mode != AnchorMode::Direct,
        "every framed mode except Direct carries a prefix frame"
    );
    let layout = FramedLayout {
        row_count: narrow(row_count),
        validity: validity_ref,
        row_out_offsets: &row_out_offsets,
        prefix: prefix.as_ref(),
    };
    let residuals = read_residuals::<S>(&mut reader, header.flags, layout, codecs)?;
    reader.finish()?;
    Ok(BlockData::Framed {
        prefix,
        row_out_offsets,
        residuals,
    })
}

/// Byte width of the `u32` payload length prefix written before each residual stream.
pub(super) const PAYLOAD_LEN_BYTES: usize = size_of::<u32>();
/// Fixed bytes written by [`write_anchor_table`]: `u32` anchor count plus `u32` payload byte
/// length (variable-length `byte_offsets` and optional front-coded LCP streams are added on top).
pub(super) const ANCHOR_TABLE_HEADER_BYTES: usize = 2 * size_of::<u32>();

fn write_residuals_wire(
    residuals: &ResidualData,
    row_out_offsets: &[u32],
    row_count: usize,
    out: &mut impl WireSink,
) {
    assert_eq!(
        row_out_offsets.len(),
        row_count + 1,
        "a framed block keeps a leading 0 plus one end offset per row"
    );
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            assert_eq!(
                token_offsets.len(),
                row_count + 1,
                "the symbol residual keeps a leading 0 plus one end token offset per row"
            );
            write_packed_u32_lens(token_offsets, out);
            let raw_len = symbol_table.payload_byte_len(token_offsets[row_count] as usize);
            out.write_u32_le(narrow(raw_len));
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::Radix(radix) => {
            if let Some(exception) = radix.exceptions() {
                exception.write_wire(out);
            }
            let (raw_len, payload) = match radix {
                RadixResidual::SkeletonNibble16(SkeletonResidual {
                    skeleton,
                    byte_offsets,
                    payload,
                    ..
                }) => {
                    let raw_len = match byte_offsets {
                        Some(row_offsets) => row_offsets[row_count] as usize,
                        None => row_count * usize::from(skeleton.variable_len()).div_ceil(2),
                    };
                    (raw_len, payload.as_slice())
                }
                RadixResidual::Nibble16(PackedResidual {
                    byte_offsets,
                    payload,
                    ..
                })
                | RadixResidual::Radix64(PackedResidual {
                    byte_offsets,
                    payload,
                    ..
                }) => (byte_offsets[row_count] as usize, payload.as_slice()),
            };
            out.write_u32_le(narrow(raw_len));
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let raw_len = byte_offsets
                .as_deref()
                .map_or(row_out_offsets[row_count], |row_offsets| {
                    row_offsets[row_count]
                }) as usize;
            out.write_u32_le(narrow(raw_len));
            out.extend_bytes(&payload[..raw_len]);
        }
    }
}

/// Read the 128-bit external-seed fingerprint from `reader` and verify it matches `external_seed`.
pub(super) fn verify_external_seed<'a>(
    reader: &mut WireReader<'_>,
    external_seed: Option<&'a SeedDictionary>,
) -> Result<(&'a SeedDictionary, u128), CodecError> {
    let expected_fingerprint = reader.read_u128_le()?;
    let seed = external_seed.ok_or(CodecError::MissingExternalSeed)?;
    if seed.fingerprint() != expected_fingerprint {
        return Err(CodecError::SeedMismatch {
            expected: expected_fingerprint,
            actual: seed.fingerprint(),
        });
    }
    Ok((seed, expected_fingerprint))
}

fn read_symbol_table_or_seed(
    reader: &mut WireReader<'_>,
    flags: HeaderFlags,
    external_seed: Option<&SeedDictionary>,
) -> Result<(Option<Arc<SymbolTable>>, Option<u128>), CodecError> {
    if flags.uses_external_seed {
        let (seed, expected_fingerprint) = verify_external_seed(reader, external_seed)?;
        Ok((
            Some(Arc::clone(&seed.symbol_table)),
            Some(expected_fingerprint),
        ))
    } else if flags.needs_symbol_table() {
        let symbol_table = SymbolTable::read_wire(reader)?;
        if symbol_table.symbol_count() == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "SymbolTable required by header flags is empty",
            });
        }
        Ok((Some(Arc::new(symbol_table)), None))
    } else {
        Ok((None, None))
    }
}

/// `WholeDictionary` decoded length does not fit the `u32` block byte limit.
const WHOLE_DICTIONARY_LEN_OVERFLOW: CodecError = CodecError::CorruptBlock {
    detail: "WholeDictionary total uncompressed length overflow",
};
/// A NULL `WholeDictionary` row must map to the empty anchor.
const WHOLE_DICTIONARY_NULL_NON_EMPTY: CodecError = CodecError::CorruptBlock {
    detail: "WholeDictionary NULL row points to non-empty anchor",
};

/// Read a `WholeDictionary` block's anchor table and mini-block IDs.
fn read_whole_dictionary_section<S: IntegrityChecked>(
    mut reader: WireReader<'_>,
    header: &ParsedHeader<'_, S>,
    symbol_table: Option<&Arc<SymbolTable>>,
    validity_ref: Option<&[u8]>,
    decoded_bytes_max: usize,
) -> Result<BlockData, CodecError> {
    let lazy_trusted = S::IS_TRUSTED && decoded_bytes_max == BLOCK_UNCOMPRESSED_BYTES_MAX as usize;
    let anchors = if lazy_trusted {
        read_lazy_sorted_anchor_table(&mut reader, header, symbol_table)?
    } else {
        LazyAnchorTable::from_eager(read_sorted_anchor_table(
            &mut reader,
            header,
            decoded_bytes_max,
            symbol_table.map(Arc::as_ref),
        )?)
    };
    read_whole_dictionary_body(
        reader,
        anchors,
        header.row_count as usize,
        validity_ref,
        decoded_bytes_max,
        lazy_trusted,
    )
}

/// Read the `WholeDictionary` mini-block ids. On trusted loads under the default
/// `decoded_bytes_max` ceiling (`trusted == true`), loads in `O(num_groups)` time and leaves
/// `group_out_offsets` (and `total_raw_bytes`) lazily computed on demand. Otherwise derives each
/// group's decoded output offset in a single unpack pass, checking that NULL rows map to the
/// empty anchor and that the decoded size fits `decoded_bytes_max`.
fn read_whole_dictionary_body(
    mut reader: WireReader<'_>,
    anchors: LazyAnchorTable,
    row_count: usize,
    validity_ref: Option<&[u8]>,
    decoded_bytes_max: usize,
    trusted: bool,
) -> Result<BlockData, CodecError> {
    if trusted {
        let ids = MiniBlockIds::read_wire_trusted(&mut reader, row_count, anchors.count())?;
        reader.finish()?;
        return Ok(BlockData::WholeDictionary {
            anchors,
            ids,
            group_out_offsets: OnceLock::new(),
        });
    }
    let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
    let group_capacity = group_count.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "WholeDictionary group count overflow",
    })?;
    let mut group_out_offsets = Vec::new();
    let mut walker = WholeDictionaryLenWalker {
        anchor_offsets: &anchors.get().byte_offsets,
        running_total: 0,
    };
    let ids = MiniBlockIds::read_wire_with(
        &mut reader,
        row_count,
        anchors.count(),
        |group_index, kind, unpacked_ids| {
            if group_index == 0 {
                // Allocate only after `MiniBlockIds::read_wire_with` has prechecked wire bounds.
                group_out_offsets.reserve(group_capacity);
                group_out_offsets.push(0u32);
            }
            let count = group_row_count(row_count, group_index);
            let valid_mask = validity_word(validity_ref, group_index, row_count);
            walker.add_group(kind, unpacked_ids, count, valid_mask)?;
            if (walker.running_total as usize) > decoded_bytes_max {
                return Err(CodecError::LimitExceeded {
                    detail: "decoded size exceeds ReadOptions::decoded_bytes_max",
                });
            }
            group_out_offsets.push(walker.running_total);
            Ok(())
        },
    )?;
    reader.finish()?;
    if group_count == 0 {
        group_out_offsets.push(0u32);
    }
    let total_raw_bytes = walker.running_total;
    assert_eq!(
        group_out_offsets.len(),
        group_count + 1,
        "a leading 0 plus one end offset per mini-block group"
    );
    assert!(
        total_raw_bytes as usize <= decoded_bytes_max,
        "the group loop rejects a decoded size over decoded_bytes_max"
    );
    Ok(BlockData::WholeDictionary {
        anchors,
        ids,
        group_out_offsets: OnceLock::from(group_out_offsets),
    })
}

/// Running decoded length of the `WholeDictionary` groups [`read_whole_dictionary_body`] has
/// walked so far.
struct WholeDictionaryLenWalker<'a> {
    anchor_offsets: &'a [u32],
    running_total: u32,
}

impl WholeDictionaryLenWalker<'_> {
    fn anchor_len(&self, anchor_id: u32) -> u32 {
        self.anchor_offsets[anchor_id as usize + 1] - self.anchor_offsets[anchor_id as usize]
    }

    /// Add `rows` rows of anchor length `anchor_len` to the running total.
    fn add_bytes(&mut self, anchor_len: u32, rows: usize) -> Result<(), CodecError> {
        let bytes = anchor_len
            .checked_mul(narrow(rows))
            .ok_or(WHOLE_DICTIONARY_LEN_OVERFLOW)?;
        self.running_total = self
            .running_total
            .checked_add(bytes)
            .ok_or(WHOLE_DICTIONARY_LEN_OVERFLOW)?;
        Ok(())
    }

    /// Add one row mapped to `anchor_id`; a NULL row (`valid == false`) must map to the empty
    /// anchor.
    fn add_row(&mut self, anchor_id: u32, valid: bool) -> Result<(), CodecError> {
        let anchor_len = self.anchor_len(anchor_id);
        if !valid && anchor_len != 0 {
            return Err(WHOLE_DICTIONARY_NULL_NON_EMPTY);
        }
        self.add_bytes(anchor_len, 1)
    }

    /// Add the `count` rows of one group whose validated unpacked IDs are `unpacked_ids` (`&[]`
    /// for `Constant`, exception IDs for `Sparse`, all `count` IDs for `Packed`) and whose
    /// validity bits are `valid_mask`.
    fn add_group(
        &mut self,
        kind: GroupKind,
        unpacked_ids: &[u32],
        count: usize,
        valid_mask: u64,
    ) -> Result<(), CodecError> {
        assert!(
            count >= 1,
            "group_row_count gives every group at least one row"
        );
        assert!(
            count <= MINI_BLOCK_ROWS,
            "a mini-block group holds at most MINI_BLOCK_ROWS rows"
        );
        let all_valid_mask = word_tail_mask(count);
        match kind {
            GroupKind::Constant(constant_id) => {
                let anchor_len = self.anchor_len(constant_id);
                if valid_mask != all_valid_mask && anchor_len != 0 {
                    return Err(WHOLE_DICTIONARY_NULL_NON_EMPTY);
                }
                self.add_bytes(anchor_len, count)
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let base_len = self.anchor_len(base_id);
                let null_mask = all_valid_mask & !valid_mask;
                if (null_mask & !exception_mask) != 0 && base_len != 0 {
                    return Err(WHOLE_DICTIONARY_NULL_NON_EMPTY);
                }
                let exception_count = exception_mask.count_ones() as usize;
                assert_eq!(
                    unpacked_ids.len(),
                    exception_count,
                    "read_wire_with supplies one unpacked id per sparse exception"
                );
                self.add_bytes(base_len, count - exception_count)?;
                let mut mask = exception_mask;
                for &anchor_id in unpacked_ids {
                    let lane = mask.trailing_zeros();
                    self.add_row(anchor_id, ((valid_mask >> lane) & 1) != 0)?;
                    mask &= mask - 1;
                }
                Ok(())
            }
            GroupKind::Packed => {
                assert_eq!(
                    unpacked_ids.len(),
                    count,
                    "read_wire_with supplies one unpacked id per packed row"
                );
                for (lane, &anchor_id) in unpacked_ids.iter().enumerate() {
                    self.add_row(anchor_id, ((valid_mask >> lane) & 1) != 0)?;
                }
                Ok(())
            }
        }
    }
}

fn read_prefix_frame<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    anchor_mode: AnchorMode,
    anchors: Option<AnchorTable>,
    row_count: usize,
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
            let prefix_lens = read_stride8_prefix_lens::<S>(
                reader,
                &anchors,
                row_count,
                validity_ref,
                row_out_offsets,
            )?;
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
            let row_anchors = read_prefix_dictionary_row_anchors::<S>(
                reader,
                &anchors,
                row_count,
                validity_ref,
                row_out_offsets,
            )?;
            Ok(Some(PrefixFrame {
                anchors,
                index: PrefixIndex::Dictionary { row_anchors },
            }))
        }
        AnchorMode::Direct => {
            if !S::IS_TRUSTED
                && let Some(validity_bytes) = validity_ref
            {
                validate_direct_null_lens(validity_bytes, row_count, row_out_offsets)?;
            }
            Ok(None)
        }
        AnchorMode::WholeDictionary => {
            unreachable!("from_bytes takes the WholeDictionary path before reading a prefix frame")
        }
    }
}

fn validate_direct_null_lens(
    validity_bytes: &[u8],
    row_count: usize,
    row_out_offsets: &[u32],
) -> Result<(), CodecError> {
    for row_index in 0..row_count {
        if !is_valid_bit(Some(validity_bytes), row_index)
            && row_len(row_out_offsets, row_index) != 0
        {
            return Err(CodecError::CorruptBlock {
                detail: "NULL row has non-zero uncompressed length",
            });
        }
    }
    Ok(())
}

/// Read (and on untrusted loads validate) a `Stride8Prefix` block's per-row prefix lengths: each
/// fits both its row and its group's anchor, and every `NULL` row has zero length.
fn read_stride8_prefix_lens<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    anchors: &AnchorTable,
    row_count: usize,
    validity_ref: Option<&[u8]>,
    row_out_offsets: &[u32],
) -> Result<Vec<u16>, CodecError> {
    assert_eq!(
        anchors.count(),
        row_count.div_ceil(STRIDE8_ROWS),
        "read_anchor_table_check_count pins one Stride8Prefix anchor per 8 rows"
    );
    let prefix_lens = read_packed_u16_slice(reader, row_count)?;
    if !S::IS_TRUSTED {
        validate_stride8_prefix_lens(&prefix_lens, anchors, validity_ref, row_out_offsets)?;
    }
    Ok(prefix_lens)
}

fn validate_stride8_prefix_lens(
    prefix_lens: &[u16],
    anchors: &AnchorTable,
    validity_ref: Option<&[u8]>,
    row_out_offsets: &[u32],
) -> Result<(), CodecError> {
    for (row_index, &raw_prefix_len) in prefix_lens.iter().enumerate() {
        let prefix_len = usize::from(raw_prefix_len);
        let anchor_len = anchors.len_of(row_index >> STRIDE8_ROW_SHIFT);
        let total_len = row_len(row_out_offsets, row_index);
        if !is_valid_bit(validity_ref, row_index) && total_len != 0 {
            return Err(CodecError::CorruptBlock {
                detail: "NULL row has non-zero uncompressed length",
            });
        }
        if prefix_len > total_len {
            return Err(CodecError::CorruptBlock {
                detail: "Stride8Prefix row prefix length exceeds row length",
            });
        }
        if prefix_len > anchor_len {
            return Err(CodecError::CorruptBlock {
                detail: "Stride8Prefix row prefix length exceeds anchor length",
            });
        }
    }
    Ok(())
}

/// Read (and on untrusted loads validate) a `PrefixDictionary` block's per-row anchor ids: each
/// is in bounds, `0` for a `NULL` row (which must have zero length), and names an anchor no
/// longer than its row.
fn read_prefix_dictionary_row_anchors<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    anchors: &AnchorTable,
    row_count: usize,
    validity_ref: Option<&[u8]>,
    row_out_offsets: &[u32],
) -> Result<Vec<u8>, CodecError> {
    assert!(anchors.count() >= 1, "check_count keeps anchor 0 for NULLs");
    assert!(
        anchors.count() <= PREFIX_DICTIONARY_PREFIXES_MAX + 1,
        "read_anchor_table_check_count keeps every anchor id addressable by one byte"
    );
    let row_anchors = reader.read_bytes(row_count)?.to_vec();
    if !S::IS_TRUSTED {
        validate_prefix_dictionary_row_anchors(
            &row_anchors,
            anchors,
            validity_ref,
            row_out_offsets,
        )?;
    }
    Ok(row_anchors)
}

fn validate_prefix_dictionary_row_anchors(
    row_anchors: &[u8],
    anchors: &AnchorTable,
    validity_ref: Option<&[u8]>,
    row_out_offsets: &[u32],
) -> Result<(), CodecError> {
    let anchor_count = anchors.count();
    for (row_index, &raw_anchor_id) in row_anchors.iter().enumerate() {
        let anchor_id = usize::from(raw_anchor_id);
        let total_len = row_len(row_out_offsets, row_index);
        if !is_valid_bit(validity_ref, row_index) {
            if total_len != 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "NULL row has non-zero uncompressed length",
                });
            }
            if anchor_id != 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "PrefixDictionary NULL row must reference anchor 0",
                });
            }
        }
        if anchor_id >= anchor_count {
            return Err(CodecError::CorruptBlock {
                detail: "PrefixDictionary row anchor ID out of bounds",
            });
        }
        if anchors.len_of(anchor_id) > total_len {
            return Err(CodecError::CorruptBlock {
                detail: "PrefixDictionary row prefix length exceeds row length",
            });
        }
    }
    Ok(())
}

fn anchor_wire_capacity_hint<S>(anchors: &AnchorTable<S>) -> usize {
    let base = size_of::<u32>() * 2 + anchors.count();
    let payload_hint = match &anchors.wire_state {
        AnchorWireState::Raw => anchors.raw_data_len(),
        AnchorWireState::Compressed(Some(cached)) => cached.len(),
        AnchorWireState::Compressed(None) => anchors.raw_data_len() / 2,
        AnchorWireState::FrontCoded {
            cached_lcp,
            cached_compressed,
            ..
        } => {
            let lcp_hint = cached_lcp.as_ref().map_or(anchors.count(), Vec::len);
            let data_hint = cached_compressed
                .as_ref()
                .map_or(anchors.raw_data_len() / 2, Vec::len);
            lcp_hint.saturating_add(data_hint)
        }
    };
    base.saturating_add(payload_hint)
}

pub(super) fn write_anchor_table<S>(
    anchors: &AnchorTable<S>,
    symbol_table: Option<&Arc<SymbolTable>>,
    out: &mut impl WireSink,
) {
    let count = anchors.count();
    out.write_u32_le(narrow(count));
    write_packed_u32_lens(&anchors.byte_offsets, out);
    match &anchors.wire_state {
        AnchorWireState::Raw => {
            let raw = &anchors.data[..anchors.raw_data_len()];
            out.write_u32_le(narrow(raw.len()));
            out.extend_bytes(raw);
        }
        AnchorWireState::Compressed(cached) => {
            if let Some(compressed) = cached {
                out.write_u32_le(narrow(compressed.len()));
                out.extend_bytes(compressed);
            } else {
                write_symbol_encoded_bytes(
                    &anchors.data[..anchors.raw_data_len()],
                    symbol_table,
                    out,
                );
            }
        }
        AnchorWireState::FrontCoded {
            wire_compressed,
            cached_lcp,
            cached_compressed,
        } => {
            write_front_coded_anchor_payload(
                anchors,
                *wire_compressed,
                cached_lcp.as_deref(),
                cached_compressed.as_deref(),
                symbol_table,
                out,
            );
        }
    }
}

fn write_symbol_encoded_bytes(
    raw: &[u8],
    symbol_table: Option<&Arc<SymbolTable>>,
    out: &mut impl WireSink,
) {
    let symbol_table =
        symbol_table.expect("a wire-compressed anchor table always has a block symbol table");
    let encoder = SymbolEncoder::from_symbol_table(Arc::clone(symbol_table));
    let mut compressed = Vec::with_capacity(raw.len());
    encoder.encode(raw, &mut compressed);
    out.write_u32_le(narrow(compressed.len()));
    out.extend_bytes(&compressed);
}

fn write_front_coded_anchor_payload<S>(
    anchors: &AnchorTable<S>,
    wire_compressed: bool,
    cached_lcp: Option<&[u8]>,
    cached_compressed: Option<&[u8]>,
    symbol_table: Option<&Arc<SymbolTable>>,
    out: &mut impl WireSink,
) {
    let count = anchors.count();
    assert!(
        count >= 2,
        "readers reject front-coded tables of fewer than 2 anchors"
    );
    if let Some(lcp_wire) = cached_lcp {
        out.extend_bytes(lcp_wire);
        if let Some(compressed) = cached_compressed {
            out.write_u32_le(narrow(compressed.len()));
            out.extend_bytes(compressed);
        } else {
            write_front_coded_cached_uncompressed(anchors, lcp_wire, out);
        }
        return;
    }
    let mut lcps = Vec::with_capacity(count - 1);
    let mut total_lcp = 0usize;
    for anchor_index in 1..count {
        let shared = lcp_len(anchors.slice(anchor_index - 1), anchors.slice(anchor_index));
        total_lcp += shared;
        lcps.push(narrow(shared));
    }
    write_packed_u32_slice(&lcps, out);
    let suffix_bytes = anchors.raw_data_len() - total_lcp;
    if wire_compressed {
        let mut suffixes = Vec::with_capacity(suffix_bytes);
        suffixes.extend_from_slice(anchors.slice(0));
        for (anchor_index, &shared) in (1..count).zip(&lcps) {
            suffixes.extend_from_slice(&anchors.slice(anchor_index)[shared as usize..]);
        }
        write_symbol_encoded_bytes(&suffixes, symbol_table, out);
    } else {
        out.write_u32_le(narrow(suffix_bytes));
        if out.is_counting() {
            out.skip_bytes(suffix_bytes);
            return;
        }
        out.extend_bytes(anchors.slice(0));
        for (anchor_index, &shared) in (1..count).zip(&lcps) {
            out.extend_bytes(&anchors.slice(anchor_index)[shared as usize..]);
        }
    }
}

fn write_front_coded_cached_uncompressed<S>(
    anchors: &AnchorTable<S>,
    lcp_wire: &[u8],
    out: &mut impl WireSink,
) {
    const LCP_VALID: &str = "front-coded LCP stream was produced in-crate";
    let count = anchors.count();
    let mut lcp_reader = WireReader::new(lcp_wire);
    let lcps = BorrowedPackedU32::borrow(&mut lcp_reader, narrow(count - 1)).expect(LCP_VALID);
    if out.is_counting() {
        let total_lcp = lcps.sum().expect(LCP_VALID) as usize;
        let suffix_bytes = anchors.raw_data_len() - total_lcp;
        out.write_u32_le(narrow(suffix_bytes));
        out.skip_bytes(suffix_bytes);
        return;
    }
    let len_pos = out.reserve_u32_le();
    let suffixes_start = out.written_bytes();
    out.extend_bytes(anchors.slice(0));
    let mut anchor_index = 1usize;
    lcps.for_each_group(|group| {
        for &shared in group {
            out.extend_bytes(&anchors.slice(anchor_index)[shared as usize..]);
            anchor_index += 1;
        }
    })
    .expect(LCP_VALID);
    assert_eq!(
        anchor_index, count,
        "front-coding writes one suffix per anchor"
    );
    let written_suffix_bytes = out.written_bytes() - suffixes_start;
    out.patch_u32_le(len_pos, narrow(written_suffix_bytes));
}

/// Validate that `WholeDictionary` anchors are strictly sorted in unsigned byte lexicographic
/// order (proving uniqueness and enabling `O(log D)` queries) and compute `len_max` in zero
/// auxiliary memory.
fn validate_whole_dictionary_sorted(
    data: &[u8],
    byte_offsets: &[u32],
    anchor_count: usize,
) -> Result<usize, CodecError> {
    if anchor_count == 0 {
        return Ok(0);
    }
    let anchor_slice = |index: usize| -> &[u8] {
        &data[byte_offsets[index] as usize..byte_offsets[index + 1] as usize]
    };
    let mut previous = anchor_slice(0);
    let mut len_max = previous.len();
    for anchor_id in 1..anchor_count {
        let current = anchor_slice(anchor_id);
        if previous >= current {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDictionary anchor table is not strictly sorted",
            });
        }
        len_max = len_max.max(current.len());
        previous = current;
    }
    Ok(len_max)
}

/// Reconstruct a flat [`AnchorTable`] from front-coded `WholeDictionary` wire bytes in a single
/// linear pass, enforcing `decoded_bytes_max` before allocation and verifying canonical strict
/// lexicographic ordering + exact LCP lengths in `O(1)` per anchor.
fn read_front_coded_anchor_table<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    anchor_count: usize,
    byte_offsets: Vec<u32>,
    payload: AnchorPayload<'_>,
    decoded_bytes_max: usize,
) -> Result<AnchorTable<Sorted>, CodecError> {
    assert!(
        anchor_count >= 2,
        "read_anchor_table rejects front-coded tables with fewer than 2 anchors"
    );
    assert_eq!(
        byte_offsets.len(),
        anchor_count + 1,
        "anchor offsets hold a leading 0 plus one end per anchor"
    );
    let raw_anchor_bytes = byte_offsets[anchor_count] as usize;
    if raw_anchor_bytes > decoded_bytes_max {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds ReadOptions::decoded_bytes_max",
        });
    }
    let wire_compressed = matches!(payload, AnchorPayload::SymbolCompressed(_));
    let padded = raw_anchor_bytes
        .checked_add(DECODE_BUFFER_PADDING as usize)
        .ok_or(CodecError::CorruptBlock {
            detail: "anchor table length overflow",
        })?;

    let (data, len_max) = with_query_scratch(
        |scratch| &scratch.front_code_lcp,
        |lcp_lens| {
            read_packed_u32_into(reader, anchor_count - 1, lcp_lens)?;
            let total_suffix_bytes =
                read_front_coded_anchor_table_suffix_bytes(&byte_offsets, lcp_lens)?;
            with_query_scratch(
                |scratch| &scratch.front_code_suffixes,
                |suffix_scratch| {
                    let suffixes = read_anchor_payload_into::<S>(
                        reader,
                        payload,
                        total_suffix_bytes,
                        suffix_scratch,
                    )?;
                    let mut data = vec![0u8; padded];
                    let len_max = read_front_coded_anchor_table_rebuild::<S>(
                        &mut data,
                        raw_anchor_bytes,
                        &byte_offsets,
                        lcp_lens,
                        suffixes,
                        total_suffix_bytes,
                    )?;
                    data[raw_anchor_bytes..].fill(0);
                    Ok::<_, CodecError>((data, len_max))
                },
            )
        },
    )?;

    Ok(AnchorTable::new_sorted(
        data,
        byte_offsets,
        AnchorWireState::FrontCoded {
            wire_compressed,
            cached_lcp: None,
            cached_compressed: None,
        },
        narrow(len_max),
    ))
}

/// Total front-coded suffix bytes on the wire: the first anchor whole, then each anchor past its
/// LCP with the previous one. Rejects an LCP longer than either anchor.
fn read_front_coded_anchor_table_suffix_bytes(
    byte_offsets: &[u32],
    lcp_lens: &[u32],
) -> Result<usize, CodecError> {
    assert_eq!(
        lcp_lens.len() + 2,
        byte_offsets.len(),
        "one LCP per adjacent anchor pair"
    );
    let mut previous_start = 0usize;
    let mut previous_end = byte_offsets[1] as usize;
    let mut total_suffix_bytes = previous_end;
    for (&current_end_u32, &shared_u32) in byte_offsets[2..].iter().zip(lcp_lens.iter()) {
        let current_end = current_end_u32 as usize;
        let previous_len = previous_end - previous_start;
        let current_len = current_end - previous_end;
        let shared = shared_u32 as usize;
        if shared > previous_len.min(current_len) {
            return Err(CodecError::CorruptBlock {
                detail: "front-coded anchor LCP exceeds anchor length",
            });
        }
        total_suffix_bytes = total_suffix_bytes.checked_add(current_len - shared).ok_or(
            CodecError::CorruptBlock {
                detail: "front-coded anchor suffix length overflow",
            },
        )?;
        previous_start = previous_end;
        previous_end = current_end;
    }
    Ok(total_suffix_bytes)
}

/// Copy `len` bytes from `src` into `dst` (which must have at least `len.max(16)` bytes available)
/// using inline 16/32-byte fixed-size copies so short prefixes and suffixes never call into libc
/// `memmove`.
///
/// May overwrite up to `16 - len` slack bytes past `dst[..len]` when `len < 16` and `src.len() >= 16`.
#[inline(always)]
fn copy_inline_padded(src: &[u8], len: usize, dst: &mut [u8]) {
    if len == 0 {
        return;
    }
    if len <= 16 {
        if let (Some(s), Some(d)) = (src.first_chunk::<16>(), dst.first_chunk_mut::<16>()) {
            *d = *s;
            return;
        }
        let mut off = 0usize;
        if len >= 8 {
            dst[..8].copy_from_slice(&src[..8]);
            off = 8;
        }
        if len - off >= 4 {
            dst[off..off + 4].copy_from_slice(&src[off..off + 4]);
            off += 4;
        }
        while off < len {
            dst[off] = src[off];
            off += 1;
        }
        return;
    }
    if len <= 32 {
        *dst.first_chunk_mut::<16>()
            .expect("dst has at least len >= 17 bytes") = *src
            .first_chunk::<16>()
            .expect("src has at least len >= 17 bytes");
        *dst[..len]
            .last_chunk_mut::<16>()
            .expect("dst[..len] has at least 16 bytes") = *src[..len]
            .last_chunk::<16>()
            .expect("src[..len] has at least 16 bytes");
        return;
    }
    if len <= 64 {
        *dst.first_chunk_mut::<32>()
            .expect("dst has at least len >= 33 bytes") = *src
            .first_chunk::<32>()
            .expect("src has at least len >= 33 bytes");
        *dst[..len]
            .last_chunk_mut::<32>()
            .expect("dst[..len] has at least 32 bytes") = *src[..len]
            .last_chunk::<32>()
            .expect("src[..len] has at least 32 bytes");
        return;
    }
    if len > 256 {
        dst[..len].copy_from_slice(&src[..len]);
        return;
    }
    let (dst_chunks, _) = dst[..len].as_chunks_mut::<32>();
    let (src_chunks, _) = src[..len].as_chunks::<32>();
    for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
        *d = *s;
    }
    *dst[..len]
        .last_chunk_mut::<32>()
        .expect("dst[..len] has at least 65 bytes") = *src[..len]
        .last_chunk::<32>()
        .expect("src[..len] has at least 65 bytes");
}

/// Rebuild the flat anchor bytes into pre-sized `data` (which carries `+DECODE_BUFFER_PADDING`
/// slack bytes past `raw_anchor_bytes`) from `suffixes`, checking canonical strict order and exact
/// LCPs in `O(1)` per anchor on untrusted loads. Returns the longest anchor's length.
fn read_front_coded_anchor_table_rebuild<S: IntegrityChecked>(
    data: &mut [u8],
    raw_anchor_bytes: usize,
    byte_offsets: &[u32],
    lcp_lens: &[u32],
    suffixes: &[u8],
    total_suffix_bytes: usize,
) -> Result<usize, CodecError> {
    assert!(
        data.len() >= raw_anchor_bytes + 16,
        "data carries DECODE_BUFFER_PADDING slack past raw_anchor_bytes for 16B inline stores"
    );
    let len0 = byte_offsets[1] as usize;
    data[..len0].copy_from_slice(&suffixes[..len0]);
    let mut previous_start = 0usize;
    let mut previous_end = len0;
    let mut suffix_position = len0;
    let mut len_max = len0;

    for (&current_end_u32, &shared_u32) in byte_offsets[2..].iter().zip(lcp_lens.iter()) {
        let current_end = current_end_u32 as usize;
        let previous_len = previous_end - previous_start;
        let current_len = current_end - previous_end;
        let shared = shared_u32 as usize;
        let suffix_len = current_len - shared;

        let (prev_buf, curr_buf) = data.split_at_mut(previous_end);
        let prev_slice = &prev_buf[previous_start..];
        let suffix_src = &suffixes[suffix_position..];
        suffix_position += suffix_len;

        if !S::IS_TRUSTED {
            // Canonical strict order check in O(1). An empty suffix makes `current <= previous` (a
            // duplicate or a shorter prefix).
            if suffix_len == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDictionary anchor table is not canonically strictly sorted",
                });
            }
            // When `previous` continues past `shared` (the short-circuit guards the index),
            // `previous[shared] < suffix[0]` proves both `previous < current` and that `shared` is
            // the exact LCP (rejecting forged shorter LCPs). Otherwise `previous` is a proper prefix
            // of `current`, which is already ascending with an exact LCP.
            if shared < previous_len && prev_slice[shared] >= suffix_src[0] {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDictionary anchor table is not canonically strictly sorted",
                });
            }
        }

        copy_inline_padded(prev_slice, shared, curr_buf);
        copy_inline_padded(suffix_src, suffix_len, &mut curr_buf[shared..]);
        len_max = len_max.max(current_len);
        previous_start = previous_end;
        previous_end = current_end;
    }
    assert_eq!(
        suffix_position, total_suffix_bytes,
        "the suffix byte total counts every anchor's suffix"
    );
    Ok(len_max)
}

/// Read an anchor payload (`u32` wire length + bytes) into `scratch` when symbol-compressed, or
/// borrow the raw wire slice directly. Returned slice has at least `decoded_len` bytes (plus
/// `DECODE_BUFFER_PADDING` slack when symbol-compressed).
fn read_anchor_payload_into<'w: 's, 's, S: IntegrityChecked>(
    reader: &mut WireReader<'w>,
    payload: AnchorPayload<'_>,
    decoded_len: usize,
    scratch: &'s mut Vec<u8>,
) -> Result<&'s [u8], CodecError> {
    let wire_len = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wire_len)?;
    match payload {
        AnchorPayload::SymbolCompressed(symbol_table) => {
            decode_symbol_anchor_payload::<S>(symbol_table, raw_wire, decoded_len, 0, scratch)?;
            Ok(scratch.as_slice())
        }
        AnchorPayload::Raw => {
            if wire_len != decoded_len {
                return Err(CodecError::CorruptBlock {
                    detail: "uncompressed anchor payload length mismatch",
                });
            }
            Ok(raw_wire)
        }
    }
}

/// Decode a `SymbolCompressed` anchor payload into `buffer`, growing it to at least
/// `decoded_len + max(trailing_padding, DECODE_BUFFER_PADDING)` without zeroing already-present
/// bytes. Leaves `buffer[..decoded_len]` holding the decoded payload.
fn decode_symbol_anchor_payload<S: IntegrityChecked>(
    symbol_table: &SymbolTable,
    raw_wire: &[u8],
    decoded_len: usize,
    trailing_padding: usize,
    buffer: &mut Vec<u8>,
) -> Result<(), CodecError> {
    if (decoded_len as u64) > symbol_table.decoded_bytes_max(raw_wire.len()) {
        return Err(CodecError::CorruptBlock {
            detail: "anchor table length exceeds what its symbol payload can decode to",
        });
    }
    let alloc_len = decoded_len
        .checked_add(trailing_padding.max(DECODE_BUFFER_PADDING as usize))
        .ok_or(CodecError::CorruptBlock {
            detail: "anchor table length overflow",
        })?;
    if buffer.len() < alloc_len {
        buffer.resize(alloc_len, 0);
    }
    if S::IS_TRUSTED {
        symbol_table.decode_trusted(raw_wire, decoded_len, &mut buffer[..alloc_len])?;
    } else {
        symbol_table.decode_checked(raw_wire, decoded_len, &mut buffer[..alloc_len])?;
    }
    Ok(())
}

/// Read an anchor payload (`u32` wire length + bytes) that decodes to exactly `decoded_len`
/// bytes, rejecting a decoded size over `decoded_bytes_max` before decoding.
///
/// Returns borrowed raw wire bytes or an owned decode buffer with `trailing_padding` zero bytes
/// after `decoded_len`.
fn read_anchor_payload<'a, S: IntegrityChecked>(
    reader: &mut WireReader<'a>,
    payload: AnchorPayload<'_>,
    decoded_len: usize,
    trailing_padding: usize,
    decoded_bytes_max: usize,
) -> Result<Cow<'a, [u8]>, CodecError> {
    let wire_len = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wire_len)?;
    if decoded_len > decoded_bytes_max {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds ReadOptions::decoded_bytes_max",
        });
    }
    match payload {
        AnchorPayload::SymbolCompressed(symbol_table) => {
            let padded =
                decoded_len
                    .checked_add(trailing_padding)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "anchor table length overflow",
                    })?;
            let mut buffer = Vec::new();
            decode_symbol_anchor_payload::<S>(
                symbol_table,
                raw_wire,
                decoded_len,
                trailing_padding,
                &mut buffer,
            )?;
            buffer.truncate(padded);
            if trailing_padding > 0 {
                buffer[decoded_len..].fill(0);
            }
            Ok(Cow::Owned(buffer))
        }
        AnchorPayload::Raw => {
            if wire_len != decoded_len {
                return Err(CodecError::CorruptBlock {
                    detail: "uncompressed anchor payload length mismatch",
                });
            }
            Ok(Cow::Borrowed(raw_wire))
        }
    }
}

/// How an anchor table's byte payload is stored on the wire (header flag `anchor_wire_compressed`).
#[derive(Clone, Copy)]
enum AnchorPayload<'a> {
    /// Raw anchor bytes.
    Raw,
    /// Anchor bytes compressed with the block's [`SymbolTable`].
    SymbolCompressed(&'a SymbolTable),
}

struct RawAnchorBuffers {
    data: Vec<u8>,
    byte_offsets: Vec<u32>,
    wire_compressed: bool,
}

/// Read the anchor count, prefix-sum offsets, and uncompressed/decompressed padded anchor payload.
fn read_raw_anchor_buffers<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    anchor_count: usize,
    byte_offsets: Vec<u32>,
    payload: AnchorPayload<'_>,
    decoded_bytes_max: usize,
) -> Result<RawAnchorBuffers, CodecError> {
    let raw_anchor_bytes = byte_offsets[anchor_count] as usize;
    let wire_compressed = matches!(payload, AnchorPayload::SymbolCompressed(_));
    let decoded = read_anchor_payload::<S>(
        reader,
        payload,
        raw_anchor_bytes,
        DECODE_BUFFER_PADDING as usize,
        decoded_bytes_max,
    )?;
    let data = match decoded {
        Cow::Owned(buffer) => buffer,
        Cow::Borrowed(raw_wire) => {
            let padded = raw_anchor_bytes
                .checked_add(DECODE_BUFFER_PADDING as usize)
                .ok_or(CodecError::CorruptBlock {
                    detail: "anchor table length overflow",
                })?;
            let mut buffer = Vec::with_capacity(padded);
            buffer.extend_from_slice(raw_wire);
            buffer.resize(padded, 0);
            buffer
        }
    };
    assert_eq!(
        data.len(),
        raw_anchor_bytes + DECODE_BUFFER_PADDING as usize,
        "anchor bytes are padded by DECODE_BUFFER_PADDING for SIMD loads"
    );
    Ok(RawAnchorBuffers {
        data,
        byte_offsets,
        wire_compressed,
    })
}

/// Skip the serialized anchor table in `O(1)` (without allocating or decompressing) and return
/// `(anchor_count, anchor_lens, raw_wire)`. Shared by [`super::FrseBlockRef`] and lazy trusted
/// `WholeDictionary` loading.
pub(super) fn borrow_anchor_table_lens<'a>(
    reader: &mut WireReader<'a>,
    front_coded: bool,
) -> Result<(u32, BorrowedPackedU32<'a>, &'a [u8]), CodecError> {
    let anchor_count = reader.read_u32_le()?;
    if front_coded && anchor_count < 2 {
        return Err(CodecError::CorruptBlock {
            detail: "front-coded anchor table requires at least 2 anchors",
        });
    }
    let anchor_lens = BorrowedPackedU32::borrow(reader, anchor_count)?;
    if front_coded {
        // Validate and skip the LCP stream; only its position matters here.
        let _ = BorrowedPackedU32::borrow(reader, anchor_count - 1)?;
    }
    let wire_len = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wire_len)?;
    if front_coded {
        assert!(
            anchor_count >= 2,
            "front-coded tables with fewer than 2 anchors are rejected above"
        );
    }
    Ok((anchor_count, anchor_lens, raw_wire))
}

fn resolve_anchor_payload_flags<'s>(
    anchor_wire_compressed: bool,
    symbol_table: Option<&'s SymbolTable>,
) -> Result<AnchorPayload<'s>, CodecError> {
    if anchor_wire_compressed {
        let Some(symbol_table) = symbol_table else {
            return Err(CodecError::CorruptBlock {
                detail: "compressed anchor payload missing SymbolTable",
            });
        };
        Ok(AnchorPayload::SymbolCompressed(symbol_table))
    } else {
        Ok(AnchorPayload::Raw)
    }
}

fn resolve_anchor_payload<'s, S: IntegrityChecked>(
    header: &ParsedHeader<'_, S>,
    symbol_table: Option<&'s SymbolTable>,
) -> Result<AnchorPayload<'s>, CodecError> {
    resolve_anchor_payload_flags(header.flags.anchor_wire_compressed, symbol_table)
}

/// Validate and capture `WholeDictionary` anchor framing in `O(1)` on trusted loads, deferring
/// decompression and anchor-table reconstruction until first full-anchor access.
fn read_lazy_sorted_anchor_table<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    header: &ParsedHeader<'_, S>,
    symbol_table: Option<&Arc<SymbolTable>>,
) -> Result<LazyAnchorTable, CodecError> {
    assert!(
        S::IS_TRUSTED,
        "read_lazy_sorted_anchor_table is only valid for trusted loads"
    );
    assert_eq!(
        header.flags.anchor_mode,
        AnchorMode::WholeDictionary,
        "read_lazy_sorted_anchor_table is only for WholeDictionary blocks"
    );
    let anchor_start = reader.position();
    let (anchor_count, anchor_lens, _raw_wire) =
        borrow_anchor_table_lens(reader, header.anchor_front_coded)?;
    read_anchor_table_check_count(header, anchor_count as usize)?;
    let _ = resolve_anchor_payload(header, symbol_table.map(Arc::as_ref))?;
    let first_anchor_is_empty = anchor_lens.first()?.is_some_and(|len| len == 0);
    let wire_bytes = Box::<[u8]>::from(reader.slice_from(anchor_start));
    Ok(LazyAnchorTable::from_deferred(
        anchor_count,
        first_anchor_is_empty,
        DeferredAnchorWire {
            wire_bytes,
            anchor_front_coded: header.anchor_front_coded,
            anchor_wire_compressed: header.flags.anchor_wire_compressed,
            symbol_table: if header.flags.anchor_wire_compressed {
                symbol_table.cloned()
            } else {
                None
            },
        },
    ))
}

/// Materialize a deferred trusted `WholeDictionary` anchor table via the shared
/// [`read_sorted_anchor_table_inner`] path.
pub(super) fn decode_deferred_sorted_anchor_table(
    deferred: &DeferredAnchorWire,
) -> Result<AnchorTable<Sorted>, CodecError> {
    let mut reader = WireReader::new(&deferred.wire_bytes);
    let table = read_sorted_anchor_table_inner::<Trusted>(
        &mut reader,
        deferred.anchor_front_coded,
        deferred.anchor_wire_compressed,
        0,
        BLOCK_UNCOMPRESSED_BYTES_MAX as usize,
        deferred.symbol_table.as_deref(),
    )?;
    reader.finish()?;
    Ok(table)
}

/// Decode only `sorted_unique_ids` (strictly ascending, all `< anchor_count`) from a deferred
/// trusted `WholeDictionary` anchor wire payload into `(out_data, out_offsets)`, without
/// materializing the full [`AnchorTable<Sorted>`].
///
/// `out_data` is padded with [`DECODE_BUFFER_PADDING`] zero bytes so callers may use
/// `copy_padded_slice` directly.
pub(super) fn decode_deferred_sorted_anchors_sparse(
    deferred: &DeferredAnchorWire,
    sorted_unique_ids: &[u32],
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<u32>,
) -> Result<(), CodecError> {
    out_data.clear();
    out_offsets.clear();
    out_offsets.push(0);
    if sorted_unique_ids.is_empty() {
        out_data.resize(DECODE_BUFFER_PADDING as usize, 0);
        return Ok(());
    }

    let mut reader = WireReader::new(&deferred.wire_bytes);
    let anchor_count = reader.read_u32_le()?;
    let anchor_lens = BorrowedPackedU32::borrow(&mut reader, anchor_count)?;

    if deferred.anchor_front_coded {
        let lcp_lens = BorrowedPackedU32::borrow(&mut reader, anchor_count - 1)?;
        let wire_len = reader.read_u32_le()? as usize;
        let raw_wire = reader.read_bytes(wire_len)?;
        decode_deferred_front_coded_sparse(
            deferred,
            &anchor_lens,
            &lcp_lens,
            raw_wire,
            sorted_unique_ids,
            out_data,
            out_offsets,
        )?;
    } else {
        let wire_len = reader.read_u32_le()? as usize;
        let raw_wire = reader.read_bytes(wire_len)?;
        decode_deferred_raw_sparse(
            deferred,
            &anchor_lens,
            raw_wire,
            sorted_unique_ids,
            out_data,
            out_offsets,
        )?;
    }

    out_data.resize(out_data.len() + DECODE_BUFFER_PADDING as usize, 0);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper for front-coded deferred sparse anchor decode"
)]
fn decode_deferred_front_coded_sparse(
    deferred: &DeferredAnchorWire,
    anchor_lens: &BorrowedPackedU32<'_>,
    lcp_lens: &BorrowedPackedU32<'_>,
    raw_wire: &[u8],
    sorted_unique_ids: &[u32],
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<u32>,
) -> Result<(), CodecError> {
    let max_id = *sorted_unique_ids
        .last()
        .expect("sorted_unique_ids is non-empty") as usize;
    with_query_scratch(
        |scratch| &scratch.anchor_state,
        |lens| {
            anchor_lens.unpack_prefix_into(max_id + 1, lens)?;
            with_query_scratch(
                |scratch| &scratch.front_code_lcp,
                |lcps| {
                    lcp_lens.unpack_prefix_into(max_id, lcps)?;
                    if deferred.anchor_wire_compressed {
                        let symbol_table = deferred
                            .symbol_table
                            .as_deref()
                            .expect("compressed deferred anchors always carry SymbolTable");
                        let mut suffix_end = lens[0] as usize;
                        for i in 1..=max_id {
                            suffix_end += (lens[i] - lcps[i - 1]) as usize;
                        }
                        with_query_scratch(
                            |scratch| &scratch.front_code_suffixes,
                            |suffix_scratch| {
                                let needed = suffix_end + 128;
                                if suffix_scratch.len() < needed {
                                    suffix_scratch.resize(needed, 0);
                                }
                                symbol_table.decode_trusted_prefix(
                                    raw_wire,
                                    suffix_end,
                                    &mut suffix_scratch[..needed],
                                )?;
                                collect_front_coded_sparse(
                                    lens,
                                    lcps,
                                    &suffix_scratch[..suffix_end],
                                    sorted_unique_ids,
                                    out_data,
                                    out_offsets,
                                );
                                Ok::<_, CodecError>(())
                            },
                        )?;
                    } else {
                        collect_front_coded_sparse(
                            lens,
                            lcps,
                            raw_wire,
                            sorted_unique_ids,
                            out_data,
                            out_offsets,
                        );
                    }
                    Ok::<_, CodecError>(())
                },
            )
        },
    )
}

fn decode_deferred_raw_sparse(
    deferred: &DeferredAnchorWire,
    anchor_lens: &BorrowedPackedU32<'_>,
    raw_wire: &[u8],
    sorted_unique_ids: &[u32],
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<u32>,
) -> Result<(), CodecError> {
    let mut spans = Vec::with_capacity(sorted_unique_ids.len());
    let end_offset = anchor_lens.collect_spans_at(sorted_unique_ids, &mut spans)? as usize;
    let total: usize = spans.iter().map(|&(_, len)| len as usize).sum();
    out_data.reserve(total + DECODE_BUFFER_PADDING as usize);
    out_offsets.reserve(sorted_unique_ids.len());
    if deferred.anchor_wire_compressed {
        let symbol_table = deferred
            .symbol_table
            .as_deref()
            .expect("compressed deferred anchors always carry SymbolTable");
        with_query_scratch(
            |scratch| &scratch.front_code_suffixes,
            |suffix_scratch| {
                let needed = end_offset + 128;
                if suffix_scratch.len() < needed {
                    suffix_scratch.resize(needed, 0);
                }
                symbol_table.decode_trusted_prefix(
                    raw_wire,
                    end_offset,
                    &mut suffix_scratch[..needed],
                )?;
                copy_sparse_spans(suffix_scratch, &spans, out_data, out_offsets);
                Ok::<_, CodecError>(())
            },
        )?;
    } else {
        copy_sparse_spans(raw_wire, &spans, out_data, out_offsets);
    }
    Ok(())
}

fn copy_sparse_spans(
    src: &[u8],
    spans: &[(u32, u32)],
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<u32>,
) {
    let mut written = 0u32;
    for &(start, len) in spans {
        if len > 0 {
            let start = start as usize;
            out_data.extend_from_slice(&src[start..start + len as usize]);
            written += len;
        }
        out_offsets.push(written);
    }
}

fn collect_front_coded_sparse(
    lens: &[u32],
    lcps: &[u32],
    suffixes: &[u8],
    sorted_unique_ids: &[u32],
    out_data: &mut Vec<u8>,
    out_offsets: &mut Vec<u32>,
) {
    let max_id = *sorted_unique_ids
        .last()
        .expect("sorted_unique_ids is non-empty") as usize;
    out_offsets.reserve(sorted_unique_ids.len());
    with_query_scratch(
        |scratch| &scratch.row,
        |current| {
            let mut suffix_pos = 0usize;
            let mut uid_idx = 0usize;
            let mut written = 0u32;
            for i in 0..=max_id {
                let shared = if i == 0 { 0 } else { lcps[i - 1] as usize };
                let curr_len = lens[i] as usize;
                let suffix_len = curr_len - shared;
                let is_wanted = sorted_unique_ids[uid_idx] as usize == i;
                if is_wanted {
                    if current.len() < curr_len {
                        current.resize(curr_len, 0);
                    }
                    if suffix_len > 0 {
                        current[shared..curr_len]
                            .copy_from_slice(&suffixes[suffix_pos..suffix_pos + suffix_len]);
                    }
                    out_data.extend_from_slice(&current[..curr_len]);
                    written += narrow::<u32, _>(curr_len);
                    out_offsets.push(written);
                    uid_idx += 1;
                    if uid_idx == sorted_unique_ids.len() {
                        break;
                    }
                } else {
                    let next_lcp = lcps[i] as usize;
                    if next_lcp > shared {
                        if current.len() < next_lcp {
                            current.resize(next_lcp, 0);
                        }
                        let copy_len = next_lcp - shared;
                        current[shared..next_lcp]
                            .copy_from_slice(&suffixes[suffix_pos..suffix_pos + copy_len]);
                    }
                }
                suffix_pos += suffix_len;
            }
        },
    );
}

/// Read and strictly sort-validate a `WholeDictionary` anchor table.
fn read_sorted_anchor_table<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    header: &ParsedHeader<'_, S>,
    decoded_bytes_max: usize,
    symbol_table: Option<&SymbolTable>,
) -> Result<AnchorTable<Sorted>, CodecError> {
    assert_eq!(
        header.flags.anchor_mode,
        AnchorMode::WholeDictionary,
        "read_sorted_anchor_table is only for WholeDictionary blocks"
    );
    read_sorted_anchor_table_inner::<S>(
        reader,
        header.anchor_front_coded,
        header.flags.anchor_wire_compressed,
        header.row_count as usize,
        decoded_bytes_max,
        symbol_table,
    )
}

pub(super) fn read_sorted_anchor_table_inner<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    anchor_front_coded: bool,
    anchor_wire_compressed: bool,
    row_count: usize,
    decoded_bytes_max: usize,
    symbol_table: Option<&SymbolTable>,
) -> Result<AnchorTable<Sorted>, CodecError> {
    let anchor_count = reader.read_u32_le()? as usize;
    check_anchor_count(
        AnchorMode::WholeDictionary,
        anchor_front_coded,
        row_count,
        anchor_count,
    )?;
    let byte_offsets = read_packed_u32_lens(reader, anchor_count)?;
    let payload = resolve_anchor_payload_flags(anchor_wire_compressed, symbol_table)?;
    if anchor_front_coded {
        return read_front_coded_anchor_table::<S>(
            reader,
            anchor_count,
            byte_offsets,
            payload,
            decoded_bytes_max,
        );
    }
    let raw = read_raw_anchor_buffers::<S>(
        reader,
        anchor_count,
        byte_offsets,
        payload,
        decoded_bytes_max,
    )?;
    let len_max = if S::IS_TRUSTED {
        raw.byte_offsets
            .windows(2)
            .map(|pair| (pair[1] - pair[0]) as usize)
            .max()
            .unwrap_or(0)
    } else {
        validate_whole_dictionary_sorted(&raw.data, &raw.byte_offsets, anchor_count)?
    };
    assert!(
        len_max <= raw.byte_offsets[anchor_count] as usize,
        "it is one anchor's length"
    );
    let wire_state = if raw.wire_compressed {
        AnchorWireState::Compressed(None)
    } else {
        AnchorWireState::Raw
    };
    Ok(AnchorTable::new_sorted(
        raw.data,
        raw.byte_offsets,
        wire_state,
        narrow(len_max),
    ))
}

/// Read an unsorted prefix-frame anchor table (`Stride8Prefix` or `PrefixDictionary`).
fn read_unsorted_anchor_table<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    header: &ParsedHeader<'_, S>,
    decoded_bytes_max: usize,
    symbol_table: Option<&SymbolTable>,
) -> Result<AnchorTable<Unsorted>, CodecError> {
    let anchor_mode = header.flags.anchor_mode;
    assert!(
        matches!(
            anchor_mode,
            AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary
        ),
        "read_unsorted_anchor_table is only for prefix-framed blocks"
    );
    let anchor_count = reader.read_u32_le()? as usize;
    read_anchor_table_check_count(header, anchor_count)?;
    let byte_offsets = read_packed_u32_lens(reader, anchor_count)?;
    if anchor_mode == AnchorMode::PrefixDictionary && byte_offsets[1] != 0 {
        return Err(CodecError::CorruptBlock {
            detail: "PrefixDictionary anchor 0 must be the empty prefix",
        });
    }
    let payload = resolve_anchor_payload(header, symbol_table)?;
    let raw = read_raw_anchor_buffers::<S>(
        reader,
        anchor_count,
        byte_offsets,
        payload,
        decoded_bytes_max,
    )?;
    // An anchor table with no anchors has a longest anchor of 0 bytes.
    let len_max = raw
        .byte_offsets
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as usize)
        .max()
        .unwrap_or(0);
    assert!(
        len_max <= raw.byte_offsets[anchor_count] as usize,
        "it is one anchor's length"
    );
    let wire_state = if raw.wire_compressed {
        AnchorWireState::Compressed(None)
    } else {
        AnchorWireState::Raw
    };
    Ok(AnchorTable::new_unsorted(
        raw.data,
        raw.byte_offsets,
        wire_state,
        narrow(len_max),
    ))
}

/// Reject an anchor count that does not fit `anchor_mode`, `anchor_front_coded`, and `row_count`.
/// Shared by both [`FrseBlock::from_bytes`] and [`super::FrseBlockRef`] so wire validation rules
/// live in one place.
pub(super) fn check_anchor_count(
    anchor_mode: AnchorMode,
    anchor_front_coded: bool,
    row_count: usize,
    anchor_count: usize,
) -> Result<(), CodecError> {
    match anchor_mode {
        AnchorMode::WholeDictionary => {
            if row_count > 0 && anchor_count == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDictionary block has rows but zero anchors",
                });
            }
            if anchor_front_coded && anchor_count < 2 {
                return Err(CodecError::CorruptBlock {
                    detail: "front-coded anchor table requires at least 2 anchors",
                });
            }
        }
        AnchorMode::Stride8Prefix => {
            if anchor_count != row_count.div_ceil(STRIDE8_ROWS) {
                return Err(CodecError::CorruptBlock {
                    detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
                });
            }
        }
        AnchorMode::PrefixDictionary => {
            if !(1..=PREFIX_DICTIONARY_PREFIXES_MAX + 1).contains(&anchor_count) {
                return Err(CodecError::CorruptBlock {
                    detail: "PrefixDictionary anchor count must be in 1..=256",
                });
            }
        }
        AnchorMode::Direct => unreachable!("from_bytes reads no anchor table for Direct blocks"),
    }
    Ok(())
}

/// Reject an anchor count that does not fit the block's anchor mode and row count.
fn read_anchor_table_check_count<S: IntegrityChecked>(
    header: &ParsedHeader<'_, S>,
    anchor_count: usize,
) -> Result<(), CodecError> {
    check_anchor_count(
        header.flags.anchor_mode,
        header.anchor_front_coded,
        header.row_count as usize,
        anchor_count,
    )
}

/// Lockstep O(1)-per-row helper advancing `exception_cursor` over sorted
/// `RadixExceptions::row_ids`.
#[inline]
fn next_exception_index(
    exceptions: Option<&RadixExceptions>,
    exception_cursor: &mut usize,
    row_index: usize,
) -> Option<usize> {
    let exception_table = exceptions?;
    if *exception_cursor < exception_table.row_ids().len()
        && exception_table.row_ids()[*exception_cursor] as usize == row_index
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
    row_count: usize,
    validity: Option<&[u8]>,
    exceptions: Option<&RadixExceptions>,
    residual_len: impl Fn(usize) -> usize,
    mut row_packed_len: impl FnMut(usize) -> Result<u32, CodecError>,
) -> Result<(Vec<u32>, usize), CodecError> {
    let offsets_capacity = row_count.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "residual offset count overflow",
    })?;
    let mut byte_offsets = Vec::with_capacity(offsets_capacity);
    byte_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut exception_cursor = 0usize;
    for row_index in 0..row_count {
        let is_valid = is_valid_bit(validity, row_index);
        if let Some(exception_table) = exceptions
            && let Some(exception_index) =
                next_exception_index(Some(exception_table), &mut exception_cursor, row_index)
        {
            if !is_valid {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception cannot reference a NULL row",
                });
            }
            if exception_table.len_of(exception_index) != residual_len(row_index) {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception byte length does not match row residual length",
                });
            }
            byte_offsets.push(running_offset);
            continue;
        }
        if !is_valid {
            byte_offsets.push(running_offset);
            continue;
        }
        let packed_len = row_packed_len(row_index)?;
        running_offset =
            running_offset
                .checked_add(packed_len)
                .ok_or(CodecError::CorruptBlock {
                    detail: "residual payload offset overflow",
                })?;
        byte_offsets.push(running_offset);
    }
    assert_eq!(
        byte_offsets.len(),
        row_count + 1,
        "a leading 0 plus one end offset per row"
    );
    if let Some(exception_table) = exceptions {
        assert_eq!(
            exception_cursor,
            exception_table.len(),
            "RadixExceptions::read_wire keeps row ids strictly ascending and in bounds, so the \
             row walk visits every exception"
        );
    }
    Ok((byte_offsets, running_offset as usize))
}

/// Validate every non-null, non-exception row slice in a radix residual payload against `is_valid`.
/// Rejects with `CorruptBlock { detail }`.
fn validate_radix_rows(
    layout: FramedLayout<'_>,
    exceptions: Option<&RadixExceptions>,
    raw_payload: &[u8],
    detail: &'static str,
    row_span: impl Fn(usize) -> (usize, usize),
    is_valid_row: impl Fn(usize, &[u8]) -> bool,
) -> Result<(), CodecError> {
    let mut exception_cursor = 0usize;
    for row_index in 0..layout.row_count() {
        if next_exception_index(exceptions, &mut exception_cursor, row_index).is_some() {
            continue;
        }
        if !is_valid_bit(layout.validity, row_index) {
            continue;
        }
        let (packed_start, packed_end) = row_span(row_index);
        if !is_valid_row(row_index, &raw_payload[packed_start..packed_end]) {
            return Err(CodecError::CorruptBlock { detail });
        }
    }
    if let Some(exception_table) = exceptions {
        assert_eq!(
            exception_cursor,
            exception_table.len(),
            "RadixExceptions::read_wire keeps row ids strictly ascending and in bounds, so the \
             row walk visits every exception"
        );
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

fn read_residual_offsets_and_len<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    mode: ResidualMode,
    layout: FramedLayout<'_>,
    exceptions: Option<&RadixExceptions>,
    codecs: &ResidualCodecs<'_>,
) -> Result<(Option<Vec<u32>>, usize), CodecError> {
    let residual_len = |row_index: usize| layout.residual_len(row_index);
    match mode {
        ResidualMode::Symbol => {
            let Some(symbol_table) = codecs.symbol_table else {
                return Err(CodecError::CorruptBlock {
                    detail: "Symbol residual mode present without symbol dictionary",
                });
            };
            let token_offsets = read_packed_u32_lens(reader, layout.row_count())?;
            let expected = symbol_table
                .checked_payload_byte_len(token_offsets[layout.row_count()] as usize)?;
            Ok((Some(token_offsets), expected))
        }
        ResidualMode::Nibble16 => {
            let (byte_offsets, expected) = accumulate_radix_offsets(
                layout.row_count(),
                layout.validity,
                exceptions,
                residual_len,
                |row_index| Ok(narrow::<u32, _>(residual_len(row_index)).div_ceil(2)),
            )?;
            Ok((Some(byte_offsets), expected))
        }
        ResidualMode::SkeletonNibble16 => {
            let RadixWireHeader::SkeletonNibble16 { skeleton, .. } = &codecs.radix_header else {
                unreachable!("SkeletonNibble16 always parses SkeletonTemplate header")
            };
            read_residual_offsets_and_len_skeleton::<S>(layout, exceptions, skeleton)
        }
        ResidualMode::Radix64 => {
            let (byte_offsets, expected) = accumulate_radix_offsets(
                layout.row_count(),
                layout.validity,
                exceptions,
                residual_len,
                |row_index| {
                    let bits = (residual_len(row_index) as u64) * 6;
                    u32::try_from(bits.div_ceil(8)).map_err(|_| CodecError::CorruptBlock {
                        detail: "residual payload offset overflow",
                    })
                },
            )?;
            Ok((Some(byte_offsets), expected))
        }
        ResidualMode::Raw => {
            if layout.prefix.is_none() {
                Ok((None, layout.row_out_offsets[layout.row_count()] as usize))
            } else {
                let (byte_offsets, expected) = accumulate_radix_offsets(
                    layout.row_count(),
                    layout.validity,
                    None,
                    residual_len,
                    |row_index| Ok(narrow(residual_len(row_index))),
                )?;
                Ok((Some(byte_offsets), expected))
            }
        }
        ResidualMode::Empty => {
            unreachable!("read_residuals returns ResidualData::Empty before reading offsets")
        }
    }
}

/// `SkeletonNibble16` row offsets and payload length: every non-NULL, non-exception row must be
/// exactly `skeleton.total_len()` bytes. A clean non-nullable block needs no offsets (each row
/// packs to the same length).
fn read_residual_offsets_and_len_skeleton<S: IntegrityChecked>(
    layout: FramedLayout<'_>,
    exceptions: Option<&RadixExceptions>,
    skeleton: &SkeletonTemplate,
) -> Result<(Option<Vec<u32>>, usize), CodecError> {
    let residual_len = |row_index: usize| layout.residual_len(row_index);
    let skeleton_packed_len = usize::from(skeleton.variable_len()).div_ceil(2);
    let total_len = usize::from(skeleton.total_len());
    // With no exceptions and no NULLs, every row packs to the same length.
    let every_row_packed = exceptions.is_none() && layout.validity.is_none();
    if every_row_packed {
        if !S::IS_TRUSTED {
            for row_index in 0..layout.row_count() {
                if residual_len(row_index) != total_len {
                    return Err(CodecError::CorruptBlock {
                        detail: "SkeletonNibble16 residual length mismatch",
                    });
                }
            }
        }
        let expected = layout.row_count().checked_mul(skeleton_packed_len).ok_or(
            CodecError::CorruptBlock {
                detail: "residual payload offset overflow",
            },
        )?;
        return Ok((None, expected));
    }
    let packed_len_u32: u32 = narrow(skeleton_packed_len);
    let (byte_offsets, expected) = accumulate_radix_offsets(
        layout.row_count(),
        layout.validity,
        exceptions,
        residual_len,
        |row_index| {
            if !S::IS_TRUSTED && residual_len(row_index) != total_len {
                return Err(CodecError::CorruptBlock {
                    detail: "SkeletonNibble16 residual length mismatch",
                });
            }
            Ok(packed_len_u32)
        },
    )?;
    Ok((Some(byte_offsets), expected))
}

fn read_residuals<S: IntegrityChecked>(
    reader: &mut WireReader<'_>,
    flags: HeaderFlags,
    layout: FramedLayout<'_>,
    codecs: ResidualCodecs<'_>,
) -> Result<ResidualData, CodecError> {
    if flags.residual_mode == ResidualMode::Empty {
        if !S::IS_TRUSTED {
            for row_index in 0..layout.row_count() {
                if layout.residual_len(row_index) != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "Empty residual mode has non-zero residual length",
                    });
                }
            }
        }
        return Ok(ResidualData::Empty);
    }

    let exceptions = if flags.has_exceptions {
        Some(Box::new(RadixExceptions::read_wire(
            reader,
            layout.row_count(),
        )?))
    } else {
        None
    };

    let (optional_offsets, expected_payload_len) = read_residual_offsets_and_len::<S>(
        reader,
        flags.residual_mode,
        layout,
        exceptions.as_deref(),
        &codecs,
    )?;

    let payload_len = reader.read_u32_le()? as usize;
    if expected_payload_len != payload_len {
        return Err(CodecError::CorruptBlock {
            detail: "residual payload length does not match sum of row payload lengths",
        });
    }
    let raw_payload = reader.read_bytes(payload_len)?;

    build_validated_residuals::<S>(
        flags.residual_mode,
        layout,
        exceptions,
        optional_offsets,
        raw_payload,
        codecs,
    )
}

fn build_validated_residuals<S: IntegrityChecked>(
    mode: ResidualMode,
    layout: FramedLayout<'_>,
    exceptions: Option<Box<RadixExceptions>>,
    optional_offsets: Option<Vec<u32>>,
    raw_payload: &[u8],
    codecs: ResidualCodecs<'_>,
) -> Result<ResidualData, CodecError> {
    let ResidualCodecs {
        symbol_table,
        radix_header,
    } = codecs;
    let expect_offsets = |byte_offsets: Option<Vec<u32>>| {
        byte_offsets.expect("read_residual_offsets_and_len always returns this mode's row offsets")
    };
    let radix = match mode {
        ResidualMode::Symbol => {
            let token_offsets = expect_offsets(optional_offsets);
            return build_validated_residuals_symbol::<S>(
                layout,
                symbol_table,
                token_offsets,
                raw_payload,
            );
        }
        ResidualMode::Nibble16 => {
            let RadixWireHeader::Nibble16(alphabet) = radix_header else {
                unreachable!("Nibble16 always parses Alphabet16 header")
            };
            let byte_offsets = expect_offsets(optional_offsets);
            RadixResidual::Nibble16(build_validated_nibble16_residual::<S>(
                layout,
                alphabet,
                byte_offsets,
                exceptions,
                raw_payload,
            )?)
        }
        ResidualMode::SkeletonNibble16 => {
            let RadixWireHeader::SkeletonNibble16 { alphabet, skeleton } = radix_header else {
                unreachable!("SkeletonNibble16 always parses SkeletonTemplate header")
            };
            build_validated_residuals_skeleton::<S>(
                layout,
                alphabet,
                skeleton,
                optional_offsets,
                exceptions,
                raw_payload,
            )?
        }
        ResidualMode::Radix64 => {
            let RadixWireHeader::Radix64(alphabet) = radix_header else {
                unreachable!("Radix64 always parses Alphabet64 header")
            };
            let byte_offsets = expect_offsets(optional_offsets);
            RadixResidual::Radix64(build_validated_radix64_residual::<S>(
                layout,
                alphabet,
                byte_offsets,
                exceptions,
                raw_payload,
                "Radix64 payload has out-of-alphabet digit or non-zero padding",
            )?)
        }
        ResidualMode::Raw => {
            return Ok(ResidualData::Raw {
                byte_offsets: optional_offsets,
                payload: copy_padded_payload(raw_payload),
            });
        }
        ResidualMode::Empty => {
            unreachable!("read_residuals returns ResidualData::Empty before reading offsets")
        }
    };
    Ok(ResidualData::Radix(radix))
}

/// Validate a continuous per-row `Symbol` token stream (on untrusted loads), then build the residual.
fn build_validated_residuals_symbol<S: IntegrityChecked>(
    layout: FramedLayout<'_>,
    symbol_table: Option<&Arc<SymbolTable>>,
    token_offsets: Vec<u32>,
    raw_payload: &[u8],
) -> Result<ResidualData, CodecError> {
    let Some(symbol_table) = symbol_table else {
        return Err(CodecError::CorruptBlock {
            detail: "Symbol residual mode present without symbol dictionary",
        });
    };
    if !S::IS_TRUSTED {
        symbol_table.validate_rows_stream(
            raw_payload,
            &token_offsets,
            layout.row_count(),
            |row_index: usize| layout.residual_len(row_index),
        )?;
    }
    Ok(ResidualData::Symbol {
        symbol_table: Arc::clone(symbol_table),
        token_offsets,
        payload: copy_padded_payload(raw_payload),
    })
}

/// Validate every `Nibble16` row's digits and odd-length padding (on untrusted loads), then build
/// the residual.
///
/// When `digits < 16`, a single flat byte scan over `raw_payload` validates all nibble digits
/// (canonical zero padding nibbles always satisfy `0 < digits`), leaving only odd-length rows to
/// verify their zero high-nibble padding.
fn build_validated_nibble16_residual<S: IntegrityChecked>(
    layout: FramedLayout<'_>,
    alphabet: Box<Alphabet16>,
    byte_offsets: Vec<u32>,
    exceptions: Option<Box<RadixExceptions>>,
    raw_payload: &[u8],
) -> Result<PackedResidual<Alphabet16>, CodecError> {
    if !S::IS_TRUSTED {
        const DETAIL: &str = "Nibble16 payload has out-of-alphabet digit or non-zero padding";
        let digits = alphabet.digits();
        if digits < 16 {
            let limit = narrow::<u8, _>(digits);
            if !raw_payload
                .iter()
                .all(|&byte| (byte & 0x0F) < limit && (byte >> 4) < limit)
            {
                return Err(CodecError::CorruptBlock { detail: DETAIL });
            }
        }
        validate_radix_rows(
            layout,
            exceptions.as_deref(),
            raw_payload,
            DETAIL,
            |row_index| {
                (
                    byte_offsets[row_index] as usize,
                    byte_offsets[row_index + 1] as usize,
                )
            },
            |row_index, compressed| {
                let residual_len = layout.residual_len(row_index);
                if residual_len & 1 == 0 {
                    return true;
                }
                compressed[residual_len / 2] >> 4 == 0
            },
        )?;
    }
    Ok(PackedResidual {
        alphabet,
        byte_offsets,
        payload: copy_padded_payload(raw_payload),
        exceptions,
    })
}

/// Validate every `Radix64` row's digits and padding (on untrusted loads), then build the residual.
fn build_validated_radix64_residual<S: IntegrityChecked>(
    layout: FramedLayout<'_>,
    alphabet: Box<Alphabet64>,
    byte_offsets: Vec<u32>,
    exceptions: Option<Box<RadixExceptions>>,
    raw_payload: &[u8],
    detail: &'static str,
) -> Result<PackedResidual<Alphabet64>, CodecError> {
    if !S::IS_TRUSTED {
        let digits = alphabet.canonical_digits();
        validate_radix_rows(
            layout,
            exceptions.as_deref(),
            raw_payload,
            detail,
            |row_index| {
                (
                    byte_offsets[row_index] as usize,
                    byte_offsets[row_index + 1] as usize,
                )
            },
            |row_index, compressed| {
                let residual_len = layout.residual_len(row_index);
                if digits >= 64 && (residual_len & 3) == 0 {
                    return true;
                }
                alphabet.is_canonical_row(compressed, residual_len, digits)
            },
        )?;
    }
    Ok(PackedResidual {
        alphabet,
        byte_offsets,
        payload: copy_padded_payload(raw_payload),
        exceptions,
    })
}

/// Validate every `SkeletonNibble16` row's variable digits and padding (on untrusted loads), then
/// build the residual.
fn build_validated_residuals_skeleton<S: IntegrityChecked>(
    layout: FramedLayout<'_>,
    alphabet: Box<Alphabet16>,
    skeleton: Box<SkeletonTemplate>,
    byte_offsets: Option<Vec<u32>>,
    exceptions: Option<Box<RadixExceptions>>,
    raw_payload: &[u8],
) -> Result<RadixResidual, CodecError> {
    if !S::IS_TRUSTED {
        const DETAIL: &str =
            "SkeletonNibble16 payload has out-of-alphabet digit or non-zero padding";
        let digits = alphabet.digits();
        let variable_len = usize::from(skeleton.variable_len());
        if variable_len & 1 == 0 {
            // Even variable length has no padding nibble; when `digits == 16`, every byte is valid.
            if digits < 16 {
                let limit = narrow::<u8, _>(digits);
                if !raw_payload
                    .iter()
                    .all(|&byte| (byte & 0x0F) < limit && (byte >> 4) < limit)
                {
                    return Err(CodecError::CorruptBlock { detail: DETAIL });
                }
            }
        } else {
            let skeleton_packed_len = variable_len.div_ceil(2);
            validate_radix_rows(
                layout,
                exceptions.as_deref(),
                raw_payload,
                DETAIL,
                |row_index| {
                    skeleton_row_span(byte_offsets.as_deref(), skeleton_packed_len, row_index)
                },
                |_, compressed| alphabet.is_canonical(compressed, variable_len, digits),
            )?;
        }
    }
    Ok(RadixResidual::SkeletonNibble16(SkeletonResidual {
        alphabet,
        skeleton,
        byte_offsets,
        payload: copy_padded_payload(raw_payload),
        exceptions,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_coded_cached_uncompressed_counting_and_vec_agree() {
        let entries: Vec<String> = (0..150)
            .map(|i| format!("https://example.com/api/v1/resource/item-{i:04}"))
            .collect();
        let mut data = Vec::new();
        let mut byte_offsets = Vec::with_capacity(entries.len() + 1);
        byte_offsets.push(0u32);
        let mut len_max = 0u32;
        for entry in &entries {
            data.extend_from_slice(entry.as_bytes());
            byte_offsets.push(narrow(data.len()));
            len_max = len_max.max(narrow(entry.len()));
        }
        let anchors = AnchorTable::new_unsorted(data, byte_offsets, AnchorWireState::Raw, len_max);

        let mut lcps = Vec::with_capacity(entries.len() - 1);
        for i in 1..entries.len() {
            lcps.push(narrow(lcp_len(anchors.slice(i - 1), anchors.slice(i))));
        }
        let mut lcp_wire = Vec::new();
        write_packed_u32_slice(&lcps, &mut lcp_wire);

        let mut vec_out = Vec::new();
        write_front_coded_cached_uncompressed(&anchors, &lcp_wire, &mut vec_out);

        let mut counter = CountingSink::default();
        write_front_coded_cached_uncompressed(&anchors, &lcp_wire, &mut counter);
        assert_eq!(counter.written_bytes(), vec_out.len() as u64);
    }

    #[test]
    fn wire_len_is_lazy_on_encode_and_populated_by_to_bytes_or_compressed_bytes() {
        let rows: [&[u8]; 4] = [b"alpha", b"beta", b"gamma", b"alpha"];
        let block = crate::FrseCodec::default().encode(&rows).expect("encode");
        assert!(block.wire_len.get().is_none());

        let block_before = block.clone();
        assert!(block_before.wire_len.get().is_none());

        let wire = block.to_bytes();
        assert_eq!(block.wire_len.get(), Some(&(wire.len() as u64)));
        assert_eq!(block.compressed_bytes(), wire.len() as u64);

        let computed = block_before.compressed_bytes();
        assert_eq!(block_before.wire_len.get(), Some(&computed));
        assert_eq!(block_before.to_bytes().len() as u64, computed);
        assert_eq!(computed, wire.len() as u64);

        let decoded = FrseBlock::from_bytes(&wire, &ReadOptions::new()).expect("from_bytes");
        assert_eq!(decoded.wire_len.get(), Some(&(wire.len() as u64)));
        assert_eq!(decoded.compressed_bytes(), wire.len() as u64);
    }

    fn sample_whole_dictionary_wire() -> Vec<u8> {
        let dict: Vec<String> = (0..180)
            .map(|i| format!("https://example.org/search?q=item_{i:03}&tab=all"))
            .collect();
        let mut owned_rows = Vec::with_capacity(640);
        for g in 0..10usize {
            for lane in 0..64usize {
                let s = match g {
                    0 | 1 => dict[5].clone(),
                    2 | 3 if lane == 7 || lane == 51 => dict[42].clone(),
                    2 | 3 => dict[10].clone(),
                    _ => dict[(g * 31 + lane * 7) % dict.len()].clone(),
                };
                owned_rows.push(s);
            }
        }
        let refs: Vec<&[u8]> = owned_rows.iter().map(String::as_bytes).collect();
        let codec =
            crate::FrseCodec::with_config(crate::CodecConfig::default().with_checksum(true));
        let encoded = codec.encode(&refs).expect("encode");
        assert_eq!(encoded.anchor_mode(), AnchorMode::WholeDictionary);
        encoded.to_bytes()
    }

    fn is_whole_dict_offsets_init(block: &FrseBlock) -> bool {
        match &block.data {
            BlockData::WholeDictionary {
                group_out_offsets, ..
            } => group_out_offsets.get().is_some(),
            BlockData::Framed { .. } => panic!("expected WholeDictionary"),
        }
    }

    fn is_whole_dict_anchors_init(block: &FrseBlock) -> bool {
        match &block.data {
            BlockData::WholeDictionary { anchors, .. } => anchors.is_materialized(),
            BlockData::Framed { .. } => panic!("expected WholeDictionary"),
        }
    }

    fn build_whole_dict_wire_variants(
        include_empty: bool,
        with_nulls: bool,
    ) -> Vec<(&'static str, Vec<u8>)> {
        let codec =
            crate::FrseCodec::with_config(crate::CodecConfig::default().with_checksum(true));
        let mut dict: Vec<String> = (0..180)
            .map(|i| format!("https://example.org/trace?id=item_{i:03}&env=prod"))
            .collect();
        if include_empty {
            dict.push(String::new());
        }
        let row_count = 640usize;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        let rows: Vec<&[u8]> = (0..row_count)
            .map(|i| {
                let is_null = with_nulls && (i % 7 == 0);
                if !is_null {
                    validity[i / 8] |= 1u8 << (i % 8);
                }
                if is_null || (include_empty && i % 5 == 0) {
                    b"".as_slice()
                } else {
                    dict[(i * 13 + 7) % dict.len()].as_bytes()
                }
            })
            .collect();
        let input = if with_nulls {
            crate::EncodeInput::slices(&rows).with_validity(&validity)
        } else {
            crate::EncodeInput::slices(&rows)
        };
        let mut base = codec
            .encode_with(input, crate::EncodeOptions::default())
            .expect("encode WholeDictionary");
        assert_eq!(base.anchor_mode(), AnchorMode::WholeDictionary);
        assert!(base.symbol_table.is_some());

        let mut variants = Vec::new();
        // 1. Symbol + FrontCoded
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::FrontCoded {
                wire_compressed: true,
                cached_lcp: None,
                cached_compressed: None,
            };
        }
        base.wire_len = OnceLock::new();
        variants.push(("sym+front_coded", base.to_bytes()));

        // 2. FrontCoded only
        base.symbol_table = None;
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::FrontCoded {
                wire_compressed: false,
                cached_lcp: None,
                cached_compressed: None,
            };
        }
        base.wire_len = OnceLock::new();
        variants.push(("front_coded", base.to_bytes()));

        // 3. Raw
        if let BlockData::WholeDictionary { anchors, .. } = &mut base.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::Raw;
        }
        base.wire_len = OnceLock::new();
        variants.push(("raw", base.to_bytes()));
        variants
    }

    fn assert_empty_filters_match(
        label: &str,
        untrusted: &FrseBlock,
        trusted: &FrseBlock,
        mask: Option<&[u64]>,
    ) {
        let (mut bm_u, mut bm_t) = (Vec::new(), Vec::new());
        let mut fu = untrusted.filter();
        let mut ft = trusted.filter();
        if let Some(m) = mask {
            fu = fu.with_selection_mask(m);
            ft = ft.with_selection_mask(m);
        }
        fu.eq(b"", &mut bm_u).expect("eq");
        ft.eq(b"", &mut bm_t).expect("eq");
        assert_eq!(bm_t, bm_u, "eq('') {label}");
        fu.ne(b"", &mut bm_u).expect("ne");
        ft.ne(b"", &mut bm_t).expect("ne");
        assert_eq!(bm_t, bm_u, "ne('') {label}");
        fu.gt(b"", &mut bm_u).expect("gt");
        ft.gt(b"", &mut bm_t).expect("gt");
        assert_eq!(bm_t, bm_u, "gt('') {label}");
        fu.le(b"", &mut bm_u).expect("le");
        ft.le(b"", &mut bm_t).expect("le");
        assert_eq!(bm_t, bm_u, "le('') {label}");
        fu.ignore_ascii_case().eq(b"", &mut bm_u).expect("eq ci");
        ft.ignore_ascii_case().eq(b"", &mut bm_t).expect("eq ci");
        assert_eq!(bm_t, bm_u, "eq_ci('') {label}");
    }

    fn assert_lazy_empty_predicates_match(label: &str, wire: &[u8]) {
        use std::ops::Bound;

        let untrusted = FrseBlock::from_bytes(wire, &ReadOptions::default()).expect("from_bytes");
        let trusted =
            FrseBlock::from_bytes_trusted(wire, &ReadOptions::default()).expect("trusted");
        assert!(is_whole_dict_anchors_init(&untrusted), "{label}");
        assert!(!is_whole_dict_anchors_init(&trusted), "{label}");
        assert!(!is_whole_dict_offsets_init(&trusted), "{label}");

        let selection: Vec<u64> = (0..trusted.row_count().div_ceil(64))
            .map(|w| 0x5555_AAAA_3333_CCCCu64.rotate_left(w * 7))
            .collect();
        for mask in [None, Some(selection.as_slice())] {
            assert_empty_filters_match(label, &untrusted, &trusted, mask);
        }

        for row_id in [0u32, 1, 5, 7, 63, 64, trusted.row_count() - 1] {
            assert_eq!(
                trusted.rows().eq(row_id, b"").expect("row eq"),
                untrusted.rows().eq(row_id, b"").expect("row eq")
            );
            assert_eq!(
                trusted.rows().ne(row_id, b"").expect("row ne"),
                untrusted.rows().ne(row_id, b"").expect("row ne")
            );
            assert_eq!(
                trusted.rows().gt(row_id, b"").expect("row gt"),
                untrusted.rows().gt(row_id, b"").expect("row gt")
            );
            assert_eq!(
                trusted.rows().le(row_id, b"").expect("row le"),
                untrusted.rows().le(row_id, b"").expect("row le")
            );
        }

        assert_eq!(
            trusted.prune().might_contain(b""),
            untrusted.prune().might_contain(b"")
        );
        assert_eq!(
            trusted
                .prune()
                .might_contain_range(Bound::Excluded(b""), Bound::Unbounded),
            untrusted
                .prune()
                .might_contain_range(Bound::Excluded(b""), Bound::Unbounded)
        );
        assert_eq!(trusted.compressed_bytes(), untrusted.compressed_bytes());
        assert_eq!(trusted.to_bytes(), wire);

        let cloned = trusted.clone();
        assert!(!is_whole_dict_anchors_init(&trusted), "{label}");
        assert!(!is_whole_dict_anchors_init(&cloned), "{label}");
        assert!(!is_whole_dict_offsets_init(&trusted), "{label}");
    }

    #[test]
    fn from_bytes_trusted_lazy_anchors_empty_predicates_stay_unmaterialized() {
        for (include_empty, with_nulls) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            for (label, wire) in build_whole_dict_wire_variants(include_empty, with_nulls) {
                assert_lazy_empty_predicates_match(label, &wire);
            }
        }
    }

    #[test]
    fn from_bytes_trusted_lazy_anchors_materialize_on_demand_parity() {
        for (label, wire) in build_whole_dict_wire_variants(true, true) {
            let untrusted =
                FrseBlock::from_bytes(&wire, &ReadOptions::default()).expect("from_bytes");
            let probe = b"https://example.org/trace?id=item_042&env=prod";

            // 1. filter().contains()
            let t1 = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default()).expect("t1");
            assert!(!is_whole_dict_anchors_init(&t1));
            let (mut bm_u, mut bm_t) = (Vec::new(), Vec::new());
            untrusted
                .filter()
                .contains(b"item_042", &mut bm_u)
                .expect("u");
            t1.filter().contains(b"item_042", &mut bm_t).expect("t");
            assert!(is_whole_dict_anchors_init(&t1), "contains {label}");
            assert_eq!(bm_t, bm_u, "contains {label}");

            // 2. filter().eq(non_empty)
            let t2 = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default()).expect("t2");
            assert!(!is_whole_dict_anchors_init(&t2));
            untrusted.filter().eq(probe, &mut bm_u).expect("u");
            t2.filter().eq(probe, &mut bm_t).expect("t");
            assert!(is_whole_dict_anchors_init(&t2), "eq {label}");
            assert_eq!(bm_t, bm_u, "eq {label}");

            // 3. decode().all()
            let t3 = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default()).expect("t3");
            assert!(!is_whole_dict_anchors_init(&t3));
            let (mut all_u, mut off_u, mut all_t, mut off_t) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            untrusted.decode().all(&mut all_u, &mut off_u);
            t3.decode().all(&mut all_t, &mut off_t);
            assert!(is_whole_dict_anchors_init(&t3), "all {label}");
            assert_eq!((&all_t, &off_t), (&all_u, &off_u), "all {label}");
            assert_eq!(t3.to_bytes(), wire, "to_bytes after materialize {label}");

            // 4. decode().range()
            let t4 = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default()).expect("t4");
            assert!(!is_whole_dict_anchors_init(&t4));
            untrusted
                .decode()
                .range(10..150, &mut all_u, &mut off_u)
                .expect("u");
            t4.decode()
                .range(10..150, &mut all_t, &mut off_t)
                .expect("t");
            assert!(is_whole_dict_anchors_init(&t4), "range {label}");
            assert_eq!((&all_t, &off_t), (&all_u, &off_u), "range {label}");

            // 5. as_whole_dictionary()
            let t5 = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default()).expect("t5");
            assert!(!is_whole_dict_anchors_init(&t5));
            let eu = untrusted.as_whole_dictionary().expect("eu");
            let et = t5.as_whole_dictionary().expect("et");
            assert!(is_whole_dict_anchors_init(&t5), "export {label}");
            assert_eq!(et.dictionary_data(), eu.dictionary_data());
            assert_eq!(et.dictionary_offsets(), eu.dictionary_offsets());
        }
    }

    #[test]
    fn from_bytes_trusted_lazy_whole_dictionary_matches_from_bytes() {
        let wire = sample_whole_dictionary_wire();
        let untrusted = FrseBlock::from_bytes(&wire, &ReadOptions::default()).expect("from_bytes");
        let trusted = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default())
            .expect("from_bytes_trusted");
        let block_ref = crate::FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default())
            .expect("block_ref");
        let from_ref = block_ref.to_owned_block().expect("to_owned_block");

        assert!(is_whole_dict_offsets_init(&untrusted));
        assert!(!is_whole_dict_offsets_init(&trusted));
        assert!(!is_whole_dict_offsets_init(&from_ref));

        let (mut mask_u, mut mask_t) = (vec![0u64; 10], vec![0u64; 10]);
        untrusted
            .filter()
            .contains(b"item_042", &mut mask_u)
            .unwrap();
        trusted.filter().contains(b"item_042", &mut mask_t).unwrap();
        assert_eq!(mask_t, mask_u);
        assert!(!is_whole_dict_offsets_init(&trusted));

        let (mut out_u, mut off_u) = (Vec::new(), Vec::new());
        let (mut out_t, mut off_t) = (Vec::new(), Vec::new());
        untrusted
            .decode()
            .mask(&mask_u, &mut out_u, &mut off_u)
            .unwrap();
        trusted
            .decode()
            .mask(&mask_t, &mut out_t, &mut off_t)
            .unwrap();
        assert_eq!((&out_t, &off_t), (&out_u, &off_u));
        assert!(!is_whole_dict_offsets_init(&trusted));

        assert_eq!(trusted.total_raw_bytes(), untrusted.total_raw_bytes());
        assert!(is_whole_dict_offsets_init(&trusted));

        let (mut all_u, mut all_off_u) = (Vec::new(), Vec::new());
        let (mut all_t, mut all_off_t) = (Vec::new(), Vec::new());
        let (mut all_r, mut all_off_r) = (Vec::new(), Vec::new());
        untrusted.decode().all(&mut all_u, &mut all_off_u);
        trusted.decode().all(&mut all_t, &mut all_off_t);
        from_ref.decode().all(&mut all_r, &mut all_off_r);
        assert!(is_whole_dict_offsets_init(&from_ref));
        assert_eq!((&all_t, &all_off_t), (&all_u, &all_off_u));
        assert_eq!((&all_r, &all_off_r), (&all_u, &all_off_u));

        let tight = ReadOptions::new().with_decoded_bytes_max(untrusted.total_raw_bytes() - 1);
        assert!(matches!(
            FrseBlock::from_bytes_trusted(&wire, &tight),
            Err(CodecError::LimitExceeded { .. })
        ));
    }

    fn assert_trusted_matches_untrusted(wire: &[u8]) {
        let untrusted = FrseBlock::from_bytes(wire, &ReadOptions::default()).expect("from_bytes");
        let trusted = FrseBlock::from_bytes_trusted(wire, &ReadOptions::default())
            .expect("from_bytes_trusted");
        let from_ref = crate::FrseBlockRef::from_bytes_trusted(wire, &ReadOptions::default())
            .expect("block_ref")
            .to_owned_block()
            .expect("to_owned_block");

        let (mut out_u, mut off_u) = (Vec::new(), Vec::new());
        let (mut out_t, mut off_t) = (Vec::new(), Vec::new());
        let (mut out_r, mut off_r) = (Vec::new(), Vec::new());
        untrusted.decode().all(&mut out_u, &mut off_u);
        trusted.decode().all(&mut out_t, &mut off_t);
        from_ref.decode().all(&mut out_r, &mut off_r);
        assert_eq!((&out_t, &off_t), (&out_u, &off_u));
        assert_eq!((&out_r, &off_r), (&out_u, &off_u));
        assert_eq!(trusted.to_bytes(), wire);
        assert_eq!(from_ref.to_bytes(), wire);
    }

    #[test]
    fn from_bytes_trusted_parity_whole_dict_u8_and_u12() {
        for symbols_max in [256u16, 4096u16] {
            let codec = crate::FrseCodec::with_config(
                crate::CodecConfig::default()
                    .with_symbols_max(symbols_max)
                    .expect("symbols_max")
                    .with_checksum(true),
            );
            let dict: Vec<String> = (0..180)
                .map(|i| format!("https://example.org/search?q=item_{i:03}&tab=all&lang=en"))
                .collect();
            let wd_rows: Vec<String> = (0..640)
                .map(|i| dict[(i * 13 + 7) % dict.len()].clone())
                .collect();
            let wd_refs: Vec<&[u8]> = wd_rows.iter().map(String::as_bytes).collect();
            let mut wd_block = codec.encode(&wd_refs).expect("encode WholeDictionary");
            assert_eq!(wd_block.anchor_mode(), AnchorMode::WholeDictionary);
            assert!(wd_block.symbol_table.is_some());

            // FrontCoded + SymbolCompressed
            if let BlockData::WholeDictionary { anchors, .. } = &mut wd_block.data {
                anchors.get_mut_eager().wire_state = AnchorWireState::FrontCoded {
                    wire_compressed: true,
                    cached_lcp: None,
                    cached_compressed: None,
                };
            }
            wd_block.wire_len = OnceLock::new();
            assert_trusted_matches_untrusted(&wd_block.to_bytes());

            // SymbolCompressed only (not front-coded)
            if let BlockData::WholeDictionary { anchors, .. } = &mut wd_block.data {
                anchors.get_mut_eager().wire_state = AnchorWireState::Compressed(None);
            }
            wd_block.wire_len = OnceLock::new();
            assert_trusted_matches_untrusted(&wd_block.to_bytes());

            // FrontCoded only (uncompressed suffixes, no symbol table needed)
            wd_block.symbol_table = None;
            if let BlockData::WholeDictionary { anchors, .. } = &mut wd_block.data {
                anchors.get_mut_eager().wire_state = AnchorWireState::FrontCoded {
                    wire_compressed: false,
                    cached_lcp: None,
                    cached_compressed: None,
                };
            }
            wd_block.wire_len = OnceLock::new();
            assert_trusted_matches_untrusted(&wd_block.to_bytes());

            // Raw (neither front-coded nor symbol-compressed)
            if let BlockData::WholeDictionary { anchors, .. } = &mut wd_block.data {
                anchors.get_mut_eager().wire_state = AnchorWireState::Raw;
            }
            wd_block.wire_len = OnceLock::new();
            assert_trusted_matches_untrusted(&wd_block.to_bytes());
        }
    }

    #[test]
    fn from_bytes_trusted_parity_framed_u8_and_u12() {
        for symbols_max in [256u16, 4096u16] {
            let codec = crate::FrseCodec::with_config(
                crate::CodecConfig::default()
                    .with_symbols_max(symbols_max)
                    .expect("symbols_max")
                    .with_checksum(true),
            );

            // 1. Framed: Direct × Symbol
            let words = [
                "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
                "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
            ];
            let direct_rows: Vec<String> = (0..512)
                .map(|i| {
                    format!(
                        "{:03x}-{}-{}-log_entry_{i}: status=ok path=/api/v1/resource/{}/detail?trace={:x}",
                        (i * 197 + 13) % 4096,
                        words[i % words.len()],
                        words[(i * 7 + 2) % words.len()],
                        i * 17 % 997,
                        i * 0x9e37
                    )
                })
                .collect();
            let direct_refs: Vec<&[u8]> = direct_rows.iter().map(String::as_bytes).collect();
            let direct_block = codec.encode(&direct_refs).expect("encode Direct×Symbol");
            assert_eq!(direct_block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(direct_block.residual_mode(), ResidualMode::Symbol);
            assert_trusted_matches_untrusted(&direct_block.to_bytes());

            // 2. Framed: PrefixDictionary × Symbol
            let prefixes = [
                "https://cdn.example.com/static/assets/v2/images/",
                "https://api.example.org/graphql/v3/queries/users/",
                "https://docs.example.net/reference/modules/core/",
                "https://media.example.io/streams/hd/segments/eu/",
            ];
            let pdict_rows: Vec<String> = (0..512)
                .map(|i| {
                    format!(
                        "{}{}_{i}_chunk_{}_meta={:x}&fmt=webp&tag={}",
                        prefixes[i % prefixes.len()],
                        words[(i * 5) % words.len()],
                        (i * 31) % 251,
                        i * 0x45d9,
                        words[(i * 11) % words.len()],
                    )
                })
                .collect();
            let pdict_refs: Vec<&[u8]> = pdict_rows.iter().map(String::as_bytes).collect();
            let pdict_block = codec.encode(&pdict_refs).expect("encode PrefixDict×Symbol");
            assert_eq!(pdict_block.anchor_mode(), AnchorMode::PrefixDictionary);
            assert_eq!(pdict_block.residual_mode(), ResidualMode::Symbol);
            assert_trusted_matches_untrusted(&pdict_block.to_bytes());

            // 3. Framed: Stride8Prefix × Symbol (sorted unique URLs with long shared prefixes)
            let stride_rows: Vec<String> = (0..512)
                .map(|i| {
                    format!(
                        "https://archive.example.org/year/2026/bucket_{:02}/{}_record_{i}/payload?sig={:x}&extra={}",
                        i / 8,
                        words[(i * 3) % words.len()],
                        i * 0x1337,
                        words[(i * 7) % words.len()],
                    )
                })
                .collect();
            let stride_refs: Vec<&[u8]> = stride_rows.iter().map(String::as_bytes).collect();
            let stride_block = codec.encode(&stride_refs).expect("encode Stride8×Symbol");
            assert_eq!(stride_block.anchor_mode(), AnchorMode::Stride8Prefix);
            assert_eq!(stride_block.residual_mode(), ResidualMode::Symbol);
            assert_trusted_matches_untrusted(&stride_block.to_bytes());
        }
    }

    #[test]
    fn untrusted_rejects_corrupt_radix_while_trusted_loads_valid() {
        let codec = crate::FrseCodec::default();

        // 1. Nibble16 (unique variable-length decimal digits ending on an odd-length row so both
        // digit and high-nibble padding checks are exercised)
        let nib_rows: Vec<String> = (0..128u64)
            .map(|i| {
                let len = if i == 127 { 15 } else { 11 + (i % 7) as usize };
                let mut state = i.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (0..len)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        char::from(b'0' + u8::try_from((state >> 32) % 10).expect("mod 10"))
                    })
                    .collect()
            })
            .collect();
        let nib_refs: Vec<&[u8]> = nib_rows.iter().map(String::as_bytes).collect();
        let nib_block = codec.encode(&nib_refs).expect("encode Nibble16");
        assert_eq!(nib_block.residual_mode(), ResidualMode::Nibble16);
        let nib_wire = nib_block.to_bytes();
        assert_trusted_matches_untrusted(&nib_wire);
        let mut nib_bad = nib_wire;
        *nib_bad.last_mut().expect("non-empty wire") |= 0xF0;
        assert!(matches!(
            FrseBlock::from_bytes(&nib_bad, &ReadOptions::default()),
            Err(CodecError::CorruptBlock { .. })
        ));

        // 2. Radix64 (unique non-multiple-of-4 length so trailing padding bits are checked)
        let b64_chars = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let r64_rows: Vec<Vec<u8>> = (0..128u64)
            .map(|i| {
                let mut state = i.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(7);
                (0..17)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        b64_chars[((state >> 32) as usize) % b64_chars.len()]
                    })
                    .collect()
            })
            .collect();
        let r64_refs: Vec<&[u8]> = r64_rows.iter().map(Vec::as_slice).collect();
        let r64_block = codec.encode(&r64_refs).expect("encode Radix64");
        assert_eq!(r64_block.residual_mode(), ResidualMode::Radix64);
        let r64_wire = r64_block.to_bytes();
        assert_trusted_matches_untrusted(&r64_wire);
        let mut r64_bad = r64_wire;
        *r64_bad.last_mut().expect("non-empty wire") |= 0xC0;
        assert!(matches!(
            FrseBlock::from_bytes(&r64_bad, &ReadOptions::default()),
            Err(CodecError::CorruptBlock { .. })
        ));

        // 3. SkeletonNibble16 (odd variable length 9 so padding nibble is validated)
        let skel_rows: Vec<String> = (0..128u32)
            .map(|i| format!("id-{:09}-ok", i * 7919))
            .collect();
        let skel_refs: Vec<&[u8]> = skel_rows.iter().map(String::as_bytes).collect();
        let skel_block = codec.encode(&skel_refs).expect("encode SkeletonNibble16");
        assert_eq!(skel_block.residual_mode(), ResidualMode::SkeletonNibble16);
        let skel_wire = skel_block.to_bytes();
        assert_trusted_matches_untrusted(&skel_wire);
        let mut skel_bad = skel_wire;
        *skel_bad.last_mut().expect("non-empty wire") |= 0xF0;
        assert!(matches!(
            FrseBlock::from_bytes(&skel_bad, &ReadOptions::default()),
            Err(CodecError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn untrusted_rejects_corrupt_prefix_and_whole_dict_while_trusted_loads_valid() {
        let codec = crate::FrseCodec::default();

        // 1. Non-front-coded WholeDictionary: unsorted anchor bytes must be rejected by from_bytes.
        let wd_vals = [b"alpha".as_slice(), b"bravo", b"charl", b"delta"];
        let wd_rows: Vec<&[u8]> = (0..128).map(|i| wd_vals[i % wd_vals.len()]).collect();
        let mut wd_block = codec.encode(&wd_rows).expect("encode WholeDictionary");
        assert_eq!(wd_block.anchor_mode(), AnchorMode::WholeDictionary);
        if let BlockData::WholeDictionary { anchors, .. } = &mut wd_block.data {
            anchors.get_mut_eager().wire_state = AnchorWireState::Raw;
        }
        wd_block.wire_len = OnceLock::new();
        let wd_wire = wd_block.to_bytes();
        assert_trusted_matches_untrusted(&wd_wire);
        let mut wd_bad = wd_wire;
        let pos = wd_bad
            .windows(5)
            .position(|w| w == b"alpha")
            .expect("anchor 'alpha' in raw wire");
        wd_bad[pos] = b'z';
        assert!(matches!(
            FrseBlock::from_bytes(&wd_bad, &ReadOptions::default()),
            Err(CodecError::CorruptBlock { .. })
        ));

        // 2. PrefixDictionary: out-of-bounds row anchor ID must be rejected by from_bytes.
        let pdict_prefixes = ["https://alpha.example/", "https://beta.example/"];
        let pdict_rows: Vec<String> = (0..128)
            .map(|i| format!("{}item-{i:04}-payload-{}", pdict_prefixes[i % 2], i * 31))
            .collect();
        let pdict_refs: Vec<&[u8]> = pdict_rows.iter().map(String::as_bytes).collect();
        let mut pdict_block = codec.encode(&pdict_refs).expect("encode PrefixDictionary");
        assert_eq!(pdict_block.anchor_mode(), AnchorMode::PrefixDictionary);
        assert_trusted_matches_untrusted(&pdict_block.to_bytes());
        if let BlockData::Framed {
            prefix:
                Some(PrefixFrame {
                    index: PrefixIndex::Dictionary { row_anchors },
                    ..
                }),
            ..
        } = &mut pdict_block.data
        {
            row_anchors[0] = 250;
        }
        pdict_block.wire_len = OnceLock::new();
        assert!(matches!(
            FrseBlock::from_bytes(&pdict_block.to_bytes(), &ReadOptions::default()),
            Err(CodecError::CorruptBlock { .. })
        ));
    }

    #[test]
    fn whole_dictionary_count_zero_decode_and_framed_none() {
        for (include_empty, with_nulls) in [(false, false), (true, false), (false, true)] {
            for (label, wire) in build_whole_dict_wire_variants(include_empty, with_nulls) {
                let untrusted =
                    FrseBlock::from_bytes(&wire, &ReadOptions::default()).expect("from_bytes");
                let trusted = FrseBlock::from_bytes_trusted(&wire, &ReadOptions::default())
                    .expect("from_bytes_trusted");
                assert!(!is_whole_dict_anchors_init(&trusted), "{label}");

                let expected = untrusted
                    .as_whole_dictionary()
                    .expect("WholeDictionary export")
                    .dictionary_count() as usize;
                assert_eq!(trusted.whole_dictionary_count(), Some(expected), "{label}");
                assert_eq!(
                    untrusted.whole_dictionary_count(),
                    Some(expected),
                    "{label}"
                );
                assert!(
                    !is_whole_dict_anchors_init(&trusted),
                    "whole_dictionary_count must not materialize deferred anchors ({label})"
                );
            }
        }

        // Framed blocks (`Direct`, `PrefixDictionary`, `Stride8Prefix`) return `None`.
        let codec = crate::FrseCodec::with_config(
            crate::CodecConfig::default().with_whole_dictionary(false),
        );
        let framed_rows: Vec<String> = (0..128)
            .map(|i| format!("https://example.org/framed/item-{i:04}-{}", i * 31))
            .collect();
        let framed_refs: Vec<&[u8]> = framed_rows.iter().map(String::as_bytes).collect();
        let framed = codec.encode(&framed_refs).expect("encode framed");
        assert_ne!(framed.anchor_mode(), AnchorMode::WholeDictionary);
        assert_eq!(framed.whole_dictionary_count(), None);
        let framed_trusted =
            FrseBlock::from_bytes_trusted(&framed.to_bytes(), &ReadOptions::default())
                .expect("trusted framed");
        assert_eq!(framed_trusted.whole_dictionary_count(), None);
    }
}
