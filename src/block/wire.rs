//! Exact `FRSE` wire serialization (`WireSink`), CRC32C integrity verification, and hardened
//! untrusted deserialization.
//!
//! Single-source-of-truth serialization: [`FrseBlock::write_wire_body`] drives both
//! [`FrseBlock::to_bytes`] (`Vec<u8>`) and [`FrseBlock::compute_wire_bytes`] ([`CountingSink`]),
//! guaranteeing `compressed_bytes() == to_bytes().len()` by construction.

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use super::{
    AnchorMode, AnchorTable, BlockData, EXT_HAS_CHECKSUM, EXT_HAS_NULLS, EXT_KNOWN_MASK, FrseBlock,
    PrefixFrame, PrefixIndex, ResidualData, ResidualMode, WIRE_MAGIC, WIRE_VERSION, row_len,
    skel_row_span,
};
use crate::codecs::mini_block::{GroupKind, MiniBlockIds};
use crate::codecs::radix::{Alpha16, Alpha64, RadixExceptions, SkeletonTemplate};
use crate::codecs::sym::{SeedDictionary, SymDict};
use crate::config::{DecodeLimits, WHOLE_DICT_HASH_DEDUP_LIMIT, WHOLE_DICT_HASH_INIT_CAP};
use crate::errors::CodecError;
use crate::util::bitmap::{is_valid_bit, validity_word};
use crate::util::crc32c::crc32c;
use crate::util::wire::{
    CountingSink, WireReader, WireSink, read_compact_u16_slice, read_compact_u32_lens,
    write_compact_u16_slice, write_compact_u32_lens,
};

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
///     .with_limits(DecodeLimits::default().with_max_decoded_bytes(64 << 20));
/// let block = FrseBlock::from_bytes(&wire, &opts)?;
/// assert_eq!(block.num_rows(), 2);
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

    /// Convenience setter for [`DecodeLimits::with_max_rows`].
    #[inline]
    #[must_use]
    pub const fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.limits = self.limits.with_max_rows(max_rows);
        self
    }

    /// Convenience setter for [`DecodeLimits::with_max_decoded_bytes`].
    #[inline]
    #[must_use]
    pub const fn with_max_decoded_bytes(mut self, max_decoded_bytes: usize) -> Self {
        self.limits = self.limits.with_max_decoded_bytes(max_decoded_bytes);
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
/// - `6`: `ext_flags` byte (`0x01` = `HAS_NULLS`, `0x02` = `HAS_CHECKSUM`; bits `2..=7` reserved)
/// - `7..11`: `num_rows` (`u32` little-endian)
///
/// `flags` bit layout:
/// - `0..=1`: [`AnchorMode`] (`0 = WholeDict`, `1 = Stride8Prefix`, `2 = PrefixDict`, `3 = Direct`)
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
        if anchor_mode == AnchorMode::WholeDict && residual_mode != ResidualMode::Empty {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDict block must have Empty residual mode",
            });
        }
        if uses_external_seed && !anchor_wire_compressed && residual_mode != ResidualMode::Sym {
            return Err(CodecError::CorruptBlock {
                detail: "external seed flag set on block that does not use SymDict",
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
    pub(super) const fn needs_sym_dict(self) -> bool {
        self.anchor_wire_compressed || matches!(self.residual_mode, ResidualMode::Sym)
    }
}

/// Decoded and verified 11-byte `FRSE` block header plus CRC32C-stripped body slice.
#[derive(Debug, Clone, Copy)]
pub(super) struct ParsedHeader<'a> {
    pub(super) flags: HeaderFlags,
    pub(super) num_rows: usize,
    pub(super) has_nulls: bool,
    pub(super) has_checksum: bool,
    /// Slice covering the entire block *excluding* any trailing 4-byte CRC32C checksum.
    pub(super) body: &'a [u8],
}

/// Parse the 11-byte `FRSE` header and verify any trailing CRC32C checksum.
pub(super) fn parse_header_and_verify_checksum(buf: &[u8]) -> Result<ParsedHeader<'_>, CodecError> {
    if buf.len() < 11 || buf[0..4] != WIRE_MAGIC {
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
    let num_rows = u32::from_le_bytes([buf[7], buf[8], buf[9], buf[10]]) as usize;
    let has_nulls = (ext_flags & EXT_HAS_NULLS) != 0;
    let has_checksum = (ext_flags & EXT_HAS_CHECKSUM) != 0;

    let body = if has_checksum {
        if buf.len() < 15 {
            return Err(CodecError::Truncated {
                expected: 15,
                actual: buf.len(),
            });
        }
        let split = buf.len() - 4;
        let expected =
            u32::from_le_bytes([buf[split], buf[split + 1], buf[split + 2], buf[split + 3]]);
        let actual = crc32c(&buf[..split]);
        if actual != expected {
            return Err(CodecError::ChecksumMismatch { expected, actual });
        }
        &buf[..split]
    } else {
        buf
    };

    Ok(ParsedHeader {
        flags,
        num_rows,
        has_nulls,
        has_checksum,
        body,
    })
}

/// Validate and count nulls in a borrowed canonical validity bitmap slice.
pub(super) fn validate_borrowed_validity(raw: &[u8], num_rows: usize) -> Result<usize, CodecError> {
    if num_rows == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "EXT_HAS_NULLS flag set on empty block",
        });
    }
    let rem = num_rows & 7;
    if rem != 0 {
        let last = raw[raw.len() - 1];
        if (last >> rem) != 0 {
            return Err(CodecError::CorruptBlock {
                detail: "non-zero trailing padding bits in validity bitmap",
            });
        }
    }
    let valid_ones: usize = raw.iter().map(|b| b.count_ones() as usize).sum();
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
pub fn verify_block_checksum(buf: &[u8]) -> Result<bool, CodecError> {
    let hdr = parse_header_and_verify_checksum(buf)?;
    Ok(hdr.has_checksum)
}

impl FrseBlock {
    /// Serialize this block into an exact, self-contained `FRSE` wire byte vector.
    ///
    /// Guaranteed invariant: `self.to_bytes().len() == self.compressed_bytes()`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.wire_bytes.max(64));
        self.write_wire_body(&mut out);
        if self.has_checksum {
            let sum = crc32c(&out);
            out.extend_from_slice(&sum.to_le_bytes());
        }
        out
    }

    pub(super) fn compute_wire_bytes(&self) -> usize {
        let mut sink = CountingSink::default();
        self.write_wire_body(&mut sink);
        sink.0 + if self.has_checksum { 4 } else { 0 }
    }

    fn write_wire_body(&self, out: &mut impl WireSink) {
        let (anchor_wire_compressed, has_exceptions) = match &self.data {
            BlockData::WholeDict { anchors, .. } => (anchors.is_wire_compressed(), false),
            BlockData::Framed {
                prefix, residuals, ..
            } => (
                prefix
                    .as_ref()
                    .is_some_and(|p| p.anchors.is_wire_compressed()),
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

        out.extend_bytes(&WIRE_MAGIC);
        out.push_byte(WIRE_VERSION);
        out.push_byte(flags.encode());
        out.push_byte(ext_flags);
        out.write_u32_le(self.num_rows as u32);

        // 0. Optional validity bitmap (`ceil(num_rows / 8)` bytes, Arrow LSB-first).
        if let Some(val) = &self.validity {
            out.extend_bytes(val);
        }

        // 1. Symbol dictionary (external 16B u128 fingerprint or inline SymDict when needed).
        if let Some(fp) = self.external_seed_fingerprint {
            out.write_u128_le(fp);
        } else if flags.needs_sym_dict() {
            if let Some(dict) = &self.sym_dict {
                dict.write_wire(out);
            } else {
                SymDict::empty().write_wire(out);
            }
        }

        // 2. Residual metadata (`Alpha16` / `SkeletonTemplate` / `Alpha64`).
        if let BlockData::Framed { residuals, .. } = &self.data {
            match residuals {
                ResidualData::SkeletonNibble16 {
                    alpha, skeleton, ..
                } => {
                    alpha.write_wire(out);
                    skeleton.write_wire(out);
                }
                ResidualData::Nibble16 { alpha, .. } => alpha.write_wire(out),
                ResidualData::Radix64 { alpha, .. } => alpha.write_wire(out),
                ResidualData::Empty | ResidualData::Sym { .. } | ResidualData::Raw { .. } => {}
            }
        }

        // 3. Anchor table + block payload.
        match &self.data {
            BlockData::WholeDict { anchors, ids, .. } => {
                write_anchor_table(anchors, out);
                ids.write_wire(out);
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => {
                if let Some(p) = prefix {
                    write_anchor_table(&p.anchors, out);
                }
                write_compact_u32_lens(row_out_offsets, out);
                if let Some(p) = prefix {
                    match &p.index {
                        PrefixIndex::Stride8 { prefix_lens } => {
                            write_compact_u16_slice(prefix_lens, out);
                        }
                        PrefixIndex::Dict { row_anchors } => {
                            out.extend_bytes(row_anchors);
                        }
                    }
                }
                write_residuals_wire(residuals, row_out_offsets, self.num_rows, out);
            }
        }
    }

    /// Deserialize and structurally validate a [`FrseBlock`] from `FRSE` wire bytes produced by
    /// [`FrseBlock::to_bytes`].
    ///
    /// Returns a typed [`CodecError`] on any truncated, corrupted, checksum-mismatched,
    /// inconsistent, trailing, seed-mismatched, limit-exceeded, or non-canonical input without
    /// panicking. Memory allocation is strictly bounded by the input wire size (including for
    /// `WholeDict` blocks with huge constant runs), and caller-supplied [`DecodeLimits`] in
    /// `options` reject oversized blocks during parsing before any decoded output is allocated.
    pub fn from_bytes(buf: &[u8], options: &ReadOptions<'_>) -> Result<Self, CodecError> {
        let hdr = parse_header_and_verify_checksum(buf)?;
        let flags = hdr.flags;
        let num_rows = hdr.num_rows;
        let limits = options.limits;
        if num_rows > limits.max_rows {
            return Err(CodecError::LimitExceeded {
                detail: "num_rows exceeds DecodeLimits::max_rows",
            });
        }

        let mut reader = WireReader::new(hdr.body);
        let _hdr_bytes = reader.read_bytes(11)?;

        // 0. Optional validity bitmap.
        let (validity, null_count) = if hdr.has_nulls {
            let raw_val = reader.read_bytes(num_rows.div_ceil(8))?;
            let nc = validate_borrowed_validity(raw_val, num_rows)?;
            (Some(raw_val.to_vec()), nc)
        } else {
            (None, 0)
        };
        let val_ref = validity.as_deref();

        // 1. Symbol dictionary or external 128-bit seed verification.
        let (sym_dict, external_seed_fingerprint) =
            read_sym_dict_or_seed(&mut reader, flags, options.external_seed)?;

        // 2. Residual metadata.
        let alpha16 = match flags.residual_mode {
            ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16 => {
                Some(Box::new(Alpha16::read_wire(&mut reader)?))
            }
            _ => None,
        };
        let skeleton = if flags.residual_mode == ResidualMode::SkeletonNibble16 {
            Some(Box::new(SkeletonTemplate::read_wire(&mut reader)?))
        } else {
            None
        };
        let alpha64 = if flags.residual_mode == ResidualMode::Radix64 {
            Some(Box::new(Alpha64::read_wire(&mut reader)?))
        } else {
            None
        };

        // 3. Anchor table (`WholeDict` / `Stride8Prefix` / `PrefixDict`).
        let anchors = if flags.anchor_mode != AnchorMode::Direct {
            Some(read_anchor_table(
                &mut reader,
                flags.anchor_mode,
                num_rows,
                flags.anchor_wire_compressed,
                sym_dict.as_deref(),
            )?)
        } else {
            None
        };

        // 4a. WholeDict path: O(wire_bytes) memory via `group_out_offsets` (no per-row arrays).
        if flags.anchor_mode == AnchorMode::WholeDict {
            let Some(anchors) = anchors else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing WholeDict anchor table",
                });
            };
            let (ids, group_out_offsets, total_raw_bytes) = read_whole_dict_body(
                reader,
                &anchors,
                num_rows,
                val_ref,
                limits.max_decoded_bytes,
            )?;
            let blk = Self {
                num_rows,
                total_raw_bytes,
                validity,
                null_count,
                has_checksum: hdr.has_checksum,
                zone_map: OnceLock::new(),
                sym_dict,
                external_seed_fingerprint,
                data: BlockData::WholeDict {
                    anchors,
                    ids,
                    group_out_offsets,
                },
                wire_bytes: buf.len(),
            };
            debug_assert_eq!(blk.compute_wire_bytes(), buf.len());
            return Ok(blk);
        }

        // 4b. Framed path (`Stride8Prefix`, `PrefixDict`, or `Direct`).
        let (data, total_raw_bytes) = read_framed_body(
            reader,
            flags,
            anchors,
            num_rows,
            val_ref,
            sym_dict.as_ref(),
            alpha16,
            skeleton,
            alpha64,
            limits.max_decoded_bytes,
        )?;
        let blk = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum: hdr.has_checksum,
            zone_map: OnceLock::new(),
            sym_dict,
            external_seed_fingerprint,
            data,
            wire_bytes: buf.len(),
        };
        debug_assert_eq!(blk.compute_wire_bytes(), buf.len());
        Ok(blk)
    }
}

#[allow(clippy::too_many_arguments)]
fn read_framed_body(
    mut reader: WireReader<'_>,
    flags: HeaderFlags,
    anchors: Option<AnchorTable>,
    num_rows: usize,
    val_ref: Option<&[u8]>,
    sym_dict: Option<&Arc<SymDict>>,
    alpha16: Option<Box<Alpha16>>,
    skeleton: Option<Box<SkeletonTemplate>>,
    alpha64: Option<Box<Alpha64>>,
    max_decoded_bytes: usize,
) -> Result<(BlockData, usize), CodecError> {
    let row_out_offsets = read_compact_u32_lens(&mut reader, num_rows)?;
    let total_raw_bytes = row_out_offsets[num_rows] as usize;
    if total_raw_bytes > max_decoded_bytes {
        return Err(CodecError::LimitExceeded {
            detail: "decoded size exceeds DecodeLimits::max_decoded_bytes",
        });
    }
    if let Some(val) = val_ref {
        for r in 0..num_rows {
            if !is_valid_bit(Some(val), r) && row_len(&row_out_offsets, r) != 0 {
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
        val_ref,
        &row_out_offsets,
    )?;
    let residuals = read_residuals(
        &mut reader,
        flags.residual_mode,
        flags.has_exceptions,
        num_rows,
        val_ref,
        &row_out_offsets,
        prefix.as_ref(),
        sym_dict,
        alpha16,
        skeleton,
        alpha64,
    )?;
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
        ResidualData::Sym {
            dict,
            offsets,
            payload,
        } => {
            write_compact_u32_lens(offsets, out);
            let raw_len = dict.payload_byte_len(offsets[num_rows] as usize);
            out.write_u32_le(raw_len as u32);
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::SkeletonNibble16 {
            skeleton,
            offsets,
            payload,
            exceptions,
            ..
        } => {
            if let Some(ex) = exceptions {
                ex.write_wire(out);
            }
            let raw_len = match offsets {
                Some(o) => o[num_rows] as usize,
                None => num_rows * usize::from(skeleton.var_len).div_ceil(2),
            };
            out.write_u32_le(raw_len as u32);
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::Nibble16 {
            offsets,
            payload,
            exceptions,
            ..
        }
        | ResidualData::Radix64 {
            offsets,
            payload,
            exceptions,
            ..
        } => {
            if let Some(ex) = exceptions {
                ex.write_wire(out);
            }
            let raw_len = offsets[num_rows] as usize;
            out.write_u32_le(raw_len as u32);
            out.extend_bytes(&payload[..raw_len]);
        }
        ResidualData::Raw { offsets, payload } => {
            let raw_len = offsets
                .as_deref()
                .map_or(row_out_offsets[num_rows], |o| o[num_rows])
                as usize;
            out.write_u32_le(raw_len as u32);
            out.extend_bytes(&payload[..raw_len]);
        }
    }
}

fn read_sym_dict_or_seed(
    reader: &mut WireReader<'_>,
    flags: HeaderFlags,
    external_seed: Option<&SeedDictionary>,
) -> Result<(Option<Arc<SymDict>>, Option<u128>), CodecError> {
    if flags.uses_external_seed {
        let expected_fp = reader.read_u128_le()?;
        let Some(seed) = external_seed else {
            return Err(CodecError::MissingExternalSeed);
        };
        if seed.fingerprint() != expected_fp {
            return Err(CodecError::SeedMismatch {
                expected: expected_fp,
                actual: seed.fingerprint(),
            });
        }
        Ok((Some(Arc::clone(&seed.dict)), Some(expected_fp)))
    } else if flags.needs_sym_dict() {
        let dict = SymDict::read_wire(reader)?;
        if dict.n_syms == 0 {
            return Err(CodecError::CorruptBlock {
                detail: "SymDict required by header flags is empty",
            });
        }
        Ok((Some(Arc::new(dict)), None))
    } else {
        Ok((None, None))
    }
}

fn read_whole_dict_body(
    mut reader: WireReader<'_>,
    anchors: &AnchorTable,
    num_rows: usize,
    val_ref: Option<&[u8]>,
    max_decoded_bytes: usize,
) -> Result<(MiniBlockIds, Vec<u32>, usize), CodecError> {
    let n_anc = anchors.count();
    let ids = MiniBlockIds::read_wire(&mut reader, num_rows, n_anc)?;
    reader.finish()?;

    let n_groups = ids.group_count();
    let grp_cap = n_groups.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "WholeDict group count overflow",
    })?;
    let mut group_out_offsets = Vec::with_capacity(grp_cap);
    group_out_offsets.push(0u32);
    let mut total_acc = 0u32;
    let mut grp_buf = [0u32; 64];
    for g in 0..n_groups {
        let count = (num_rows - g * 64).min(64);
        let vw = validity_word(val_ref, g, num_rows);
        let all_valid_mask = if count == 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        match ids.group_kind(g) {
            GroupKind::Constant(c) => {
                let l = anchors.offsets[c as usize + 1] - anchors.offsets[c as usize];
                if vw != all_valid_mask && l != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "WholeDict NULL row points to non-empty anchor",
                    });
                }
                let grp_bytes = l
                    .checked_mul(count as u32)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "WholeDict total uncompressed length overflow",
                    })?;
                total_acc = total_acc
                    .checked_add(grp_bytes)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "WholeDict total uncompressed length overflow",
                    })?;
            }
            GroupKind::Packed => {
                ids.unpack_group(g, count, &mut grp_buf);
                for (lane, &id) in grp_buf.iter().enumerate().take(count) {
                    let l = anchors.offsets[id as usize + 1] - anchors.offsets[id as usize];
                    if ((vw >> lane) & 1) == 0 && l != 0 {
                        return Err(CodecError::CorruptBlock {
                            detail: "WholeDict NULL row points to non-empty anchor",
                        });
                    }
                    total_acc = total_acc.checked_add(l).ok_or(CodecError::CorruptBlock {
                        detail: "WholeDict total uncompressed length overflow",
                    })?;
                }
            }
        }
        if (total_acc as usize) > max_decoded_bytes {
            return Err(CodecError::LimitExceeded {
                detail: "decoded size exceeds DecodeLimits::max_decoded_bytes",
            });
        }
        group_out_offsets.push(total_acc);
    }
    Ok((ids, group_out_offsets, total_acc as usize))
}

fn read_prefix_frame(
    reader: &mut WireReader<'_>,
    anchor_mode: AnchorMode,
    anchors: Option<AnchorTable>,
    num_rows: usize,
    val_ref: Option<&[u8]>,
    row_out_offsets: &[u32],
) -> Result<Option<PrefixFrame>, CodecError> {
    match anchor_mode {
        AnchorMode::Stride8Prefix => {
            let Some(anchors) = anchors else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing Stride8Prefix anchor table",
                });
            };
            let prefix_lens = read_compact_u16_slice(reader, num_rows)?;
            for (r, &plen) in prefix_lens.iter().enumerate() {
                let p = usize::from(plen);
                let anc_len = anchors.len_of(r >> 3);
                if p > row_len(row_out_offsets, r) || p > anc_len {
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
        AnchorMode::PrefixDict => {
            let Some(anchors) = anchors else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing PrefixDict anchor table",
                });
            };
            let row_anchors = reader.read_bytes(num_rows)?.to_vec();
            let n_anc = anchors.count();
            for (r, &aid) in row_anchors.iter().enumerate() {
                let id = usize::from(aid);
                if id >= n_anc {
                    return Err(CodecError::CorruptBlock {
                        detail: "PrefixDict row anchor ID out of bounds",
                    });
                }
                if !is_valid_bit(val_ref, r) && id != 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "PrefixDict NULL row must reference anchor 0",
                    });
                }
                if anchors.len_of(id) > row_len(row_out_offsets, r) {
                    return Err(CodecError::CorruptBlock {
                        detail: "PrefixDict row prefix length exceeds row length",
                    });
                }
            }
            Ok(Some(PrefixFrame {
                anchors,
                index: PrefixIndex::Dict { row_anchors },
            }))
        }
        AnchorMode::Direct => Ok(None),
        AnchorMode::WholeDict => unreachable!(),
    }
}

fn write_anchor_table(anchors: &AnchorTable, out: &mut impl WireSink) {
    let wire = anchors.raw_wire_bytes();
    out.write_u32_le(anchors.count() as u32);
    write_compact_u32_lens(&anchors.offsets, out);
    out.write_u32_le(wire.len() as u32);
    out.extend_bytes(wire);
}

/// Validate `WholeDict` anchor uniqueness and compute `max_len` with bounded auxiliary memory.
///
/// - Pigeonhole pre-checks reject `> 1` empty anchors, `> 256` 1-byte anchors, or `> 65_536`
///   2-byte anchors in zero bytes of extra memory.
/// - Moderate tables (`<= WHOLE_DICT_HASH_DEDUP_LIMIT`) grow a `HashSet` lazily from a small
///   initial capacity (`<= WHOLE_DICT_HASH_INIT_CAP`), failing fast on early duplicates.
/// - Large tables probe the first `WHOLE_DICT_HASH_INIT_CAP` anchors for early duplicates, then
///   sort compact 4-byte `u32` indices (`~7x` smaller than `HashSet<&[u8]>`).
fn validate_whole_dict_unique(
    data: &[u8],
    offsets: &[u32],
    n_anc: usize,
) -> Result<usize, CodecError> {
    let mut max_len = 0usize;
    let mut len0 = 0usize;
    let mut len1 = 0usize;
    let mut len2 = 0usize;
    for w in offsets.windows(2) {
        let l = (w[1] - w[0]) as usize;
        max_len = max_len.max(l);
        match l {
            0 => len0 += 1,
            1 => len1 += 1,
            2 => len2 += 1,
            _ => {}
        }
    }
    if len0 > 1 || len1 > 256 || len2 > 65_536 {
        return Err(CodecError::CorruptBlock {
            detail: "WholeDict anchor table contains duplicate values",
        });
    }
    if n_anc <= 1 {
        return Ok(max_len);
    }

    let anc_slice =
        |idx: usize| -> &[u8] { &data[offsets[idx] as usize..offsets[idx + 1] as usize] };

    if n_anc <= WHOLE_DICT_HASH_DEDUP_LIMIT {
        let mut seen = HashSet::with_capacity(n_anc.min(WHOLE_DICT_HASH_INIT_CAP));
        for i in 0..n_anc {
            if !seen.insert(anc_slice(i)) {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDict anchor table contains duplicate values",
                });
            }
        }
        return Ok(max_len);
    }

    // Quick bounded HashSet probe to catch early duplicates in O(1) memory/time.
    let probe_n = n_anc.min(WHOLE_DICT_HASH_INIT_CAP);
    let mut probe = HashSet::with_capacity(probe_n);
    for i in 0..probe_n {
        if !probe.insert(anc_slice(i)) {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDict anchor table contains duplicate values",
            });
        }
    }
    drop(probe);

    // Compact 4B/entry index sort for very large anchor tables.
    let mut order: Vec<u32> = (0..n_anc as u32).collect();
    order.sort_unstable_by(|&a, &b| anc_slice(a as usize).cmp(anc_slice(b as usize)));
    for pair in order.windows(2) {
        if anc_slice(pair[0] as usize) == anc_slice(pair[1] as usize) {
            return Err(CodecError::CorruptBlock {
                detail: "WholeDict anchor table contains duplicate values",
            });
        }
    }
    Ok(max_len)
}

pub(super) fn read_anchor_table(
    reader: &mut WireReader<'_>,
    anchor_mode: AnchorMode,
    num_rows: usize,
    wire_compressed: bool,
    sym_dict: Option<&SymDict>,
) -> Result<AnchorTable, CodecError> {
    let n_anc = reader.read_u32_le()? as usize;
    // Validate structural anchor counts BEFORE reading offsets or allocating/decompressing data.
    match anchor_mode {
        AnchorMode::WholeDict => {
            if num_rows > 0 && n_anc == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "WholeDict block has rows but zero anchors",
                });
            }
        }
        AnchorMode::Stride8Prefix => {
            if n_anc != num_rows.div_ceil(8) {
                return Err(CodecError::CorruptBlock {
                    detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
                });
            }
        }
        AnchorMode::PrefixDict => {
            if n_anc == 0 || n_anc > 256 {
                return Err(CodecError::CorruptBlock {
                    detail: "PrefixDict anchor count must be in 1..=256",
                });
            }
        }
        AnchorMode::Direct => unreachable!(),
    }

    let offsets = read_compact_u32_lens(reader, n_anc)?;
    if anchor_mode == AnchorMode::PrefixDict && offsets[1] != 0 {
        return Err(CodecError::CorruptBlock {
            detail: "PrefixDict anchor 0 must be the empty prefix",
        });
    }
    let wlen = reader.read_u32_le()? as usize;
    let raw_wire = reader.read_bytes(wlen)?;
    let raw_anc_len = offsets[n_anc] as usize;

    let (data, wire_compressed_buf) = if wire_compressed {
        let Some(dict) = sym_dict else {
            return Err(CodecError::CorruptBlock {
                detail: "compressed anchor payload missing SymDict",
            });
        };
        if (raw_anc_len as u64) > dict.max_decoded_bytes(wlen) {
            return Err(CodecError::CorruptBlock {
                detail: "symbol payload decoded length does not match row length",
            });
        }
        let padded = raw_anc_len
            .checked_add(64)
            .ok_or(CodecError::CorruptBlock {
                detail: "anchor table length overflow",
            })?;
        let mut buf = vec![0u8; padded];
        dict.decode_checked(raw_wire, raw_anc_len, &mut buf)?;
        (buf, Some(raw_wire.to_vec()))
    } else {
        if wlen != raw_anc_len {
            return Err(CodecError::CorruptBlock {
                detail: "uncompressed anchor payload length mismatch",
            });
        }
        let padded = raw_anc_len
            .checked_add(64)
            .ok_or(CodecError::CorruptBlock {
                detail: "anchor table length overflow",
            })?;
        let mut buf = Vec::with_capacity(padded);
        buf.extend_from_slice(raw_wire);
        buf.resize(padded, 0);
        (buf, None)
    };

    let max_len = if anchor_mode == AnchorMode::WholeDict {
        validate_whole_dict_unique(&data, &offsets, n_anc)?
    } else {
        offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0)
    };

    Ok(AnchorTable {
        data,
        offsets,
        hashes: OnceLock::new(),
        wire_compressed: wire_compressed_buf,
        max_len,
    })
}

/// Lockstep O(1)-per-row helper advancing `ex_idx` over sorted `RadixExceptions::row_ids`.
#[inline]
fn next_exception_idx(
    ex: Option<&RadixExceptions>,
    ex_idx: &mut usize,
    row: usize,
) -> Option<usize> {
    let e = ex?;
    if *ex_idx < e.row_ids.len() && e.row_ids[*ex_idx] as usize == row {
        let cur = *ex_idx;
        *ex_idx += 1;
        Some(cur)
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
    res_len: impl Fn(usize) -> usize,
    mut row_packed_len: impl FnMut(usize) -> Result<u32, CodecError>,
) -> Result<(Vec<u32>, usize), CodecError> {
    let offs_cap = num_rows.checked_add(1).ok_or(CodecError::CorruptBlock {
        detail: "residual offset count overflow",
    })?;
    let mut offs = Vec::with_capacity(offs_cap);
    offs.push(0u32);
    let mut acc = 0u32;
    let mut ex_cursor = 0usize;
    for r in 0..num_rows {
        let is_valid = is_valid_bit(validity, r);
        if let Some(ex) = exceptions
            && let Some(ei) = next_exception_idx(Some(ex), &mut ex_cursor, r)
        {
            if !is_valid {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception cannot reference a NULL row",
                });
            }
            if ex.len_of(ei) != res_len(r) {
                return Err(CodecError::CorruptBlock {
                    detail: "radix exception byte length does not match row residual length",
                });
            }
            offs.push(acc);
            continue;
        }
        if !is_valid {
            offs.push(acc);
            continue;
        }
        let pl = row_packed_len(r)?;
        acc = acc.checked_add(pl).ok_or(CodecError::CorruptBlock {
            detail: "residual payload offset overflow",
        })?;
        offs.push(acc);
    }
    Ok((offs, acc as usize))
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
    let mut val_ex = 0usize;
    for r in 0..num_rows {
        if next_exception_idx(exceptions, &mut val_ex, r).is_some() {
            continue;
        }
        if !is_valid_bit(validity, r) {
            continue;
        }
        let (ps, pe) = row_span(r);
        if !is_valid_row(r, &raw_payload[ps..pe]) {
            return Err(CodecError::CorruptBlock { detail });
        }
    }
    Ok(())
}

/// Copy `raw_payload` into a `+32B` zero-padded buffer for SIMD loads.
#[inline]
fn copy_padded_payload(raw_payload: &[u8], padded_len: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(padded_len);
    payload.extend_from_slice(raw_payload);
    payload.resize(padded_len, 0);
    payload
}

#[allow(clippy::too_many_arguments)]
fn read_residual_offsets_and_len(
    reader: &mut WireReader<'_>,
    mode: ResidualMode,
    num_rows: usize,
    validity: Option<&[u8]>,
    row_out_offsets: &[u32],
    prefix: Option<&PrefixFrame>,
    exceptions: Option<&RadixExceptions>,
    sym_dict: Option<&Arc<SymDict>>,
    skeleton: Option<&SkeletonTemplate>,
    res_len: impl Fn(usize) -> usize,
) -> Result<(Option<Vec<u32>>, usize), CodecError> {
    match mode {
        ResidualMode::Sym => {
            let Some(dict) = sym_dict else {
                return Err(CodecError::CorruptBlock {
                    detail: "Sym residual mode present without symbol dictionary",
                });
            };
            let offs = read_compact_u32_lens(reader, num_rows)?;
            let expected = dict.checked_payload_byte_len(offs[num_rows] as usize)?;
            Ok((Some(offs), expected))
        }
        ResidualMode::Nibble16 => {
            let (offs, expected) =
                accumulate_radix_offsets(num_rows, validity, exceptions, &res_len, |r| {
                    Ok((res_len(r) as u32).div_ceil(2))
                })?;
            Ok((Some(offs), expected))
        }
        ResidualMode::SkeletonNibble16 => {
            let Some(skel) = skeleton else {
                return Err(CodecError::CorruptBlock {
                    detail: "missing skeleton template",
                });
            };
            if skel.var_len == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "skeleton template has zero variable positions",
                });
            }
            let skel_plen = usize::from(skel.var_len).div_ceil(2);
            let total_len = usize::from(skel.total_len);
            if exceptions.is_none() && validity.is_none() {
                for r in 0..num_rows {
                    if res_len(r) != total_len {
                        return Err(CodecError::CorruptBlock {
                            detail: "SkeletonNibble16 residual length mismatch",
                        });
                    }
                }
                let expected = num_rows
                    .checked_mul(skel_plen)
                    .ok_or(CodecError::CorruptBlock {
                        detail: "residual payload offset overflow",
                    })?;
                Ok((None, expected))
            } else {
                let skel_plen_u32 = skel_plen as u32;
                let (offs, expected) =
                    accumulate_radix_offsets(num_rows, validity, exceptions, &res_len, |r| {
                        if res_len(r) != total_len {
                            return Err(CodecError::CorruptBlock {
                                detail: "SkeletonNibble16 residual length mismatch",
                            });
                        }
                        Ok(skel_plen_u32)
                    })?;
                Ok((Some(offs), expected))
            }
        }
        ResidualMode::Radix64 => {
            let (offs, expected) =
                accumulate_radix_offsets(num_rows, validity, exceptions, &res_len, |r| {
                    let bits = (res_len(r) as u64) * 6;
                    u32::try_from(bits.div_ceil(8)).map_err(|_| CodecError::CorruptBlock {
                        detail: "residual payload offset overflow",
                    })
                })?;
            Ok((Some(offs), expected))
        }
        ResidualMode::Raw => {
            if prefix.is_none() {
                Ok((None, row_out_offsets[num_rows] as usize))
            } else {
                let (offs, expected) =
                    accumulate_radix_offsets(num_rows, validity, None, &res_len, |r| {
                        Ok(res_len(r) as u32)
                    })?;
                Ok((Some(offs), expected))
            }
        }
        ResidualMode::Empty => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_residuals(
    reader: &mut WireReader<'_>,
    mode: ResidualMode,
    has_exceptions: bool,
    num_rows: usize,
    validity: Option<&[u8]>,
    row_out_offsets: &[u32],
    prefix: Option<&PrefixFrame>,
    sym_dict: Option<&Arc<SymDict>>,
    alpha16: Option<Box<Alpha16>>,
    skeleton: Option<Box<SkeletonTemplate>>,
    alpha64: Option<Box<Alpha64>>,
) -> Result<ResidualData, CodecError> {
    let res_len = |r: usize| -> usize {
        let plen = prefix.map_or(0, |p| p.prefix_len(r));
        row_len(row_out_offsets, r) - plen
    };

    if mode == ResidualMode::Empty {
        for r in 0..num_rows {
            if res_len(r) != 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "Empty residual mode has non-zero residual length",
                });
            }
        }
        return Ok(ResidualData::Empty);
    }

    let exceptions = if has_exceptions {
        Some(Box::new(RadixExceptions::read_wire(reader, num_rows)?))
    } else {
        None
    };

    let (offsets_opt, expected_plen) = read_residual_offsets_and_len(
        reader,
        mode,
        num_rows,
        validity,
        row_out_offsets,
        prefix,
        exceptions.as_deref(),
        sym_dict,
        skeleton.as_deref(),
        res_len,
    )?;

    let plen = reader.read_u32_le()? as usize;
    if expected_plen != plen {
        return Err(CodecError::CorruptBlock {
            detail: "residual payload length does not match sum of row payload lengths",
        });
    }
    let raw_payload = reader.read_bytes(plen)?;
    let padded_plen = plen.checked_add(32).ok_or(CodecError::CorruptBlock {
        detail: "residual payload length overflow",
    })?;

    build_validated_residuals(
        mode,
        num_rows,
        validity,
        exceptions,
        offsets_opt,
        raw_payload,
        padded_plen,
        sym_dict,
        alpha16,
        skeleton,
        alpha64,
        res_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_validated_residuals(
    mode: ResidualMode,
    num_rows: usize,
    validity: Option<&[u8]>,
    exceptions: Option<Box<RadixExceptions>>,
    offsets_opt: Option<Vec<u32>>,
    raw_payload: &[u8],
    padded_plen: usize,
    sym_dict: Option<&Arc<SymDict>>,
    alpha16: Option<Box<Alpha16>>,
    skeleton: Option<Box<SkeletonTemplate>>,
    alpha64: Option<Box<Alpha64>>,
    res_len: impl Fn(usize) -> usize,
) -> Result<ResidualData, CodecError> {
    match mode {
        ResidualMode::Sym => {
            let Some(dict) = sym_dict else {
                return Err(CodecError::CorruptBlock {
                    detail: "Sym residual mode present without symbol dictionary",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!()
            };
            dict.validate_rows_stream(raw_payload, &offsets, num_rows, res_len)?;
            Ok(ResidualData::Sym {
                dict: Arc::clone(dict),
                offsets,
                payload: copy_padded_payload(raw_payload, padded_plen),
            })
        }
        ResidualMode::Nibble16 => {
            let Some(alpha) = alpha16 else {
                return Err(CodecError::CorruptBlock {
                    detail: "Nibble16 residual mode missing alphabet",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!()
            };
            let digits = alpha.digits();
            validate_radix_rows(
                num_rows,
                validity,
                exceptions.as_deref(),
                raw_payload,
                |r| (offsets[r] as usize, offsets[r + 1] as usize),
                |r, comp| alpha.is_canonical(comp, res_len(r), digits),
                "Nibble16 payload has out-of-alphabet digit or non-zero padding",
            )?;
            Ok(ResidualData::Nibble16 {
                alpha,
                offsets,
                payload: copy_padded_payload(raw_payload, padded_plen),
                exceptions,
            })
        }
        ResidualMode::SkeletonNibble16 => {
            let (Some(alpha), Some(skeleton)) = (alpha16, skeleton) else {
                return Err(CodecError::CorruptBlock {
                    detail: "SkeletonNibble16 residual mode missing metadata",
                });
            };
            let digits = alpha.digits();
            let vlen = usize::from(skeleton.var_len);
            let skel_plen = vlen.div_ceil(2);
            validate_radix_rows(
                num_rows,
                validity,
                exceptions.as_deref(),
                raw_payload,
                |r| skel_row_span(offsets_opt.as_deref(), skel_plen, r),
                |_, comp| alpha.is_canonical(comp, vlen, digits),
                "SkeletonNibble16 payload has out-of-alphabet digit or non-zero padding",
            )?;
            Ok(ResidualData::SkeletonNibble16 {
                alpha,
                skeleton,
                offsets: offsets_opt,
                payload: copy_padded_payload(raw_payload, padded_plen),
                exceptions,
            })
        }
        ResidualMode::Radix64 => {
            let Some(alpha) = alpha64 else {
                return Err(CodecError::CorruptBlock {
                    detail: "Radix64 residual mode missing alphabet",
                });
            };
            let Some(offsets) = offsets_opt else {
                unreachable!()
            };
            let digits = alpha.digits();
            validate_radix_rows(
                num_rows,
                validity,
                exceptions.as_deref(),
                raw_payload,
                |r| (offsets[r] as usize, offsets[r + 1] as usize),
                |r, comp| alpha.is_canonical(comp, res_len(r), digits),
                "Radix64 payload has out-of-alphabet digit or non-zero padding",
            )?;
            Ok(ResidualData::Radix64 {
                alpha,
                offsets,
                payload: copy_padded_payload(raw_payload, padded_plen),
                exceptions,
            })
        }
        ResidualMode::Raw => Ok(ResidualData::Raw {
            offsets: offsets_opt,
            payload: copy_padded_payload(raw_payload, padded_plen),
        }),
        ResidualMode::Empty => unreachable!(),
    }
}
