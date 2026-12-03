//! Zero-copy borrowed [`FrseBlockRef<'a>`] view over mmap / page-cache `FRSE` byte buffers.
//!
//! Separates three loading trust levels:
//! - [`FrseBlockRef::from_bytes`]: Untrusted, panic-free canonical validation (identical security
//!   posture to [`FrseBlock::from_bytes`]), then drops the temporary validation block so the
//!   returned view stays genuinely zero-copy until materialized on demand.
//! - [`FrseBlockRef::from_bytes_checksummed`]: Requires and verifies the wire CRC32C checksum,
//!   then performs an `O(1) + O(|dict|)` zero-allocation borrowed parse without the `O(N)` per-row
//!   canonical scan.
//! - [`FrseBlockRef::from_bytes_trusted`]: Skips both CRC32C and the `O(N)` per-row canonical scan
//!   for storage pages already verified by the caller's page cache, loading in `O(1) + O(|dict|)`
//!   with zero dictionary allocation.
//!
//! Metadata, validity queries, [`FrseBlockRef::total_raw_bytes`], clean `Direct` radix-alphabet /
//! skeleton pruning (`might_contain*`), `Direct` / `Stride8Prefix` / `PrefixDictionary` `byte_len`, and
//! clean `Direct + SkeletonNibble16` / `Direct + Empty` exact random access execute directly over
//! the borrowed `&'a [u8]` slice with zero block materialization. Full batch decodes, general
//! filters, zone-map statistics, and variable-offset random access lazily materialize a cached
//! [`FrseBlock`] once on demand via [`OnceLock`].

use std::ops::Range;
use std::sync::OnceLock;

use fearless_simd::{Level, dispatch};

use super::wire::{HeaderFlags, ReadOptions, parse_header_and_verify_checksum};
use super::{
    AnchorMode, EXT_HAS_CHECKSUM, EXT_HAS_NULLS, EXT_KNOWN_MASK, FrseBlock, ResidualMode,
    WIRE_CHECKSUM_BYTES, WIRE_HEADER_BYTES, WIRE_MAGIC, WIRE_MIN_CHECKSUMMED_BYTES, WIRE_VERSION,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, SkeletonSimdRegisters, SkeletonTemplate,
};
use crate::codecs::symbol::{SeedDictionary, SymbolTable};
use crate::config::{DECODE_BUFFER_PADDING, DecodeLimits};
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::is_valid_bit;
use crate::util::bytes::next_prefix_upper_bound;
use crate::util::crc32c::crc32c;
use crate::util::wire::{WireReader, borrow_compact_u32_slice, read_compact_u32_at};

/// Borrowed residual and framing metadata parsed in `O(1)` from the `FRSE` wire slice for
/// zero-copy pruning, `byte_len`, `total_raw_bytes`, and direct random access.
#[derive(Debug, Clone)]
enum BorrowedMetadata<'a> {
    DirectEmpty {
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
    },
    DirectRaw {
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
    },
    DirectNibble16 {
        alphabet: Box<Alphabet16>,
        has_exceptions: bool,
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
    },
    DirectRadix64 {
        alphabet: Box<Alphabet64>,
        has_exceptions: bool,
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
    },
    DirectSkeleton {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
        has_exceptions: bool,
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
        /// Borrowed raw packed skeleton bytes when `!has_exceptions && !has_nulls` (constant
        /// `ceil(var_len / 2)` byte stride per row -> strict `O(1)` zero-copy random access).
        clean_payload: Option<&'a [u8]>,
    },
    DirectSym {
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
    },
    /// Borrowed `row_lens` for `Stride8Prefix` and `PrefixDictionary` blocks (enables `O(1)` zero-copy
    /// `byte_len` and zero-allocation `total_raw_bytes`).
    PrefixFramed {
        row_lens_width: u8,
        row_lens_raw: &'a [u8],
    },
    /// Borrowed anchor lengths and mini-block ID stream for `WholeDictionary` blocks (enables
    /// zero-allocation `total_raw_bytes` without decompressing anchors or materializing).
    WholeDictionary {
        anchor_lens_width: u8,
        anchor_lens_raw: &'a [u8],
        anchor_count: usize,
        mini_block_raw: &'a [u8],
    },
}

impl<'a> BorrowedMetadata<'a> {
    #[inline]
    const fn borrowed_row_lens(&self) -> Option<(u8, &'a [u8])> {
        match *self {
            Self::DirectEmpty {
                row_lens_width,
                row_lens_raw,
            }
            | Self::DirectRaw {
                row_lens_width,
                row_lens_raw,
            }
            | Self::DirectSym {
                row_lens_width,
                row_lens_raw,
            }
            | Self::DirectNibble16 {
                row_lens_width,
                row_lens_raw,
                ..
            }
            | Self::DirectRadix64 {
                row_lens_width,
                row_lens_raw,
                ..
            }
            | Self::DirectSkeleton {
                row_lens_width,
                row_lens_raw,
                ..
            }
            | Self::PrefixFramed {
                row_lens_width,
                row_lens_raw,
            } => Some((row_lens_width, row_lens_raw)),
            Self::WholeDictionary { .. } => None,
        }
    }
}

/// Zero-copy borrowed view over a serialized `FRSE` block buffer (`&'a [u8]`).
#[derive(Debug)]
pub struct FrseBlockRef<'a> {
    bytes: &'a [u8],
    flags: HeaderFlags,
    num_rows: usize,
    validity: Option<&'a [u8]>,
    null_count: OnceLock<usize>,
    total_raw_bytes: OnceLock<Result<usize, CodecError>>,
    has_checksum: bool,
    external_seed_fingerprint: Option<u128>,
    seed: Option<SeedDictionary>,
    limits: DecodeLimits,
    metadata: BorrowedMetadata<'a>,
    owned: OnceLock<Result<FrseBlock, CodecError>>,
}

impl<'a> FrseBlockRef<'a> {
    /// Untrusted, hardened deserialization into a borrowed [`FrseBlockRef`].
    ///
    /// Performs full canonical validation (and CRC32C verification if `EXT_HAS_CHECKSUM` is set)
    /// identically to [`FrseBlock::from_bytes`], then drops the temporary validated block so the
    /// returned view stays unmaterialized (`is_materialized() == false`) with zero retained heap
    /// buffers until [`Self::as_block`] or a full-decode/query method is called.
    pub fn from_bytes(bytes: &'a [u8], options: &ReadOptions<'_>) -> Result<Self, CodecError> {
        let validated = FrseBlock::from_bytes(bytes, options)?;
        let null_count = validated.null_count;
        let total_raw_bytes = validated.total_raw_bytes;
        drop(validated);
        let view = Self::parse_borrowed(bytes, options, false)?;
        let _ = view.null_count.set(null_count);
        let _ = view.total_raw_bytes.set(Ok(total_raw_bytes));
        Ok(view)
    }

    /// Checksum-verified zero-copy load (`O(wire_bytes)` CRC32C + `O(1) + O(|dict|)` header parse).
    ///
    /// Requires the block to carry a trailing CRC32C checksum (`EXT_HAS_CHECKSUM`), returning
    /// [`CodecError::MissingChecksum`] if absent or [`CodecError::ChecksumMismatch`] on corruption.
    /// Enforces [`DecodeLimits::max_rows`] immediately and retains [`DecodeLimits`] for any
    /// subsequent materialization via [`Self::as_block`] or [`Self::to_owned_block`]. Skips the
    /// `O(N)` per-row canonical validation scan and avoids allocating the symbol dictionary so
    /// metadata, [`Self::total_raw_bytes`], alphabet pruning, and `O(1)` borrowed random access
    /// stay fast on cold mmap pages.
    pub fn from_bytes_checksummed(
        bytes: &'a [u8],
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let header = parse_header_and_verify_checksum(bytes)?;
        if !header.has_checksum {
            return Err(CodecError::MissingChecksum);
        }
        Self::parse_borrowed_from_header(
            bytes,
            header.body,
            header.flags,
            header.num_rows,
            header.has_nulls,
            header.has_checksum,
            options,
        )
    }

    /// Trusted zero-copy load (`O(1) + O(|dict|)`, zero payload scan, zero CRC32C scan, zero
    /// symbol-dictionary allocation).
    ///
    /// Intended for storage pages already integrity-verified by the caller's page cache or
    /// filesystem (e.g. Parquet/Vortex page checksums). Enforces [`DecodeLimits::max_rows`]\
    /// immediately and retains [`DecodeLimits`] for any subsequent materialization, while
    /// skipping full per-row canonical validation until/unless [`Self::as_block`] runs.
    pub fn from_bytes_trusted(
        bytes: &'a [u8],
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        Self::parse_borrowed(bytes, options, false)
    }

    fn parse_borrowed(
        bytes: &'a [u8],
        options: &ReadOptions<'_>,
        verify_crc: bool,
    ) -> Result<Self, CodecError> {
        if verify_crc {
            let header = parse_header_and_verify_checksum(bytes)?;
            return Self::parse_borrowed_from_header(
                bytes,
                header.body,
                header.flags,
                header.num_rows,
                header.has_nulls,
                header.has_checksum,
                options,
            );
        }
        if bytes.len() < WIRE_HEADER_BYTES || bytes[0..4] != WIRE_MAGIC || bytes[4] != WIRE_VERSION
        {
            return Err(CodecError::InvalidHeader);
        }
        let flags = HeaderFlags::decode(bytes[5])?;
        let ext_flags = bytes[6];
        if (ext_flags & !EXT_KNOWN_MASK) != 0 {
            return Err(CodecError::InvalidHeader);
        }
        let num_rows = u32::from_le_bytes([bytes[7], bytes[8], bytes[9], bytes[10]]) as usize;
        let has_nulls = (ext_flags & EXT_HAS_NULLS) != 0;
        let has_checksum = (ext_flags & EXT_HAS_CHECKSUM) != 0;
        let body = if has_checksum {
            if bytes.len() < WIRE_MIN_CHECKSUMMED_BYTES {
                return Err(CodecError::Truncated {
                    expected: WIRE_MIN_CHECKSUMMED_BYTES,
                    actual: bytes.len(),
                });
            }
            &bytes[..bytes.len() - WIRE_CHECKSUM_BYTES]
        } else {
            bytes
        };
        Self::parse_borrowed_from_header(
            bytes,
            body,
            flags,
            num_rows,
            has_nulls,
            has_checksum,
            options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_borrowed_from_header(
        buf: &'a [u8],
        body: &'a [u8],
        flags: HeaderFlags,
        num_rows: usize,
        has_nulls: bool,
        has_checksum: bool,
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        if num_rows > options.limits.max_rows {
            return Err(CodecError::LimitExceeded {
                detail: "num_rows exceeds DecodeLimits::max_rows",
            });
        }
        let external_seed = options.external_seed;
        let mut reader = WireReader::new(&body[WIRE_HEADER_BYTES..]);

        // 0. Optional validity bitmap (`O(1)` borrow).
        let validity = if has_nulls {
            if num_rows == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "EXT_HAS_NULLS flag set on empty block",
                });
            }
            let validity_len = num_rows.div_ceil(8);
            Some(reader.read_bytes(validity_len)?)
        } else {
            None
        };

        // 1. Seed fingerprint check or zero-allocation `SymbolTable::skip_wire`.
        let external_seed_fingerprint = if flags.uses_external_seed {
            let expected_fingerprint = reader.read_u128_le()?;
            let seed = external_seed.ok_or(CodecError::MissingExternalSeed)?;
            if seed.fingerprint() != expected_fingerprint {
                return Err(CodecError::SeedMismatch {
                    expected: expected_fingerprint,
                    actual: seed.fingerprint(),
                });
            }
            Some(expected_fingerprint)
        } else {
            if flags.needs_symbol_table() {
                let symbol_count = SymbolTable::skip_wire(&mut reader)?;
                if symbol_count == 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymbolTable required by header flags is empty",
                    });
                }
            }
            None
        };

        // 2. Borrowed metadata (`O(1)` zero-copy across all anchor modes).
        let metadata = match flags.anchor_mode {
            AnchorMode::Direct => {
                parse_direct_borrowed_metadata(reader, flags, num_rows, has_nulls)?
            }
            AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary => {
                parse_prefix_borrowed_metadata(reader, flags, num_rows)?
            }
            AnchorMode::WholeDictionary => {
                parse_whole_dictionary_borrowed_metadata(reader, num_rows)?
            }
        };

        let null_count = OnceLock::new();
        if validity.is_none() {
            let _ = null_count.set(0);
        }
        let total_raw_bytes = OnceLock::new();
        if num_rows == 0 {
            let _ = total_raw_bytes.set(Ok(0));
        }

        Ok(Self {
            bytes: buf,
            flags,
            num_rows,
            validity,
            null_count,
            total_raw_bytes,
            has_checksum,
            external_seed_fingerprint,
            seed: external_seed.cloned(),
            limits: options.limits,
            metadata,
            owned: OnceLock::new(),
        })
    }

    // ============================================================================================
    // O(1) ZERO-COPY METADATA & INTEGRITY
    // ============================================================================================

    /// Borrow the underlying raw `FRSE` wire slice.
    #[inline]
    #[must_use]
    pub const fn wire_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Exact serialized wire byte count (`== self.wire_bytes().len()`).
    #[inline]
    #[must_use]
    pub const fn compressed_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Number of rows in this block (including any `NULL` rows).
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.num_rows
    }

    /// Returns `true` if the block contains zero rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.num_rows == 0
    }

    /// Total uncompressed string payload size in bytes across all valid rows, computed directly
    /// from the borrowed wire buffer with **zero block materialization and zero heap allocation**.
    ///
    /// Callers enforcing per-page or query-engine memory budgets (e.g. rejecting decompression
    /// bombs before calling [`Self::decode_all`] or [`Self::decode_all_into`]) can inspect this
    /// size up front on any `Direct`, `Stride8Prefix`, `PrefixDictionary`, or `WholeDictionary` block.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the borrowed wire stream is truncated, corrupt, or overflows the
    /// 32-bit uncompressed block length ceiling.
    pub fn total_raw_bytes(&self) -> Result<usize, CodecError> {
        self.total_raw_bytes
            .get_or_init(|| self.compute_total_raw_bytes_borrowed())
            .clone()
    }

    /// Minimum byte length required for the `out` slice passed to [`Self::decode_all_into`]
    /// (`0` for empty blocks, otherwise `total_raw_bytes + DECODE_BUFFER_PADDING`), computed
    /// without materializing the block.
    ///
    /// # Errors
    /// Propagates any wire validation error from [`Self::total_raw_bytes`].
    pub fn decoded_buffer_len(&self) -> Result<usize, CodecError> {
        if self.num_rows == 0 {
            return Ok(0);
        }
        let raw_bytes = self.total_raw_bytes()?;
        raw_bytes
            .checked_add(DECODE_BUFFER_PADDING)
            .ok_or(CodecError::LimitExceeded {
                detail: "decoded output buffer length overflow",
            })
    }

    fn compute_total_raw_bytes_borrowed(&self) -> Result<usize, CodecError> {
        if let Some((width, raw_lens)) = self.metadata.borrowed_row_lens() {
            let mut total = 0u32;
            for row_idx in 0..self.num_rows {
                let len = read_compact_u32_at(width, raw_lens, row_idx);
                total = total.checked_add(len).ok_or(CodecError::CorruptBlock {
                    detail: "compact length prefix-sum overflow",
                })?;
            }
            return Ok(total as usize);
        }
        let BorrowedMetadata::WholeDictionary {
            anchor_lens_width,
            anchor_lens_raw,
            anchor_count,
            mini_block_raw,
        } = self.metadata
        else {
            unreachable!()
        };
        let mut reader = WireReader::new(mini_block_raw);
        let total = MiniBlockIds::sum_wire_lengths(
            &mut reader,
            self.num_rows,
            anchor_count,
            |anchor_id| read_compact_u32_at(anchor_lens_width, anchor_lens_raw, anchor_id),
        )?;
        reader.finish()?;
        Ok(total)
    }

    /// Returns `true` if this block carries a wire validity bitmap (`EXT_HAS_NULLS`).
    #[inline]
    #[must_use]
    pub const fn has_nulls(&self) -> bool {
        self.validity.is_some()
    }

    /// Number of `NULL` rows in this block (`0` if non-nullable; computed once lazily from the
    /// borrowed validity bitmap).
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> usize {
        *self.null_count.get_or_init(|| {
            let Some(validity_bytes) = self.validity else {
                return 0;
            };
            let mut valid = 0usize;
            for (byte_idx, &byte) in validity_bytes.iter().enumerate() {
                let bits = (self.num_rows - byte_idx * 8).min(8);
                let mask = if bits == 8 { 0xFF } else { (1u8 << bits) - 1 };
                valid += (byte & mask).count_ones() as usize;
            }
            self.num_rows - valid
        })
    }

    /// Number of non-null rows in this block (`num_rows() - null_count()`).
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> usize {
        self.num_rows - self.null_count()
    }

    /// Strict `O(1)` validity check directly over the borrowed validity bitmap.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_valid(&self, row_id: usize) -> Result<bool, RowError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id));
        }
        Ok(is_valid_bit(self.validity, row_id))
    }

    /// Strict `O(1)` null check directly over the borrowed validity bitmap.
    ///
    /// # Errors
    /// Returns [`RowError::OutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_null(&self, row_id: usize) -> Result<bool, RowError> {
        Ok(!self.is_valid(row_id)?)
    }

    /// Borrow the Arrow-compatible LSB-first validity bitmap directly from the wire buffer.
    #[inline]
    #[must_use]
    pub const fn validity_bitmap(&self) -> Option<&'a [u8]> {
        self.validity
    }

    /// Returns `true` if this block carries a wire CRC32C checksum.
    #[inline]
    #[must_use]
    pub const fn has_checksum(&self) -> bool {
        self.has_checksum
    }

    /// Block anchor mode (`O(1)`).
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.flags.anchor_mode
    }

    /// Block residual mode (`O(1)`).
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        self.flags.residual_mode
    }

    /// Returns `true` if this block references an external [`SeedDictionary`].
    #[inline]
    #[must_use]
    pub const fn uses_external_seed(&self) -> bool {
        self.external_seed_fingerprint.is_some()
    }

    /// External 128-bit seed fingerprint if this block uses an external [`SeedDictionary`].
    #[inline]
    #[must_use]
    pub const fn external_seed_fingerprint(&self) -> Option<u128> {
        self.external_seed_fingerprint
    }

    /// Returns `true` if the full [`FrseBlock`] has been materialized into the internal cache.
    #[inline]
    #[must_use]
    pub fn is_materialized(&self) -> bool {
        self.owned.get().is_some_and(Result::is_ok)
    }

    /// Verify the block's trailing CRC32C checksum on demand.
    ///
    /// # Errors
    /// Returns [`CodecError::MissingChecksum`] if `EXT_HAS_CHECKSUM` is not set, or
    /// [`CodecError::ChecksumMismatch`] if the checksum fails.
    pub fn verify_checksum(&self) -> Result<(), CodecError> {
        if !self.has_checksum {
            return Err(CodecError::MissingChecksum);
        }
        let split = self.bytes.len() - 4;
        let expected = u32::from_le_bytes([
            self.bytes[split],
            self.bytes[split + 1],
            self.bytes[split + 2],
            self.bytes[split + 3],
        ]);
        let actual = crc32c(&self.bytes[..split]);
        if actual != expected {
            return Err(CodecError::ChecksumMismatch { expected, actual });
        }
        Ok(())
    }

    // ============================================================================================
    // BLOCK-LEVEL PRUNING
    // ============================================================================================

    /// Minimum non-null value in this block (materializes the block lazily once and caches its
    /// zone-map bounds).
    pub fn min_value(&self) -> Result<Option<&[u8]>, CodecError> {
        if self.num_rows == 0 {
            return Ok(None);
        }
        Ok(self.as_block()?.min_value())
    }

    /// Maximum non-null value in this block (materializes the block lazily once and caches its
    /// zone-map bounds).
    pub fn max_value(&self) -> Result<Option<&[u8]>, CodecError> {
        if self.num_rows == 0 {
            return Ok(None);
        }
        Ok(self.as_block()?.max_value())
    }

    /// Zero-false-negative block-level point pruning (`O(1)` zero-copy rejection on borrowed clean
    /// `Direct` radix alphabet/skeleton metadata; otherwise delegates to [`FrseBlock::might_contain`]).
    pub fn might_contain(&self, needle: &[u8]) -> Result<bool, CodecError> {
        if self.num_rows == 0 {
            return Ok(false);
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } if !needle.is_empty() => return Ok(false),
            BorrowedMetadata::DirectNibble16 {
                alphabet,
                has_exceptions: false,
                ..
            } if !alphabet.covers(needle) => return Ok(false),
            BorrowedMetadata::DirectRadix64 {
                alphabet,
                has_exceptions: false,
                ..
            } if !alphabet.covers(needle) => return Ok(false),
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                has_exceptions: false,
                ..
            } if !skeleton.matches_row(needle, alphabet) => return Ok(false),
            _ => {}
        }
        Ok(self.as_block()?.might_contain(needle))
    }

    /// Zero-false-negative block-level range pruning.
    pub fn might_contain_range(
        &self,
        lower: Option<(&[u8], bool)>,
        upper: Option<(&[u8], bool)>,
    ) -> Result<bool, CodecError> {
        if self.num_rows == 0 {
            return Ok(false);
        }
        if let (Some((low_bound, low_inclusive)), Some((high_bound, high_inclusive))) =
            (lower, upper)
            && (low_bound > high_bound
                || (low_bound == high_bound && !(low_inclusive && high_inclusive)))
        {
            return Ok(false);
        }
        Ok(self.as_block()?.might_contain_range(lower, upper))
    }

    /// Zero-false-negative block-level prefix pruning (`O(1)` zero-copy rejection on borrowed clean
    /// `Direct` radix alphabet/skeleton metadata).
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> Result<bool, CodecError> {
        if self.num_rows == 0 {
            return Ok(false);
        }
        if prefix.is_empty() {
            return Ok(self.valid_count() > 0);
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => return Ok(false),
            BorrowedMetadata::DirectNibble16 {
                alphabet,
                has_exceptions: false,
                ..
            } if !alphabet.covers(prefix) => return Ok(false),
            BorrowedMetadata::DirectRadix64 {
                alphabet,
                has_exceptions: false,
                ..
            } if !alphabet.covers(prefix) => return Ok(false),
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                has_exceptions: false,
                ..
            } => {
                if prefix.len() > usize::from(skeleton.total_len) {
                    return Ok(false);
                }
                for (pos, &byte) in prefix.iter().enumerate() {
                    if ((skeleton.const_mask >> pos) & 1) != 0 {
                        if skeleton.template_bytes[pos] != byte {
                            return Ok(false);
                        }
                    } else if alphabet.inverse[usize::from(byte)] == 255 {
                        return Ok(false);
                    }
                }
            }
            _ => {}
        }
        let upper = next_prefix_upper_bound(prefix);
        self.might_contain_range(
            Some((prefix, true)),
            upper.as_deref().map(|bound| (bound, false)),
        )
    }

    /// Zero-false-negative block-level substring pruning (`O(1)` zero-copy, never materializes).
    #[must_use]
    pub fn might_contain_substring(&self, needle: &[u8]) -> bool {
        if self.num_rows == 0 {
            return false;
        }
        if needle.is_empty() {
            return self.valid_count() > 0;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => false,
            BorrowedMetadata::DirectNibble16 {
                alphabet,
                has_exceptions: false,
                ..
            } => alphabet.covers(needle),
            BorrowedMetadata::DirectRadix64 {
                alphabet,
                has_exceptions: false,
                ..
            } => alphabet.covers(needle),
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                has_exceptions: false,
                ..
            } => {
                needle.len() <= usize::from(skeleton.total_len)
                    && needle.iter().all(|&byte| {
                        alphabet.inverse[usize::from(byte)] != 255 || skeleton.has_const_byte(byte)
                    })
            }
            _ => true,
        }
    }

    // ============================================================================================
    // O(1) ZERO-COPY RANDOM ACCESS & LAZY MATERIALIZATION
    // ============================================================================================

    /// Exact uncompressed byte length of `row_id` (`O(1)` zero-copy directly from the borrowed wire
    /// slice on all `Direct`, `Stride8Prefix`, and `PrefixDictionary` blocks).
    pub fn byte_len(&self, row_id: usize) -> Result<usize, CodecError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id).into());
        }
        if let Some((width, raw_lens)) = self.metadata.borrowed_row_lens() {
            return Ok(read_compact_u32_at(width, raw_lens, row_id) as usize);
        }
        Ok(self.as_block()?.byte_len(row_id)?)
    }

    /// Exact-slice `O(|row_i|)` random-access decode without `+64B` caller padding.
    ///
    /// Executes with **zero heap allocation and zero block materialization** directly over the
    /// borrowed `&'a [u8]` buffer on `Direct + Empty` and clean `Direct + SkeletonNibble16`
    /// blocks (e.g. UUIDs, ISO timestamps), and lazily materializes via [`Self::as_block`] for
    /// variable-offset modes.
    pub fn decode_row_exact(
        &self,
        row_id: usize,
        output: &mut [u8],
    ) -> Result<Option<usize>, CodecError> {
        if row_id >= self.num_rows {
            return Err(RowError::out_of_bounds(row_id).into());
        }
        if !is_valid_bit(self.validity, row_id) {
            return Ok(None);
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => return Ok(Some(0)),
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                clean_payload: Some(raw_payload),
                ..
            } => {
                let total_len = usize::from(skeleton.total_len);
                if output.len() < total_len {
                    return Err(RowError::buffer_too_small(total_len).into());
                }
                let skeleton_packed_len = usize::from(skeleton.var_len).div_ceil(2);
                if skeleton_packed_len == 0 {
                    output[..total_len].copy_from_slice(&skeleton.template_bytes[..total_len]);
                    return Ok(Some(total_len));
                }
                let packed_start = row_id * skeleton_packed_len;
                let packed_end = packed_start + skeleton_packed_len;
                if packed_end > raw_payload.len() {
                    return Err(CodecError::Truncated {
                        expected: packed_end,
                        actual: raw_payload.len(),
                    });
                }
                let mut padded = [0u8; 64];
                padded[..skeleton_packed_len]
                    .copy_from_slice(&raw_payload[packed_start..packed_end]);
                dispatch!(Level::new(), simd => {
                    let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
                    let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
                    skeleton.decode_row_simd(
                        simd,
                        &padded,
                        nibble_regs,
                        skeleton_regs,
                        alphabet,
                        &mut output[..total_len],
                    );
                });
                return Ok(Some(total_len));
            }
            _ => {}
        }
        Ok(self.as_block()?.decode_row_exact(row_id, output)?)
    }

    /// Borrow the fully materialized [`FrseBlock`], lazily deserializing and caching it once
    /// across concurrent readers via [`OnceLock::get_or_init`].
    pub fn as_block(&self) -> Result<&FrseBlock, CodecError> {
        match self.owned.get_or_init(|| {
            let options = ReadOptions::new()
                .with_optional_seed(self.seed.as_ref())
                .with_limits(self.limits);
            FrseBlock::from_bytes(self.bytes, &options)
        }) {
            Ok(block) => Ok(block),
            Err(err) => Err(err.clone()),
        }
    }

    /// Convert (or clone) into an owned [`FrseBlock`].
    pub fn to_owned_block(&self) -> Result<FrseBlock, CodecError> {
        if let Some(Ok(block)) = self.owned.get() {
            return Ok(block.clone());
        }
        let options = ReadOptions::new()
            .with_optional_seed(self.seed.as_ref())
            .with_limits(self.limits);
        FrseBlock::from_bytes(self.bytes, &options)
    }

    /// Decode the entire block sequentially into `output` and `row_offsets`.
    pub fn decode_all(
        &self,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        self.as_block()?.decode_all(output, row_offsets);
        Ok(())
    }

    /// Decode the entire block sequentially into caller-sized slices without growing or
    /// allocating output buffers.
    ///
    /// Inspect [`Self::decoded_buffer_len`] before calling to size `output` (and `self.row_count() + 1`
    /// for `row_offsets`) without materializing the block first. Returns `Ok(total_raw_bytes)`.
    ///
    /// # Errors
    /// Returns [`CodecError::Row`] wrapping [`RowError::BufferTooSmall`] if `output` or `row_offsets`
    /// is smaller than required,
    /// or any deserialization error if lazy materialization fails.
    pub fn decode_all_into(
        &self,
        output: &mut [u8],
        row_offsets: &mut [u32],
    ) -> Result<usize, CodecError> {
        self.as_block()?.decode_all_into(output, row_offsets)
    }

    /// Decode a contiguous range of rows into `output` and 0-based `row_offsets`.
    pub fn decode_range(
        &self,
        range: Range<usize>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        self.as_block()?.decode_range(range, output, row_offsets)
    }

    /// Vectorized late materialization (`take`) for `indices`.
    pub fn decode_indices(
        &self,
        indices: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), CodecError> {
        self.as_block()?
            .decode_indices(indices, output, row_offsets)
    }

    /// Vectorized equality filter (`row == needle`) with optional `selection_mask`.
    pub fn filter_eq(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), CodecError> {
        self.as_block()?
            .filter_eq(needle, selection_mask, output_bitmap);
        Ok(())
    }

    /// Vectorized prefix filter (`row.starts_with(prefix)`) with optional `selection_mask`.
    pub fn filter_starts_with(
        &self,
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), CodecError> {
        self.as_block()?
            .filter_starts_with(prefix_needle, selection_mask, output_bitmap);
        Ok(())
    }

    /// Vectorized substring filter (`row.contains(needle)`) with optional `selection_mask`.
    pub fn filter_contains(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), CodecError> {
        self.as_block()?
            .filter_contains(needle, selection_mask, output_bitmap);
        Ok(())
    }
}

/// Skip the serialized anchor table in `O(1)` (without allocating or decompressing) and return
/// `(anchor_count, anchor_lens_width, anchor_lens_raw)`.
fn borrow_anchor_table_lens<'a>(
    reader: &mut WireReader<'a>,
) -> Result<(usize, u8, &'a [u8]), CodecError> {
    let anchor_count = reader.read_u32_le()? as usize;
    let (width, raw_lens) = borrow_compact_u32_slice(reader, anchor_count)?;
    let wire_len = reader.read_u32_le()? as usize;
    let _raw_wire = reader.read_bytes(wire_len)?;
    Ok((anchor_count, width, raw_lens))
}

/// Skip any residual metadata (`Alphabet16` / `SkeletonTemplate` / `Alphabet64`) before the anchor table
/// in `Stride8Prefix` / `PrefixDictionary` blocks, then borrow `row_lens` in `O(1)`.
fn parse_prefix_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    num_rows: usize,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    match flags.residual_mode {
        ResidualMode::Nibble16 => {
            let _ = Alphabet16::read_wire(&mut reader)?;
        }
        ResidualMode::SkeletonNibble16 => {
            let _ = Alphabet16::read_wire(&mut reader)?;
            let _ = SkeletonTemplate::read_wire(&mut reader)?;
        }
        ResidualMode::Radix64 => {
            let _ = Alphabet64::read_wire(&mut reader)?;
        }
        ResidualMode::Empty | ResidualMode::Symbol | ResidualMode::Raw => {}
    }
    let _ = borrow_anchor_table_lens(&mut reader)?;
    let (row_lens_width, row_lens_raw) = borrow_compact_u32_slice(&mut reader, num_rows)?;
    Ok(BorrowedMetadata::PrefixFramed {
        row_lens_width,
        row_lens_raw,
    })
}

/// Borrow `WholeDictionary` anchor lengths and `MiniBlockIds` wire slice in `O(1)`.
fn parse_whole_dictionary_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    num_rows: usize,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    let (anchor_count, anchor_lens_width, anchor_lens_raw) = borrow_anchor_table_lens(&mut reader)?;
    if num_rows > 0 && anchor_count == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "WholeDictionary block has rows but zero anchors",
        });
    }
    let remaining = reader.remaining();
    let mini_block_raw = reader.read_bytes(remaining)?;
    Ok(BorrowedMetadata::WholeDictionary {
        anchor_lens_width,
        anchor_lens_raw,
        anchor_count,
        mini_block_raw,
    })
}

/// Parse `O(1)` borrowed metadata (`row_lens`, radix alphabets, and clean skeleton payload) for a
/// `Direct` block.
fn parse_direct_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    num_rows: usize,
    has_nulls: bool,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    Ok(match flags.residual_mode {
        ResidualMode::Empty => {
            let (width, raw_lens) = borrow_compact_u32_slice(&mut reader, num_rows)?;
            BorrowedMetadata::DirectEmpty {
                row_lens_width: width,
                row_lens_raw: raw_lens,
            }
        }
        ResidualMode::Raw => {
            let (width, raw_lens) = borrow_compact_u32_slice(&mut reader, num_rows)?;
            BorrowedMetadata::DirectRaw {
                row_lens_width: width,
                row_lens_raw: raw_lens,
            }
        }
        ResidualMode::Symbol => {
            let (width, raw_lens) = borrow_compact_u32_slice(&mut reader, num_rows)?;
            BorrowedMetadata::DirectSym {
                row_lens_width: width,
                row_lens_raw: raw_lens,
            }
        }
        ResidualMode::Nibble16 => {
            let alphabet = Box::new(Alphabet16::read_wire(&mut reader)?);
            let (width, raw_lens) = borrow_compact_u32_slice(&mut reader, num_rows)?;
            BorrowedMetadata::DirectNibble16 {
                alphabet,
                has_exceptions: flags.has_exceptions,
                row_lens_width: width,
                row_lens_raw: raw_lens,
            }
        }
        ResidualMode::Radix64 => {
            let alphabet = Box::new(Alphabet64::read_wire(&mut reader)?);
            let (width, raw_lens) = borrow_compact_u32_slice(&mut reader, num_rows)?;
            BorrowedMetadata::DirectRadix64 {
                alphabet,
                has_exceptions: flags.has_exceptions,
                row_lens_width: width,
                row_lens_raw: raw_lens,
            }
        }
        ResidualMode::SkeletonNibble16 => {
            let alphabet = Box::new(Alphabet16::read_wire(&mut reader)?);
            let skeleton = Box::new(SkeletonTemplate::read_wire(&mut reader)?);
            let (width, raw_lens) = borrow_compact_u32_slice(&mut reader, num_rows)?;
            let clean_payload = if !flags.has_exceptions && !has_nulls {
                let payload_len = reader.read_u32_le()? as usize;
                let skeleton_packed_len = usize::from(skeleton.var_len).div_ceil(2);
                let expected =
                    num_rows
                        .checked_mul(skeleton_packed_len)
                        .ok_or(CodecError::CorruptBlock {
                            detail: "skeleton payload length overflow",
                        })?;
                if payload_len != expected {
                    return Err(CodecError::CorruptBlock {
                        detail: "clean skeleton payload length mismatch",
                    });
                }
                let slice = reader.read_bytes(payload_len)?;
                reader.finish()?;
                Some(slice)
            } else {
                None
            };
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                has_exceptions: flags.has_exceptions,
                row_lens_width: width,
                row_lens_raw: raw_lens,
                clean_payload,
            }
        }
    })
}
