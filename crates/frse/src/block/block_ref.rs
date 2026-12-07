//! Zero-copy borrowed [`FrseBlockRef<'a>`] view over mmap / page-cache `FRSE` byte buffers.
//!
//! A lazy handle for pages whose integrity is already established, so that pages a query prunes
//! never pay for a full parse. Two loaders:
//! - [`FrseBlockRef::from_bytes_checksummed`]: Requires and verifies the wire CRC32C checksum,
//!   then performs an `O(1) + O(|dictionary|)` borrowed parse without the `O(N)` per-row
//!   canonical scan. The parse copies no row or dictionary bytes; clean `Direct` radix blocks box
//!   their small fixed-size alphabet and skeleton tables (at most two allocations).
//! - [`FrseBlockRef::from_bytes_trusted`]: Skips both CRC32C and the `O(N)` per-row canonical scan
//!   for storage pages already verified by the caller's page cache, loading in
//!   `O(1) + O(|dictionary|)` with zero dictionary allocation.
//!
//! There is deliberately no untrusted loader. Bytes with no checksum and no trusted source must be
//! validated row by row before use, and that full scan is [`FrseBlock::from_bytes`], which already
//! yields the parsed block. A lazy view over such bytes would pay for the scan up front and again
//! on materialization.
//!
//! The view exposes only what the borrowed `&'a [u8]` slice can answer: metadata, validity
//! queries, [`FrseBlockRef::total_raw_bytes`], non-materializing pruning (`might_contain*`),
//! `byte_len`, and exact random access. Everything else (batch decodes, filters, zone-map
//! statistics) lives on [`FrseBlock`], reached through the one explicit materialization boundary,
//! [`FrseBlockRef::as_block`], which deserializes once and caches the result in a [`OnceLock`].
//! Only `byte_len` on `WholeDictionary` blocks and `decode_row_exact` on variable-offset layouts
//! materialize implicitly.

use std::sync::OnceLock;

use fearless_simd::{Level, dispatch};

use super::wire::{
    HeaderFlags, ParsedHeader, ReadOptions, parse_header, parse_header_and_verify_checksum,
};
use super::{
    AnchorMode, FrseBlock, ResidualMode, WIRE_CHECKSUM_BYTES, WIRE_CHECKSUMMED_BYTES_MIN,
    WIRE_HEADER_BYTES,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, SkeletonSimdRegisters, SkeletonTemplate,
};
use crate::codecs::symbol::{SeedDictionary, SymbolTable};
use crate::config::{DECODE_BUFFER_PADDING, DecodeLimits};
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::is_valid_bit;
use crate::util::crc32c::crc32c;
use crate::util::u64_to_usize;
use crate::util::wire::{BorrowedPackedU32, WireReader};

/// Borrowed residual and framing metadata parsed in `O(1)` from the `FRSE` wire slice for
/// zero-copy pruning, `byte_len`, `total_raw_bytes`, and direct random access.
#[derive(Debug, Clone)]
enum BorrowedMetadata<'a> {
    DirectEmpty {
        row_lens: BorrowedPackedU32<'a>,
    },
    DirectRaw {
        row_lens: BorrowedPackedU32<'a>,
    },
    DirectNibble16 {
        alphabet: Box<Alphabet16>,
        has_exceptions: bool,
        row_lens: BorrowedPackedU32<'a>,
    },
    DirectRadix64 {
        alphabet: Box<Alphabet64>,
        has_exceptions: bool,
        row_lens: BorrowedPackedU32<'a>,
    },
    DirectSkeleton {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
        has_exceptions: bool,
        row_lens: BorrowedPackedU32<'a>,
        /// Borrowed raw packed skeleton bytes when `!has_exceptions && !has_nulls` (constant
        /// `ceil(variable_len / 2)` byte stride per row -> strict `O(1)` zero-copy random access).
        clean_payload: Option<&'a [u8]>,
    },
    DirectSymbol {
        row_lens: BorrowedPackedU32<'a>,
    },
    /// Borrowed `row_lens` for `Stride8Prefix` and `PrefixDictionary` blocks (enables `O(1)` zero-copy
    /// `byte_len` and zero-allocation `total_raw_bytes`).
    PrefixFramed {
        row_lens: BorrowedPackedU32<'a>,
    },
    /// Borrowed anchor lengths and mini-block ID stream for `WholeDictionary` blocks (enables
    /// non-materializing `total_raw_bytes` without decompressing anchors).
    WholeDictionary {
        anchor_lens: BorrowedPackedU32<'a>,
        anchor_count: u32,
        mini_block_raw: &'a [u8],
    },
}

impl<'a> BorrowedMetadata<'a> {
    #[inline]
    const fn borrowed_row_lens(&self) -> Option<&BorrowedPackedU32<'a>> {
        match self {
            Self::DirectEmpty { row_lens }
            | Self::DirectRaw { row_lens }
            | Self::DirectSymbol { row_lens }
            | Self::DirectNibble16 { row_lens, .. }
            | Self::DirectRadix64 { row_lens, .. }
            | Self::DirectSkeleton { row_lens, .. }
            | Self::PrefixFramed { row_lens } => Some(row_lens),
            Self::WholeDictionary { .. } => None,
        }
    }
}

/// Zero-copy borrowed view over a serialized `FRSE` block buffer (`&'a [u8]`).
#[derive(Debug)]
pub struct FrseBlockRef<'a> {
    bytes: &'a [u8],
    flags: HeaderFlags,
    row_count: u32,
    validity: Option<&'a [u8]>,
    null_count: OnceLock<u32>,
    total_raw_bytes: OnceLock<Result<u32, CodecError>>,
    has_checksum: bool,
    external_seed_fingerprint: Option<u128>,
    seed: Option<SeedDictionary>,
    limits: DecodeLimits,
    metadata: BorrowedMetadata<'a>,
    owned: OnceLock<Result<FrseBlock, CodecError>>,
}

impl<'a> FrseBlockRef<'a> {
    /// Checksum-verified zero-copy load (`O(wire_bytes)` CRC32C + `O(1) + O(|dictionary|)` header
    /// parse).
    ///
    /// Requires the block to carry a trailing CRC32C checksum (`EXT_HAS_CHECKSUM`), returning
    /// [`CodecError::MissingChecksum`] if absent or [`CodecError::ChecksumMismatch`] on corruption.
    /// Enforces [`DecodeLimits::rows_max`] immediately and retains [`DecodeLimits`] for any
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
        Self::parse_borrowed_from_header(bytes, header, options)
    }

    /// Trusted zero-copy load (`O(1) + O(|dictionary|)`, zero payload scan, zero CRC32C scan, zero
    /// symbol-dictionary allocation).
    ///
    /// Intended for storage pages already integrity-verified by the caller's page cache or
    /// filesystem (e.g. Parquet/Vortex page checksums). Enforces [`DecodeLimits::rows_max`]
    /// immediately and retains [`DecodeLimits`] for any subsequent materialization, while
    /// skipping full per-row canonical validation until/unless [`Self::as_block`] runs.
    pub fn from_bytes_trusted(
        bytes: &'a [u8],
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let header = parse_header(bytes)?;
        Self::parse_borrowed_from_header(bytes, header, options)
    }

    fn parse_borrowed_from_header(
        buffer: &'a [u8],
        header: ParsedHeader<'a>,
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let ParsedHeader {
            flags,
            row_count,
            has_nulls,
            has_checksum,
            anchor_front_coded,
            body,
        } = header;
        if row_count > options.limits.rows_max {
            return Err(CodecError::LimitExceeded {
                detail: "num_rows exceeds DecodeLimits::rows_max",
            });
        }
        let external_seed = options.external_seed;
        let mut reader = WireReader::new(&body[WIRE_HEADER_BYTES..]);

        // 0. Optional validity bitmap (`O(1)` borrow).
        let validity = if has_nulls {
            if row_count == 0 {
                return Err(CodecError::CorruptBlock {
                    detail: "EXT_HAS_NULLS flag set on empty block",
                });
            }
            let validity_len = (row_count as usize).div_ceil(8);
            Some(reader.read_bytes(validity_len)?)
        } else {
            None
        };

        // 1. Seed fingerprint check or zero-allocation `SymbolTable::skip_wire`.
        let external_seed_fingerprint =
            Self::parse_borrowed_from_header_seed(&mut reader, flags, external_seed)?;

        // 2. Borrowed metadata (`O(1)` zero-copy across all anchor modes).
        let metadata = match flags.anchor_mode {
            AnchorMode::Direct => {
                parse_direct_borrowed_metadata(reader, flags, row_count, has_nulls)?
            }
            AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary => {
                parse_prefix_borrowed_metadata(reader, flags, row_count)?
            }
            AnchorMode::WholeDictionary => {
                parse_whole_dictionary_borrowed_metadata(reader, row_count, anchor_front_coded)?
            }
        };

        let null_count = if validity.is_none() {
            OnceLock::from(0)
        } else {
            OnceLock::new()
        };
        let total_raw_bytes = if row_count == 0 {
            OnceLock::from(Ok(0))
        } else {
            OnceLock::new()
        };

        Ok(Self {
            bytes: buffer,
            flags,
            row_count,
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

    /// Reads the external-seed fingerprint (checking it against `external_seed`), or skips the
    /// in-band `SymbolTable` when the header flags need one.
    fn parse_borrowed_from_header_seed(
        reader: &mut WireReader<'a>,
        flags: HeaderFlags,
        external_seed: Option<&SeedDictionary>,
    ) -> Result<Option<u128>, CodecError> {
        if !flags.uses_external_seed {
            if flags.needs_symbol_table() {
                let symbol_count = SymbolTable::skip_wire(reader)?;
                if symbol_count == 0 {
                    return Err(CodecError::CorruptBlock {
                        detail: "SymbolTable required by header flags is empty",
                    });
                }
            }
            return Ok(None);
        }
        let expected_fingerprint = reader.read_u128_le()?;
        let seed = external_seed.ok_or(CodecError::MissingExternalSeed)?;
        if seed.fingerprint() != expected_fingerprint {
            return Err(CodecError::SeedMismatch {
                expected: expected_fingerprint,
                actual: seed.fingerprint(),
            });
        }
        Ok(Some(expected_fingerprint))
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
    pub const fn compressed_bytes(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Number of rows in this block (including any `NULL` rows).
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

    /// Total uncompressed string payload size in bytes across all valid rows, computed directly
    /// from the borrowed wire buffer with **zero block materialization and zero heap allocation**.
    ///
    /// Callers enforcing per-page or query-engine memory budgets (e.g. rejecting decompression
    /// bombs before calling [`FrseBlock::decode_all`] or [`FrseBlock::decode_all_into`]) can inspect
    /// this size up front on any `Direct`, `Stride8Prefix`, `PrefixDictionary`, or `WholeDictionary`
    /// block.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the borrowed wire stream is truncated, corrupt, or overflows the
    /// 32-bit uncompressed block length ceiling.
    pub fn total_raw_bytes(&self) -> Result<u32, CodecError> {
        self.total_raw_bytes
            .get_or_init(|| self.compute_total_raw_bytes_borrowed())
            .clone()
    }

    /// Minimum byte length required for the `out` slice passed to [`FrseBlock::decode_all_into`]
    /// (`0` for empty blocks, otherwise `total_raw_bytes + DECODE_BUFFER_PADDING`), computed
    /// without materializing the block.
    ///
    /// # Errors
    /// Propagates any wire validation error from [`Self::total_raw_bytes`].
    pub fn decoded_buffer_len(&self) -> Result<u64, CodecError> {
        if self.row_count == 0 {
            return Ok(0);
        }
        Ok(u64::from(self.total_raw_bytes()?) + u64::from(DECODE_BUFFER_PADDING))
    }

    fn compute_total_raw_bytes_borrowed(&self) -> Result<u32, CodecError> {
        assert!(
            self.row_count > 0,
            "the loader pre-seeds total_raw_bytes with 0 for empty blocks"
        );
        let (anchor_lens, anchor_count, mini_block_raw) = match &self.metadata {
            BorrowedMetadata::WholeDictionary {
                anchor_lens,
                anchor_count,
                mini_block_raw,
            } => (anchor_lens, anchor_count, mini_block_raw),
            BorrowedMetadata::DirectEmpty { row_lens }
            | BorrowedMetadata::DirectRaw { row_lens }
            | BorrowedMetadata::DirectSymbol { row_lens }
            | BorrowedMetadata::DirectNibble16 { row_lens, .. }
            | BorrowedMetadata::DirectRadix64 { row_lens, .. }
            | BorrowedMetadata::DirectSkeleton { row_lens, .. }
            | BorrowedMetadata::PrefixFramed { row_lens } => return row_lens.sum(),
        };
        let mut reader = WireReader::new(mini_block_raw);
        let total = MiniBlockIds::sum_wire_lengths(
            &mut reader,
            self.row_count as usize,
            *anchor_count as usize,
            |anchor_id| anchor_lens.get(anchor_id),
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
    pub fn null_count(&self) -> u32 {
        *self.null_count.get_or_init(|| {
            let Some(validity_bytes) = self.validity else {
                return 0;
            };
            assert_eq!(
                validity_bytes.len(),
                (self.row_count as usize).div_ceil(8),
                "the loader borrows exactly ceil(row_count / 8) bitmap bytes"
            );
            let mut valid = 0u32;
            for (byte_index, &byte) in (0u32..).zip(validity_bytes.iter()) {
                let bits = (self.row_count - byte_index * 8).min(8);
                let mask = if bits == 8 { 0xFF } else { (1u8 << bits) - 1 };
                valid += (byte & mask).count_ones();
            }
            assert!(
                valid <= self.row_count,
                "bits past row_count are masked off above"
            );
            self.row_count - valid
        })
    }

    /// Number of non-null rows in this block (`row_count() - null_count()`).
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> u32 {
        self.row_count - self.null_count()
    }

    /// Strict `O(1)` validity check directly over the borrowed validity bitmap.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_valid(&self, row_id: u32) -> Result<bool, RowError> {
        if row_id >= self.row_count {
            return Err(RowError::id_out_of_bounds(row_id));
        }
        Ok(is_valid_bit(self.validity, row_id as usize))
    }

    /// Strict `O(1)` null check directly over the borrowed validity bitmap.
    ///
    /// # Errors
    /// Returns [`RowError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_null(&self, row_id: u32) -> Result<bool, RowError> {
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
        assert!(
            self.bytes.len() >= WIRE_CHECKSUMMED_BYTES_MIN,
            "parse_header rejects checksummed buffers shorter than the header plus the CRC"
        );
        let split = self.bytes.len() - WIRE_CHECKSUM_BYTES;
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

    /// Zero-false-negative block-level point pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Rejects only on borrowed clean `Direct` radix alphabet/skeleton metadata and answers
    /// `true` otherwise. [`FrseBlock::might_contain`] on [`Self::as_block`] adds zone-map bounds.
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        if self.row_count == 0 {
            return false;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => needle.is_empty(),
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
            } => skeleton.matches_row(needle, alphabet),
            // Exception rows may hold any bytes, and the other layouts carry no per-byte
            // metadata, so these cannot reject.
            BorrowedMetadata::DirectNibble16 {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectRadix64 {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectSkeleton {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectRaw { .. }
            | BorrowedMetadata::DirectSymbol { .. }
            | BorrowedMetadata::PrefixFramed { .. }
            | BorrowedMetadata::WholeDictionary { .. } => true,
        }
    }

    /// Zero-false-negative block-level prefix pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Rejects only on borrowed clean `Direct` radix alphabet/skeleton metadata and answers
    /// `true` otherwise. [`FrseBlock::might_contain_prefix`] on [`Self::as_block`] adds zone-map
    /// bounds.
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        if self.row_count == 0 {
            return false;
        }
        if prefix.is_empty() {
            return self.valid_count() > 0;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => false,
            BorrowedMetadata::DirectNibble16 {
                alphabet,
                has_exceptions: false,
                ..
            } => alphabet.covers(prefix),
            BorrowedMetadata::DirectRadix64 {
                alphabet,
                has_exceptions: false,
                ..
            } => alphabet.covers(prefix),
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                has_exceptions: false,
                ..
            } => skeleton.matches_prefix(prefix, alphabet),
            // Exception rows may hold any bytes, and the other layouts carry no per-byte
            // metadata, so these cannot reject.
            BorrowedMetadata::DirectNibble16 {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectRadix64 {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectSkeleton {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectRaw { .. }
            | BorrowedMetadata::DirectSymbol { .. }
            | BorrowedMetadata::PrefixFramed { .. }
            | BorrowedMetadata::WholeDictionary { .. } => true,
        }
    }

    /// Zero-false-negative block-level substring pruning (`O(1)` zero-copy, never materializes).
    #[must_use]
    pub fn might_contain_substring(&self, needle: &[u8]) -> bool {
        if self.row_count == 0 {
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
            } => skeleton.might_contain_substring(needle, alphabet),
            // Exception rows may hold any bytes, and the other layouts carry no per-byte
            // metadata, so these cannot reject.
            BorrowedMetadata::DirectNibble16 {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectRadix64 {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectSkeleton {
                has_exceptions: true,
                ..
            }
            | BorrowedMetadata::DirectRaw { .. }
            | BorrowedMetadata::DirectSymbol { .. }
            | BorrowedMetadata::PrefixFramed { .. }
            | BorrowedMetadata::WholeDictionary { .. } => true,
        }
    }

    // ============================================================================================
    // O(1) ZERO-COPY RANDOM ACCESS & LAZY MATERIALIZATION
    // ============================================================================================

    /// Exact uncompressed byte length of `row_id` (`O(1)` zero-copy directly from the borrowed wire
    /// slice on all `Direct`, `Stride8Prefix`, and `PrefixDictionary` blocks).
    pub fn byte_len(&self, row_id: u32) -> Result<u32, CodecError> {
        if row_id >= self.row_count {
            return Err(RowError::id_out_of_bounds(row_id).into());
        }
        if let Some(row_lens) = self.metadata.borrowed_row_lens() {
            return row_lens.get(row_id as usize);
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
        row_id: u32,
        output: &mut [u8],
    ) -> Result<Option<u32>, CodecError> {
        if row_id >= self.row_count {
            return Err(RowError::id_out_of_bounds(row_id).into());
        }
        if !is_valid_bit(self.validity, row_id as usize) {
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
                let row_len = u32::from(skeleton.total_len());
                let total_len = row_len as usize;
                if output.len() < total_len {
                    return Err(RowError::buffer_too_small(u64::from(row_len)).into());
                }
                let skeleton_packed_len = usize::from(skeleton.variable_len()).div_ceil(2);
                let packed_start = row_id as usize * skeleton_packed_len;
                let packed_end = packed_start + skeleton_packed_len;
                if packed_end > raw_payload.len() {
                    return Err(CodecError::Truncated {
                        expected: packed_end as u64,
                        actual: raw_payload.len() as u64,
                    });
                }
                let mut padded = [0u8; 64];
                padded[..skeleton_packed_len]
                    .copy_from_slice(&raw_payload[packed_start..packed_end]);
                dispatch!(Level::new(), simd => {
                    let nibble_registers = NibbleSimdRegisters::load(simd, alphabet);
                    let skeleton_registers = SkeletonSimdRegisters::load(simd, skeleton);
                    skeleton.decode_row_simd(
                        simd,
                        &padded,
                        nibble_registers,
                        skeleton_registers,
                        &mut output[..total_len],
                    );
                });
                return Ok(Some(row_len));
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
            let parsed = FrseBlock::from_bytes(self.bytes, &options);
            if let Ok(block) = &parsed {
                assert_eq!(
                    block.row_count(),
                    self.row_count,
                    "the full parse reads the same header as the borrowed view"
                );
            }
            parsed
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
}

/// Skip the serialized anchor table in `O(1)` (without allocating or decompressing) and return
/// `(anchor_count, anchor_lens)`.
fn borrow_anchor_table_lens<'a>(
    reader: &mut WireReader<'a>,
    front_coded: bool,
) -> Result<(u32, BorrowedPackedU32<'a>), CodecError> {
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
    let _raw_wire = reader.read_bytes(wire_len)?;
    if front_coded {
        assert!(
            anchor_count >= 2,
            "front-coded tables with fewer than 2 anchors are rejected above"
        );
    }
    Ok((anchor_count, anchor_lens))
}

/// Skip any residual metadata (`Alphabet16` / `SkeletonTemplate` / `Alphabet64`) before the anchor table
/// in `Stride8Prefix` / `PrefixDictionary` blocks, then borrow `row_lens` in `O(1)`.
fn parse_prefix_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    // Validate and skip the residual header and anchor table (`?` propagates bad input); only the
    // reader position matters, because this view borrows nothing from them.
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
    let _ = borrow_anchor_table_lens(&mut reader, false)?;
    let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
    Ok(BorrowedMetadata::PrefixFramed { row_lens })
}

/// Borrow `WholeDictionary` anchor lengths and `MiniBlockIds` wire slice in `O(1)`.
fn parse_whole_dictionary_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    row_count: u32,
    front_coded: bool,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    let (anchor_count, anchor_lens) = borrow_anchor_table_lens(&mut reader, front_coded)?;
    if row_count > 0 && anchor_count == 0 {
        return Err(CodecError::CorruptBlock {
            detail: "WholeDictionary block has rows but zero anchors",
        });
    }
    let remaining = reader.remaining();
    let mini_block_raw = reader.read_bytes(remaining)?;
    assert_eq!(
        reader.remaining(),
        0,
        "the mini-block id stream takes every remaining body byte"
    );
    if row_count > 0 {
        assert!(
            anchor_count > 0,
            "a WholeDictionary block with rows and no anchors is rejected above"
        );
    }
    Ok(BorrowedMetadata::WholeDictionary {
        anchor_lens,
        anchor_count,
        mini_block_raw,
    })
}

/// Parse `O(1)` borrowed metadata (`row_lens`, radix alphabets, and clean skeleton payload) for a
/// `Direct` block.
fn parse_direct_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
    has_nulls: bool,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    Ok(match flags.residual_mode {
        ResidualMode::Empty => BorrowedMetadata::DirectEmpty {
            row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
        },
        ResidualMode::Raw => BorrowedMetadata::DirectRaw {
            row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
        },
        ResidualMode::Symbol => BorrowedMetadata::DirectSymbol {
            row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
        },
        ResidualMode::Nibble16 => {
            let alphabet = Box::new(Alphabet16::read_wire(&mut reader)?);
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            BorrowedMetadata::DirectNibble16 {
                alphabet,
                has_exceptions: flags.has_exceptions,
                row_lens,
            }
        }
        ResidualMode::Radix64 => {
            let alphabet = Box::new(Alphabet64::read_wire(&mut reader)?);
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            BorrowedMetadata::DirectRadix64 {
                alphabet,
                has_exceptions: flags.has_exceptions,
                row_lens,
            }
        }
        ResidualMode::SkeletonNibble16 => {
            let alphabet = Box::new(Alphabet16::read_wire(&mut reader)?);
            let skeleton = Box::new(SkeletonTemplate::read_wire(&mut reader)?);
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            // Only a block with no exceptions and no NULLs packs every row to one stride, which
            // the borrowed view reads in place.
            let clean_payload = if flags.has_exceptions || has_nulls {
                None
            } else {
                let payload_len = u64::from(reader.read_u32_le()?);
                let expected =
                    u64::from(row_count) * u64::from(skeleton.variable_len().div_ceil(2));
                if payload_len != expected {
                    return Err(CodecError::CorruptBlock {
                        detail: "clean skeleton payload length mismatch",
                    });
                }
                let slice = reader.read_bytes(u64_to_usize(payload_len))?;
                reader.finish()?;
                assert!(
                    skeleton.variable_len() >= 1,
                    "SkeletonTemplate::from_parts requires a variable position, so every clean \
                     row has a non-empty packed stride"
                );
                Some(slice)
            };
            BorrowedMetadata::DirectSkeleton {
                alphabet,
                skeleton,
                has_exceptions: flags.has_exceptions,
                row_lens,
                clean_payload,
            }
        }
    })
}
