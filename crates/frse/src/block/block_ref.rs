//! Zero-copy cold-page [`FrseBlockRef<'a>`] handle over mmap / page-cache `FRSE` byte buffers.
//!
//! A lightweight, lazy handle for pages whose integrity is already established, so that pages a
//! query prunes never pay for a full parse. Two loaders:
//! - [`FrseBlockRef::from_bytes_checksummed`]: Requires and verifies the wire CRC32C checksum,
//!   then performs an `O(1) + O(|dictionary|)` borrowed parse without the `O(N)` per-row
//!   canonical scan.
//! - [`FrseBlockRef::from_bytes_trusted`]: Skips both CRC32C and the `O(N)` per-row canonical scan
//!   for storage pages already verified by the caller's page cache, loading in
//!   `O(1) + O(|dictionary|)` with zero dictionary allocation.
//!
//! There is deliberately no untrusted loader. Bytes with no checksum and no trusted source must be
//! validated row by row before use, and that full scan is [`FrseBlock::from_bytes`], which already
//! yields the parsed block.
//!
//! Every method on `FrseBlockRef` is genuinely non-materializing: header metadata, validity
//! queries, [`FrseBlockRef::total_raw_bytes`], and clean `Direct` radix pruning
//! (`might_contain*`). When a page survives pruning, call [`FrseBlockRef::as_block`] (cached once
//! in a [`OnceLock`]) or [`FrseBlockRef::to_owned_block`] to materialize a [`FrseBlock`] without
//! re-running CRC32C verification.

use std::sync::OnceLock;

use super::wire::{HeaderFlags, IntegrityChecked, ParsedHeader, ReadOptions, verify_external_seed};
use super::{AnchorMode, FrseBlock, ResidualMode, WIRE_HEADER_BYTES};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{Alphabet16, Alphabet64, SkeletonTemplate};
use crate::codecs::symbol::{SeedDictionary, SymbolTable};
use crate::errors::{CodecError, RowError};
use crate::util::bitmap::is_valid_bit;
use crate::util::narrow;
use crate::util::scratch::with_query_scratch;
use crate::util::wire::{BorrowedPackedU32, PACKED_GROUP_SIZE, WireReader};

/// Zero-copy borrowed view over a serialized `FRSE` block buffer (`&'a [u8]`) for `mmap` and
/// cold-page caches (lower-level API).
///
/// Use `FrseBlockRef` when you want to inspect headers, check [`Self::total_raw_bytes`], or run
/// `O(1)` radix pruning (`might_contain*`) on cold pages without allocating or parsing the full
/// block. When a page survives pruning, call [`Self::as_block`] (cached once in a [`OnceLock`]) or
/// [`Self::to_owned_block`] to materialize a [`FrseBlock`] without re-running CRC32C verification.
///
/// Two constructors are provided:
/// - [`Self::from_bytes_checksummed`]: requires and verifies the trailing wire CRC32C checksum,
///   then opens the page in `O(1) + O(|dictionary|)` without the `O(N)` per-row canonical scan.
/// - [`Self::from_bytes_trusted`]: skips both CRC32C and the `O(N)` scan for pages already
///   integrity-verified by the host storage layer (for example, Parquet or Vortex page checksums).
///
/// For untrusted bytes without a checksum, use [`FrseBlock::from_bytes`] directly.
///
/// # Example
///
/// ```
/// use frse::{CodecConfig, FrseBlockRef, FrseCodec, ReadOptions};
///
/// let owned: Vec<String> = (0u64..32)
///     .map(|i| format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
///     .collect();
/// let rows: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
/// let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
/// let wire = codec.encode(&rows)?.to_bytes();
///
/// let page = FrseBlockRef::from_bytes_checksummed(&wire, &ReadOptions::default())?;
/// assert!(!page.is_materialized());
/// assert_eq!(page.total_raw_bytes()?, 32 * 16);
/// assert!(!page.might_contain(b"not-hex!"));
///
/// let block = page.as_block()?;
/// assert_eq!(block.row_count(), 32);
/// # Ok::<(), frse::CodecError>(())
/// ```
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
    rows_max: u32,
    decoded_bytes_max: u32,
    metadata: BorrowedMetadata<'a>,
    owned: OnceLock<Result<Box<FrseBlock>, CodecError>>,
}

impl<'a> FrseBlockRef<'a> {
    /// Checksum-verified zero-copy load (`O(wire_bytes)` CRC32C + `O(1) + O(|dictionary|)` header
    /// parse).
    ///
    /// Requires the block to carry a trailing CRC32C checksum (`EXT_HAS_CHECKSUM`), returning
    /// [`CodecError::MissingChecksum`] if absent or [`CodecError::ChecksumMismatch`] on corruption.
    /// Enforces [`ReadOptions::rows_max`] immediately and retains the read limits for any
    /// subsequent materialization via [`Self::as_block`] or [`Self::to_owned_block`]. Skips the
    /// `O(N)` per-row canonical validation scan and avoids allocating the symbol dictionary so
    /// metadata, [`Self::total_raw_bytes`], alphabet pruning, and `O(1)` borrowed random access
    /// stay fast on cold mmap pages.
    pub fn from_bytes_checksummed(
        bytes: &'a [u8],
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let header = ParsedHeader::parse(bytes)?.verify_required_checksum()?;
        Self::parse_borrowed_from_header(bytes, header, options)
    }

    /// Trusted zero-copy load (`O(1) + O(|dictionary|)`, zero payload scan, zero CRC32C scan, zero
    /// symbol-dictionary allocation).
    ///
    /// Intended for storage pages already integrity-verified by the caller's page cache or
    /// filesystem (e.g. Parquet/Vortex page checksums). Enforces [`ReadOptions::rows_max`]
    /// immediately and retains the read limits for any subsequent materialization, while
    /// skipping full per-row canonical validation until/unless [`Self::as_block`] runs.
    pub fn from_bytes_trusted(
        bytes: &'a [u8],
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let header = ParsedHeader::parse(bytes)?.assume_trusted();
        Self::parse_borrowed_from_header(bytes, header, options)
    }

    fn parse_borrowed_from_header<S: IntegrityChecked>(
        buffer: &'a [u8],
        header: ParsedHeader<'a, S>,
        options: &ReadOptions<'_>,
    ) -> Result<Self, CodecError> {
        let has_checksum = header.has_checksum();
        let ParsedHeader {
            flags,
            row_count,
            has_nulls,
            anchor_front_coded,
            body,
            ..
        } = header;
        if row_count > options.rows_max {
            return Err(CodecError::LimitExceeded {
                detail: "num_rows exceeds ReadOptions::rows_max",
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
            AnchorMode::Direct => parse_direct_borrowed_metadata(reader, flags, row_count)?,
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
            seed: if flags.uses_external_seed {
                external_seed.cloned()
            } else {
                None
            },
            rows_max: options.rows_max,
            decoded_bytes_max: options.decoded_bytes_max,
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
        let (_seed, expected_fingerprint) = verify_external_seed(reader, external_seed)?;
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
    /// from the borrowed wire buffer with **zero block materialization** (zero heap allocation
    /// for all non-`WholeDictionary` blocks and for `WholeDictionary` blocks with `<= 256`
    /// anchors; `257..=65_536` anchors unpack into a reused thread-local scratch table, and
    /// larger tables fall back to a 4-slot decoded-group stack cache with lazily indexed
    /// 64-anchor group offsets).
    ///
    /// Callers enforcing per-page or query-engine memory budgets (e.g. rejecting decompression
    /// bombs before calling [`BlockDecoder::all`](crate::BlockDecoder::all) or
    /// [`BlockDecoder::all_into`](crate::BlockDecoder::all_into)) can
    /// inspect this size up front on any `Direct`, `Stride8Prefix`, `PrefixDictionary`, or
    /// `WholeDictionary` block.
    ///
    /// # Errors
    /// Returns [`CodecError`] if the borrowed wire stream is truncated, corrupt, or overflows the
    /// 32-bit uncompressed block length ceiling.
    pub fn total_raw_bytes(&self) -> Result<u32, CodecError> {
        self.total_raw_bytes
            .get_or_init(|| self.compute_total_raw_bytes_borrowed())
            .clone()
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
            | BorrowedMetadata::DirectOpaque { row_lens }
            | BorrowedMetadata::DirectAlphabet { row_lens, .. }
            | BorrowedMetadata::DirectSkeleton { row_lens, .. }
            | BorrowedMetadata::PrefixFramed { row_lens } => return row_lens.sum(),
        };
        const STACK_TABLE_MAX_ANCHORS: usize = 256;
        const SCRATCH_TABLE_MAX_ANCHORS: usize = 65_536;

        let anchor_count = *anchor_count as usize;
        let row_count = self.row_count as usize;
        let mut reader = WireReader::new(mini_block_raw);
        let total = if anchor_count <= STACK_TABLE_MAX_ANCHORS {
            let mut len_table = [0u32; STACK_TABLE_MAX_ANCHORS];
            anchor_lens.unpack_into(&mut len_table[..anchor_count])?;
            MiniBlockIds::sum_wire_lengths(&mut reader, row_count, anchor_count, |id| {
                Ok(len_table[id])
            })?
        } else if anchor_count <= row_count.min(SCRATCH_TABLE_MAX_ANCHORS) {
            // Unpack all anchor lengths once into a reused thread-local scratch buffer so
            // unsorted `WholeDictionary` rows do `O(1)` lookups instead of thrashing 64-element
            // `PackedU32` group decodes per row.
            with_query_scratch(
                |scratch| &scratch.batch_offsets,
                |len_table| {
                    len_table.resize(anchor_count, 0);
                    anchor_lens.unpack_into(&mut len_table[..anchor_count])?;
                    MiniBlockIds::sum_wire_lengths(&mut reader, row_count, anchor_count, |id| {
                        Ok(len_table[id])
                    })
                },
            )?
        } else {
            sum_whole_dictionary_lengths_cached(&mut reader, row_count, anchor_count, anchor_lens)?
        };
        reader.finish()?;
        Ok(total)
    }
}

/// Direct-mapped 4-slot stack cache (1 KiB) fallback for `WholeDictionary` `total_raw_bytes`
/// when `anchor_count` exceeds the TLS scratch table ceiling.
fn sum_whole_dictionary_lengths_cached(
    reader: &mut WireReader<'_>,
    row_count: usize,
    anchor_count: usize,
    anchor_lens: &BorrowedPackedU32<'_>,
) -> Result<u32, CodecError> {
    const GROUP_CACHE_SLOTS: usize = 4;
    let group_offsets = anchor_lens.group_offsets()?;
    // `u32::MAX` is an impossible group index (`anchor_count <= u32::MAX` =>
    // `group_index <= u32::MAX / 64 < u32::MAX`).
    let mut cache_tags = [u32::MAX; GROUP_CACHE_SLOTS];
    let mut cache_values = [[0u32; PACKED_GROUP_SIZE]; GROUP_CACHE_SLOTS];
    MiniBlockIds::sum_wire_lengths(reader, row_count, anchor_count, |anchor_id| {
        let group_index = anchor_id / PACKED_GROUP_SIZE;
        let lane = anchor_id % PACKED_GROUP_SIZE;
        let slot = group_index & (GROUP_CACHE_SLOTS - 1);
        let tag: u32 = narrow(group_index);
        if cache_tags[slot] != tag {
            let _ = anchor_lens.unpack_group_at(
                group_index,
                group_offsets[group_index],
                &mut cache_values[slot],
            )?;
            cache_tags[slot] = tag;
        }
        Ok(cache_values[slot][lane])
    })
}

impl<'a> FrseBlockRef<'a> {
    /// Returns `true` if this block carries a wire validity bitmap (`EXT_HAS_NULLS`).
    #[inline]
    #[must_use]
    pub const fn has_nulls(&self) -> bool {
        self.validity.is_some()
    }

    /// Number of `NULL` rows in this block (`0` if non-nullable; computed once lazily from the
    /// borrowed validity bitmap).
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input.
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
            crate::util::bitmap::count_null_bits(validity_bytes, self.row_count)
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

    // ============================================================================================
    // BLOCK-LEVEL PRUNING
    // ============================================================================================

    /// Zero-false-negative block-level point pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Rejects only on borrowed clean `Direct` radix alphabet/skeleton metadata and answers
    /// `true` otherwise. [`BlockPruner::might_contain`](crate::BlockPruner::might_contain) on
    /// [`Self::as_block`] adds zone-map bounds.
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        if self.row_count == 0 {
            return false;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => needle.is_empty(),
            BorrowedMetadata::DirectAlphabet { alphabet_mask, .. } => {
                mask_covers_bytes(alphabet_mask, needle)
            }
            BorrowedMetadata::DirectSkeleton {
                alphabet, skeleton, ..
            } => skeleton.matches_row(needle, alphabet),
            BorrowedMetadata::DirectOpaque { .. }
            | BorrowedMetadata::PrefixFramed { .. }
            | BorrowedMetadata::WholeDictionary { .. } => true,
        }
    }

    /// Zero-false-negative block-level prefix pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Rejects only on borrowed clean `Direct` radix alphabet/skeleton metadata and answers
    /// `true` otherwise.
    /// [`BlockPruner::might_contain_prefix`](crate::BlockPruner::might_contain_prefix) on
    /// [`Self::as_block`] adds zone-map bounds.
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
            BorrowedMetadata::DirectAlphabet { alphabet_mask, .. } => {
                mask_covers_bytes(alphabet_mask, prefix)
            }
            BorrowedMetadata::DirectSkeleton {
                alphabet, skeleton, ..
            } => skeleton.matches_prefix(prefix, alphabet),
            BorrowedMetadata::DirectOpaque { .. }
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
            BorrowedMetadata::DirectAlphabet { alphabet_mask, .. } => {
                mask_covers_bytes(alphabet_mask, needle)
            }
            BorrowedMetadata::DirectSkeleton {
                alphabet, skeleton, ..
            } => skeleton.might_contain_substring(needle, alphabet),
            BorrowedMetadata::DirectOpaque { .. }
            | BorrowedMetadata::PrefixFramed { .. }
            | BorrowedMetadata::WholeDictionary { .. } => true,
        }
    }

    // ============================================================================================
    // EXPLICIT MATERIALIZATION
    // ============================================================================================

    /// Borrow the fully materialized [`FrseBlock`], lazily deserializing and caching it once
    /// across concurrent readers via [`OnceLock::get_or_init`].
    ///
    /// Skips redundant CRC32C verification because integrity was already established when this
    /// [`FrseBlockRef`] was constructed.
    ///
    /// # Panics
    /// Panics only if an internal invariant is broken, which is a bug in this crate; never on
    /// caller input or wire bytes (those return errors).
    pub fn as_block(&self) -> Result<&FrseBlock, CodecError> {
        match self
            .owned
            .get_or_init(|| self.materialize_block().map(Box::new))
        {
            Ok(block) => Ok(block),
            Err(err) => Err(err.clone()),
        }
    }

    /// Convert (or clone) into an owned [`FrseBlock`], skipping redundant CRC32C verification.
    pub fn to_owned_block(&self) -> Result<FrseBlock, CodecError> {
        if let Some(cached) = self.owned.get() {
            return match cached {
                Ok(block) => Ok((**block).clone()),
                Err(err) => Err(err.clone()),
            };
        }
        self.materialize_block()
    }

    fn materialize_block(&self) -> Result<FrseBlock, CodecError> {
        let options = ReadOptions::new()
            .with_optional_seed(self.seed.as_ref())
            .with_rows_max(self.rows_max)
            .with_decoded_bytes_max(self.decoded_bytes_max);
        // Integrity was already established at construction (`from_bytes_checksummed` or
        // `from_bytes_trusted`), so skip a redundant CRC32C pass and use the fast trusted
        // `WholeDictionary` path when under default decode limits.
        let header = ParsedHeader::parse(self.bytes)?.assume_trusted();
        let parsed = FrseBlock::from_verified_header(self.bytes, header, &options, true);
        if let Ok(block) = &parsed {
            assert_eq!(
                block.row_count(),
                self.row_count,
                "the full parse reads the same header as the borrowed view"
            );
        }
        parsed
    }
}

/// Borrowed residual and framing metadata parsed in `O(1)` from the `FRSE` wire slice for
/// zero-copy pruning and `total_raw_bytes`.
#[derive(Debug, Clone)]
enum BorrowedMetadata<'a> {
    DirectEmpty {
        row_lens: BorrowedPackedU32<'a>,
    },
    /// Any `Direct` layout that cannot prune on borrowed metadata (`Raw`, `Symbol`, or radix with
    /// PFOR exceptions).
    DirectOpaque {
        row_lens: BorrowedPackedU32<'a>,
    },
    /// Clean `Direct + Nibble16` or `Direct + Radix64`: 256-bit presence mask for `O(1)` byte
    /// coverage checks.
    DirectAlphabet {
        alphabet_mask: [u64; 4],
        row_lens: BorrowedPackedU32<'a>,
    },
    /// Clean `Direct + SkeletonNibble16` (no PFOR exceptions).
    DirectSkeleton {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
        row_lens: BorrowedPackedU32<'a>,
    },
    /// Borrowed `row_lens` for `Stride8Prefix` and `PrefixDictionary` blocks.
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

#[inline]
fn mask_covers_bytes(mask: &[u64; 4], bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|&byte| (mask[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0)
}

/// Skip any residual metadata (`Alphabet16` / `SkeletonTemplate` / `Alphabet64`) before the anchor
/// table in `Stride8Prefix` / `PrefixDictionary` blocks, then borrow `row_lens` in `O(1)`.
fn parse_prefix_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    // Validate and skip the residual header and anchor table (`?` propagates bad input); only the
    // reader position matters, because this view borrows nothing from them.
    super::wire::skip_radix_wire_header(&mut reader, flags.residual_mode)?;
    let (anchor_count, _) = borrow_anchor_table_lens(&mut reader, false)?;
    super::wire::check_anchor_count(
        flags.anchor_mode,
        false,
        row_count as usize,
        anchor_count as usize,
    )?;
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
    super::wire::check_anchor_count(
        AnchorMode::WholeDictionary,
        front_coded,
        row_count as usize,
        anchor_count as usize,
    )?;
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

/// Parse `O(1)` borrowed metadata (`row_lens` and clean radix pruning metadata) for a `Direct`
/// block.
fn parse_direct_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
) -> Result<BorrowedMetadata<'a>, CodecError> {
    Ok(match flags.residual_mode {
        ResidualMode::Empty => BorrowedMetadata::DirectEmpty {
            row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
        },
        ResidualMode::Raw | ResidualMode::Symbol => BorrowedMetadata::DirectOpaque {
            row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
        },
        ResidualMode::Nibble16 => {
            let alphabet_mask = Alphabet16::read_wire_mask(&mut reader)?;
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            if flags.has_exceptions {
                BorrowedMetadata::DirectOpaque { row_lens }
            } else {
                BorrowedMetadata::DirectAlphabet {
                    alphabet_mask,
                    row_lens,
                }
            }
        }
        ResidualMode::Radix64 => {
            let alphabet_mask = Alphabet64::read_wire_mask(&mut reader)?;
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            if flags.has_exceptions {
                BorrowedMetadata::DirectOpaque { row_lens }
            } else {
                BorrowedMetadata::DirectAlphabet {
                    alphabet_mask,
                    row_lens,
                }
            }
        }
        ResidualMode::SkeletonNibble16 => {
            if flags.has_exceptions {
                let _ = Alphabet16::read_wire_mask(&mut reader)?;
                SkeletonTemplate::skip_wire(&mut reader)?;
                let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
                BorrowedMetadata::DirectOpaque { row_lens }
            } else {
                let alphabet = Box::new(Alphabet16::read_wire(&mut reader)?);
                let skeleton = Box::new(SkeletonTemplate::read_wire(&mut reader)?);
                let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
                BorrowedMetadata::DirectSkeleton {
                    alphabet,
                    skeleton,
                    row_lens,
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrseCodec;

    /// Verify `FrseBlockRef::total_raw_bytes()` matches `FrseBlock::total_raw_bytes()` on
    /// `WholeDictionary` blocks both at/below the 256-anchor stack-table threshold and above it
    /// (exercising the 4-slot decoded-group cache).
    #[test]
    fn whole_dictionary_total_raw_bytes_small_and_large_anchor_tables() {
        let codec = FrseCodec::default();
        for anchor_count in [100usize, 256, 257, 400] {
            // Distinct strings of varying lengths (28..=59 bytes) repeated 12x so `WholeDictionary`
            // is unambiguously chosen and anchor lengths span multiple bit-packed groups.
            let anchors: Vec<String> = (0..anchor_count)
                .map(|idx| {
                    let pad = "x".repeat(idx % 32);
                    format!("tenant-endpoint/{idx:04}/region/{pad}")
                })
                .collect();
            let row_count = anchor_count * 12;
            let rows: Vec<&[u8]> = (0..row_count)
                .map(|row_idx| {
                    // Mix sequential runs and strided jumps across groups to hit both cache hits
                    // and evictions.
                    let anchor_idx = if row_idx % 3 == 0 {
                        (row_idx / 3) % anchor_count
                    } else {
                        (row_idx * 73) % anchor_count
                    };
                    anchors[anchor_idx].as_bytes()
                })
                .collect();

            let block = codec.encode(&rows).expect("encode WholeDictionary");
            assert_eq!(
                block.anchor_mode(),
                AnchorMode::WholeDictionary,
                "anchor_count={anchor_count} should encode as WholeDictionary"
            );
            let wire = block.to_bytes();
            let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default())
                .expect("open FrseBlockRef");
            assert!(!block_ref.is_materialized());
            assert_eq!(
                block_ref.total_raw_bytes().expect("total_raw_bytes"),
                block.total_raw_bytes(),
                "total_raw_bytes mismatch for anchor_count={anchor_count}"
            );
            assert!(
                !block_ref.is_materialized(),
                "total_raw_bytes must not materialize the block"
            );
            // Also directly exercise the 4-slot decoded-group cache fallback used above
            // `SCRATCH_TABLE_MAX_ANCHORS` without needing >65,536 distinct anchors in unit tests.
            if let BorrowedMetadata::WholeDictionary {
                anchor_count: borrowed_anchors,
                anchor_lens,
                mini_block_raw,
            } = &block_ref.metadata
            {
                let mut reader = WireReader::new(mini_block_raw);
                let cached_total = sum_whole_dictionary_lengths_cached(
                    &mut reader,
                    block_ref.row_count as usize,
                    *borrowed_anchors as usize,
                    anchor_lens,
                )
                .expect("cached total_raw_bytes");
                reader.finish().expect("mini_block_raw consumed");
                assert_eq!(
                    cached_total,
                    block.total_raw_bytes(),
                    "4-slot cache mismatch for anchor_count={anchor_count}"
                );
            }
        }
    }
}
