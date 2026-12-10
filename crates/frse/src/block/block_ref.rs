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

use std::ops::Bound;
use std::sync::OnceLock;

use super::query::prune::{interval_is_empty, zone_map_excludes};
use super::wire::{DecodeOptions, HeaderFlags, IntegrityChecked, ParsedHeader};
use super::{AnchorMode, FrseBlock, ResidualMode, WIRE_CHECKSUM_BYTES, WIRE_HEADER_BYTES};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{Alphabet16, Alphabet64, SkeletonTemplate};
use crate::codecs::symbol::SymbolTable;
use crate::errors::FrseError;
use crate::util::bitmap::{BorrowedValidityWire, borrow_validity_wire, is_valid_bit};
use crate::util::bytes::next_prefix_upper_bound;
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
/// use frse::{CodecConfig, FrseBlockRef, FrseCodec, DecodeOptions};
///
/// let owned: Vec<String> = (0u64..32)
///     .map(|i| format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
///     .collect();
/// let rows: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
/// let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
/// let wire = codec.encode(&rows)?.to_bytes();
///
/// let page = FrseBlockRef::from_bytes_checksummed(&wire, &DecodeOptions::default())?;
/// assert!(!page.is_materialized());
/// assert_eq!(page.total_raw_bytes()?, 32 * 16);
/// assert!(!page.might_contain(b"not-hex!"));
///
/// let block = page.as_block()?;
/// assert_eq!(block.row_count(), 32);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug)]
pub struct FrseBlockRef<'a> {
    bytes: &'a [u8],
    flags: HeaderFlags,
    row_count: u32,
    validity: Option<BorrowedValidityWire<'a>>,
    decoded_validity: OnceLock<Vec<u8>>,
    null_count: OnceLock<u32>,
    total_raw_bytes: OnceLock<Result<u32, FrseError>>,
    has_checksum: bool,
    all_ascii: bool,
    fixed_overhead_bytes: u64,
    rows_max: u32,
    decoded_bytes_max: u32,
    metadata: BorrowedMetadata<'a>,
    owned: OnceLock<Result<Box<FrseBlock>, FrseError>>,
}

impl<'a> FrseBlockRef<'a> {
    /// Checksum-verified zero-copy load (`O(wire_bytes)` CRC32C + `O(1) + O(|dictionary|)` header
    /// parse).
    ///
    /// Requires the block to carry a trailing CRC32C checksum (`EXT_HAS_CHECKSUM`), returning
    /// [`FrseError::MissingChecksum`] if absent or [`FrseError::ChecksumMismatch`] on corruption.
    /// Enforces [`DecodeOptions::rows_max`] immediately and retains the read limits for any
    /// subsequent materialization via [`Self::as_block`] or [`Self::to_owned_block`]. Skips the
    /// `O(N)` per-row canonical validation scan and avoids allocating the symbol dictionary so
    /// metadata, [`Self::total_raw_bytes`], alphabet pruning, and `O(1)` borrowed random access
    /// stay fast on cold mmap pages.
    pub fn from_bytes_checksummed(
        bytes: &'a [u8],
        options: &DecodeOptions,
    ) -> Result<Self, FrseError> {
        let header = ParsedHeader::parse(bytes)?.verify_required_checksum()?;
        Self::parse_borrowed_from_header(bytes, header, options)
    }

    /// Trusted zero-copy load (`O(1) + O(|dictionary|)`, zero payload scan, zero CRC32C scan, zero
    /// symbol-dictionary allocation).
    ///
    /// Intended for storage pages already integrity-verified by the caller's page cache or
    /// filesystem (e.g. Parquet/Vortex page checksums). Enforces [`DecodeOptions::rows_max`]
    /// immediately and retains the read limits for any subsequent materialization, while
    /// skipping full per-row canonical validation until/unless [`Self::as_block`] runs.
    pub fn from_bytes_trusted(bytes: &'a [u8], options: &DecodeOptions) -> Result<Self, FrseError> {
        let header = ParsedHeader::parse(bytes)?.assume_trusted();
        Self::parse_borrowed_from_header(bytes, header, options)
    }

    fn parse_borrowed_from_header<S: IntegrityChecked>(
        buffer: &'a [u8],
        header: ParsedHeader<'a, S>,
        options: &DecodeOptions,
    ) -> Result<Self, FrseError> {
        let has_checksum = header.has_checksum();
        let ParsedHeader {
            flags,
            row_count,
            has_nulls,
            anchor_front_coded,
            all_ascii,
            body,
            ..
        } = header;
        if row_count > options.rows_max {
            return Err(FrseError::LimitExceeded {
                detail: "num_rows exceeds DecodeOptions::rows_max",
            });
        }
        let mut reader = WireReader::new(&body[WIRE_HEADER_BYTES..]);

        // 0. Optional validity bitmap (`O(1)` borrow).
        let validity = if has_nulls {
            Some(borrow_validity_wire(&mut reader, row_count as usize)?)
        } else {
            None
        };

        // 1. Zero-allocation `SymbolTable::skip_wire` when the header flags need one.
        let symbol_before = reader.remaining();
        if flags.needs_symbol_table() {
            let symbol_count = SymbolTable::skip_wire(&mut reader)?;
            if symbol_count == 0 {
                return Err(FrseError::CorruptBlock {
                    detail: "SymbolTable required by header flags is empty",
                });
            }
        }
        let symbol_wire_bytes = symbol_before - reader.remaining();

        // 2. Borrowed metadata (`O(1)` zero-copy across all anchor modes).
        let (metadata, radix_wire_bytes) = parse_borrowed_metadata(
            reader,
            flags,
            row_count,
            anchor_front_coded,
            options.decoded_bytes_max as usize,
        )?;
        let fixed_overhead_bytes = (WIRE_HEADER_BYTES
            + if has_checksum { WIRE_CHECKSUM_BYTES } else { 0 }
            + symbol_wire_bytes
            + radix_wire_bytes) as u64;

        let null_count = match validity {
            None => OnceLock::from(0),
            Some(BorrowedValidityWire::AllNull) => OnceLock::from(row_count),
            Some(_) => OnceLock::new(),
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
            decoded_validity: OnceLock::new(),
            null_count,
            total_raw_bytes,
            has_checksum,
            all_ascii,
            fixed_overhead_bytes,
            rows_max: options.rows_max,
            decoded_bytes_max: options.decoded_bytes_max,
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

    /// Returns `true` iff every valid (non-null) row in this block consists solely of ASCII bytes
    /// (`<= 0x7F`; vacuously `true` for empty and all-`NULL` blocks).
    #[inline]
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        self.all_ascii
    }

    /// Total uncompressed string payload size in bytes across all valid rows, computed directly
    /// from the borrowed wire buffer with **zero block materialization** (zero heap allocation
    /// for all non-`WholeDictionary` blocks and for `WholeDictionary` blocks with `<= 256`
    /// anchors; `257..=65_536` anchors unpack into a reused thread-local scratch table, and
    /// larger tables fall back to a 32-slot decoded-group stack cache with lazily indexed
    /// 64-anchor group offsets).
    ///
    /// Callers enforcing per-page or query-engine memory budgets (e.g. rejecting decompression
    /// bombs before calling [`BlockDecoder::all`](crate::BlockDecoder::all) or
    /// [`BlockDecoder::all_into`](crate::BlockDecoder::all_into)) can
    /// inspect this size up front on any `Direct`, `Stride8Prefix`, `PrefixDictionary`, or
    /// `WholeDictionary` block.
    ///
    /// # Errors
    /// Returns [`FrseError`] if the borrowed wire stream is truncated, corrupt, or overflows the
    /// 32-bit uncompressed block length ceiling.
    pub fn total_raw_bytes(&self) -> Result<u32, FrseError> {
        *self
            .total_raw_bytes
            .get_or_init(|| self.compute_total_raw_bytes_borrowed())
    }

    fn compute_total_raw_bytes_borrowed(&self) -> Result<u32, FrseError> {
        assert!(
            self.row_count > 0,
            "the loader pre-seeds total_raw_bytes with 0 for empty blocks"
        );
        let (anchor_lens, anchor_count, mini_block_raw) = match &self.metadata {
            BorrowedMetadata::WholeDictionary {
                anchor_lens,
                anchor_count,
                mini_block_raw,
                ..
            } => (anchor_lens, anchor_count, mini_block_raw),
            BorrowedMetadata::DirectEmpty { row_lens }
            | BorrowedMetadata::DirectOpaque { row_lens }
            | BorrowedMetadata::DirectAlphabet { row_lens, .. }
            | BorrowedMetadata::DirectSkeleton { row_lens, .. }
            | BorrowedMetadata::PrefixFramed { row_lens } => return row_lens.sum(),
        };
        const STACK_TABLE_MAX_ANCHORS: usize = 256;
        const SCRATCH_TABLE_MAX_ANCHORS: usize = 65_536;
        const TEMP_TABLE_MAX_ANCHORS: usize = 1 << 20;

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
        } else if anchor_count <= row_count.min(TEMP_TABLE_MAX_ANCHORS) {
            // Unpack into a temporary table (dropped immediately so TLS scratch does not retain
            // large allocations) to keep `O(anchor_count + row_count)` lookup time above 65,536
            // anchors without cache thrashing.
            let mut len_table = vec![0u32; anchor_count];
            anchor_lens.unpack_into(&mut len_table)?;
            MiniBlockIds::sum_wire_lengths(&mut reader, row_count, anchor_count, |id| {
                Ok(len_table[id])
            })?
        } else {
            sum_whole_dictionary_lengths_cached(&mut reader, row_count, anchor_count, anchor_lens)?
        };
        reader.finish()?;
        Ok(total)
    }
}

/// Direct-mapped 32-slot stack cache (8 KiB) fallback for `WholeDictionary` `total_raw_bytes`
/// when `anchor_count` exceeds the flat length-table ceiling.
fn sum_whole_dictionary_lengths_cached(
    reader: &mut WireReader<'_>,
    row_count: usize,
    anchor_count: usize,
    anchor_lens: &BorrowedPackedU32<'_>,
) -> Result<u32, FrseError> {
    const GROUP_CACHE_SLOTS: usize = 32;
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
    /// borrowed validity representation with zero heap allocation).
    #[inline]
    #[must_use]
    pub fn null_count(&self) -> u32 {
        *self.null_count.get_or_init(|| {
            let Some(validity) = self.validity else {
                return 0;
            };
            validity.count_nulls(self.row_count)
        })
    }

    /// Number of non-null rows in this block (`row_count() - null_count()`).
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> u32 {
        self.row_count - self.null_count()
    }

    /// Strict validity check over the borrowed validity representation (`O(1)` for non-nullable,
    /// all-null, and raw bitmaps; lazily materializes compact bitmaps once on first row query).
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_valid(&self, row_id: u32) -> Result<bool, FrseError> {
        if row_id >= self.row_count {
            return Err(FrseError::id_out_of_bounds(row_id));
        }
        match self.validity {
            None => Ok(true),
            Some(BorrowedValidityWire::AllNull) => Ok(false),
            Some(BorrowedValidityWire::Raw(raw)) => Ok(is_valid_bit(Some(raw), row_id as usize)),
            Some(compact @ BorrowedValidityWire::Compact { .. }) => {
                let decoded = self.decoded_validity.get_or_init(|| {
                    compact
                        .decode_bitmap(self.row_count as usize)
                        .unwrap_or_else(|_| vec![0u8; (self.row_count as usize).div_ceil(8)])
                });
                Ok(is_valid_bit(Some(decoded), row_id as usize))
            }
        }
    }

    /// Strict null check over the borrowed validity representation.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= self.row_count()`.
    #[inline(always)]
    pub fn is_null(&self, row_id: u32) -> Result<bool, FrseError> {
        Ok(!self.is_valid(row_id)?)
    }

    /// Borrow the Arrow-compatible LSB-first validity bitmap (zero-copy for raw wire bitmaps;
    /// lazily decoded once for compact/all-null wire encodings).
    #[inline]
    #[must_use]
    pub fn validity_bitmap(&self) -> Option<&[u8]> {
        match self.validity? {
            BorrowedValidityWire::Raw(raw) => Some(raw),
            other @ (BorrowedValidityWire::AllNull | BorrowedValidityWire::Compact { .. }) => {
                let decoded = self.decoded_validity.get_or_init(|| {
                    other
                        .decode_bitmap(self.row_count as usize)
                        .unwrap_or_else(|_| vec![0u8; (self.row_count as usize).div_ceil(8)])
                });
                Some(decoded.as_slice())
            }
        }
    }

    /// Returns `true` if this block carries a wire CRC32C checksum.
    #[inline]
    #[must_use]
    pub const fn has_checksum(&self) -> bool {
        self.has_checksum
    }

    /// Fixed per-block wire overhead in bytes (header, optional checksum, inline symbol table, and
    /// radix alphabet/skeleton metadata) that does not grow with the number of rows (`O(1)`).
    #[inline]
    #[must_use]
    pub const fn fixed_overhead_bytes(&self) -> u64 {
        self.fixed_overhead_bytes
    }

    /// Block anchor mode (`O(1)`).
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.flags.anchor_mode
    }

    /// Block residual mode (`O(1)`).
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        self.flags.residual_mode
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

    /// Minimum non-null value in this block under unsigned byte lexicographic order when readable
    /// directly from the borrowed wire buffer without materializing (`None` if the block has zero
    /// valid rows or if determining the exact minimum requires decoding the payload).
    ///
    /// Available in `O(1)` zero-copy for `Direct + Empty` blocks, non-nullable uncompressed
    /// `WholeDictionary` blocks (raw or front-coded), and single-anchor nullable
    /// `WholeDictionary` blocks. For nullable `WholeDictionary` blocks with multiple anchors,
    /// anchor 0 may be a NULL-only `""` placeholder, so this returns `None` rather than scanning
    /// the row-ID stream; use [`Self::as_block`] and
    /// [`FrseBlock::value_min`] for exact bounds on any block.
    #[inline]
    #[must_use]
    pub fn value_min(&self) -> Option<&'a [u8]> {
        if self.valid_count() == 0 {
            return None;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => Some(b""),
            BorrowedMetadata::WholeDictionary {
                anchor_count,
                anchor_bounds,
                ..
            } => {
                if self.has_nulls() && *anchor_count > 1 {
                    return None;
                }
                match anchor_bounds {
                    BorrowedAnchorBounds::MinOnly(min) | BorrowedAnchorBounds::MinMax(min, _) => {
                        Some(min)
                    }
                    BorrowedAnchorBounds::None => None,
                }
            }
            BorrowedMetadata::DirectOpaque { .. }
            | BorrowedMetadata::DirectAlphabet { .. }
            | BorrowedMetadata::DirectSkeleton { .. }
            | BorrowedMetadata::PrefixFramed { .. } => None,
        }
    }

    /// Maximum non-null value in this block under unsigned byte lexicographic order when readable
    /// directly from the borrowed wire buffer without materializing (`None` if the block has zero
    /// valid rows or if determining the exact maximum requires decoding the payload).
    ///
    /// Available in `O(1)` zero-copy for `Direct + Empty` blocks and uncompressed non-front-coded
    /// `WholeDictionary` blocks. For other layouts, use [`Self::as_block`] and
    /// [`FrseBlock::value_max`].
    #[inline]
    #[must_use]
    pub fn value_max(&self) -> Option<&'a [u8]> {
        if self.valid_count() == 0 {
            return None;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => Some(b""),
            BorrowedMetadata::WholeDictionary { anchor_bounds, .. } => match anchor_bounds {
                BorrowedAnchorBounds::MinMax(_, max) => Some(max),
                BorrowedAnchorBounds::None | BorrowedAnchorBounds::MinOnly(_) => None,
            },
            BorrowedMetadata::DirectOpaque { .. }
            | BorrowedMetadata::DirectAlphabet { .. }
            | BorrowedMetadata::DirectSkeleton { .. }
            | BorrowedMetadata::PrefixFramed { .. } => None,
        }
    }

    /// Zero-false-negative block-level point pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Rejects on empty/all-null blocks, borrowed clean `Direct` radix alphabet/skeleton metadata,
    /// `Direct + Empty`, and borrowed uncompressed `WholeDictionary` anchor bounds; answers `true`
    /// otherwise. [`FrseBlock::might_contain`] on
    /// [`Self::as_block`] adds exact dictionary membership and framed zone-map bounds.
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        if self.valid_count() == 0 {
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
            BorrowedMetadata::WholeDictionary { anchor_bounds, .. } => match anchor_bounds {
                BorrowedAnchorBounds::MinMax(min, max) => needle >= *min && needle <= *max,
                BorrowedAnchorBounds::MinOnly(min) => needle >= *min,
                BorrowedAnchorBounds::None => true,
            },
            BorrowedMetadata::DirectOpaque { .. } | BorrowedMetadata::PrefixFramed { .. } => true,
        }
    }

    /// Zero-false-negative block-level range pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Returns `false` only when no non-null row in this block can fall inside the interval
    /// bounded by `lower` and `upper` (each side `Included`, `Excluded`, or `Unbounded`).
    /// Prunes empty/all-null blocks, empty intervals, `Direct + Empty`, and uncompressed
    /// `WholeDictionary` blocks using borrowed anchor bounds; returns `true` otherwise.
    #[must_use]
    pub fn might_contain_range(&self, lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if interval_is_empty(lower, upper) {
            return false;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => !zone_map_excludes(b"", b"", lower, upper),
            BorrowedMetadata::WholeDictionary { anchor_bounds, .. } => match anchor_bounds {
                BorrowedAnchorBounds::MinMax(min, max) => {
                    !zone_map_excludes(min, max, lower, upper)
                }
                BorrowedAnchorBounds::MinOnly(min) => !match upper {
                    Bound::Included(bound) => *min > bound,
                    Bound::Excluded(bound) => *min >= bound,
                    Bound::Unbounded => false,
                },
                BorrowedAnchorBounds::None => true,
            },
            BorrowedMetadata::DirectOpaque { .. }
            | BorrowedMetadata::DirectAlphabet { .. }
            | BorrowedMetadata::DirectSkeleton { .. }
            | BorrowedMetadata::PrefixFramed { .. } => true,
        }
    }

    /// Zero-false-negative block-level prefix pruning (`O(1)` zero-copy, never materializes).
    ///
    /// Rejects on empty/all-null blocks, borrowed clean `Direct` radix alphabet/skeleton metadata,
    /// `Direct + Empty`, and borrowed uncompressed `WholeDictionary` anchor bounds; answers `true`
    /// otherwise.
    /// [`FrseBlock::might_contain_prefix`] on
    /// [`Self::as_block`] adds exact dictionary membership and framed zone-map bounds.
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if prefix.is_empty() {
            return true;
        }
        match &self.metadata {
            BorrowedMetadata::DirectEmpty { .. } => false,
            BorrowedMetadata::DirectAlphabet { alphabet_mask, .. } => {
                mask_covers_bytes(alphabet_mask, prefix)
            }
            BorrowedMetadata::DirectSkeleton {
                alphabet, skeleton, ..
            } => skeleton.matches_prefix(prefix, alphabet),
            BorrowedMetadata::WholeDictionary { anchor_bounds, .. } => match anchor_bounds {
                BorrowedAnchorBounds::MinMax(_, _) | BorrowedAnchorBounds::MinOnly(_) => {
                    with_query_scratch(
                        |scratch| &scratch.bound,
                        |bound_buffer| {
                            let upper = next_prefix_upper_bound(prefix, bound_buffer);
                            self.might_contain_range(
                                Bound::Included(prefix),
                                upper.map_or(Bound::Unbounded, Bound::Excluded),
                            )
                        },
                    )
                }
                BorrowedAnchorBounds::None => true,
            },
            BorrowedMetadata::DirectOpaque { .. } | BorrowedMetadata::PrefixFramed { .. } => true,
        }
    }

    /// Zero-false-negative block-level substring pruning (`O(1)` zero-copy, never materializes).
    #[must_use]
    pub fn might_contain_substring(&self, needle: &[u8]) -> bool {
        if self.valid_count() == 0 {
            return false;
        }
        if needle.is_empty() {
            return true;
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

    /// Zero-false-negative block-level SQL `LIKE` pruning (`O(1)` zero-copy, never materializes).
    #[must_use]
    pub fn might_contain_like(&self, pattern: &[u8]) -> bool {
        super::query::LikePattern::parse(pattern).might_match(
            self.valid_count() > 0,
            |lit| self.might_contain(lit),
            |lit| self.might_contain_prefix(lit),
            |lit| self.might_contain_substring(lit),
        )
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
    pub fn as_block(&self) -> Result<&FrseBlock, FrseError> {
        match self
            .owned
            .get_or_init(|| self.materialize_block().map(Box::new))
        {
            Ok(block) => Ok(block),
            Err(err) => Err(*err),
        }
    }

    /// Convert (or clone) into an owned [`FrseBlock`], skipping redundant CRC32C verification.
    pub fn to_owned_block(&self) -> Result<FrseBlock, FrseError> {
        if let Some(cached) = self.owned.get() {
            return match cached {
                Ok(block) => Ok((**block).clone()),
                Err(err) => Err(*err),
            };
        }
        self.materialize_block()
    }

    fn materialize_block(&self) -> Result<FrseBlock, FrseError> {
        let options = DecodeOptions::new()
            .with_rows_max(self.rows_max)
            .with_decoded_bytes_max(self.decoded_bytes_max);
        // Integrity was already established at construction (`from_bytes_checksummed` or
        // `from_bytes_trusted`), so skip a redundant CRC32C pass and use the fast trusted
        // `WholeDictionary` path when under default decode limits.
        let header = ParsedHeader::parse(self.bytes)?.assume_trusted();
        let parsed = FrseBlock::from_verified_header(self.bytes, header, &options);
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

/// Zero-copy sorted anchor bounds borrowed directly from an uncompressed `WholeDictionary` wire
/// payload.
#[derive(Debug, Clone, Copy)]
enum BorrowedAnchorBounds<'a> {
    /// Bounds cannot be read without decompressing the anchor payload (`Symbol`-compressed anchors
    /// or empty anchor table).
    None,
    /// Uncompressed front-coded anchors: only anchor 0 is stored whole on the wire.
    MinOnly(&'a [u8]),
    /// Uncompressed non-front-coded anchors: both first and last anchors are borrowed directly
    /// from the flat wire payload.
    MinMax(&'a [u8], &'a [u8]),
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
    /// Borrowed anchor lengths, mini-block ID stream, and zero-copy sorted anchor bounds for
    /// `WholeDictionary` blocks (enables non-materializing `total_raw_bytes` and range pruning).
    WholeDictionary {
        anchor_lens: BorrowedPackedU32<'a>,
        anchor_count: u32,
        mini_block_raw: &'a [u8],
        anchor_bounds: BorrowedAnchorBounds<'a>,
    },
}

fn parse_borrowed_metadata<'a>(
    reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
    anchor_front_coded: bool,
    decoded_bytes_max: usize,
) -> Result<(BorrowedMetadata<'a>, usize), FrseError> {
    match flags.anchor_mode {
        AnchorMode::Direct => parse_direct_borrowed_metadata(reader, flags, row_count),
        AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary => {
            parse_prefix_borrowed_metadata(reader, flags, row_count)
        }
        AnchorMode::WholeDictionary => {
            let metadata = parse_whole_dictionary_borrowed_metadata(
                reader,
                flags,
                row_count,
                anchor_front_coded,
                decoded_bytes_max,
            )?;
            Ok((metadata, 0))
        }
    }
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
) -> Result<(BorrowedMetadata<'a>, usize), FrseError> {
    // Validate and skip the residual header and anchor table (`?` propagates bad input); only the
    // reader position matters, because this view borrows nothing from them.
    let radix_before = reader.remaining();
    super::wire::skip_radix_wire_header(&mut reader, flags.residual_mode)?;
    let radix_wire_bytes = radix_before - reader.remaining();
    let (anchor_count, _, _) = super::wire::borrow_anchor_table_lens(&mut reader, false)?;
    super::wire::check_anchor_count(
        flags.anchor_mode,
        false,
        row_count as usize,
        anchor_count as usize,
    )?;
    let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
    Ok((
        BorrowedMetadata::PrefixFramed { row_lens },
        radix_wire_bytes,
    ))
}

/// Borrow `WholeDictionary` anchor lengths, zero-copy bounds, and `MiniBlockIds` wire slice.
fn parse_whole_dictionary_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
    front_coded: bool,
    decoded_bytes_max: usize,
) -> Result<BorrowedMetadata<'a>, FrseError> {
    let (anchor_count, anchor_lens, raw_wire) =
        super::wire::borrow_anchor_table_lens(&mut reader, front_coded)?;
    super::wire::check_anchor_count(
        AnchorMode::WholeDictionary,
        front_coded,
        row_count as usize,
        anchor_count as usize,
    )?;
    super::wire::check_whole_dictionary_anchor_bounds(
        anchor_count as usize,
        flags.anchor_wire_compressed,
        decoded_bytes_max,
        raw_wire.len(),
    )?;
    let anchor_bounds = if anchor_count == 0 || flags.anchor_wire_compressed {
        BorrowedAnchorBounds::None
    } else if front_coded {
        let first_len = anchor_lens.first()?.unwrap_or(0) as usize;
        if first_len > raw_wire.len() {
            return Err(FrseError::CorruptBlock {
                detail: "front-coded anchor 0 length exceeds anchor payload",
            });
        }
        BorrowedAnchorBounds::MinOnly(&raw_wire[..first_len])
    } else if let Some((first_len, last_len)) = anchor_lens.first_and_last()? {
        let first_len = first_len as usize;
        let last_len = last_len as usize;
        let bounds_valid = if anchor_count == 1 {
            first_len == raw_wire.len()
        } else {
            first_len
                .checked_add(last_len)
                .is_some_and(|sum| sum <= raw_wire.len())
        };
        if !bounds_valid {
            return Err(FrseError::CorruptBlock {
                detail: "uncompressed anchor payload length mismatch",
            });
        }
        BorrowedAnchorBounds::MinMax(
            &raw_wire[..first_len],
            &raw_wire[raw_wire.len() - last_len..],
        )
    } else {
        BorrowedAnchorBounds::None
    };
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
        anchor_bounds,
    })
}

/// Parse `O(1)` borrowed metadata (`row_lens` and clean radix pruning metadata) for a `Direct`
/// block.
fn parse_direct_borrowed_metadata<'a>(
    mut reader: WireReader<'a>,
    flags: HeaderFlags,
    row_count: u32,
) -> Result<(BorrowedMetadata<'a>, usize), FrseError> {
    Ok(match flags.residual_mode {
        ResidualMode::Empty => (
            BorrowedMetadata::DirectEmpty {
                row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
            },
            0,
        ),
        ResidualMode::Raw | ResidualMode::Symbol => (
            BorrowedMetadata::DirectOpaque {
                row_lens: BorrowedPackedU32::borrow(&mut reader, row_count)?,
            },
            0,
        ),
        ResidualMode::Nibble16 => {
            let radix_before = reader.remaining();
            let alphabet_mask = Alphabet16::read_wire_mask(&mut reader)?;
            let radix_wire_bytes = radix_before - reader.remaining();
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            let meta = if flags.has_exceptions {
                BorrowedMetadata::DirectOpaque { row_lens }
            } else {
                BorrowedMetadata::DirectAlphabet {
                    alphabet_mask,
                    row_lens,
                }
            };
            (meta, radix_wire_bytes)
        }
        ResidualMode::Radix64 => {
            let radix_before = reader.remaining();
            let alphabet_mask = Alphabet64::read_wire_mask(&mut reader)?;
            let radix_wire_bytes = radix_before - reader.remaining();
            let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
            let meta = if flags.has_exceptions {
                BorrowedMetadata::DirectOpaque { row_lens }
            } else {
                BorrowedMetadata::DirectAlphabet {
                    alphabet_mask,
                    row_lens,
                }
            };
            (meta, radix_wire_bytes)
        }
        ResidualMode::SkeletonNibble16 => {
            let radix_before = reader.remaining();
            if flags.has_exceptions {
                let _ = Alphabet16::read_wire_mask(&mut reader)?;
                SkeletonTemplate::skip_wire(&mut reader)?;
                let radix_wire_bytes = radix_before - reader.remaining();
                let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
                (
                    BorrowedMetadata::DirectOpaque { row_lens },
                    radix_wire_bytes,
                )
            } else {
                let alphabet = Box::new(Alphabet16::read_wire(&mut reader)?);
                let skeleton = Box::new(SkeletonTemplate::read_wire(&mut reader)?);
                let radix_wire_bytes = radix_before - reader.remaining();
                let row_lens = BorrowedPackedU32::borrow(&mut reader, row_count)?;
                (
                    BorrowedMetadata::DirectSkeleton {
                        alphabet,
                        skeleton,
                        row_lens,
                    },
                    radix_wire_bytes,
                )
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
    /// (exercising the 32-slot decoded-group cache).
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
            let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &DecodeOptions::default())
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
            // Also directly exercise the 32-slot decoded-group cache fallback used above
            // `SCRATCH_TABLE_MAX_ANCHORS` without needing >65,536 distinct anchors in unit tests.
            if let BorrowedMetadata::WholeDictionary {
                anchor_count: borrowed_anchors,
                anchor_lens,
                mini_block_raw,
                ..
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
                    "32-slot cache mismatch for anchor_count={anchor_count}"
                );
            }
        }
    }

    type ByteRange<'b> = (Bound<&'b [u8]>, Bound<&'b [u8]>);

    fn encode_nullable_test_block(codec: &FrseCodec, rows: &[Option<&[u8]>]) -> FrseBlock {
        use crate::EncodeInput;

        let slices: Vec<&[u8]> = rows.iter().map(|r| r.unwrap_or(b"")).collect();
        let mut validity = vec![0u8; rows.len().div_ceil(8)];
        for (i, row) in rows.iter().enumerate() {
            if row.is_some() {
                validity[i / 8] |= 1 << (i % 8);
            }
        }
        codec
            .encode_with(EncodeInput::slices(&slices).with_validity(&validity))
            .expect("encode_with nullable")
    }

    fn assert_block_ref_pruning_consistent(
        name: &str,
        block: &FrseBlock,
        expect_min: bool,
        expect_max: bool,
        probe_bounds: &[ByteRange<'_>],
        probe_needles: &[&[u8]],
    ) {
        let wire = block.to_bytes();
        let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &DecodeOptions::default())
            .expect("open FrseBlockRef");
        let pruner = block;

        let ref_min = block_ref.value_min();
        let ref_max = block_ref.value_max();
        assert!(!expect_min || ref_min.is_some(), "{name}: expected min");
        assert!(!expect_max || ref_max.is_some(), "{name}: expected max");
        if let Some(min_val) = ref_min {
            assert_eq!(Some(min_val), pruner.value_min(), "{name}: min mismatch");
        }
        if let Some(max_val) = ref_max {
            assert_eq!(Some(max_val), pruner.value_max(), "{name}: max mismatch");
        }
        for &(lower, upper) in probe_bounds {
            if !block_ref.might_contain_range(lower, upper) {
                assert!(
                    !pruner.might_contain_range(lower, upper),
                    "{name}: false negative on range ({lower:?}, {upper:?})"
                );
            }
        }
        for &needle in probe_needles {
            if !block_ref.might_contain(needle) {
                assert!(!pruner.might_contain(needle), "{name}: eq false negative");
            }
            if !block_ref.might_contain_prefix(needle) {
                assert!(
                    !pruner.might_contain_prefix(needle),
                    "{name}: prefix false negative"
                );
            }
        }
        assert!(
            !block_ref.is_materialized(),
            "{name}: zero-copy pruning must not materialize FrseBlock"
        );
    }

    fn build_block_ref_pruning_cases(
        codec: &FrseCodec,
    ) -> Vec<(&'static str, FrseBlock, bool, bool)> {
        let dict_vals = ["bravo", "charlie", "delta", "echo", "foxtrot"];
        let empty: [&[u8]; 0] = [];
        let all_null: Vec<Option<&[u8]>> = vec![None; 64];
        let direct_empty: Vec<&[u8]> = vec![b""; 64];
        let mut direct_empty_null: Vec<Option<&[u8]>> = vec![Some(b""); 64];
        direct_empty_null[0] = None;
        let wd_rows: Vec<&[u8]> = (0..512).map(|i| dict_vals[i % 5].as_bytes()).collect();
        let wd_null: Vec<Option<&[u8]>> = (0..512)
            .map(|i| (i % 16 != 0).then(|| dict_vals[i % 5].as_bytes()))
            .collect();
        let wd_single: Vec<Option<&[u8]>> = (0..128)
            .map(|i| (i % 4 != 0).then_some(b"only".as_slice()))
            .collect();
        let uuids: Vec<String> = (0..256u32)
            .map(|i| format!("{i:08x}-1234-4abc-8def-{:012x}", u64::from(i) * 97))
            .collect();
        let uuid_refs: Vec<&[u8]> = uuids.iter().map(String::as_bytes).collect();
        let urls: Vec<String> = (0..256)
            .map(|i| format!("https://example.org/api/v1/items/row-{i:04}/detail?k={i}"))
            .collect();
        let url_refs: Vec<&[u8]> = urls.iter().map(String::as_bytes).collect();
        let enc = |rows: &[&[u8]]| codec.encode(rows).expect("encode");
        let enc_n = |rows: &[Option<&[u8]>]| encode_nullable_test_block(codec, rows);

        vec![
            ("empty", enc(&empty), false, false),
            ("all_null", enc_n(&all_null), false, false),
            ("direct_empty", enc(&direct_empty), true, true),
            (
                "direct_empty_nullable",
                enc_n(&direct_empty_null),
                true,
                true,
            ),
            ("wd_raw", enc(&wd_rows), true, true),
            ("wd_nullable_no_empty", enc_n(&wd_null), false, true),
            ("wd_single_nullable", enc_n(&wd_single), false, true),
            ("uuid_skeleton", enc(&uuid_refs), false, false),
            ("framed_urls", enc(&url_refs), false, false),
        ]
    }

    #[test]
    fn block_ref_zero_copy_bounds_and_range_pruning_match_block_pruner() {
        let codec = FrseCodec::default();
        let cases = build_block_ref_pruning_cases(&codec);

        let probe_bounds: &[ByteRange<'_>] = &[
            (Bound::Unbounded, Bound::Unbounded),
            (Bound::Included(b""), Bound::Included(b"")),
            (Bound::Excluded(b""), Bound::Unbounded),
            (Bound::Unbounded, Bound::Excluded(b"")),
            (Bound::Included(b"aaa"), Bound::Included(b"aab")),
            (Bound::Unbounded, Bound::Excluded(b"bravo")),
            (Bound::Unbounded, Bound::Included(b"bravo")),
            (Bound::Included(b"foxtrot"), Bound::Unbounded),
            (Bound::Excluded(b"foxtrot"), Bound::Unbounded),
            (Bound::Included(b"golf"), Bound::Included(b"hotel")),
            (Bound::Included(b"delta"), Bound::Included(b"echo")),
            (Bound::Included(b"z"), Bound::Included(b"a")),
            (Bound::Excluded(b"delta"), Bound::Included(b"delta")),
            (Bound::Included(b"delta"), Bound::Excluded(b"delta")),
        ];
        let probe_needles: &[&[u8]] = &[b"", b"aaa", b"bravo", b"delta", b"foxtrot", b"zzz"];

        for (name, block, expect_min, expect_max) in &cases {
            assert_block_ref_pruning_consistent(
                name,
                block,
                *expect_min,
                *expect_max,
                probe_bounds,
                probe_needles,
            );
        }

        // Explicitly verify raw WholeDictionary prunes out-of-range queries zero-copy.
        let wire = cases[4].1.to_bytes();
        let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &DecodeOptions::default())
            .expect("open FrseBlockRef");
        assert_eq!(block_ref.value_min(), Some(b"bravo".as_slice()));
        assert_eq!(block_ref.value_max(), Some(b"foxtrot".as_slice()));
        assert!(!block_ref.might_contain_range(Bound::Unbounded, Bound::Excluded(b"bravo")));
        assert!(!block_ref.might_contain_range(Bound::Excluded(b"foxtrot"), Bound::Unbounded));
        assert!(!block_ref.might_contain(b"alpha"));
        assert!(!block_ref.might_contain(b"golf"));
        assert!(!block_ref.might_contain_prefix(b"a"));
        assert!(!block_ref.might_contain_prefix(b"g"));
        assert!(block_ref.might_contain_prefix(b"br"));
        assert!(!block_ref.is_materialized());
    }

    fn build_fixed_overhead_datasets() -> Vec<(&'static str, Vec<Vec<u8>>)> {
        let dict_vals = [
            "alpha-region",
            "beta-region",
            "gamma-region",
            "delta-region",
        ];
        let wd_rows: Vec<Vec<u8>> = (0..256)
            .map(|i| dict_vals[i % 4].as_bytes().to_vec())
            .collect();
        let prefix_rows: Vec<Vec<u8>> = (0..256)
            .map(|i| {
                format!(
                    "https://service-{}.example.org/api/v2/records/{i:06x}",
                    i % 8
                )
                .into_bytes()
            })
            .collect();
        let b64 = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let radix64_rows: Vec<Vec<u8>> = (0..256)
            .map(|_| {
                (0..32)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        b64[(state >> 58) as usize]
                    })
                    .collect()
            })
            .collect();
        let nibble16_rows: Vec<Vec<u8>> = (0..256u64)
            .map(|i| {
                let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                format!("{h:016x}{:016x}", h.rotate_left(17)).into_bytes()
            })
            .collect();
        let skeleton_rows: Vec<Vec<u8>> = (0..256u32)
            .map(|i| format!("{i:08x}-1234-4abc-8def-{:012x}", u64::from(i) * 97).into_bytes())
            .collect();
        let raw_rows: Vec<Vec<u8>> = (0..256u32)
            .map(|i| {
                (0..24u32)
                    .map(|j| u8::try_from((i * 37 + j * 131) & 0xFF).expect("masked to 0..256"))
                    .collect()
            })
            .collect();
        vec![
            ("whole_dict", wd_rows),
            ("prefix_dict", prefix_rows),
            ("radix64", radix64_rows),
            ("nibble16", nibble16_rows),
            ("skeleton_nibble16", skeleton_rows),
            ("direct_raw", raw_rows),
            ("empty", Vec::new()),
        ]
    }

    #[test]
    fn block_ref_fixed_overhead_bytes_matches_block_across_modes_and_checksum() {
        use crate::CodecConfig;

        let datasets = build_fixed_overhead_datasets();
        for checksum in [false, true] {
            let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(checksum));
            let (mut saw_wd, mut saw_prefix, mut saw_direct) = (false, false, false);
            let (mut saw_radix64, mut saw_nibble16) = (false, false);

            for (name, owned) in &datasets {
                let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
                let block = codec.encode(&rows).expect("encode");
                saw_wd |= block.anchor_mode() == AnchorMode::WholeDictionary;
                saw_prefix |= block.anchor_mode() == AnchorMode::PrefixDictionary;
                saw_direct |= block.anchor_mode() == AnchorMode::Direct;
                saw_radix64 |= block.residual_mode() == ResidualMode::Radix64;
                saw_nibble16 |= block.residual_mode() == ResidualMode::Nibble16;

                let wire = block.to_bytes();
                let block_ref = if checksum {
                    FrseBlockRef::from_bytes_checksummed(&wire, &DecodeOptions::default())
                } else {
                    FrseBlockRef::from_bytes_trusted(&wire, &DecodeOptions::default())
                }
                .expect("open FrseBlockRef");
                assert_eq!(
                    block_ref.fixed_overhead_bytes(),
                    block.fixed_overhead_bytes(),
                    "fixed_overhead_bytes mismatch for {name} (checksum={checksum}, anchor={:?}, residual={:?})",
                    block.anchor_mode(),
                    block.residual_mode(),
                );
                assert!(!block_ref.is_materialized());
            }

            assert!(saw_wd && saw_prefix && saw_direct && saw_radix64 && saw_nibble16);
        }
    }
}
