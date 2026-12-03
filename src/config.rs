//! Numerical and wire-feature configuration parameters for [`FrseCodec`](crate::FrseCodec).

use std::ops::RangeInclusive;

use crate::errors::CodecError;

/// Maximum number of rows permitted in a single [`FrseBlock`](crate::FrseBlock) (`u32::MAX`).
///
/// Matches the 4-byte `num_rows: u32` wire header field and keeps in-memory row offsets at
/// 4 bytes/row (`Vec<u32>`). Multi-gigabyte columns should be partitioned into standard
/// 64 KiB–16 MiB pages by the host container for multi-core decode and zone-map pruning.
pub const MAX_BLOCK_ROWS: usize = u32::MAX as usize;

/// Maximum total valid uncompressed byte length permitted in a single
/// [`FrseBlock`](crate::FrseBlock) (`u32::MAX`, ~4 GiB).
///
/// Keeps in-memory `row_out_offsets` and residual `offsets` at 4 bytes/row (`Vec<u32>`) instead
/// of doubling offset metadata to `Vec<u64>`, while exceeding every mainstream columnar page
/// format (Parquet/Arrow `StringArray`/ORC ≤ 2 GiB; Vortex/Lance/DuckDB/ClickHouse use `u32`
/// offsets over 64 KiB–16 MiB pages). Larger columns should be split across multiple blocks by
/// the host container.
pub const MAX_BLOCK_UNCOMPRESSED_BYTES: usize = u32::MAX as usize;

/// Trailing SIMD tail-padding bytes required past the exact decoded length when writing into
/// caller-owned slices via [`FrseBlock::decode_all_into`](crate::FrseBlock::decode_all_into) or
/// [`FrseBlock::decode_row_into_slice`](crate::FrseBlock::decode_row_into_slice).
pub const DECODE_BUFFER_PADDING: usize = 64;

/// Maximum byte length of any single slice fed into the `SymbolTable` pair-merge trainer.
///
/// Long rows are chunked into `<= MAX_TRAINING_SAMPLE_CHUNK_BYTES` pieces (analogous to FSST's
/// 512-byte sample chunking) so per-thread training scratch (`token_buf`) remains strictly bounded
/// (`<= 1 KiB`) even when a column contains multi-megabyte blobs.
pub(crate) const MAX_TRAINING_SAMPLE_CHUNK_BYTES: usize = 512;

/// Minimum block row count before mid-encode `WholeDictionary` cardinality / byte-budget fallback
/// activates.
pub(crate) const WHOLE_DICT_FALLBACK_MIN_ROWS: usize = 256;

/// Maximum distinct-value percentage of `num_rows` tolerated during `WholeDictionary` encoding before
/// aborting and falling back to framed encoding (`65%`).
pub(crate) const WHOLE_DICT_MAX_DISTINCT_PCT: usize = 65;

/// Parquet-style dictionary byte ceiling (`16 MiB`) enforced during `WholeDictionary` encoding once
/// distinct entries reach [`WHOLE_DICT_FALLBACK_MIN_ROWS`].
pub(crate) const WHOLE_DICT_MAX_ANCHOR_BYTES: usize = 16 * 1024 * 1024;

/// Anchor-count threshold above which untrusted `WholeDictionary` wire duplicate detection switches from
/// a `HashSet<&[u8]>` to a compact 4 B/entry sorted index scan (`<= 4x` wire bytes).
pub(crate) const WHOLE_DICT_HASH_DEDUP_LIMIT: usize = 65_536;

/// Initial capacity cap for the `WholeDictionary` wire duplicate-check `HashSet` so crafted early
/// duplicates fail before reserving memory proportional to `anchor_count`.
pub(crate) const WHOLE_DICT_HASH_INIT_CAP: usize = 1024;

/// Maximum rows decoded per streaming scratch batch in internal scans (`hash_all_with` and
/// `compute_zone_map_framed`).
pub(crate) const STREAM_BATCH_ROWS: usize = 2048;

/// Maximum uncompressed bytes decoded per streaming scratch batch in internal scans
/// (`hash_all_with` and `compute_zone_map_framed`).
pub(crate) const STREAM_BATCH_BYTES: u32 = 65_536;

/// Minimum byte slack tolerated before shrinking oversized `Vec` capacities retained inside a
/// finished [`FrseBlock`](crate::FrseBlock).
pub(crate) const VEC_SHRINK_SLACK_BYTES: usize = 256;

const _: () = assert!(MAX_BLOCK_ROWS <= u32::MAX as usize);
const _: () = assert!(MAX_BLOCK_UNCOMPRESSED_BYTES <= u32::MAX as usize);
const _: () = assert!(DECODE_BUFFER_PADDING >= 64);
const _: () = assert!(STREAM_BATCH_ROWS > 0 && STREAM_BATCH_BYTES > 0);
const _: () = assert!(WHOLE_DICT_MAX_DISTINCT_PCT > 0 && WHOLE_DICT_MAX_DISTINCT_PCT <= 100);
const _: () = assert!(*CodecConfig::MAX_SYMBOLS_RANGE.start() >= 256);
const _: () =
    assert!(*CodecConfig::MAX_SYMBOLS_RANGE.start() <= *CodecConfig::MAX_SYMBOLS_RANGE.end());
const _: () = assert!(
    *CodecConfig::TRAIN_ROUNDS_RANGE.start() >= 1
        && *CodecConfig::TRAIN_ROUNDS_RANGE.start() <= *CodecConfig::TRAIN_ROUNDS_RANGE.end()
);

/// Configuration parameters for [`FrseCodec`](crate::FrseCodec).
///
/// Every value is validated when it is set, so a `CodecConfig` that exists is always in range and
/// the codec uses it exactly as written (nothing is clamped). Every block uses the same codec
/// architecture and fast paths regardless of configuration.
///
/// ```
/// use frse::CodecConfig;
///
/// let config = CodecConfig::default()
///     .with_max_symbols(1024)?
///     .with_train_rounds(3)?
///     .with_checksum(true);
/// assert_eq!(config.max_symbols(), 1024);
/// assert!(CodecConfig::default().with_max_symbols(100).is_err());
/// # Ok::<(), frse::CodecError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecConfig {
    pub(crate) max_symbols: usize,
    pub(crate) train_rounds: u8,
    pub(crate) checksum: bool,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            max_symbols: 4096,
            train_rounds: 4,
            checksum: false,
        }
    }
}

impl CodecConfig {
    /// Accepted values for [`Self::max_symbols`].
    pub const MAX_SYMBOLS_RANGE: RangeInclusive<usize> = 256..=4096;

    /// Accepted values for [`Self::train_rounds`].
    pub const TRAIN_ROUNDS_RANGE: RangeInclusive<u8> = 1..=5;

    /// Set the maximum symbol dictionary capacity.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidConfig`] if `max_symbols` is outside
    /// [`Self::MAX_SYMBOLS_RANGE`].
    pub fn with_max_symbols(mut self, max_symbols: usize) -> Result<Self, CodecError> {
        if !Self::MAX_SYMBOLS_RANGE.contains(&max_symbols) {
            return Err(CodecError::InvalidConfig {
                field: "max_symbols",
                min: *Self::MAX_SYMBOLS_RANGE.start(),
                max: *Self::MAX_SYMBOLS_RANGE.end(),
                actual: max_symbols,
            });
        }
        self.max_symbols = max_symbols;
        Ok(self)
    }

    /// Set the number of pair-merge training rounds.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidConfig`] if `train_rounds` is outside
    /// [`Self::TRAIN_ROUNDS_RANGE`].
    pub fn with_train_rounds(mut self, train_rounds: u8) -> Result<Self, CodecError> {
        if !Self::TRAIN_ROUNDS_RANGE.contains(&train_rounds) {
            return Err(CodecError::InvalidConfig {
                field: "train_rounds",
                min: usize::from(*Self::TRAIN_ROUNDS_RANGE.start()),
                max: usize::from(*Self::TRAIN_ROUNDS_RANGE.end()),
                actual: usize::from(train_rounds),
            });
        }
        self.train_rounds = train_rounds;
        Ok(self)
    }

    /// Enable or disable trailing CRC32C block integrity checksums.
    #[inline]
    #[must_use]
    pub const fn with_checksum(mut self, checksum: bool) -> Self {
        self.checksum = checksum;
        self
    }

    /// Maximum symbol dictionary capacity (default `4096`).
    ///
    /// Values `<= 256` naturally stay in 8-bit (`SymbolWidth::U8`, `<= 4 KB` L1d-resident) and skip
    /// 12-bit candidate evaluation; larger values allow `SymbolWidth::U12` up to this cap when it
    /// beats `U8` on total wire bytes.
    #[must_use]
    pub const fn max_symbols(&self) -> usize {
        self.max_symbols
    }

    /// Number of pair-merge training rounds (default `4`).
    ///
    /// Lower values reduce dictionary training time and sample budget at a modest ratio cost;
    /// higher values train deeper phrases up to 16 bytes.
    #[must_use]
    pub const fn train_rounds(&self) -> u8 {
        self.train_rounds
    }

    /// Whether serialized wire blocks carry a trailing 4-byte CRC32C integrity checksum (default
    /// `false`).
    ///
    /// Enabled via `ext_flags` bit `1` (`HAS_CHECKSUM`), allowing zero-copy
    /// [`FrseBlockRef::from_bytes_checksummed`](crate::FrseBlockRef::from_bytes_checksummed)
    /// verification on cold/mmap storage pages.
    #[must_use]
    pub const fn checksum(&self) -> bool {
        self.checksum
    }
}

/// Caller-supplied ceilings enforced while deserializing a [`FrseBlock`](crate::FrseBlock) or
/// [`FrseBlockRef`](crate::FrseBlockRef).
///
/// Defaults to the wire-format ceilings ([`MAX_BLOCK_ROWS`] and
/// [`MAX_BLOCK_UNCOMPRESSED_BYTES`]). Supply tighter limits via
/// [`ReadOptions`](crate::ReadOptions) when reading untrusted wire buffers so high-ratio
/// decompression bombs are rejected during parsing with [`CodecError::LimitExceeded`] before any
/// large output buffer is allocated.
///
/// ```
/// use frse::{DecodeLimits, MAX_BLOCK_ROWS, MAX_BLOCK_UNCOMPRESSED_BYTES};
///
/// let limits = DecodeLimits::default()
///     .with_max_rows(1 << 20)
///     .with_max_decoded_bytes(64 << 20);
/// assert_eq!(limits.max_rows(), 1 << 20);
/// assert_eq!(limits.max_decoded_bytes(), 64 << 20);
/// assert_eq!(DecodeLimits::default().max_rows(), MAX_BLOCK_ROWS);
/// assert_eq!(
///     DecodeLimits::default().max_decoded_bytes(),
///     MAX_BLOCK_UNCOMPRESSED_BYTES
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    pub(crate) max_rows: usize,
    pub(crate) max_decoded_bytes: usize,
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeLimits {
    /// Construct default limits matching the wire-format ceilings ([`MAX_BLOCK_ROWS`] and
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`]).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_rows: MAX_BLOCK_ROWS,
            max_decoded_bytes: MAX_BLOCK_UNCOMPRESSED_BYTES,
        }
    }

    /// Set the maximum row count permitted while deserializing a block.
    #[inline]
    #[must_use]
    pub const fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = max_rows;
        self
    }

    /// Set the maximum total uncompressed byte size permitted while deserializing a block.
    #[inline]
    #[must_use]
    pub const fn with_max_decoded_bytes(mut self, max_decoded_bytes: usize) -> Self {
        self.max_decoded_bytes = max_decoded_bytes;
        self
    }

    /// Maximum permitted row count.
    #[inline]
    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Maximum permitted total uncompressed payload bytes.
    #[inline]
    #[must_use]
    pub const fn max_decoded_bytes(&self) -> usize {
        self.max_decoded_bytes
    }
}
