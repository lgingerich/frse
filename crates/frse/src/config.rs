//! Numerical and wire-feature configuration parameters for [`FrseCodec`](crate::FrseCodec).

use std::ops::RangeInclusive;

use crate::errors::CodecError;

/// Maximum number of rows permitted in a single [`FrseBlock`](crate::FrseBlock) (`u32::MAX`).
///
/// Matches the 4-byte `num_rows: u32` wire header field and keeps in-memory row offsets at
/// 4 bytes/row (`Vec<u32>`). Multi-gigabyte columns should be partitioned into standard
/// 64 KiB–16 MiB pages by the host container for multi-core decode and zone-map pruning.
pub const MAX_BLOCK_ROWS: u32 = u32::MAX;

/// Maximum total valid uncompressed byte length permitted in a single
/// [`FrseBlock`](crate::FrseBlock) (`u32::MAX`, ~4 GiB).
///
/// Keeps in-memory `row_out_offsets` and residual `offsets` at 4 bytes/row (`Vec<u32>`) instead
/// of doubling offset metadata to `Vec<u64>`, while exceeding every mainstream columnar page
/// format (Parquet/Arrow `StringArray`/ORC ≤ 2 GiB; Vortex/Lance/DuckDB/ClickHouse use `u32`
/// offsets over 64 KiB–16 MiB pages). Larger columns should be split across multiple blocks by
/// the host container.
pub const MAX_BLOCK_UNCOMPRESSED_BYTES: u32 = u32::MAX;

/// Trailing SIMD tail-padding bytes required past the exact decoded length when writing into
/// caller-owned slices via [`FrseBlock::decode_all_into`](crate::FrseBlock::decode_all_into) or
/// [`FrseBlock::decode_row_into_slice`](crate::FrseBlock::decode_row_into_slice).
///
/// Bulk decode (`decode_all_into`) zeroes these bytes after decoding. Single-row decode
/// (`decode_row_into_slice`) leaves them as undefined SIMD scratch space.
pub const DECODE_BUFFER_PADDING: u32 = 64;

/// Zero bytes appended to every in-memory residual payload (`Symbol`, `Raw`, and radix packed
/// bytes) so row decoders can take fixed-width loads past a row's last payload byte. Checked
/// against the widest such load at its use sites (`codecs/radix/decode.rs`,
/// `codecs/symbol/decode.rs`).
pub(crate) const RESIDUAL_PADDING_BYTES: usize = 32;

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

/// Maximum rows decoded per streaming scratch batch in internal scans (`hash_all_with` and
/// `compute_zone_map_framed`).
pub(crate) const STREAM_BATCH_ROWS: usize = 2048;

/// Maximum uncompressed bytes decoded per streaming scratch batch in internal scans
/// (`hash_all_with` and `compute_zone_map_framed`).
pub(crate) const STREAM_BATCH_BYTES: usize = 65_536;

/// Minimum byte slack tolerated before shrinking oversized `Vec` capacities retained inside a
/// finished [`FrseBlock`](crate::FrseBlock).
pub(crate) const VEC_SHRINK_SLACK_BYTES: usize = 256;

// The crate requires a 64-bit (or wider) `usize`; 32-bit targets such as `wasm32` are not
// supported. Row ids and byte offsets are `u32`, and wire lengths are at most `u64`-sized sums
// of `u32` values, so widening them to `usize` to index slices is always lossless, and sums
// such as `u32::MAX + DECODE_BUFFER_PADDING` cannot overflow `usize`.
const _: () = assert!(usize::BITS >= 64);
// Decode buffers are `u32` byte totals plus padding, and `u32` row counts plus one; both always
// fit in `usize`, so sizing them needs no overflow check.
const _: () = assert!(
    (u32::MAX as usize)
        .checked_add(DECODE_BUFFER_PADDING as usize)
        .is_some()
);
// `DECODE_BUFFER_PADDING` is checked where its size matters: against the widest SIMD store at
// each use site (`codecs/symbol/mod.rs`, `block/decode/framed.rs`,
// `block/decode/whole_dictionary.rs`).
const _: () = assert!(STREAM_BATCH_ROWS > 0);
const _: () = assert!(STREAM_BATCH_BYTES > 0);
const _: () = assert!(WHOLE_DICT_MAX_DISTINCT_PCT > 0);
const _: () = assert!(WHOLE_DICT_MAX_DISTINCT_PCT <= 100);
const _: () = assert!(*CodecConfig::MAX_SYMBOLS_RANGE.start() >= 256);
const _: () =
    assert!(*CodecConfig::MAX_SYMBOLS_RANGE.start() <= *CodecConfig::MAX_SYMBOLS_RANGE.end());
const _: () = assert!(*CodecConfig::TRAIN_ROUNDS_RANGE.start() >= 1);
const _: () =
    assert!(*CodecConfig::TRAIN_ROUNDS_RANGE.start() <= *CodecConfig::TRAIN_ROUNDS_RANGE.end());
// The defaults must be values the setters would accept.
const _: () = assert!(*CodecConfig::MAX_SYMBOLS_RANGE.start() <= MAX_SYMBOLS_DEFAULT);
const _: () = assert!(MAX_SYMBOLS_DEFAULT <= *CodecConfig::MAX_SYMBOLS_RANGE.end());
const _: () = assert!(*CodecConfig::TRAIN_ROUNDS_RANGE.start() <= TRAIN_ROUNDS_DEFAULT);
const _: () = assert!(TRAIN_ROUNDS_DEFAULT <= *CodecConfig::TRAIN_ROUNDS_RANGE.end());

/// Default [`CodecConfig::max_symbols`].
const MAX_SYMBOLS_DEFAULT: u16 = 4096;

/// Default [`CodecConfig::train_rounds`].
const TRAIN_ROUNDS_DEFAULT: u8 = 4;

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
    pub(crate) max_symbols: u16,
    pub(crate) train_rounds: u8,
    pub(crate) checksum: bool,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            max_symbols: MAX_SYMBOLS_DEFAULT,
            train_rounds: TRAIN_ROUNDS_DEFAULT,
            checksum: false,
        }
    }
}

impl CodecConfig {
    /// Accepted values for [`Self::max_symbols`].
    pub const MAX_SYMBOLS_RANGE: RangeInclusive<u16> = 256..=4096;

    /// Accepted values for [`Self::train_rounds`].
    pub const TRAIN_ROUNDS_RANGE: RangeInclusive<u8> = 1..=5;

    /// Set the maximum symbol dictionary capacity.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidConfig`] if `max_symbols` is outside
    /// [`Self::MAX_SYMBOLS_RANGE`].
    pub fn with_max_symbols(mut self, max_symbols: u16) -> Result<Self, CodecError> {
        if !Self::MAX_SYMBOLS_RANGE.contains(&max_symbols) {
            return Err(CodecError::InvalidConfig {
                field: "max_symbols",
                min: u32::from(*Self::MAX_SYMBOLS_RANGE.start()),
                max: u32::from(*Self::MAX_SYMBOLS_RANGE.end()),
                actual: u32::from(max_symbols),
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
                min: u32::from(*Self::TRAIN_ROUNDS_RANGE.start()),
                max: u32::from(*Self::TRAIN_ROUNDS_RANGE.end()),
                actual: u32::from(train_rounds),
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
    pub const fn max_symbols(&self) -> u16 {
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
    pub(crate) max_rows: u32,
    pub(crate) max_decoded_bytes: u32,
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
    pub const fn with_max_rows(mut self, max_rows: u32) -> Self {
        self.max_rows = max_rows;
        self
    }

    /// Set the maximum total uncompressed byte size permitted while deserializing a block.
    #[inline]
    #[must_use]
    pub const fn with_max_decoded_bytes(mut self, max_decoded_bytes: u32) -> Self {
        self.max_decoded_bytes = max_decoded_bytes;
        self
    }

    /// Maximum permitted row count.
    #[inline]
    #[must_use]
    pub const fn max_rows(&self) -> u32 {
        self.max_rows
    }

    /// Maximum permitted total uncompressed payload bytes.
    #[inline]
    #[must_use]
    pub const fn max_decoded_bytes(&self) -> u32 {
        self.max_decoded_bytes
    }
}
