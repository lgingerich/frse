//! Numerical and wire-feature configuration parameters for [`FrseCodec`](crate::FrseCodec).

use std::ops::RangeInclusive;

#[cfg(feature = "ablation")]
use crate::errors::FrseError;

/// Maximum number of rows permitted in a single [`FrsePage`](crate::FrsePage) (`u32::MAX`).
///
/// Matches the 4-byte `num_rows: u32` wire header field and keeps in-memory row offsets at
/// 4 bytes/row (`Vec<u32>`). Multi-gigabyte columns should be partitioned into standard
/// 64 KiB–16 MiB pages by the host container for multi-core decode and zone-map pruning.
pub const BLOCK_ROWS_MAX: u32 = u32::MAX;

/// Maximum total valid uncompressed byte length permitted in a single
/// [`FrsePage`](crate::FrsePage) (`u32::MAX`, ~4 GiB).
///
/// Keeps in-memory `row_out_offsets` and residual `offsets` at 4 bytes/row (`Vec<u32>`) instead
/// of doubling offset metadata to `Vec<u64>`, while exceeding every mainstream columnar page
/// format (Parquet/Arrow `StringArray`/ORC ≤ 2 GiB; Vortex/Lance/DuckDB/ClickHouse use `u32`
/// offsets over 64 KiB–16 MiB pages). Larger columns should be split across multiple blocks by
/// the host container.
pub const BLOCK_UNCOMPRESSED_BYTES_MAX: u32 = u32::MAX;

/// Internal trailing SIMD tail-padding bytes kept past the exact decoded length on internal
/// scratch and `Vec<u8>` decode buffers so fixed-width 16..64-byte SIMD stores never bounds-check.
pub(crate) const DECODE_BUFFER_PADDING: u32 = 64;

/// Compression-speed vs. ratio preset for [`CodecConfig`].
///
/// Centralizes symbol dictionary capacity, BPE training depth, dictionary compaction, and
/// decode-speed Pareto margins:
/// - [`Self::Fast`]: U8-only (`256` symbols), 5 BPE rounds, 5% indirection margin.
/// - [`Self::Balanced`] *(default)*: U8+U12 (`4096` symbols), 10 BPE rounds, 3% indirection/U12
///   margin.
/// - [`Self::Best`]: U8+U12 (`4096` symbols), 12 BPE rounds, 0% Pareto margins (minimum wire
///   bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressionLevel {
    /// Fastest encode/decode preset: U8-only (`256` symbols), 5 BPE rounds, 5% indirection margin.
    Fast,
    /// Default balanced preset: U8+U12 (`4096` symbols), 10 BPE rounds, 3% indirection/U12
    /// margin.
    #[default]
    Balanced,
    /// Maximum compression preset: U8+U12 (`4096` symbols), 12 BPE rounds, 0% Pareto margins.
    Best,
}

impl CompressionLevel {
    const fn default_symbols_max(self) -> u16 {
        match self {
            Self::Fast => 256,
            Self::Balanced | Self::Best => SYMBOLS_MAX_DEFAULT,
        }
    }

    const fn default_train_rounds(self) -> u8 {
        match self {
            Self::Fast => 2,
            Self::Balanced => TRAIN_ROUNDS_DEFAULT,
            Self::Best => 5,
        }
    }
}

/// Configuration parameters for [`FrseCodec`](crate::FrseCodec).
///
/// Every value is validated when it is set, so a `CodecConfig` that exists is always in range and
/// the codec uses it exactly as written (nothing is clamped). Every block uses the same codec
/// architecture and fast paths regardless of configuration.
///
/// ```
/// use frse::{CodecConfig, CompressionLevel};
///
/// let config = CodecConfig::default()
///     .with_compression_level(CompressionLevel::Fast)
///     .with_checksum(true);
/// assert_eq!(config.compression_level(), CompressionLevel::Fast);
/// assert_eq!(config.symbols_max(), 256);
/// assert_eq!(config.train_rounds(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecConfig {
    compression_level: CompressionLevel,
    symbols_max: u16,
    train_rounds: u8,
    checksum: bool,
    whole_dictionary: bool,
    store_validity: bool,
    #[cfg(feature = "ablation")]
    ablation_disable: u16,
}

#[cfg(feature = "ablation")]
const ABLATION_NO_PREFIX: u16 = 1 << 1;
#[cfg(feature = "ablation")]
const ABLATION_NO_RADIX: u16 = 1 << 2;
#[cfg(feature = "ablation")]
const ABLATION_NO_CONST_PREFIX: u16 = 1 << 3;
#[cfg(feature = "ablation")]
const ABLATION_NO_DELTA16: u16 = 1 << 4;
#[cfg(feature = "ablation")]
const ABLATION_NO_LONG_PREFIX: u16 = 1 << 5;
#[cfg(feature = "ablation")]
const ABLATION_NO_RMP: u16 = 1 << 6;
#[cfg(feature = "ablation")]
const ABLATION_FORCE_DELTA16: u16 = 1 << 7;
#[cfg(feature = "ablation")]
const ABLATION_FORCE_WHOLE_DICT: u16 = 1 << 8;
#[cfg(feature = "ablation")]
const ABLATION_NO_ROW_LZ: u16 = 1 << 9;

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            compression_level: CompressionLevel::Balanced,
            symbols_max: SYMBOLS_MAX_DEFAULT,
            train_rounds: TRAIN_ROUNDS_DEFAULT,
            checksum: false,
            whole_dictionary: true,
            store_validity: true,
            #[cfg(feature = "ablation")]
            ablation_disable: 0,
        }
    }
}

impl CodecConfig {
    /// Accepted values for [`Self::symbols_max`].
    pub const SYMBOLS_MAX_RANGE: RangeInclusive<u16> = 256..=4096;

    /// Accepted values for [`Self::train_rounds`].
    pub const TRAIN_ROUNDS_RANGE: RangeInclusive<u8> = 1..=5;

    /// Select a [`CompressionLevel`] preset, updating [`Self::symbols_max`],
    /// [`Self::train_rounds`], and decode-speed vs. ratio Pareto margins together.
    #[inline]
    #[must_use]
    pub const fn with_compression_level(mut self, level: CompressionLevel) -> Self {
        self.compression_level = level;
        self.symbols_max = level.default_symbols_max();
        self.train_rounds = level.default_train_rounds();
        self
    }

    /// Set the maximum symbol dictionary capacity (benchmark/ablation override).
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidConfig`] if `symbols_max` is outside
    /// [`Self::SYMBOLS_MAX_RANGE`].
    #[cfg(feature = "ablation")]
    pub fn with_symbols_max(mut self, symbols_max: u16) -> Result<Self, FrseError> {
        if !Self::SYMBOLS_MAX_RANGE.contains(&symbols_max) {
            return Err(FrseError::InvalidConfig {
                field: "symbols_max",
                min: u32::from(*Self::SYMBOLS_MAX_RANGE.start()),
                max: u32::from(*Self::SYMBOLS_MAX_RANGE.end()),
                actual: u32::from(symbols_max),
            });
        }
        self.symbols_max = symbols_max;
        Ok(self)
    }

    /// Set the number of pair-merge training rounds (benchmark/ablation override).
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidConfig`] if `train_rounds` is outside
    /// [`Self::TRAIN_ROUNDS_RANGE`].
    #[cfg(feature = "ablation")]
    pub fn with_train_rounds(mut self, train_rounds: u8) -> Result<Self, FrseError> {
        if !Self::TRAIN_ROUNDS_RANGE.contains(&train_rounds) {
            return Err(FrseError::InvalidConfig {
                field: "train_rounds",
                min: u32::from(*Self::TRAIN_ROUNDS_RANGE.start()),
                max: u32::from(*Self::TRAIN_ROUNDS_RANGE.end()),
                actual: u32::from(train_rounds),
            });
        }
        self.train_rounds = train_rounds;
        Ok(self)
    }

    /// Internal helper lowering `symbols_max` / `train_rounds` for MDL probe/small-block tiers
    /// without mutating public invariants.
    #[inline]
    #[must_use]
    pub(crate) const fn with_probe_limits(mut self, max_symbols: u16, max_rounds: u8) -> Self {
        if self.symbols_max > max_symbols {
            self.symbols_max = max_symbols;
        }
        if self.train_rounds > max_rounds {
            self.train_rounds = max_rounds;
        }
        self
    }

    /// Enable or disable trailing CRC32C block integrity checksums.
    #[inline]
    #[must_use]
    pub const fn with_checksum(mut self, checksum: bool) -> Self {
        self.checksum = checksum;
        self
    }

    /// Enable or disable Stage 1 `WholeDictionary` anchor framing (default `true`).
    ///
    /// When disabled, blocks are encoded using framed modes (`Direct` or `Delta16`) only.
    #[inline]
    #[must_use]
    pub const fn with_whole_dictionary(mut self, whole_dictionary: bool) -> Self {
        self.whole_dictionary = whole_dictionary;
        self
    }

    /// Control whether `NULL` validity bitmaps are persisted inside the FRSE wire block
    /// (default `true`).
    ///
    /// When `false`, `NULL` rows in [`EncodeInput`](crate::EncodeInput) are still excluded from
    /// input decoding (avoiding reads of uninitialized null views/slices) and encoded as empty
    /// strings without writing the `[0] VALIDITY` wire section. Container formats that already
    /// persist their own validity bitmap or definition levels (such as Vortex and Parquet) can set
    /// this to `false` to avoid duplicating null bitmaps on disk.
    #[inline]
    #[must_use]
    pub const fn with_store_validity(mut self, store_validity: bool) -> Self {
        self.store_validity = store_validity;
        self
    }

    /// Configured [`CompressionLevel`] preset (default [`CompressionLevel::Balanced`]).
    #[inline]
    #[must_use]
    pub const fn compression_level(&self) -> CompressionLevel {
        self.compression_level
    }

    /// Maximum symbol dictionary capacity (default `4096`).
    ///
    /// Values `<= 256` naturally stay in 8-bit (`SymbolWidth::U8`, `<= 4 KB` L1d-resident) and skip
    /// 12-bit candidate evaluation; larger values allow `SymbolWidth::U12` up to this cap when it
    /// beats `U8` on total wire bytes.
    #[must_use]
    pub const fn symbols_max(&self) -> u16 {
        self.symbols_max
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
    /// Verified automatically by [`FrsePage::open`](crate::FrsePage::open) or explicitly via
    /// [`FrsePage::verify_checksum`](crate::FrsePage::verify_checksum).
    #[must_use]
    pub const fn checksum(&self) -> bool {
        self.checksum
    }

    /// Whether Stage 1 `WholeDictionary` anchor framing is enabled (default `true`).
    #[must_use]
    pub const fn whole_dictionary(&self) -> bool {
        self.whole_dictionary
    }

    /// Whether `NULL` validity bitmaps are stored inside the FRSE wire block (default `true`).
    #[must_use]
    pub const fn store_validity(&self) -> bool {
        self.store_validity
    }

    /// Required wire-byte savings percentage for prefixed/indirect modes over `Direct`.
    #[inline]
    pub(crate) const fn indirection_margin_percent(&self) -> usize {
        match self.compression_level {
            CompressionLevel::Fast => 5,
            CompressionLevel::Balanced => 3,
            CompressionLevel::Best => 0,
        }
    }

    /// Required wire-byte savings percentage for `U12` over `U8`.
    #[inline]
    pub(crate) const fn u12_margin_percent(&self) -> usize {
        match self.compression_level {
            CompressionLevel::Fast => 5,
            CompressionLevel::Balanced => 3,
            CompressionLevel::Best => 0,
        }
    }

    /// Required wire-byte savings percentage for compressing a `WholeDictionary`'s embedded
    /// dictionary page over zero-copy `Direct + Raw` to justify dictionary decode indirection.
    #[inline]
    pub(crate) const fn anchor_compact_margin_percent(&self) -> usize {
        match self.compression_level {
            CompressionLevel::Fast | CompressionLevel::Balanced => 12,
            CompressionLevel::Best => 0,
        }
    }

    /// Enable or disable Stage 1 `WholeDictionary` selection (benchmark ablation alias for
    /// [`Self::with_whole_dictionary`]).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_whole_dictionary_enabled(self, enabled: bool) -> Self {
        self.with_whole_dictionary(enabled)
    }

    /// Enable or disable Stage 1 prefix framing (`Delta16`, benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_prefix_framing_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_PREFIX;
        } else {
            self.ablation_disable |= ABLATION_NO_PREFIX;
        }
        self
    }

    /// Enable or disable Stage 2 `Radix` residuals (`SkeletonNibble16`, `Nibble16`, `Radix64`,
    /// benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_radix_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_RADIX;
        } else {
            self.ablation_disable |= ABLATION_NO_RADIX;
        }
        self
    }

    /// Enable or disable Stage 1 `const_prefix` stripping (benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_const_prefix_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_CONST_PREFIX;
        } else {
            self.ablation_disable |= ABLATION_NO_CONST_PREFIX;
        }
        self
    }

    /// Enable or disable Stage 1 `Delta16` prefix coding (benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_delta16_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_DELTA16;
        } else {
            self.ablation_disable |= ABLATION_NO_DELTA16;
        }
        self
    }

    /// Enable or disable Stage 2 Token-0 `LongPrefix` mining (benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_long_prefix_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_LONG_PREFIX;
        } else {
            self.ablation_disable |= ABLATION_NO_LONG_PREFIX;
        }
        self
    }

    /// Enable or disable Stage 1 `RadixMultiPrefix` framing (benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_radix_multi_prefix_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_RMP;
        } else {
            self.ablation_disable |= ABLATION_NO_RMP;
        }
        self
    }

    /// Force top-level framed pages onto `Delta16` (benchmark Oracle evaluation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_force_delta16(mut self, force: bool) -> Self {
        if force {
            self.ablation_disable |= ABLATION_FORCE_DELTA16;
        } else {
            self.ablation_disable &= !ABLATION_FORCE_DELTA16;
        }
        self
    }

    /// Force top-level pages to try `WholeDictionary` regardless of the Tier-0 wire gate
    /// (still subject to hard cardinality/byte caps; benchmark Oracle evaluation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_force_whole_dictionary(mut self, force: bool) -> Self {
        if force {
            self.ablation_disable |= ABLATION_FORCE_WHOLE_DICT;
        } else {
            self.ablation_disable &= !ABLATION_FORCE_WHOLE_DICT;
        }
        self
    }

    /// Enable or disable Stage 2 `RowLz` residuals (benchmark ablation only).
    #[cfg(feature = "ablation")]
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub const fn with_row_lz_enabled(mut self, enabled: bool) -> Self {
        if enabled {
            self.ablation_disable &= !ABLATION_NO_ROW_LZ;
        } else {
            self.ablation_disable |= ABLATION_NO_ROW_LZ;
        }
        self
    }

    #[inline]
    pub(crate) const fn allow_whole_dictionary(&self) -> bool {
        self.whole_dictionary
    }

    #[inline]
    pub(crate) const fn force_whole_dictionary(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & ABLATION_FORCE_WHOLE_DICT) != 0 && self.whole_dictionary
        }
        #[cfg(not(feature = "ablation"))]
        {
            false
        }
    }

    #[inline]
    pub(crate) const fn allow_const_prefix(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & (ABLATION_NO_PREFIX | ABLATION_NO_CONST_PREFIX)) == 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }

    #[inline]
    pub(crate) const fn allow_delta16(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & (ABLATION_NO_PREFIX | ABLATION_NO_DELTA16)) == 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }

    #[inline]
    pub(crate) const fn allow_long_prefix(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & (ABLATION_NO_PREFIX | ABLATION_NO_LONG_PREFIX)) == 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }

    #[inline]
    pub(crate) const fn allow_radix_multi_prefix(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & (ABLATION_NO_PREFIX | ABLATION_NO_RMP)) == 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }

    #[inline]
    pub(crate) const fn force_delta16(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & ABLATION_FORCE_DELTA16) != 0 && self.allow_delta16()
        }
        #[cfg(not(feature = "ablation"))]
        {
            false
        }
    }

    #[inline]
    pub(crate) const fn allow_radix(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & ABLATION_NO_RADIX) == 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }

    #[inline]
    pub(crate) const fn allow_row_lz(&self) -> bool {
        #[cfg(feature = "ablation")]
        {
            (self.ablation_disable & ABLATION_NO_ROW_LZ) == 0
        }
        #[cfg(not(feature = "ablation"))]
        {
            true
        }
    }
}

/// Default [`CodecConfig::symbols_max`].
const SYMBOLS_MAX_DEFAULT: u16 = 4096;

/// Default [`CodecConfig::train_rounds`].
const TRAIN_ROUNDS_DEFAULT: u8 = 4;

/// Zero bytes appended to every in-memory residual payload (`Symbol`, `Raw`, and radix packed
/// bytes) so row decoders can take fixed-width loads past a row's last payload byte. Checked
/// against the widest such load at its use sites (`codecs/radix/decode.rs`,
/// `codecs/symbol/decode.rs`).
pub(crate) const RESIDUAL_PADDING_BYTES: usize = 32;

/// Maximum byte length of any single slice fed into the `SymbolTable` pair-merge trainer.
///
/// Long rows are chunked into `<= TRAINING_SAMPLE_CHUNK_BYTES_MAX` pieces (analogous to FSST's
/// 512-byte sample chunking) so caller-owned [`EncodeScratch`](crate::codecs::symbol::EncodeScratch)
/// training buffers stay strictly bounded (zero hidden thread-local storage) even when a column
/// contains multi-megabyte blobs.
pub(crate) const TRAINING_SAMPLE_CHUNK_BYTES_MAX: usize = 512;

/// Minimum valid rows seen before mid-encode `WholeDictionary` wire-divergence fallback activates.
pub(crate) const WHOLE_DICTIONARY_FALLBACK_ROWS_MIN: usize = 512;

/// Parquet-style dictionary byte ceiling (`16 MiB`) enforced during `WholeDictionary` encoding.
pub(crate) const WHOLE_DICTIONARY_ANCHOR_BYTES_MAX: usize = 16 * 1024 * 1024;

/// Maximum estimated distinct entries admitted by Stage-1 `WholeDictionary` planning (`1 << 20`,
/// derived as `WHOLE_DICTIONARY_ANCHOR_BYTES_MAX / 16` = 1M 16-byte strings / 20-bit IDs).
pub(crate) const WHOLE_DICTIONARY_MAX_DISTINCT: usize = WHOLE_DICTIONARY_ANCHOR_BYTES_MAX / 16;

const _: () = assert!(WHOLE_DICTIONARY_MAX_DISTINCT == (1usize << 20));

/// Minimum byte slack tolerated before shrinking oversized `Vec` capacities retained in
/// finished [`FrseBuf`](crate::FrseBuf) / encoder buffers.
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
// each use site (`codecs/symbol/mod.rs`, `block/page/decode.rs`).
const _: () = assert!(*CodecConfig::SYMBOLS_MAX_RANGE.start() >= 256);
const _: () =
    assert!(*CodecConfig::SYMBOLS_MAX_RANGE.start() <= *CodecConfig::SYMBOLS_MAX_RANGE.end());
const _: () = assert!(*CodecConfig::TRAIN_ROUNDS_RANGE.start() >= 1);
const _: () =
    assert!(*CodecConfig::TRAIN_ROUNDS_RANGE.start() <= *CodecConfig::TRAIN_ROUNDS_RANGE.end());
// The defaults must be values the setters would accept.
const _: () = assert!(*CodecConfig::SYMBOLS_MAX_RANGE.start() <= SYMBOLS_MAX_DEFAULT);
const _: () = assert!(SYMBOLS_MAX_DEFAULT <= *CodecConfig::SYMBOLS_MAX_RANGE.end());
const _: () = assert!(*CodecConfig::TRAIN_ROUNDS_RANGE.start() <= TRAIN_ROUNDS_DEFAULT);
const _: () = assert!(TRAIN_ROUNDS_DEFAULT <= *CodecConfig::TRAIN_ROUNDS_RANGE.end());

#[cfg(test)]
mod tests {
    use crate::{AnchorMode, CodecConfig, CompressionLevel, DecodeOptions, EncodeInput, FrseCodec};

    #[test]
    fn with_whole_dictionary_false_never_emits_whole_dictionary() {
        let config = CodecConfig::default().with_whole_dictionary(false);
        assert!(!config.whole_dictionary());
        assert!(CodecConfig::default().whole_dictionary());

        let codec = FrseCodec::with_config(config);

        let constant: Vec<&[u8]> = vec![b"CONSTANT_VALUE_0001"; 256];
        let enums: Vec<&[u8]> = (0..512)
            .map(|i| match i % 4 {
                0 => b"us-east-1".as_slice(),
                1 => b"eu-west-1".as_slice(),
                2 => b"ap-south-1".as_slice(),
                _ => b"sa-east-1".as_slice(),
            })
            .collect();

        for rows in [&constant, &enums] {
            let buf = codec.encode(rows).expect("stateless encode");
            assert_ne!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
            let decoded = crate::FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).unwrap();
            let (mut data, mut offsets) = (Vec::new(), Vec::new());
            decoded.decode().all(&mut data, &mut offsets);
            for (i, &expected) in rows.iter().enumerate() {
                assert_eq!(
                    &data[offsets[i] as usize..offsets[i + 1] as usize],
                    expected
                );
            }
        }

        // All-NULL blocks (>= 16 rows) must also respect `with_whole_dictionary(false)`.
        let empty_rows: Vec<&[u8]> = vec![b""; 64];
        let all_null_validity = [0u8; 8];
        let null_buf = codec
            .encode_with(EncodeInput::slices(&empty_rows).with_validity(&all_null_validity))
            .expect("all-null encode");
        assert_ne!(
            null_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        assert!(null_buf.as_page().all_null());
    }

    #[test]
    fn compression_level_presets_match_spec() {
        let cases = [
            (CompressionLevel::Fast, 256u16, 2u8, 5, 5, 12),
            (CompressionLevel::Balanced, 4096, 4, 3, 3, 12),
            (CompressionLevel::Best, 4096, 5, 0, 0, 0),
        ];
        assert_eq!(
            CodecConfig::default().compression_level(),
            CompressionLevel::Balanced
        );
        for (level, syms, rounds, ind, u12, anc_cmp) in cases {
            let cfg = CodecConfig::default().with_compression_level(level);
            assert_eq!(
                (
                    cfg.compression_level(),
                    cfg.symbols_max(),
                    cfg.train_rounds(),
                    cfg.indirection_margin_percent(),
                    cfg.u12_margin_percent(),
                    cfg.anchor_compact_margin_percent(),
                ),
                (level, syms, rounds, ind, u12, anc_cmp)
            );
        }
    }

    #[test]
    fn compression_level_presets_roundtrip() {
        let rows: Vec<Vec<u8>> = (0..512usize)
            .map(|i| {
                format!(
                    "https://cdn-{:02}.example.org/assets/v2/region-{}/item-{i:04}.json",
                    i % 13,
                    i % 7
                )
                .into_bytes()
            })
            .collect();
        let slices: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        for level in [
            CompressionLevel::Fast,
            CompressionLevel::Balanced,
            CompressionLevel::Best,
        ] {
            let buf = FrseCodec::with_config(CodecConfig::default().with_compression_level(level))
                .encode(&slices)
                .expect("encode");
            let opened =
                crate::FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("open");
            let (mut data, mut offsets) = (Vec::new(), Vec::new());
            opened.decode().all(&mut data, &mut offsets);
            for (i, &expected) in slices.iter().enumerate() {
                assert_eq!(
                    &data[offsets[i] as usize..offsets[i + 1] as usize],
                    expected
                );
            }
        }
    }
}

#[cfg(all(test, feature = "ablation"))]
mod ablation_tests {
    use crate::{AnchorMode, CodecConfig, FrseCodec, ResidualMode};

    #[test]
    fn ablation_toggles_disable_targeted_stages() {
        // Low-cardinality enums normally choose WholeDictionary.
        let enums: Vec<&[u8]> = (0..128)
            .map(|i| match i % 3 {
                0 => b"us-east-1".as_slice(),
                1 => b"eu-west-1".as_slice(),
                _ => b"ap-south-1".as_slice(),
            })
            .collect();
        let no_wd = CodecConfig::default().with_whole_dictionary_enabled(false);
        let enum_block = FrseCodec::with_config(no_wd)
            .encode(&enums)
            .expect("encode");
        assert_ne!(
            enum_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

        // Shared-prefix URLs normally choose Delta16.
        let urls: Vec<Vec<u8>> = (0..128)
            .map(|i| {
                format!("https://shop.example.com/api/v2/orders/item-{i:04}-payload").into_bytes()
            })
            .collect();
        let url_slices: Vec<&[u8]> = urls.iter().map(Vec::as_slice).collect();
        let no_prefix = CodecConfig::default().with_prefix_framing_enabled(false);
        let url_block = FrseCodec::with_config(no_prefix)
            .encode(&url_slices)
            .expect("encode");
        assert_eq!(url_block.as_page().anchor_mode(), AnchorMode::Direct);

        // Fixed-shape hex strings normally choose SkeletonNibble16 or Nibble16.
        let hexes: Vec<Vec<u8>> = (0..128)
            .map(|i| format!("{i:08x}-1234-4abc-8def-{:012x}", i * 2654435761u64).into_bytes())
            .collect();
        let hex_slices: Vec<&[u8]> = hexes.iter().map(Vec::as_slice).collect();
        let no_radix = CodecConfig::default().with_radix_enabled(false);
        let hex_block = FrseCodec::with_config(no_radix)
            .encode(&hex_slices)
            .expect("encode");
        assert!(!matches!(
            hex_block.as_page().residual_mode(),
            ResidualMode::SkeletonNibble16 | ResidualMode::Nibble16 | ResidualMode::Radix64
        ));
    }
}
