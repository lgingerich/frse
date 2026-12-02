//! Configuration knobs, named presets, ablation controls, and error types for
//! [`FrseCodec`](crate::FrseCodec).

use thiserror::Error;

/// Errors returned by wire deserialization of a [`FrseBlock`](crate::FrseBlock) or
/// [`SeedDictionary`](crate::SeedDictionary).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// Input buffer is truncated or shorter than required by the wire stream.
    #[error("truncated compressed block: expected at least {expected} bytes, got {actual}")]
    Truncated {
        /// Minimum total buffer length required to read the next field.
        expected: usize,
        /// Actual length of the provided buffer.
        actual: usize,
    },
    /// Magic bytes, reserved flag bits, or format version mismatch.
    #[error("invalid block magic or unsupported header")]
    InvalidHeader,
    /// Invalid enum or width tag inside the serialized stream.
    #[error("invalid tag {tag} in {field}")]
    InvalidTag {
        /// Name of the serialized field containing the invalid tag.
        field: &'static str,
        /// Raw tag byte encountered in the stream.
        tag: u8,
    },
    /// The block requires an externally supplied [`SeedDictionary`](crate::SeedDictionary),
    /// but `None` was provided to [`FrseBlock::from_bytes`](crate::FrseBlock::from_bytes).
    #[error("block requires an external seed dictionary, but none was provided")]
    MissingExternalSeed,
    /// The supplied external [`SeedDictionary`](crate::SeedDictionary) does not match the
    /// fingerprint recorded in the block header.
    #[error(
        "external seed dictionary fingerprint mismatch: expected {expected:#018x}, got {actual:#018x}"
    )]
    SeedMismatch {
        /// 64-bit fingerprint recorded in the block header.
        expected: u64,
        /// 64-bit fingerprint of the supplied seed dictionary.
        actual: u64,
    },
    /// Structural invariant violation inside the serialized block payload or metadata.
    #[error("corrupt compressed block: {detail}")]
    CorruptBlock {
        /// Human-readable description of the violated invariant.
        detail: &'static str,
    },
    /// Unconsumed trailing bytes remained after deserializing the block.
    #[error("unexpected {remaining} trailing bytes after compressed block")]
    TrailingBytes {
        /// Number of unconsumed bytes at the end of the buffer.
        remaining: usize,
    },
}

/// Named presets along the Decode/Encode Speed <-> Compression Ratio frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// L1-resident `U8` phrase tables and 3-round training for maximum decode and ingest speed.
    Fast,
    /// Zero-config default (`CodecConfig::default()`): dual-width `U8`/`U12` + 4-round training.
    Balanced,
    /// Deeper 5-round `U8`/`U12` training and larger dictionary budget for maximum ratio.
    HighRatio,
}

/// Optional ablation toggles for isolating individual codec mechanisms (all `true` by default).
///
/// `enable_ilp4` and `enable_compressed_queries` act at decode/query time and are not
/// serialized: they apply to blocks returned by [`FrseCodec`](crate::FrseCodec) encoding,
/// while blocks from [`FrseBlock::from_bytes`](crate::FrseBlock::from_bytes) always use the
/// defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AblationFlags {
    /// Enable 1-hop Anchor Frame (`WholeDict`, `Stride8Prefix`, `PrefixDict`).
    pub enable_anchors: bool,
    /// Enable pure-SIMD Algebraic Radix (`SkeletonNibble16`, `Nibble16`, `Radix64`).
    pub enable_radix: bool,
    /// Enable 4-quarter disjoint-slice 4-way ILP vector decode (vs 1-way sequential decode).
    pub enable_ilp4: bool,
    /// Enable 16-byte SIMD phrases (vs 8-byte cap).
    pub enable_wide_phrases: bool,
    /// Enable compressed-domain filters (`CONTAINS` NFA / radix scan, anchor pre-scan).
    pub enable_compressed_queries: bool,
}

impl Default for AblationFlags {
    fn default() -> Self {
        Self {
            enable_anchors: true,
            enable_radix: true,
            enable_ilp4: true,
            enable_wide_phrases: true,
            enable_compressed_queries: true,
        }
    }
}

/// Orthogonal configuration for [`FrseCodec`](crate::FrseCodec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecConfig {
    /// Allow 12-bit (`SymWidth::U12`, up to 4096 symbols) dictionaries when they beat `U8`.
    pub allow_u12: bool,
    /// Number of pair-merge training rounds (`3` = fast, `4` = balanced, `5` = high ratio).
    pub train_rounds: u8,
    /// Maximum dictionary byte budget (controls L1d vs L2 cache footprint).
    pub max_dict_bytes: usize,
    /// Ablation controls (all enabled in normal operation).
    pub ablations: AblationFlags,
}

impl Default for CodecConfig {
    /// Fixed zero-config default ([`Preset::Balanced`]).
    fn default() -> Self {
        Preset::Balanced.into()
    }
}

impl From<Preset> for CodecConfig {
    fn from(preset: Preset) -> Self {
        let (allow_u12, train_rounds, max_dict_bytes) = match preset {
            Preset::Fast => (false, 3, 16_384),
            Preset::Balanced => (true, 4, 49_152),
            Preset::HighRatio => (true, 5, 131_072),
        };
        Self {
            allow_u12,
            train_rounds,
            max_dict_bytes,
            ablations: AblationFlags::default(),
        }
    }
}

impl CodecConfig {
    /// Maximum phrase length in bytes (`16` -> 1-load/1-store `u8x16` L1d `table16`, or `8`
    /// when wide phrases are ablated).
    #[must_use]
    pub const fn max_phrase_len(&self) -> usize {
        if self.ablations.enable_wide_phrases {
            16
        } else {
            8
        }
    }
}
