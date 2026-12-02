//! Configuration knobs, named presets, SLA objectives, ablation controls, and errors for
//! [`VectraCodec`](crate::VectraCodec).

use thiserror::Error;

/// Errors returned by wire deserialization of a [`VectraBlock`](crate::VectraBlock).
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
    /// but `None` was provided to [`VectraBlock::from_bytes`](crate::VectraBlock::from_bytes).
    #[error("block requires an external seed dictionary, but none was provided")]
    MissingExternalSeed,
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

/// Named presets along the Decode Speed <-> Compression Ratio <-> Encode Speed simplex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Maximum SIMD decode throughput, L1d-resident tables, fastest encoding.
    FastestDecode,
    /// Zero-config default (`CodecConfig::default()`): balanced across all string regimes.
    BalancedDefault,
    /// Deeper phrase banks, compact bit-packed symbol codes, and DP/Viterbi parsing.
    HighRatio,
    /// Ultra-fast ingestion with minimal dictionary training overhead.
    FastestIngest,
}

/// Optional ablation toggles for isolating individual codec mechanisms (all `true` by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AblationFlags {
    /// Enable 1-hop Anchor Frame (`WholeDict`, `Stride8Prefix`, `MinedPrefix`).
    pub enable_anchors: bool,
    /// Enable pure-SIMD Algebraic Radix (`Nibble16`, `SkeletonNibble16`, `Radix64`).
    pub enable_radix: bool,
    /// Enable 4-quarter disjoint-slice 4-way ILP vector decode (vs 1-way scalar-row decode).
    pub enable_ilp4: bool,
    /// Enable 16B/32B wide phrases (`Sym16Wide` vs 8B cap).
    pub enable_wide_phrases: bool,
    /// Enable compressed-domain SIMD filters (`CONTAINS` NFA / nibble scan, anchor pre-scan).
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

/// Orthogonal configuration for [`VectraCodec`](crate::VectraCodec).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CodecConfig {
    /// Continuous speed-vs-ratio knob in `0.0..=1.0`:
    /// - `0.0`: pure fast L1 tables, zero bit-packing overhead, max decode GB/s.
    /// - `0.5`: balanced default.
    /// - `1.0`: deeper phrase dictionary + 32B phrases + exact bit-packed symbol codes.
    pub decode_vs_ratio: f32,
    /// Encoding effort level:
    /// - `0`: fast sub-sampled greedy encoding.
    /// - `1`: default multi-round OptFSST training + O(1) lossless Hash3 greedy parse.
    /// - `2`: deep OptFSST training + optimal DP/Viterbi segmentation.
    pub encode_effort: u8,
    /// Maximum dictionary byte budget (controls L1d vs L2 cache footprint).
    pub max_dict_bytes: usize,
    /// Ablation controls (all enabled in normal operation).
    pub ablations: AblationFlags,
}

impl Default for CodecConfig {
    /// Fixed zero-config default — evaluated head-to-head against all baselines without tuning.
    fn default() -> Self {
        Self {
            decode_vs_ratio: 0.50,
            encode_effort: 1,
            max_dict_bytes: 49_152,
            ablations: AblationFlags::default(),
        }
    }
}

impl From<Preset> for CodecConfig {
    fn from(preset: Preset) -> Self {
        Self::from_preset(preset)
    }
}

impl CodecConfig {
    /// Construct a `CodecConfig` from a named [`Preset`].
    #[must_use]
    pub const fn from_preset(preset: Preset) -> Self {
        let ablations = AblationFlags {
            enable_anchors: true,
            enable_radix: true,
            enable_ilp4: true,
            enable_wide_phrases: true,
            enable_compressed_queries: true,
        };
        match preset {
            Preset::FastestDecode => Self {
                decode_vs_ratio: 0.0,
                encode_effort: 0,
                max_dict_bytes: 16_384,
                ablations,
            },
            Preset::BalancedDefault => Self {
                decode_vs_ratio: 0.50,
                encode_effort: 1,
                max_dict_bytes: 49_152,
                ablations,
            },
            Preset::HighRatio => Self {
                decode_vs_ratio: 1.0,
                encode_effort: 2,
                max_dict_bytes: 131_072,
                ablations,
            },
            Preset::FastestIngest => Self {
                decode_vs_ratio: 0.25,
                encode_effort: 0,
                max_dict_bytes: 24_576,
                ablations,
            },
        }
    }

    /// Whether general bit-packed symbol code compression is enabled for `Sym16Wide`.
    #[must_use]
    pub fn use_bitpacked_codes(&self) -> bool {
        self.decode_vs_ratio >= 0.78
    }

    /// Maximum phrase length in bytes (`16` at default -> 1-load/1-store `u8x16` L1d `table16`,
    /// `32` at `HighRatio`, `8` when wide phrases are ablated).
    #[must_use]
    pub fn max_phrase_len(&self) -> usize {
        if !self.ablations.enable_wide_phrases {
            8
        } else if self.decode_vs_ratio >= 0.78 {
            32
        } else {
            16
        }
    }
}

/// High-level user SLA objective passed to [`WarehouseProfiler::analyze`](crate::WarehouseProfiler::analyze).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlaObjective {
    /// Maximize sequential decode & compressed-domain query speed.
    MaxDecodeSpeed,
    /// Balanced decode speed, compression ratio, and encode speed.
    Balanced,
    /// Minimize storage footprint while preserving O(1) random access.
    MaxCompressionRatio,
    /// Maximize ingestion / encoding throughput.
    MaxEncodeSpeed,
}
