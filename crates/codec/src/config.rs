//! Configuration knobs, named presets, SLA objectives, and ablation controls for `VectraCodec`.

use thiserror::Error;

/// Errors returned by wire serialization/deserialization of `VectraBlock`.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CodecError {
    /// Input buffer is truncated or shorter than required by header.
    #[error("truncated compressed block: expected at least {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },
    /// Magic bytes or format version mismatch.
    #[error("invalid block magic or unsupported version")]
    InvalidHeader,
    /// Invalid enum tag inside serialized stream.
    #[error("invalid tag {tag} in {field}")]
    InvalidTag { field: &'static str, tag: u8 },
}

/// Named presets along the Decode Speed <-> Compression Ratio <-> Encode Speed simplex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Maximum SIMD decode throughput, L1d-resident tables, fastest encoding.
    FastestDecode,
    /// Zero-config default (`CodecConfig::default()`): wins across the full 8-regime matrix.
    BalancedDefault,
    /// Deeper phrase banks + compact bit-packed symbol codes + DP parsing.
    HighRatio,
    /// Ultra-fast ingestion with minimal training overhead.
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

/// Clean 3-knob orthogonal configuration for `VectraCodec`.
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

impl CodecConfig {
    /// Construct a `CodecConfig` from a named preset.
    #[must_use]
    pub fn from_preset(preset: Preset) -> Self {
        match preset {
            Preset::FastestDecode => Self {
                decode_vs_ratio: 0.0,
                encode_effort: 0,
                max_dict_bytes: 16_384,
                ablations: AblationFlags::default(),
            },
            Preset::BalancedDefault => Self::default(),
            Preset::HighRatio => Self {
                decode_vs_ratio: 1.0,
                encode_effort: 2,
                max_dict_bytes: 131_072,
                ablations: AblationFlags::default(),
            },
            Preset::FastestIngest => Self {
                decode_vs_ratio: 0.25,
                encode_effort: 0,
                max_dict_bytes: 24_576,
                ablations: AblationFlags::default(),
            },
        }
    }

    /// Whether bit-packed symbol code compression is enabled for `Sym16Wide`.
    #[must_use]
    pub fn use_bitpacked_codes(&self) -> bool {
        self.decode_vs_ratio >= 0.78
    }

    /// Maximum phrase length in bytes (`16` at default -> 1-load/1-store `u8x16` L1d `table16`,
    /// `32` at `HighRatio`, `8` when wide phrases ablated).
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

/// High-level user SLA objective passed to `WarehouseProfiler::analyze`.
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
