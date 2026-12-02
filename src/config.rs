//! Numerical configuration parameters and error types for [`FrseCodec`](crate::FrseCodec).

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

/// Numerical tuning parameters for [`FrseCodec`](crate::FrseCodec).
///
/// All parameters are pure numerical constants — every block uses the same codec architecture and
/// fast paths regardless of configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecConfig {
    /// Maximum symbol dictionary capacity (`256..=4096`, default `4096`).
    ///
    /// Values `<= 256` naturally stay in 8-bit (`SymWidth::U8`, `<= 4 KB` L1d-resident) and skip
    /// 12-bit candidate evaluation; larger values allow `SymWidth::U12` up to this cap when it
    /// beats `U8` on total wire bytes.
    pub max_symbols: usize,
    /// Number of pair-merge training rounds (`1..=5`, default `4`).
    ///
    /// Lower values reduce dictionary training time and sample budget at a modest ratio cost;
    /// higher values train deeper phrases up to 16 bytes.
    pub train_rounds: u8,
}

impl Default for CodecConfig {
    fn default() -> Self {
        Self {
            max_symbols: 4096,
            train_rounds: 4,
        }
    }
}
