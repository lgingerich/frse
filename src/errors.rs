//! Top-level boundary error type composed from the lower-layer `errors.rs` modules.

use thiserror::Error;

use crate::block::errors::BlockError;
use crate::codecs::errors::{MiniBlockError, RadixError, SymError};
use crate::util::errors::WireError;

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

impl From<WireError> for CodecError {
    #[inline]
    fn from(err: WireError) -> Self {
        match err {
            WireError::Truncated { expected, actual } => Self::Truncated { expected, actual },
            WireError::InvalidTag { field, tag } => Self::InvalidTag { field, tag },
            WireError::Corrupt { detail } => Self::CorruptBlock { detail },
            WireError::TrailingBytes { remaining } => Self::TrailingBytes { remaining },
        }
    }
}

impl From<MiniBlockError> for CodecError {
    #[inline]
    fn from(err: MiniBlockError) -> Self {
        match err {
            MiniBlockError::Wire(e) => e.into(),
            MiniBlockError::Corrupt { detail } => Self::CorruptBlock { detail },
        }
    }
}

impl From<RadixError> for CodecError {
    #[inline]
    fn from(err: RadixError) -> Self {
        match err {
            RadixError::Wire(e) => e.into(),
            RadixError::Corrupt { detail } => Self::CorruptBlock { detail },
        }
    }
}

impl From<SymError> for CodecError {
    #[inline]
    fn from(err: SymError) -> Self {
        match err {
            SymError::Wire(e) => e.into(),
            SymError::InvalidHeader => Self::InvalidHeader,
            SymError::Corrupt { detail } => Self::CorruptBlock { detail },
        }
    }
}

impl From<BlockError> for CodecError {
    #[inline]
    fn from(err: BlockError) -> Self {
        match err {
            BlockError::Wire(e) => e.into(),
            BlockError::Sym(e) => e.into(),
            BlockError::Radix(e) => e.into(),
            BlockError::MiniBlock(e) => e.into(),
            BlockError::InvalidHeader => Self::InvalidHeader,
            BlockError::MissingExternalSeed => Self::MissingExternalSeed,
            BlockError::SeedMismatch { expected, actual } => {
                Self::SeedMismatch { expected, actual }
            }
            BlockError::Corrupt { detail } => Self::CorruptBlock { detail },
        }
    }
}
