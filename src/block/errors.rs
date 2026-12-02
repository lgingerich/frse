//! Block-level wire parsing, header validation, and structural integrity errors.

use thiserror::Error;

use crate::codecs::errors::{MiniBlockError, RadixError, SymError};
use crate::util::errors::WireError;

/// Errors returned while deserializing or validating a [`FrseBlock`](super::FrseBlock).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum BlockError {
    /// Underlying wire reader or compact integer decoding error.
    #[error(transparent)]
    Wire(#[from] WireError),
    /// Symbol dictionary or token stream error.
    #[error(transparent)]
    Sym(#[from] SymError),
    /// Algebraic radix metadata or exception table error.
    #[error(transparent)]
    Radix(#[from] RadixError),
    /// Mini-block dictionary ID array error.
    #[error(transparent)]
    MiniBlock(#[from] MiniBlockError),
    /// Magic bytes, reserved flag bits, or format version mismatch.
    #[error("invalid block magic or unsupported header")]
    InvalidHeader,
    /// Block requires an external `SeedDictionary`, but `None` was provided.
    #[error("block requires an external seed dictionary, but none was provided")]
    MissingExternalSeed,
    /// Supplied external `SeedDictionary` fingerprint does not match the block header.
    #[error(
        "external seed dictionary fingerprint mismatch: expected {expected:#018x}, got {actual:#018x}"
    )]
    SeedMismatch { expected: u64, actual: u64 },
    /// Structural invariant violation inside the serialized block payload or metadata.
    #[error("corrupt compressed block: {detail}")]
    Corrupt { detail: &'static str },
}
