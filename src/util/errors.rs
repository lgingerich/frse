//! Low-level wire reading and compact integer decoding errors.

use thiserror::Error;

/// Errors returned by [`WireReader`](super::wire::WireReader) and compact-integer readers.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum WireError {
    /// Input buffer is truncated or shorter than required by the wire stream.
    #[error("truncated compressed block: expected at least {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },
    /// Invalid width or enum tag byte in the serialized stream.
    #[error("invalid tag {tag} in {field}")]
    InvalidTag { field: &'static str, tag: u8 },
    /// Arithmetic overflow or structural invariant violation while reading wire fields.
    #[error("corrupt compressed block: {detail}")]
    Corrupt { detail: &'static str },
    /// Unconsumed trailing bytes remained after finishing a wire stream.
    #[error("unexpected {remaining} trailing bytes after compressed block")]
    TrailingBytes { remaining: usize },
}
