//! Errors returned while deserializing or validating `SymDict` / `SeedDictionary` wire streams.

use thiserror::Error;

use crate::util::errors::WireError;

/// Errors returned by [`crate::codecs::sym`] wire parsing and payload validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum SymError {
    /// Underlying wire reader or compact integer decoding error.
    #[error(transparent)]
    Wire(#[from] WireError),
    /// Invalid seed dictionary magic bytes or header.
    #[error("invalid seed dictionary magic or header")]
    InvalidHeader,
    /// Structural invariant violation inside a symbol dictionary or token stream.
    #[error("corrupt symbol dictionary or stream: {detail}")]
    Corrupt { detail: &'static str },
}
