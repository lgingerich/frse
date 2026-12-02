//! Errors returned while parsing or validating algebraic radix metadata and exception tables.

use thiserror::Error;

use crate::util::errors::WireError;

/// Errors returned by [`crate::codecs::radix`] wire deserialization and validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum RadixError {
    /// Underlying wire reader or compact integer decoding error.
    #[error(transparent)]
    Wire(#[from] WireError),
    /// Structural invariant violation in a radix alphabet, skeleton template, or exception table.
    #[error("corrupt radix metadata: {detail}")]
    Corrupt { detail: &'static str },
}
