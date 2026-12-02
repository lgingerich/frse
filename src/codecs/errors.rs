//! Codec-layer error definitions and re-exports from child codec modules.

use thiserror::Error;

pub(crate) use super::radix::errors::RadixError;
pub(crate) use super::sym::errors::SymError;
use crate::util::errors::WireError;

/// Errors returned while deserializing or validating [`MiniBlockIds`](super::mini_block::MiniBlockIds).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub(crate) enum MiniBlockError {
    /// Underlying wire reader or compact integer decoding error.
    #[error(transparent)]
    Wire(#[from] WireError),
    /// Structural invariant violation inside a serialized mini-block ID array.
    #[error("corrupt mini-block IDs: {detail}")]
    Corrupt { detail: &'static str },
}
