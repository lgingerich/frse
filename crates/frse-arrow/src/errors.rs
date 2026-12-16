//! Error types returned when converting FRSE pages to Apache Arrow arrays.

use std::fmt;

use arrow_schema::ArrowError;
use frse::FrseError;

/// Error returned when converting an [`frse::FrsePage`] or [`frse::FrseBuf`] into an Arrow array.
///
/// The wrapped error is returned by [`std::error::Error::source`].
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug)]
#[non_exhaustive]
pub enum FrseArrowError {
    /// The FRSE codec rejected the call (for example, a row range out of bounds) or the decoded
    /// size exceeds an Arrow offset width.
    Codec(FrseError),
    /// Arrow rejected the decoded buffers (for example, non-UTF-8 bytes in a `Utf8` array).
    Arrow(ArrowError),
}

impl fmt::Display for FrseArrowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(_) => f.write_str("FRSE codec error while converting to Arrow"),
            Self::Arrow(_) => f.write_str("Arrow rejected the decoded FRSE data"),
        }
    }
}

impl std::error::Error for FrseArrowError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Codec(err) => Some(err),
            Self::Arrow(err) => Some(err),
        }
    }
}

impl From<FrseError> for FrseArrowError {
    fn from(err: FrseError) -> Self {
        Self::Codec(err)
    }
}

impl From<ArrowError> for FrseArrowError {
    fn from(err: ArrowError) -> Self {
        Self::Arrow(err)
    }
}
