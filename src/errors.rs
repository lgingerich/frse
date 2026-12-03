//! Crate-wide encoding, wire deserialization, and runtime validation error type.

use std::fmt;

/// Errors returned by [`FrseCodec`](crate::FrseCodec) encoding, wire deserialization of a
/// [`FrseBlock`](crate::FrseBlock) / [`FrseBlockRef`](crate::FrseBlockRef) /
/// [`SeedDictionary`](crate::SeedDictionary), or checked decode/index operations.
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CodecError {
    /// Input buffer is truncated or shorter than required by the wire stream.
    Truncated {
        /// Minimum total buffer length required to read the next field.
        expected: usize,
        /// Actual length of the provided buffer.
        actual: usize,
    },
    /// Magic bytes, reserved flag bits, or format version mismatch.
    InvalidHeader,
    /// Invalid enum or width tag inside the serialized stream.
    InvalidTag {
        /// Name of the serialized field containing the invalid tag.
        field: &'static str,
        /// Raw tag byte encountered in the stream.
        tag: u8,
    },
    /// The block requires an externally supplied [`SeedDictionary`](crate::SeedDictionary),
    /// but `None` was provided to deserialization.
    MissingExternalSeed,
    /// The supplied external [`SeedDictionary`](crate::SeedDictionary) does not match the
    /// 128-bit fingerprint recorded in the block header.
    SeedMismatch {
        /// 128-bit fingerprint recorded in the block header.
        expected: u128,
        /// 128-bit fingerprint of the supplied seed dictionary.
        actual: u128,
    },
    /// CRC32C integrity checksum verification failed.
    ChecksumMismatch {
        /// Checksum stored at the end of the block.
        expected: u32,
        /// Checksum computed from the block bytes.
        actual: u32,
    },
    /// A checksum-verified load was requested, but the block header does not include a checksum.
    MissingChecksum,
    /// Structural invariant violation inside the serialized block payload or metadata.
    CorruptBlock {
        /// Human-readable description of the violated invariant.
        detail: &'static str,
    },
    /// Unconsumed trailing bytes remained after deserializing the block.
    TrailingBytes {
        /// Number of unconsumed bytes at the end of the buffer.
        remaining: usize,
    },
    /// Caller-supplied encode input violated a structural precondition (e.g. non-monotonic
    /// offsets, out-of-bounds offset, or short validity bitmap).
    InvalidInput {
        /// Human-readable description of the violated input invariant.
        detail: &'static str,
    },
    /// A [`CodecConfig`](crate::CodecConfig) value was outside its accepted range.
    InvalidConfig {
        /// Name of the rejected configuration field.
        field: &'static str,
        /// Smallest accepted value.
        min: usize,
        /// Largest accepted value.
        max: usize,
        /// Value that was supplied.
        actual: usize,
    },
    /// Input exceeded a wire-format capacity limit ([`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES)).
    LimitExceeded {
        /// Human-readable description of the exceeded limit.
        detail: &'static str,
    },
    /// Target offset type (e.g. Arrow `i32` `Utf8` offsets) cannot represent the decoded byte size.
    OffsetOverflow {
        /// Human-readable description of the overflow.
        detail: &'static str,
    },
    /// A requested row index in a selection vector is out of bounds.
    IndexOutOfBounds {
        /// Out-of-range row index.
        index: u32,
        /// Total number of rows in the block.
        num_rows: usize,
    },
    /// A per-row call was rejected (converted from [`RowError`]).
    Row(RowError),
    /// Caller-provided destination slice is smaller than the required exact byte length.
    BufferTooSmall {
        /// Exact number of bytes required.
        required: usize,
        /// Length of the caller-provided slice.
        provided: usize,
    },
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { expected, actual } => write!(
                f,
                "truncated compressed block: expected at least {expected} bytes, got {actual}"
            ),
            Self::InvalidHeader => f.write_str("invalid block magic or unsupported header"),
            Self::InvalidTag { field, tag } => write!(f, "invalid tag {tag} in {field}"),
            Self::MissingExternalSeed => {
                f.write_str("block requires an external seed dictionary, but none was provided")
            }
            Self::SeedMismatch { expected, actual } => write!(
                f,
                "external seed dictionary fingerprint mismatch: expected {expected:#034x}, got {actual:#034x}"
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "block CRC32C checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
            ),
            Self::MissingChecksum => f.write_str("block does not carry an integrity checksum"),
            Self::CorruptBlock { detail } => write!(f, "corrupt compressed block: {detail}"),
            Self::TrailingBytes { remaining } => {
                write!(
                    f,
                    "unexpected {remaining} trailing bytes after compressed block"
                )
            }
            Self::InvalidInput { detail } => write!(f, "invalid encoder input: {detail}"),
            Self::InvalidConfig {
                field,
                min,
                max,
                actual,
            } => write!(
                f,
                "invalid config: {field} must be in {min}..={max}, got {actual}"
            ),
            Self::LimitExceeded { detail } => write!(f, "block capacity limit exceeded: {detail}"),
            Self::OffsetOverflow { detail } => write!(f, "decoded offset overflow: {detail}"),
            Self::IndexOutOfBounds { index, num_rows } => write!(
                f,
                "row index {index} out of bounds for block with {num_rows} rows"
            ),
            Self::Row(err) => fmt::Display::fmt(err, f),
            Self::BufferTooSmall { required, provided } => write!(
                f,
                "destination buffer too small: required {required} bytes, got {provided}"
            ),
        }
    }
}

impl std::error::Error for CodecError {}

impl From<RowError> for CodecError {
    fn from(err: RowError) -> Self {
        Self::Row(err)
    }
}

/// Why a per-row call on [`FrseBlock`](crate::FrseBlock), [`FrseBlockRef`](crate::FrseBlockRef),
/// or [`WholeDictExport`](crate::WholeDictExport) was rejected.
///
/// Each variant carries a single `u32` so that every `Result` a per-row call returns fits in
/// registers.
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RowError {
    /// A row id, dictionary id, or row range was past the end of the block.
    OutOfBounds {
        /// The rejected id, or the far end of a rejected range (saturates at `u32::MAX`).
        index: u32,
    },
    /// The caller's output buffer was too small for the requested rows.
    BufferTooSmall {
        /// Smallest buffer length that would have been accepted, counted in the buffer's own
        /// elements: bytes for a decode, ids for an unpack (saturates at `u32::MAX`).
        required: u32,
    },
}

// Per-row results must fit in registers; a larger payload would push them into memory.
const _: () = assert!(size_of::<Result<Option<usize>, RowError>>() <= 2 * size_of::<usize>());

impl fmt::Display for RowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { index } => {
                write!(f, "row or dictionary index {index} out of bounds")
            }
            Self::BufferTooSmall { required } => {
                write!(f, "output buffer too small: need at least {required}")
            }
        }
    }
}

impl RowError {
    pub(crate) fn out_of_bounds(index: usize) -> Self {
        Self::OutOfBounds {
            index: u32::try_from(index).unwrap_or(u32::MAX),
        }
    }

    pub(crate) fn buffer_too_small(required: usize) -> Self {
        Self::BufferTooSmall {
            required: u32::try_from(required).unwrap_or(u32::MAX),
        }
    }
}

impl std::error::Error for RowError {}
