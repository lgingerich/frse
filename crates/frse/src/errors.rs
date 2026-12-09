//! Crate-wide encoding, wire deserialization, and runtime validation error type.

use std::fmt;
use std::ops::Range;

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
        expected: u64,
        /// Actual length of the provided buffer.
        actual: u64,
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
    /// The block requires an externally supplied
    /// [`SharedWholeDictionary`](crate::SharedWholeDictionary), but `None` was provided to
    /// deserialization.
    MissingExternalWholeDictionary,
    /// The supplied external [`SharedWholeDictionary`](crate::SharedWholeDictionary) does not
    /// match the 128-bit fingerprint recorded in the block.
    WholeDictionaryMismatch {
        /// 128-bit fingerprint recorded in the block.
        expected: u128,
        /// 128-bit fingerprint of the supplied shared whole dictionary.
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
        remaining: u64,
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
        min: u32,
        /// Largest accepted value.
        max: u32,
        /// Value that was supplied.
        actual: u32,
    },
    /// Input exceeded a wire-format capacity limit ([`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX)).
    LimitExceeded {
        /// Human-readable description of the exceeded limit.
        detail: &'static str,
    },
    /// Target offset type (e.g. Arrow `i32` `Utf8` offsets) cannot represent the decoded byte size.
    OffsetOverflow {
        /// Human-readable description of the overflow.
        detail: &'static str,
    },
    /// A row id, index list, row range, or output buffer was rejected. This is the only spelling
    /// of those conditions: per-row calls return the [`RowError`] directly, and batch calls
    /// return it wrapped here.
    Row(RowError),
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
                "external seed dictionary fingerprint mismatch: \
                 expected {expected:#034x}, got {actual:#034x}"
            ),
            Self::MissingExternalWholeDictionary => f.write_str(
                "block requires an external shared whole dictionary, but none was provided",
            ),
            Self::WholeDictionaryMismatch { expected, actual } => write!(
                f,
                "external shared whole dictionary fingerprint mismatch: \
                 expected {expected:#034x}, got {actual:#034x}"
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
            Self::Row(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for CodecError {}

impl From<RowError> for CodecError {
    fn from(err: RowError) -> Self {
        Self::Row(err)
    }
}

/// A row id, index list, row range, or output buffer that a call on
/// [`FrseBlock`](crate::FrseBlock), [`FrseBlockRef`](crate::FrseBlockRef), or
/// [`WholeDictionaryExport`](crate::WholeDictionaryExport) rejected.
///
/// Per-row calls return it directly. Batch calls, which can fail in other ways too, return it
/// wrapped in [`CodecError::Row`].
///
/// Each variant carries at most 8 bytes of payload, so `RowError` is two words and a
/// per-row `Result<(), RowError>` fits in registers.
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RowError {
    /// A row id or dictionary id was past the end of the block or dictionary.
    IdOutOfBounds {
        /// The rejected id.
        id: u32,
    },
    /// A row range was reversed (`start > end`) or ended past the end of the block.
    RangeOutOfBounds {
        /// The rejected range's start.
        start: u32,
        /// The rejected range's end (exclusive).
        end: u32,
    },
    /// A caller-supplied buffer was too small for the block's rows: a decode or unpack output,
    /// or a filter's `selection_mask`.
    BufferTooSmall {
        /// Smallest buffer length that would have been accepted, counted in the buffer's own
        /// elements: bytes for a decode, ids for an unpack, `u64` words for a selection mask.
        /// A `u64`, because a row count plus one can exceed `u32::MAX`.
        required: u64,
    },
}

// Per-row results must fit in registers; a larger payload would push them into memory.
const _: () = assert!(size_of::<Result<Option<u32>, RowError>>() <= 2 * size_of::<u64>());
const _: () = assert!(size_of::<Result<bool, RowError>>() <= 2 * size_of::<u64>());

impl fmt::Display for RowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdOutOfBounds { id } => write!(f, "row or dictionary id {id} out of bounds"),
            Self::RangeOutOfBounds { start, end } => {
                write!(f, "row range {start}..{end} out of bounds")
            }
            Self::BufferTooSmall { required } => {
                write!(f, "output buffer too small: need at least {required}")
            }
        }
    }
}

impl RowError {
    pub(crate) const fn id_out_of_bounds(id: u32) -> Self {
        Self::IdOutOfBounds { id }
    }

    pub(crate) const fn range_out_of_bounds(range: &Range<u32>) -> Self {
        Self::RangeOutOfBounds {
            start: range.start,
            end: range.end,
        }
    }

    /// `Ok` iff `range` is a forward (`start <= end`) sub-range of `0..row_count`.
    pub(crate) const fn check_range(range: &Range<u32>, row_count: u32) -> Result<(), Self> {
        if range.start <= range.end && range.end <= row_count {
            Ok(())
        } else {
            Err(Self::range_out_of_bounds(range))
        }
    }

    pub(crate) const fn buffer_too_small(required: u64) -> Self {
        Self::BufferTooSmall { required }
    }
}

impl std::error::Error for RowError {}
