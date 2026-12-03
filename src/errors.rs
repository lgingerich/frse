//! Crate-wide encoding, wire deserialization, and runtime validation error type.

use thiserror::Error;

/// Errors returned by [`FrseCodec`](crate::FrseCodec) encoding, wire deserialization of a
/// [`FrseBlock`](crate::FrseBlock) / [`FrseBlockRef`](crate::FrseBlockRef) /
/// [`SeedDictionary`](crate::SeedDictionary), or checked decode/index operations.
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
    /// but `None` was provided to deserialization.
    #[error("block requires an external seed dictionary, but none was provided")]
    MissingExternalSeed,
    /// The supplied external [`SeedDictionary`](crate::SeedDictionary) does not match the
    /// 128-bit fingerprint recorded in the block header.
    #[error(
        "external seed dictionary fingerprint mismatch: expected {expected:#034x}, got {actual:#034x}"
    )]
    SeedMismatch {
        /// 128-bit fingerprint recorded in the block header.
        expected: u128,
        /// 128-bit fingerprint of the supplied seed dictionary.
        actual: u128,
    },
    /// CRC32C integrity checksum verification failed.
    #[error("block CRC32C checksum mismatch: expected {expected:#010x}, got {actual:#010x}")]
    ChecksumMismatch {
        /// Checksum stored at the end of the block.
        expected: u32,
        /// Checksum computed from the block bytes.
        actual: u32,
    },
    /// A checksum-verified load was requested, but the block header does not include a checksum.
    #[error("block does not carry an integrity checksum")]
    MissingChecksum,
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
    /// Caller-supplied encode input violated a structural precondition (e.g. non-monotonic
    /// offsets, out-of-bounds offset, or short validity bitmap).
    #[error("invalid encoder input: {detail}")]
    InvalidInput {
        /// Human-readable description of the violated input invariant.
        detail: &'static str,
    },
    /// Input exceeded a wire-format capacity limit ([`MAX_BLOCK_ROWS`](crate::MAX_BLOCK_ROWS) or
    /// [`MAX_BLOCK_UNCOMPRESSED_BYTES`](crate::MAX_BLOCK_UNCOMPRESSED_BYTES)).
    #[error("block capacity limit exceeded: {detail}")]
    LimitExceeded {
        /// Human-readable description of the exceeded limit.
        detail: &'static str,
    },
    /// Target offset type (e.g. Arrow `i32` `Utf8` offsets) cannot represent the decoded byte size.
    #[error("decoded offset overflow: {detail}")]
    OffsetOverflow {
        /// Human-readable description of the overflow.
        detail: &'static str,
    },
    /// A requested row index in a selection vector is out of bounds.
    #[error("row index {index} out of bounds for block with {num_rows} rows")]
    IndexOutOfBounds {
        /// Out-of-range row index.
        index: u32,
        /// Total number of rows in the block.
        num_rows: usize,
    },
    /// Caller-provided destination slice is smaller than the required exact byte length.
    #[error("destination buffer too small: required {required} bytes, got {provided}")]
    BufferTooSmall {
        /// Exact number of bytes required.
        required: usize,
        /// Length of the caller-provided slice.
        provided: usize,
    },
}
