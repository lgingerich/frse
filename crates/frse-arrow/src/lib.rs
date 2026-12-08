//! Apache Arrow (`arrow-array` / `arrow-buffer` / `arrow-schema`) integration for [`frse`].
//!
//! Separated into its own crate so breaking `arrow-rs` major upgrades never force a SemVer break
//! in the core `frse` codec crate.
//!
//! # Usage
//!
//! Import the extension traits [`FrseCodecArrowExt`] and [`FrseBlockArrowExt`] to encode and
//! decode Arrow arrays directly on [`FrseCodec`] and [`FrseBlock`]:
//!
//! ```
//! use arrow_array::StringArray;
//! use frse::FrseCodec;
//! use frse_arrow::{FrseBlockArrowExt, FrseCodecArrowExt};
//!
//! let input = StringArray::from(vec![Some("alpha"), None, Some("beta")]);
//! let block = FrseCodec::default().encode_arrow(&input)?;
//! let roundtrip = block.to_string_array()?;
//! assert_eq!(roundtrip, input);
//! # Ok::<(), frse_arrow::FrseArrowError>(())
//! ```

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::types::{
    BinaryType, ByteArrayType, LargeBinaryType, LargeUtf8Type, UInt32Type, Utf8Type,
};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, GenericByteArray, LargeBinaryArray,
    LargeStringArray, OffsetSizeTrait, PrimitiveArray, StringArray, StringViewArray,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::ArrowError;
use frse::{
    CodecError, ColumnOffset, EncodeInput, EncodeOptions, FrseBlock, FrseCodec, RowError,
    WholeDictionaryExport,
};

/// Error returned when converting an [`FrseBlock`] into an Arrow array.
///
/// The wrapped error is returned by [`std::error::Error::source`].
///
/// New variants may be added in minor releases, so a `match` on this type needs a wildcard arm.
#[derive(Debug)]
#[non_exhaustive]
pub enum FrseArrowError {
    /// The FRSE codec rejected the call (for example, a row range out of bounds) or the decoded
    /// size exceeds an Arrow offset width.
    Codec(CodecError),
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

impl From<CodecError> for FrseArrowError {
    fn from(err: CodecError) -> Self {
        Self::Codec(err)
    }
}

impl From<RowError> for FrseArrowError {
    fn from(err: RowError) -> Self {
        Self::Codec(err.into())
    }
}

impl From<ArrowError> for FrseArrowError {
    fn from(err: ArrowError) -> Self {
        Self::Arrow(err)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for arrow_array::StringArray {}
    impl Sealed for arrow_array::LargeStringArray {}
    impl Sealed for arrow_array::BinaryArray {}
    impl Sealed for arrow_array::LargeBinaryArray {}
    impl Sealed for frse::FrseCodec {}
    impl Sealed for frse::FrseBlock {}
}

/// Sealed trait unifying flat-buffer Arrow string and binary arrays ([`StringArray`],
/// [`LargeStringArray`], [`BinaryArray`], [`LargeBinaryArray`]) for zero-staging encoding via
/// [`FrseCodecArrowExt::encode_arrow`].
pub trait ArrowByteArray: Array + sealed::Sealed {
    /// Offset element type (`i32` for standard arrays, `i64` for large arrays).
    type Offset: ColumnOffset;

    /// Contiguous flat values buffer.
    fn flat_values(&self) -> &[u8];

    /// Monotonic offsets into [`Self::flat_values`], one more than [`Array::len`].
    fn flat_offsets(&self) -> &[Self::Offset];
}

macro_rules! impl_arrow_byte_array {
    ($array_type:ty, $offset_type:ty) => {
        impl ArrowByteArray for $array_type {
            type Offset = $offset_type;

            #[inline]
            fn flat_values(&self) -> &[u8] {
                self.value_data()
            }

            #[inline]
            fn flat_offsets(&self) -> &[Self::Offset] {
                self.value_offsets()
            }
        }
    };
}

impl_arrow_byte_array!(StringArray, i32);
impl_arrow_byte_array!(LargeStringArray, i64);
impl_arrow_byte_array!(BinaryArray, i32);
impl_arrow_byte_array!(LargeBinaryArray, i64);

/// Extension trait adding direct zero-staging Arrow array encoding to [`FrseCodec`].
pub trait FrseCodecArrowExt: sealed::Sealed {
    /// Encode an Arrow [`StringArray`], [`LargeStringArray`], [`BinaryArray`], or
    /// [`LargeBinaryArray`] directly from its flat values buffer, offsets, and null bitmap
    /// (including sliced arrays with non-zero `NullBuffer` bit offsets).
    ///
    /// # Errors
    /// Returns [`CodecError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets.
    fn encode_arrow<A: ArrowByteArray>(&self, array: &A) -> Result<FrseBlock, CodecError> {
        self.encode_arrow_with_options(array, EncodeOptions::new())
    }

    /// [`Self::encode_arrow`] with an optional external
    /// [`SeedDictionary`](frse::SeedDictionary) and [`CodecScratch`](frse::CodecScratch)
    /// ([`EncodeOptions`]).
    ///
    /// # Errors
    /// Returns [`CodecError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets.
    fn encode_arrow_with_options<A: ArrowByteArray>(
        &self,
        array: &A,
        options: EncodeOptions<'_>,
    ) -> Result<FrseBlock, CodecError>;
}

impl FrseCodecArrowExt for FrseCodec {
    fn encode_arrow_with_options<A: ArrowByteArray>(
        &self,
        array: &A,
        options: EncodeOptions<'_>,
    ) -> Result<FrseBlock, CodecError> {
        let mut input = EncodeInput::offsets(array.flat_values(), array.flat_offsets());
        if let Some((validity, bit_offset)) = extract_arrow_validity(array.nulls(), array.len()) {
            input = input.with_validity_at(validity, bit_offset);
        }
        self.encode_with(input, options)
    }
}

/// Extension trait adding Apache Arrow decode, range decode, late materialization (`take`), and
/// `WholeDictionary` dictionary export directly to [`FrseBlock`].
pub trait FrseBlockArrowExt: sealed::Sealed {
    /// Decode the block into an Arrow [`StringArray`] (`Utf8`), validating UTF-8 safely.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::OffsetOverflow`] if uncompressed
    /// size exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if decoded bytes are not valid UTF-8.
    fn to_string_array(&self) -> Result<StringArray, FrseArrowError>;

    /// Decode the block into an Arrow [`LargeStringArray`] (`LargeUtf8`), validating UTF-8.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Arrow`] if decoded bytes are not valid UTF-8.
    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError>;

    /// Decode the block into an Arrow [`BinaryArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::OffsetOverflow`] if uncompressed
    /// size exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if Arrow rejects the buffers.
    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError>;

    /// Decode the block into an Arrow [`LargeBinaryArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Arrow`] if Arrow rejects the buffers.
    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError>;

    /// Decode the block into an Arrow [`StringViewArray`] (German Strings).
    ///
    /// For `WholeDictionary` blocks, out-of-line views reference one copy of the deduplicated
    /// dictionary buffer and UTF-8 is validated once per dictionary (`O(|dictionary|)`); expanded
    /// row bytes are never materialized. For other layouts, UTF-8 is validated once over the
    /// decoded byte buffer.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::OffsetOverflow`] if the backing
    /// buffer exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if decoded bytes are not valid
    /// UTF-8.
    fn to_string_view_array(&self) -> Result<StringViewArray, FrseArrowError>;

    /// Decode the block into an Arrow [`BinaryViewArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::OffsetOverflow`] if the backing
    /// buffer exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if Arrow rejects the views.
    fn to_binary_view_array(&self) -> Result<BinaryViewArray, FrseArrowError>;

    /// Export a `WholeDictionary` block directly as an Arrow `DictionaryArray<UInt32Type>` with
    /// `StringArray` values without materializing expanded row strings.
    ///
    /// Returns `Ok(None)` if the block does not use [`frse::AnchorMode::WholeDictionary`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::OffsetOverflow`] if dictionary
    /// bytes exceed `i32::MAX`, or [`FrseArrowError::Arrow`] if dictionary values are not valid
    /// UTF-8.
    fn to_dictionary_array(&self) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError>;

    /// Decode a contiguous row `range` (e.g. 1024/2048-row batch) into an Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`] or
    /// [`CodecError::OffsetOverflow`], or [`FrseArrowError::Arrow`] (invalid UTF-8).
    fn range_to_string_array(&self, range: Range<u32>) -> Result<StringArray, FrseArrowError>;

    /// Decode a contiguous row `range` into an Arrow [`StringViewArray`]. For `WholeDictionary`,
    /// views point into one copy of the deduplicated dictionary (or a compacted buffer for small
    /// ranges) and UTF-8 is validated once per dictionary or selected entry; row bytes are never
    /// expanded. For other layouts, UTF-8 is validated once over the decoded byte buffer.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`] or
    /// [`CodecError::OffsetOverflow`], or [`FrseArrowError::Arrow`] (invalid UTF-8).
    fn range_to_string_view_array(
        &self,
        range: Range<u32>,
    ) -> Result<StringViewArray, FrseArrowError>;

    /// Vectorized late materialization (`take`) of `indices` into an Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`] or
    /// [`CodecError::OffsetOverflow`], or [`FrseArrowError::Arrow`] (invalid UTF-8).
    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, FrseArrowError>;

    /// Vectorized late materialization (`take`) of `indices` into an Arrow [`StringViewArray`].
    /// For `WholeDictionary`, views point into one copy of the deduplicated dictionary (or a
    /// compacted buffer for small selections) and UTF-8 is validated once per dictionary or
    /// selected entry; row bytes are never expanded. For other layouts, UTF-8 is validated once
    /// over the decoded byte buffer.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`] or
    /// [`CodecError::OffsetOverflow`], or [`FrseArrowError::Arrow`] (invalid UTF-8).
    fn take_to_string_view_array(&self, indices: &[u32])
    -> Result<StringViewArray, FrseArrowError>;
}

impl FrseBlockArrowExt for FrseBlock {
    fn to_string_array(&self) -> Result<StringArray, FrseArrowError> {
        decode_to_byte_array::<Utf8Type, true>(self, UTF8_OFFSET_OVERFLOW_DETAIL)
    }

    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError> {
        decode_to_byte_array::<LargeUtf8Type, true>(self, "")
    }

    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError> {
        decode_to_byte_array::<BinaryType, false>(self, BINARY_OFFSET_OVERFLOW_DETAIL)
    }

    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError> {
        decode_to_byte_array::<LargeBinaryType, false>(self, "")
    }

    fn to_string_view_array(&self) -> Result<StringViewArray, FrseArrowError> {
        let (raw_views, buffers) = build_block_views::<true>(self)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(new_validated_byte_view_array::<
            arrow_array::types::StringViewType,
        >(raw_views, buffers, nulls))
    }

    fn to_binary_view_array(&self) -> Result<BinaryViewArray, FrseArrowError> {
        let (raw_views, buffers) = build_block_views::<false>(self)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(new_validated_byte_view_array::<
            arrow_array::types::BinaryViewType,
        >(raw_views, buffers, nulls))
    }

    fn to_dictionary_array(&self) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
        let Some(export) = self.as_whole_dictionary() else {
            return Ok(None);
        };
        let values = StringArray::try_new(
            u32_offsets_to_i32_slice(
                export.dictionary_offsets(),
                export.dictionary_data().len(),
                "WholeDictionary dictionary data exceeds i32::MAX",
            )?,
            Buffer::from_slice_ref(export.dictionary_data()),
            None,
        )?;
        let mut keys = vec![0u32; export.row_count() as usize];
        export.unpack_ids(&mut keys)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        let key_array = PrimitiveArray::<UInt32Type>::new(ScalarBuffer::from(keys), nulls);
        Ok(Some(DictionaryArray::try_new(key_array, Arc::new(values))?))
    }

    fn range_to_string_array(&self, range: Range<u32>) -> Result<StringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode()
            .range(range.clone(), &mut data, &mut byte_offsets)?;
        let nulls = if self.has_nulls() {
            exported_nulls(range.len(), move |validity_bytes| {
                self.decode().validity_range(range, validity_bytes)
            })?
        } else {
            None
        };
        finish_selected_string_array(self, data, byte_offsets, nulls)
    }

    fn range_to_string_view_array(
        &self,
        range: Range<u32>,
    ) -> Result<StringViewArray, FrseArrowError> {
        // `whole_dictionary_range_views` indexes the range directly, so check it first.
        if range.start > range.end || range.end > self.row_count() {
            return Err(RowError::RangeOutOfBounds {
                start: range.start,
                end: range.end,
            }
            .into());
        }
        let (raw_views, buffers) = if let Some(export) = self.as_whole_dictionary() {
            whole_dictionary_range_views::<true>(&export, range.clone())?
        } else {
            let mut data = Vec::new();
            let mut byte_offsets = Vec::new();
            self.decode()
                .range(range.clone(), &mut data, &mut byte_offsets)?;
            flat_views::<true>(data, &byte_offsets)?
        };
        let nulls = if self.has_nulls() {
            exported_nulls(range.len(), move |validity_bytes| {
                self.decode().validity_range(range, validity_bytes)
            })?
        } else {
            None
        };
        Ok(new_validated_byte_view_array::<
            arrow_array::types::StringViewType,
        >(raw_views, buffers, nulls))
    }

    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode()
            .indices(indices, &mut data, &mut byte_offsets)?;
        let nulls = if self.has_nulls() {
            exported_nulls(indices.len(), |validity_bytes| {
                self.decode().validity_indices(indices, validity_bytes)
            })?
        } else {
            None
        };
        finish_selected_string_array(self, data, byte_offsets, nulls)
    }

    fn take_to_string_view_array(
        &self,
        indices: &[u32],
    ) -> Result<StringViewArray, FrseArrowError> {
        let (raw_views, buffers) = if let Some(export) = self.as_whole_dictionary() {
            whole_dictionary_take_views::<true>(&export, indices)?
        } else {
            let mut data = Vec::new();
            let mut byte_offsets = Vec::new();
            self.decode()
                .indices(indices, &mut data, &mut byte_offsets)?;
            flat_views::<true>(data, &byte_offsets)?
        };
        let nulls = if self.has_nulls() {
            exported_nulls(indices.len(), |validity_bytes| {
                self.decode().validity_indices(indices, validity_bytes)
            })?
        } else {
            None
        };
        Ok(new_validated_byte_view_array::<
            arrow_array::types::StringViewType,
        >(raw_views, buffers, nulls))
    }
}

// ================================================================================================
// INTERNAL HELPERS
// ================================================================================================

/// Longest value a 16-byte Arrow view stores inline: after the 4-byte length, the other 12 bytes
/// hold the value itself, while a longer value uses them for a 4-byte prefix, buffer index, and
/// offset. Fixed by the Arrow columnar format's "Variable-size Binary View Layout"
/// (`arrow_data::MAX_INLINE_VIEW_LEN`, not a dependency here).
const VIEW_INLINE_LEN_MAX: usize = 12;

/// View of an inline (`<= 12B`) value.
#[inline]
fn encode_inline_byte_view(bytes: &[u8]) -> u128 {
    assert!(
        bytes.len() <= VIEW_INLINE_LEN_MAX,
        "inline Arrow ByteView values are at most 12 bytes"
    );
    let mut raw = [0u8; 16];
    let len = u32::try_from(bytes.len()).expect("inline length is at most 12");
    raw[0..4].copy_from_slice(&len.to_le_bytes());
    raw[4..4 + bytes.len()].copy_from_slice(bytes);
    u128::from_le_bytes(raw)
}

/// View of an out-of-line (`> 12B`) value at `offset` in Arrow buffer 0 (every view array here
/// has at most one data buffer).
#[inline]
fn encode_out_of_line_byte_view(bytes: &[u8], offset: u32, len: u32) -> u128 {
    assert!(
        bytes.len() > VIEW_INLINE_LEN_MAX,
        "out-of-line Arrow ByteView values exceed 12 bytes"
    );
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&len.to_le_bytes());
    // Bytes 8..12 hold the buffer index, which is always 0 and already zeroed.
    raw[4..8].copy_from_slice(&bytes[0..4]);
    raw[12..16].copy_from_slice(&offset.to_le_bytes());
    u128::from_le_bytes(raw)
}

/// View of `data[range]` in Arrow buffer 0 (every view array here has at most one data buffer);
/// `range` holds the `u32` offsets FRSE already produced, so the view length needs no narrowing.
#[inline]
fn encode_byte_view(data: &[u8], range: Range<u32>) -> u128 {
    assert!(
        range.start <= range.end,
        "decoded offsets are non-decreasing"
    );
    assert!(
        range.end as usize <= data.len(),
        "decoded offsets end inside the decoded bytes"
    );
    let bytes = &data[range.start as usize..range.end as usize];
    if bytes.len() <= VIEW_INLINE_LEN_MAX {
        encode_inline_byte_view(bytes)
    } else {
        encode_out_of_line_byte_view(bytes, range.start, range.end - range.start)
    }
}

/// Build Arrow byte views from `u32` offsets and report whether any view is out-of-line (`> 12B`).
fn build_views_from_u32_offsets(data: &[u8], byte_offsets: &[u32]) -> (Vec<u128>, bool) {
    let row_count = byte_offsets
        .len()
        .checked_sub(1)
        .expect("decoded row offsets are a prefix-sum array that starts with offsets[0]");
    let mut views = Vec::with_capacity(row_count);
    let mut any_out_of_line = false;
    for row_index in 0..row_count {
        let start = byte_offsets[row_index];
        let end = byte_offsets[row_index + 1];
        views.push(encode_byte_view(data, start..end));
        any_out_of_line |= (end - start) as usize > VIEW_INLINE_LEN_MAX;
    }
    assert_eq!(views.len(), row_count, "one view per decoded row");
    (views, any_out_of_line)
}

/// Validate that `bytes` is valid UTF-8 and every offset in `offsets` lands on a UTF-8 char
/// boundary, in a single pass over `bytes` plus an `O(offsets.len())` boundary check.
fn validate_utf8_with_offsets(bytes: &[u8], offsets: &[u32]) -> Result<(), FrseArrowError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    for &offset in offsets {
        if !text.is_char_boundary(offset as usize) {
            return Err(ArrowError::InvalidArgumentError(format!(
                "invalid utf-8: byte offset {offset} is not a UTF-8 char boundary"
            ))
            .into());
        }
    }
    Ok(())
}

/// Validate that a single slice is valid UTF-8, matching `StringViewArray::try_new`'s error type.
#[inline]
fn validate_utf8_slice(bytes: &[u8]) -> Result<(), FrseArrowError> {
    std::str::from_utf8(bytes)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    Ok(())
}

/// Construct a [`GenericByteViewArray`](arrow_array::GenericByteViewArray) (`StringViewArray` or
/// `BinaryViewArray`) from views and buffers already validated by this module.
///
/// One of this crate's two audited `unsafe` boundaries (alongside [`new_validated_byte_array`]):
/// callers must only pass `(raw_views, buffers)` produced by the view builders below (with
/// `VALIDATE_UTF8 = true` for `StringViewType`).
#[allow(
    unsafe_code,
    reason = "single-pass validation avoids arrow-array's per-row O(N) view re-validation in try_new"
)]
fn new_validated_byte_view_array<T: arrow_array::types::ByteViewType>(
    raw_views: Vec<u128>,
    buffers: Vec<Buffer>,
    nulls: Option<NullBuffer>,
) -> arrow_array::GenericByteViewArray<T> {
    assert!(
        nulls
            .as_ref()
            .is_none_or(|null_buffer| null_buffer.len() == raw_views.len()),
        "Arrow null buffer length must match view count"
    );
    // SAFETY:
    // 1. Every view in `raw_views` was built by `encode_inline_byte_view` (len <= 12, trailing
    //    bytes zeroed) or `encode_out_of_line_byte_view` (len > 12, 4-byte prefix copied from the
    //    value, buffer index 0, offset + len <= buffers[0].len() <= i32::MAX).
    // 2. Whenever any out-of-line view exists, `buffers` holds the single backing buffer at index
    //    0; otherwise `buffers` is empty and every view is inline.
    // 3. For `StringViewType` (`VALIDATE_UTF8 = true`), every view's bytes (including at NULL
    //    positions) were validated as UTF-8: either via single-pass `std::str::from_utf8` plus
    //    `is_char_boundary` on every offset, or per distinct entry in
    //    `push_compacted_dictionary_view`.
    // 4. `nulls`, if present, was just asserted to have length `raw_views.len()`.
    unsafe {
        arrow_array::GenericByteViewArray::<T>::new_unchecked(
            ScalarBuffer::from(raw_views),
            buffers,
            nulls,
        )
    }
}

fn build_block_views<const VALIDATE_UTF8: bool>(
    block: &FrseBlock,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if let Some(export) = block.as_whole_dictionary() {
        return whole_dictionary_range_views::<VALIDATE_UTF8>(&export, 0..export.row_count());
    }
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    block.decode().all(&mut data, &mut byte_offsets);
    let (raw_views, buffers) = flat_views::<VALIDATE_UTF8>(data, &byte_offsets)?;
    assert_eq!(
        raw_views.len(),
        block.row_count() as usize,
        "one view per block row"
    );
    Ok((raw_views, buffers))
}

/// Views for every `WholeDictionary` entry, plus the buffers they point into (empty when every
/// entry fits inline in `<= 12` bytes, otherwise one copy of the dictionary buffer).
fn dictionary_view_parts<const VALIDATE_UTF8: bool>(
    export: &WholeDictionaryExport<'_>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let dictionary_bytes = export.dictionary_data();
    let dictionary_offsets = export.dictionary_offsets();
    assert_eq!(
        dictionary_offsets.len(),
        export.dictionary_count() as usize + 1,
        "the dictionary has one offset per entry plus the end"
    );
    if VALIDATE_UTF8 {
        validate_utf8_with_offsets(dictionary_bytes, dictionary_offsets)?;
    }
    let (views, any_out_of_line) =
        build_views_from_u32_offsets(dictionary_bytes, dictionary_offsets);
    if !any_out_of_line {
        return Ok((views, Vec::new()));
    }
    if dictionary_bytes.len() > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
        }
        .into());
    }
    Ok((views, vec![Buffer::from_slice_ref(dictionary_bytes)]))
}

/// Compact selected rows into their own tight buffer instead of building all dictionary views and
/// copying the entire dictionary when the selection is small relative to the dictionary size.
#[inline]
fn should_compact_dictionary_views(selected_len: usize, dictionary_count: u32) -> bool {
    selected_len < (dictionary_count as usize) / 2
}

#[inline]
fn push_compacted_dictionary_view<const VALIDATE_UTF8: bool>(
    dictionary_data: &[u8],
    dictionary_offsets: &[u32],
    dictionary_id: u32,
    seen_views: &mut HashMap<u32, u128>,
    raw_views: &mut Vec<u128>,
    out_of_line_data: &mut Vec<u8>,
) -> Result<(), FrseArrowError> {
    if let Some(&cached_view) = seen_views.get(&dictionary_id) {
        raw_views.push(cached_view);
        return Ok(());
    }
    let entry_index = dictionary_id as usize;
    let start = dictionary_offsets[entry_index] as usize;
    let end = dictionary_offsets[entry_index + 1] as usize;
    let bytes = &dictionary_data[start..end];
    if VALIDATE_UTF8 {
        validate_utf8_slice(bytes)?;
    }
    let view = if bytes.len() <= VIEW_INLINE_LEN_MAX {
        encode_inline_byte_view(bytes)
    } else {
        if out_of_line_data
            .len()
            .checked_add(bytes.len())
            .is_none_or(|len| len > i32::MAX as usize)
        {
            return Err(CodecError::OffsetOverflow {
                detail: "Arrow ByteView buffer exceeds i32::MAX",
            }
            .into());
        }
        let offset = u32::try_from(out_of_line_data.len())
            .expect("out_of_line_data length is bounded by i32::MAX");
        let len =
            u32::try_from(bytes.len()).expect("dictionary entry length is bounded by i32::MAX");
        out_of_line_data.extend_from_slice(bytes);
        encode_out_of_line_byte_view(bytes, offset, len)
    };
    seen_views.insert(dictionary_id, view);
    raw_views.push(view);
    Ok(())
}

fn for_each_dictionary_id_in_range(
    export: &WholeDictionaryExport<'_>,
    range: Range<u32>,
    mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
) -> Result<(), FrseArrowError> {
    let mut id_chunk = [0u32; 1024];
    let mut row_offset = range.start;
    while row_offset < range.end {
        // Align the first chunk to a 64-row mini-block boundary so every subsequent chunk starts
        // at lane 0 and unpacks full groups directly into `id_chunk`.
        let next_boundary = if (row_offset & 63) != 0 {
            (row_offset & !63).saturating_add(64)
        } else {
            row_offset.saturating_add(1024)
        };
        let chunk_end = next_boundary.min(range.end);
        let chunk_len = (chunk_end - row_offset) as usize;
        export.unpack_ids_range(row_offset..chunk_end, &mut id_chunk[..chunk_len])?;
        for &dictionary_id in &id_chunk[..chunk_len] {
            visit(dictionary_id)?;
        }
        row_offset = chunk_end;
    }
    Ok(())
}

/// Static source of `WholeDictionary` dictionary IDs for [`whole_dictionary_views`], avoiding
/// per-row virtual dispatch (`&mut dyn FnMut`).
trait DictionaryIdSource {
    fn for_each_id(
        self,
        visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError>;
}

struct DictionaryIdRange<'a> {
    export: &'a WholeDictionaryExport<'a>,
    range: Range<u32>,
}

impl DictionaryIdSource for DictionaryIdRange<'_> {
    fn for_each_id(
        self,
        visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        for_each_dictionary_id_in_range(self.export, self.range, visit)
    }
}

struct DictionaryIdTake<'a> {
    export: &'a WholeDictionaryExport<'a>,
    indices: &'a [u32],
}

impl DictionaryIdSource for DictionaryIdTake<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        for &row_index in self.indices {
            let dictionary_id = self.export.id_at(row_index)?;
            visit(dictionary_id)?;
        }
        Ok(())
    }
}

/// Shared view builder for `WholeDictionary` range and take selections, deduplicating compacted
/// out-of-line entries and UTF-8 validation across repeated dictionary IDs.
fn whole_dictionary_views<const VALIDATE_UTF8: bool>(
    export: &WholeDictionaryExport<'_>,
    selected_len: usize,
    source: impl DictionaryIdSource,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if selected_len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if should_compact_dictionary_views(selected_len, export.dictionary_count()) {
        let dictionary_data = export.dictionary_data();
        let dictionary_offsets = export.dictionary_offsets();
        let mut raw_views = Vec::with_capacity(selected_len);
        let mut out_of_line_data = Vec::new();
        let mut seen_views =
            HashMap::with_capacity(selected_len.min(export.dictionary_count() as usize));
        source.for_each_id(|dictionary_id| {
            push_compacted_dictionary_view::<VALIDATE_UTF8>(
                dictionary_data,
                dictionary_offsets,
                dictionary_id,
                &mut seen_views,
                &mut raw_views,
                &mut out_of_line_data,
            )
        })?;
        assert_eq!(raw_views.len(), selected_len, "one view per selected row");
        let buffers = if out_of_line_data.is_empty() {
            Vec::new()
        } else {
            vec![Buffer::from_vec(out_of_line_data)]
        };
        return Ok((raw_views, buffers));
    }
    let (dictionary_views, buffers) = dictionary_view_parts::<VALIDATE_UTF8>(export)?;
    let mut raw_views = Vec::with_capacity(selected_len);
    source.for_each_id(|dictionary_id| {
        raw_views.push(dictionary_views[dictionary_id as usize]);
        Ok(())
    })?;
    assert_eq!(raw_views.len(), selected_len, "one view per selected row");
    Ok((raw_views, buffers))
}

/// Views for the `WholeDictionary` rows in `range`, pointing into one copy of the dictionary
/// (or a compact buffer of referenced out-of-line entries when `range` is small).
fn whole_dictionary_range_views<const VALIDATE_UTF8: bool>(
    export: &WholeDictionaryExport<'_>,
    range: Range<u32>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let range_len = range.len();
    whole_dictionary_views::<VALIDATE_UTF8>(export, range_len, DictionaryIdRange { export, range })
}

/// Views for the `WholeDictionary` rows at `indices`, pointing into one copy of the dictionary
/// (or a compact buffer of referenced out-of-line entries when `indices` is small).
fn whole_dictionary_take_views<const VALIDATE_UTF8: bool>(
    export: &WholeDictionaryExport<'_>,
    indices: &[u32],
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    whole_dictionary_views::<VALIDATE_UTF8>(
        export,
        indices.len(),
        DictionaryIdTake { export, indices },
    )
}

/// Views for decoded rows (`data` split at `offsets`), plus the buffers they point into (empty
/// when every view fits inline in `<= 12` bytes, otherwise `data`).
fn flat_views<const VALIDATE_UTF8: bool>(
    data: Vec<u8>,
    byte_offsets: &[u32],
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if VALIDATE_UTF8 {
        validate_utf8_with_offsets(&data, byte_offsets)?;
    }
    let (raw_views, any_out_of_line) = build_views_from_u32_offsets(&data, byte_offsets);
    if !any_out_of_line {
        return Ok((raw_views, Vec::new()));
    }
    if data.len() > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "Arrow ByteView buffer exceeds i32::MAX",
        }
        .into());
    }
    Ok((raw_views, vec![Buffer::from_vec(data)]))
}

/// Borrow the validity bits of an Arrow array with at least one NULL together with its starting
/// bit offset (zero-copy even when the Arrow `NullBuffer` slice is not byte-aligned).
fn extract_arrow_validity(nulls: Option<&NullBuffer>, len: usize) -> Option<(&[u8], u64)> {
    let null_buffer = nulls?;
    assert_eq!(
        null_buffer.len(),
        len,
        "an Arrow array's null buffer has one bit per element"
    );
    if null_buffer.null_count() == 0 {
        return None;
    }
    let boolean_buffer = null_buffer.inner();
    Some((boolean_buffer.values(), boolean_buffer.offset() as u64))
}

/// Arrow nulls for `len` exported rows: `copy_validity` writes their validity bits into a
/// bitmap, moved into the Arrow buffer, and reports whether any of them is NULL.
fn exported_nulls(
    len: usize,
    copy_validity: impl FnOnce(&mut Vec<u8>) -> Result<bool, CodecError>,
) -> Result<Option<NullBuffer>, CodecError> {
    let mut validity_bytes = Vec::new();
    let has_nulls = copy_validity(&mut validity_bytes)?;
    Ok(has_nulls.then(|| arrow_nulls(Buffer::from_vec(validity_bytes), len)))
}

/// Arrow nulls copied from a block's borrowed validity bitmap (`None` if it has no NULLs).
fn build_arrow_nulls(validity: Option<&[u8]>, len: usize) -> Option<NullBuffer> {
    validity.map(|validity_bytes| arrow_nulls(Buffer::from_slice_ref(validity_bytes), len))
}

/// Arrow nulls over an FRSE validity bitmap already in an Arrow buffer.
fn arrow_nulls(validity: Buffer, len: usize) -> NullBuffer {
    assert_eq!(
        validity.len(),
        len.div_ceil(8),
        "FRSE validity bitmaps hold exactly one bit per row"
    );
    NullBuffer::new(BooleanBuffer::new(validity, 0, len))
}

const UTF8_OFFSET_OVERFLOW_DETAIL: &str = "decoded byte length exceeds Arrow Utf8 i32::MAX";
const BINARY_OFFSET_OVERFLOW_DETAIL: &str = "decoded byte length exceeds Arrow Binary i32::MAX";

trait ArrowByteOffset: OffsetSizeTrait {
    fn check_total_bytes(
        total_raw_bytes: u32,
        overflow_detail: &'static str,
    ) -> Result<(), CodecError>;

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, CodecError>;
}

impl ArrowByteOffset for i32 {
    fn check_total_bytes(
        total_raw_bytes: u32,
        overflow_detail: &'static str,
    ) -> Result<(), CodecError> {
        if total_raw_bytes as usize > i32::MAX as usize {
            return Err(CodecError::OffsetOverflow {
                detail: overflow_detail,
            });
        }
        Ok(())
    }

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, CodecError> {
        u32_offsets_to_i32_owned(byte_offsets, data_len, overflow_detail)
    }
}

impl ArrowByteOffset for i64 {
    fn check_total_bytes(
        _total_raw_bytes: u32,
        _overflow_detail: &'static str,
    ) -> Result<(), CodecError> {
        Ok(())
    }

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        _data_len: usize,
        _overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, CodecError> {
        Ok(u32_offsets_to_i64(&byte_offsets))
    }
}

#[allow(
    unsafe_code,
    reason = "WholeDictionary UTF-8 validation over O(|dict|) dictionary entries avoids O(total_raw_bytes) re-validation in GenericByteArray::try_new"
)]
fn new_validated_byte_array<T: ByteArrayType>(
    offsets: OffsetBuffer<T::Offset>,
    values: Buffer,
    nulls: Option<NullBuffer>,
) -> GenericByteArray<T> {
    assert!(
        nulls
            .as_ref()
            .is_none_or(|null_buffer| null_buffer.len() == offsets.len() - 1),
        "Arrow null buffer length must match row count"
    );
    // SAFETY:
    // 1. `offsets` was validated by `OffsetBuffer::new` (monotonic, starting at 0, ending at
    //    `values.len()`).
    // 2. Every decoded row in `values` is either an empty 0-byte slice (at NULL positions) or a
    //    verbatim copy of an entry from `WholeDictionaryExport::dictionary_data()`, whose entire
    //    table + boundaries were just validated as UTF-8 by `validate_utf8_with_offsets`.
    // 3. `nulls`, if present, was just asserted to match `offsets.len() - 1`.
    unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) }
}

/// Finish a `range_to_string_array` / `take_to_string_array` decode, using `O(|dict|)` UTF-8
/// validation on `WholeDictionary` blocks when the decoded selection exceeds the dictionary size
/// (falling back to `StringArray::try_new` if an unreferenced dictionary entry is non-UTF-8).
fn finish_selected_string_array(
    block: &FrseBlock,
    data: Vec<u8>,
    byte_offsets: Vec<u32>,
    nulls: Option<NullBuffer>,
) -> Result<StringArray, FrseArrowError> {
    let offset_buffer =
        u32_offsets_to_i32_owned(byte_offsets, data.len(), UTF8_OFFSET_OVERFLOW_DETAIL)?;
    if let Some(export) = block.as_whole_dictionary()
        && data.len() > export.dictionary_data().len()
        && validate_utf8_with_offsets(export.dictionary_data(), export.dictionary_offsets()).is_ok()
    {
        return Ok(new_validated_byte_array::<arrow_array::types::Utf8Type>(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        ));
    }
    Ok(StringArray::try_new(
        offset_buffer,
        Buffer::from_vec(data),
        nulls,
    )?)
}

fn decode_to_byte_array<T: ByteArrayType, const VALIDATE_UTF8: bool>(
    block: &FrseBlock,
    overflow_detail: &'static str,
) -> Result<GenericByteArray<T>, FrseArrowError>
where
    T::Offset: ArrowByteOffset,
{
    T::Offset::check_total_bytes(block.total_raw_bytes(), overflow_detail)?;
    let whole_dict_utf8_checked = if VALIDATE_UTF8 && let Some(export) = block.as_whole_dictionary()
    {
        validate_utf8_with_offsets(export.dictionary_data(), export.dictionary_offsets())?;
        true
    } else {
        false
    };
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    block.decode().all(&mut data, &mut byte_offsets);
    let offset_buffer = T::Offset::from_u32_offsets(byte_offsets, data.len(), overflow_detail)?;
    let nulls = build_arrow_nulls(block.validity_bitmap(), block.row_count() as usize);
    if whole_dict_utf8_checked {
        Ok(new_validated_byte_array::<T>(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        ))
    } else {
        Ok(GenericByteArray::<T>::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }
}

fn u32_offsets_to_i32_owned(
    byte_offsets: Vec<u32>,
    data_len: usize,
    overflow_detail: &'static str,
) -> Result<OffsetBuffer<i32>, CodecError> {
    // The `data_len <= i32::MAX` check below bounds every offset only if the offsets start at 0
    // and end at `data_len`, which the decoder guarantees.
    assert_eq!(
        byte_offsets.first().copied(),
        Some(0),
        "decoded offsets start at 0"
    );
    assert_eq!(
        byte_offsets.last().map(|&offset| offset as usize),
        Some(data_len),
        "decoded offsets end at the decoded byte length"
    );
    if data_len > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: overflow_detail,
        });
    }
    // Every `u32` offset is `<= i32::MAX`, so its bit pattern is an identical non-negative `i32`.
    // Reinterpreting the owned `Vec<u32>` buffer avoids a second allocation and diff/resum pass.
    let offset_count = byte_offsets.len();
    let scalar = ScalarBuffer::<i32>::new(Buffer::from_vec(byte_offsets), 0, offset_count);
    Ok(OffsetBuffer::new(scalar))
}

fn u32_offsets_to_i32_slice(
    byte_offsets: &[u32],
    data_len: usize,
    overflow_detail: &'static str,
) -> Result<OffsetBuffer<i32>, CodecError> {
    assert_eq!(
        byte_offsets.first().copied(),
        Some(0),
        "decoded offsets start at 0"
    );
    assert_eq!(
        byte_offsets.last().map(|&offset| offset as usize),
        Some(data_len),
        "decoded offsets end at the decoded byte length"
    );
    if data_len > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: overflow_detail,
        });
    }
    let offsets: Vec<i32> = byte_offsets
        .iter()
        .map(|&offset| i32::try_from(offset).expect("offset <= data_len <= i32::MAX"))
        .collect();
    Ok(OffsetBuffer::new(ScalarBuffer::from(offsets)))
}

fn u32_offsets_to_i64(byte_offsets: &[u32]) -> OffsetBuffer<i64> {
    assert_eq!(
        byte_offsets.first().copied(),
        Some(0),
        "decoded offsets start at 0"
    );
    let offsets: Vec<i64> = byte_offsets
        .iter()
        .map(|&offset| i64::from(offset))
        .collect();
    OffsetBuffer::new(ScalarBuffer::from(offsets))
}

#[cfg(test)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_schema::ArrowError;
    use frse::{AnchorMode, CodecScratch, EncodeOptions};

    use super::*;

    fn sample_nullable_strings() -> Vec<Option<String>> {
        (0..120usize)
            .map(|row_index| match row_index % 7 {
                0 => None,
                1 => Some(String::new()),
                2 => Some("short".to_string()),
                _ => Some(format!(
                    "https://arrow.example.org/v1/partition={:02}/item_{row_index:04}",
                    row_index % 5
                )),
            })
            .collect()
    }

    fn assert_string_views_match(views: &StringViewArray, expected: &[Option<&str>]) {
        assert_eq!(views.len(), expected.len());
        for (index, &expected_value) in expected.iter().enumerate() {
            assert_eq!(views.is_valid(index), expected_value.is_some());
            if let Some(expected_string) = expected_value {
                assert_eq!(views.value(index), expected_string);
            }
        }
    }

    /// Nullable `StringArray` roundtrip across unaligned and byte-aligned sliced `NullBuffer`
    /// offsets, `LargeStringArray`/`StringViewArray` decodes, and `range_to_*`/`take_to_*`.
    #[test]
    fn string_array_sliced_nulls_range_and_take_roundtrip() {
        let codec = FrseCodec::default();
        let base_values = sample_nullable_strings();
        let full_strings = StringArray::from(base_values.clone());
        let sliced_strings = full_strings.slice(5, 100);
        let block = codec.encode_arrow(&sliced_strings).unwrap();

        let expected: Vec<Option<&str>> =
            base_values[5..105].iter().map(Option::as_deref).collect();
        let decoded_strings = block.to_string_array().unwrap();
        let decoded_large = block.to_large_string_array().unwrap();
        let decoded_views = block.to_string_view_array().unwrap();
        assert_eq!(decoded_strings.len(), 100);
        assert_string_views_match(&decoded_views, &expected);
        assert!(decoded_strings.iter().eq(expected.iter().copied()));
        assert!(decoded_large.iter().eq(expected.iter().copied()));

        // A byte-aligned offset borrows the null bitmap, whose last byte carries bits past the
        // slice.
        let aligned_strings = full_strings.slice(8, 100);
        let aligned_block = codec.encode_arrow(&aligned_strings).unwrap();
        assert!(
            aligned_block
                .to_string_array()
                .unwrap()
                .iter()
                .eq(aligned_strings.iter())
        );

        let range_expected = &expected[7..53];
        let range_strings = block.range_to_string_array(7..53).unwrap();
        let range_views = block.range_to_string_view_array(7..53).unwrap();
        assert!(range_strings.iter().eq(range_expected.iter().copied()));
        assert_string_views_match(&range_views, range_expected);

        let take_indices = [99u32, 0, 2, 7, 2, 50];
        let take_expected: Vec<Option<&str>> = take_indices
            .iter()
            .map(|&index| expected[index as usize])
            .collect();
        let taken_strings = block.take_to_string_array(&take_indices).unwrap();
        let taken_views = block.take_to_string_view_array(&take_indices).unwrap();
        assert!(taken_strings.iter().eq(take_expected.iter().copied()));
        assert_string_views_match(&taken_views, &take_expected);
    }

    /// `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, and `BinaryViewArray` roundtrip,
    /// including non-UTF-8 bytes (accepted by binary decoders, rejected by string decoders).
    #[test]
    fn large_string_and_binary_arrays_roundtrip() {
        let codec = FrseCodec::default();
        let large_input = LargeStringArray::from(sample_nullable_strings());
        let large_block = codec.encode_arrow(&large_input).unwrap();
        assert_eq!(large_block.to_large_string_array().unwrap(), large_input);

        let binary_values: Vec<Option<&[u8]>> = vec![
            Some(&[0xFF, 0xFE, 0x00, 0x80]),
            None,
            Some(b"valid_ascii_and_more_than_12_bytes"),
            Some(b""),
        ];
        let binary_input = BinaryArray::from(binary_values.clone());
        let binary_block = codec.encode_arrow(&binary_input).unwrap();
        assert!(matches!(
            binary_block.to_string_array(),
            Err(FrseArrowError::Arrow(_))
        ));
        assert!(matches!(
            binary_block.to_string_view_array(),
            Err(FrseArrowError::Arrow(_))
        ));
        assert_eq!(binary_block.to_binary_array().unwrap(), binary_input);
        let binary_views = binary_block.to_binary_view_array().unwrap();
        assert!(binary_views.iter().eq(binary_values.iter().copied()));

        let large_binary_input = LargeBinaryArray::from(binary_values);
        let large_binary_block = codec.encode_arrow(&large_binary_input).unwrap();
        assert_eq!(
            large_binary_block.to_large_binary_array().unwrap(),
            large_binary_input
        );
    }

    /// `WholeDictionary` blocks export `DictionaryArray<UInt32Type>` directly and build
    /// `StringViewArray` (full, range, take) against one shared dictionary buffer.
    #[test]
    fn whole_dictionary_exports_dictionary_and_view_arrays() {
        let codec = FrseCodec::default();
        let mut values: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
        for row_index in 0..136usize {
            values.push(match row_index % 10 {
                0 => None,
                1 | 2 => Some("region_us_east_1_primary"),
                3 | 4 => Some("region_eu_west_1_secondary"),
                _ => Some("short"),
            });
        }
        let block = codec
            .encode_arrow(&StringArray::from(values.clone()))
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);

        let dict_array = block
            .to_dictionary_array()
            .unwrap()
            .expect("WholeDictionary exports DictionaryArray");
        let dict_strings = dict_array.values().as_string::<i32>();
        let views = block.to_string_view_array().unwrap();
        assert_eq!(
            views.data_buffers()[0].len(),
            block.as_whole_dictionary().unwrap().dictionary_data().len()
        );
        for (row_index, &expected) in values.iter().enumerate() {
            assert_eq!(dict_array.is_valid(row_index), expected.is_some());
            if let Some(expected_string) = expected {
                let key = dict_array.keys().value(row_index) as usize;
                assert_eq!(dict_strings.value(key), expected_string);
            }
        }
        assert_string_views_match(&views, &values);

        let range_views = block.range_to_string_view_array(60..140).unwrap();
        assert_string_views_match(&range_views, &values[60..140]);

        let take_indices = [199u32, 0, 64, 65, 64];
        let take_expected: Vec<Option<&str>> = take_indices
            .iter()
            .map(|&index| values[index as usize])
            .collect();
        let take_views = block.take_to_string_view_array(&take_indices).unwrap();
        assert_string_views_match(&take_views, &take_expected);
    }

    /// Unaligned `range_to_string_view_array` across Constant/Sparse/Packed/tail mini-blocks and
    /// non-UTF-8 `to_binary_view_array` on `WholeDictionary`.
    #[test]
    fn whole_dictionary_unaligned_range_views_match_across_mini_blocks() {
        let codec = FrseCodec::default();
        let mut vals: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
        vals.extend((0..64).map(|l| match l {
            5 => None,
            17 => Some("inline_val"),
            61 => Some("region_eu_west_1_secondary"),
            _ => Some("region_ap_south_1_tertiary"),
        }));
        let pool = [
            None,
            Some("short"),
            Some("region_us_east_1_primary"),
            Some("region_eu_west_1_secondary"),
            Some("region_ap_south_1_tertiary"),
            Some("inline_val"),
        ];
        vals.extend((0..72).map(|i| pool[i % pool.len()]));
        let block = codec
            .encode_arrow(&StringArray::from(vals.clone()))
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
        for r in [0u32..0, 1..135, 63..129, 65..66, 64..128, 63..200, 191..200] {
            let views = block.range_to_string_view_array(r.clone()).unwrap();
            assert_string_views_match(&views, &vals[r.start as usize..r.end as usize]);
        }

        let bin_vals: Vec<Option<&[u8]>> = vals
            .iter()
            .enumerate()
            .map(|(i, o)| {
                o.map(|s| {
                    if i % 13 == 0 {
                        &[0xFF, 0x00, 0xFE, 0x80][..]
                    } else {
                        s.as_bytes()
                    }
                })
            })
            .collect();
        let bin_block = codec
            .encode_arrow(&BinaryArray::from(bin_vals.clone()))
            .unwrap();
        assert_eq!(bin_block.anchor_mode(), AnchorMode::WholeDictionary);
        assert!(
            bin_block
                .to_binary_view_array()
                .unwrap()
                .iter()
                .eq(bin_vals)
        );
    }

    /// Boundary transitions: empty arrays, all-NULL arrays, the 12-byte vs. 13-byte Arrow view
    /// inline cutoff, `encode_arrow_with_options`, and out-of-bounds range/take errors on both
    /// `WholeDictionary` and `Framed` layouts.
    #[test]
    fn empty_all_null_inline_cutoff_and_bounds_transitions() {
        let codec = FrseCodec::default();
        let mut scratch = CodecScratch::new();

        // Empty array (0 rows) and empty range/take.
        let empty = StringArray::from(Vec::<Option<&str>>::new());
        let empty_block = codec
            .encode_arrow_with_options(&empty, EncodeOptions::new().with_scratch(&mut scratch))
            .unwrap();
        assert_eq!(empty_block.to_string_array().unwrap().len(), 0);
        assert_eq!(empty_block.to_large_string_array().unwrap().len(), 0);
        assert_eq!(empty_block.to_binary_array().unwrap().len(), 0);
        assert_eq!(empty_block.to_large_binary_array().unwrap().len(), 0);
        assert_eq!(empty_block.to_binary_view_array().unwrap().len(), 0);
        let empty_views = empty_block.to_string_view_array().unwrap();
        assert_eq!(empty_views.len(), 0);
        assert!(empty_views.data_buffers().is_empty());
        assert_eq!(empty_block.range_to_string_array(0..0).unwrap().len(), 0);
        assert_eq!(empty_block.take_to_string_view_array(&[]).unwrap().len(), 0);

        // All-NULL array and 12-byte (inline) vs. 13-byte (buffer-backed) view cutoff.
        let all_null = StringArray::from(vec![Option::<&str>::None; 16]);
        let null_block = codec.encode_arrow(&all_null).unwrap();
        assert_eq!(null_block.to_string_array().unwrap(), all_null);
        assert!(
            null_block
                .to_string_view_array()
                .unwrap()
                .data_buffers()
                .is_empty()
        );

        let cutoff_values = [Some("123456789012"), Some("1234567890123")];
        let cutoff_block = codec
            .encode_arrow(&StringArray::from(cutoff_values.to_vec()))
            .unwrap();
        let cutoff_views = cutoff_block.to_string_view_array().unwrap();
        assert_string_views_match(&cutoff_views, &cutoff_values);
        assert_eq!(cutoff_views.data_buffers().len(), 1);
        assert!(cutoff_block.to_dictionary_array().unwrap().is_none());

        // Out-of-bounds take on WholeDictionary and Framed blocks.
        let dict_block = codec
            .encode_arrow(&StringArray::from(vec!["same_long_value"; 64]))
            .unwrap();
        assert_eq!(dict_block.anchor_mode(), AnchorMode::WholeDictionary);
        let err = dict_block
            .take_to_string_view_array(&[64])
            .expect_err("index at row_count must be rejected");
        assert!(matches!(
            err,
            FrseArrowError::Codec(CodecError::Row(RowError::IdOutOfBounds { id: 64 }))
        ));
    }

    /// Non-UTF-8 bytes decoded into a `Utf8` array are Arrow's rejection, not an encoder-input
    /// error: every string conversion hands back Arrow's own error as the source (P1.20).
    #[test]
    fn non_utf8_string_decode_reports_the_arrow_error_as_its_source() {
        let invalid: &[u8] = &[0xFF, 0xFE, 0x00, 0x80];
        let values: Vec<Option<&[u8]>> = (0..200usize)
            .map(|row_index| match row_index % 3 {
                0 => Some(invalid),
                1 => None,
                _ => Some(b"valid_ascii_and_more_than_12_bytes".as_slice()),
            })
            .collect();
        let codec = FrseCodec::default();
        let whole_dictionary_block = codec.encode_arrow(&BinaryArray::from(values)).unwrap();
        assert_eq!(
            whole_dictionary_block.anchor_mode(),
            AnchorMode::WholeDictionary
        );
        let framed_block = codec
            .encode_arrow(&BinaryArray::from(vec![Some(invalid), None]))
            .unwrap();
        assert_ne!(framed_block.anchor_mode(), AnchorMode::WholeDictionary);

        for block in [&whole_dictionary_block, &framed_block] {
            let results = [
                block.to_string_array().map(|_| ()),
                block.to_large_string_array().map(|_| ()),
                block.to_string_view_array().map(|_| ()),
                block.range_to_string_array(0..2).map(|_| ()),
                block.range_to_string_view_array(0..2).map(|_| ()),
                block.take_to_string_array(&[0]).map(|_| ()),
                block.take_to_string_view_array(&[0]).map(|_| ()),
            ];
            for result in results {
                let err = result.expect_err("non-UTF-8 bytes cannot form a Utf8 array");
                assert!(matches!(
                    err,
                    FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_))
                ));
                let source = std::error::Error::source(&err).expect("Arrow error is the source");
                assert!(source.is::<ArrowError>());
            }
        }
        let err = whole_dictionary_block
            .to_dictionary_array()
            .expect_err("non-UTF-8 dictionary values cannot form a Utf8 array");
        assert!(matches!(err, FrseArrowError::Arrow(_)));
    }

    /// All-inline (`<= 12B`) `WholeDictionary` and `Framed` views retain zero data buffers.
    #[test]
    fn all_inline_views_retain_no_data_buffers() {
        let codec = FrseCodec::default();
        let dict_vals: Vec<Option<&str>> = (0..256)
            .map(|i| {
                [
                    None,
                    Some(""),
                    Some("abc"),
                    Some("123456789012"),
                    Some("short_val"),
                ][i % 5]
            })
            .collect();
        let dict_b = codec
            .encode_arrow(&StringArray::from(dict_vals.clone()))
            .unwrap();
        assert_eq!(dict_b.anchor_mode(), AnchorMode::WholeDictionary);
        let framed_owned: Vec<Option<String>> = (0..64)
            .map(|i| (i % 9 != 0).then(|| format!("row_{i:08}")))
            .collect();
        let framed_vals: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
        let framed_b = codec
            .encode_arrow(&StringArray::from(framed_owned.clone()))
            .unwrap();
        assert_ne!(framed_b.anchor_mode(), AnchorMode::WholeDictionary);
        for (b, exp) in [(&dict_b, &dict_vals), (&framed_b, &framed_vals)] {
            let full = b.to_string_view_array().unwrap();
            assert_string_views_match(&full, exp);
            assert!(full.data_buffers().is_empty());
            assert!(b.to_binary_view_array().unwrap().data_buffers().is_empty());
            let rng = b.range_to_string_view_array(5..25).unwrap();
            assert_string_views_match(&rng, &exp[5..25]);
            assert!(rng.data_buffers().is_empty());
            let tk = b.take_to_string_view_array(&[0, 3, 12, 24, 3]).unwrap();
            assert_string_views_match(&tk, &[exp[0], exp[3], exp[12], exp[24], exp[3]]);
            assert!(tk.data_buffers().is_empty());
            assert!(
                b.range_to_string_view_array(10..10)
                    .unwrap()
                    .data_buffers()
                    .is_empty()
            );
            assert!(
                b.take_to_string_view_array(&[])
                    .unwrap()
                    .data_buffers()
                    .is_empty()
            );
        }
    }

    /// Small `range` and `take` selections on a large `WholeDictionary` compact referenced bytes
    /// (or retain zero buffers when all selected rows fit inline) and check bounds.
    #[test]
    fn small_whole_dictionary_range_and_take_compact_buffers() {
        let codec = FrseCodec::default();
        let big_owned: Vec<Option<String>> = (0..512)
            .map(|i| match i {
                2 => None,
                3 | 4 => Some("tiny_inline".into()),
                _ => Some(format!(
                    "https://storage.example.org/warehouse/tenant_{:03}/payload_{:03}",
                    i % 64,
                    i % 64
                )),
            })
            .collect();
        let big_exp: Vec<Option<&str>> = big_owned.iter().map(Option::as_deref).collect();
        let big_b = codec
            .encode_arrow(&StringArray::from(big_exp.clone()))
            .unwrap();
        assert_eq!(big_b.anchor_mode(), AnchorMode::WholeDictionary);
        let full_dict_bytes = big_b.as_whole_dictionary().unwrap().dictionary_data().len();

        let sr = big_b.range_to_string_view_array(0..6).unwrap();
        assert_string_views_match(&sr, &big_exp[0..6]);
        assert!(sr.data_buffers().len() == 1 && sr.data_buffers()[0].len() < full_dict_bytes);
        assert!(
            big_b
                .range_to_string_view_array(3..5)
                .unwrap()
                .data_buffers()
                .is_empty()
        );

        let st = big_b
            .take_to_string_view_array(&[10, 2, 3, 10, 63])
            .unwrap();
        assert_string_views_match(
            &st,
            &[
                big_exp[10],
                big_exp[2],
                big_exp[3],
                big_exp[10],
                big_exp[63],
            ],
        );
        assert!(st.data_buffers().len() == 1 && st.data_buffers()[0].len() < full_dict_bytes);
        assert!(
            big_b
                .take_to_string_view_array(&[3, 4])
                .unwrap()
                .data_buffers()
                .is_empty()
        );
        assert!(
            big_b
                .range_to_string_view_array(5..5)
                .unwrap()
                .data_buffers()
                .is_empty()
        );
        assert!(
            big_b
                .take_to_string_view_array(&[])
                .unwrap()
                .data_buffers()
                .is_empty()
        );
        let oob = big_b.row_count();
        assert!(matches!(
            big_b.take_to_string_view_array(&[0, oob]),
            Err(FrseArrowError::Codec(CodecError::Row(RowError::IdOutOfBounds { id }))) if id == oob
        ));
    }

    /// Non-nullable `WholeDictionary` and `Framed` range/take preserve `nulls() == None` & bounds.
    #[test]
    fn non_nullable_range_and_take_skip_validity_and_preserve_bounds_checks() {
        let codec = FrseCodec::default();
        let nn_dict: Vec<String> = (0..128)
            .map(|i| format!("category_value_{:02}_long_enough", i % 4))
            .collect();
        let nn_framed: Vec<String> = (0..128)
            .map(|i| format!("https://example.org/item/{i:04}/payload_bytes"))
            .collect();
        for (owned, expect_dict) in [(&nn_dict, true), (&nn_framed, false)] {
            let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
            let blk = codec
                .encode_arrow(&StringArray::from(refs.clone()))
                .unwrap();
            assert_eq!(
                blk.anchor_mode() == AnchorMode::WholeDictionary,
                expect_dict
            );
            assert!(!blk.has_nulls());
            let n = blk.row_count();
            let rs = blk.range_to_string_array(10..42).unwrap();
            let rv = blk.range_to_string_view_array(10..42).unwrap();
            assert!(rs.nulls().is_none() && rv.nulls().is_none());
            assert_eq!(rs, StringArray::from(refs[10..42].to_vec()));
            let ids = [n - 1, 0, 17, 63, 17, 120];
            let ts = blk.take_to_string_array(&ids).unwrap();
            let tv = blk.take_to_string_view_array(&ids).unwrap();
            assert!(ts.nulls().is_none() && tv.nulls().is_none());
            assert_eq!(
                ts,
                StringArray::from(ids.iter().map(|&i| refs[i as usize]).collect::<Vec<_>>())
            );
            assert!(matches!(
                blk.range_to_string_array(0..n + 1),
                Err(FrseArrowError::Codec(CodecError::Row(
                    RowError::RangeOutOfBounds { .. }
                )))
            ));
            assert!(matches!(
                blk.range_to_string_view_array(Range { start: 10, end: 5 }),
                Err(FrseArrowError::Codec(CodecError::Row(
                    RowError::RangeOutOfBounds { .. }
                )))
            ));
            assert!(matches!(
                blk.take_to_string_array(&[0, n]),
                Err(FrseArrowError::Codec(CodecError::Row(RowError::IdOutOfBounds { id }))) if id == n
            ));
        }
    }

    /// Single-pass UTF-8 validation accepts multibyte UTF-8 and rejects invalid UTF-8 and split
    /// multibyte codepoints across `WholeDictionary` (full & compacted) and `Framed` blocks.
    #[test]
    fn string_view_utf8_accepts_multibyte_and_rejects_split_codepoints() {
        let codec = FrseCodec::default();
        let pool = [
            Some("café"),
            Some("🦀rust"),
            Some("héllo_wörld_🦀_payload"),
            Some("日本語テキスト_payload"),
            None,
            Some("résumé_out_of_line_a"),
            Some("naïve_out_of_line_b"),
            Some("über_out_of_line_c"),
        ];
        let dict_vals: Vec<Option<&str>> = (0..128).map(|i| pool[i % 8]).collect();
        let framed_owned: Vec<Option<String>> = (0..16)
            .map(|i| (i % 5 != 0).then(|| format!("café_🦀_row_{i:04}_payload")))
            .collect();
        let framed_vals: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
        for (vals, is_dict) in [(&dict_vals, true), (&framed_vals, false)] {
            let b = codec
                .encode_arrow(&StringArray::from(vals.clone()))
                .unwrap();
            assert_eq!(b.anchor_mode() == AnchorMode::WholeDictionary, is_dict);
            assert_string_views_match(&b.to_string_view_array().unwrap(), vals);
            assert_string_views_match(&b.range_to_string_view_array(0..3).unwrap(), &vals[0..3]);
            assert_string_views_match(
                &b.take_to_string_view_array(&[0, 2, 4]).unwrap(),
                &[vals[0], vals[2], vals[4]],
            );
        }
        // `[0xC3], [0xA9]` concatenates to valid UTF-8 ("é"), so only `is_char_boundary` rejects it.
        let split_framed = codec
            .encode_arrow(&BinaryArray::from(vec![
                Some(&[0xC3u8][..]),
                Some(&[0xA9][..]),
            ]))
            .unwrap();
        let split_dict_rows: Vec<&[u8]> = (0..128)
            .map(|i| match i % 8 {
                0 => &[0xC3u8][..],
                1 => &[0xA9u8][..],
                2 => &[0xFFu8][..],
                k => pool[k].unwrap_or("valid_fallback_payload").as_bytes(),
            })
            .collect();
        let split_dict = codec
            .encode_arrow(&BinaryArray::from(split_dict_rows))
            .unwrap();
        assert_ne!(split_framed.anchor_mode(), AnchorMode::WholeDictionary);
        assert_eq!(split_dict.anchor_mode(), AnchorMode::WholeDictionary);
        for b in [&split_framed, &split_dict] {
            for r in [
                b.to_string_view_array().map(|_| ()),
                b.range_to_string_view_array(0..2).map(|_| ()),
                b.take_to_string_view_array(&[0, 1]).map(|_| ()),
            ] {
                assert!(matches!(
                    r,
                    Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
                ));
            }
        }
    }
}
