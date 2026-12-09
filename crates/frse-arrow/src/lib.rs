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

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` (such as
    /// one produced by [`frse::BlockFilter`]) into an Arrow [`BinaryArray`], without allocating an
    /// intermediate `Vec<u32>` index list.
    ///
    /// Bits past `self.row_count()` and trailing words past `ceil(row_count / 64)` are ignored.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`]
    /// ([`RowError::BufferTooSmall`]) if `mask` has fewer than `ceil(row_count / 64)` words, or
    /// [`CodecError::OffsetOverflow`] if decoded bytes exceed `i32::MAX`.
    fn mask_to_binary_array(&self, mask: &[u64]) -> Result<BinaryArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`StringArray`], validating UTF-8 with SIMD acceleration and without allocating an
    /// intermediate `Vec<u32>` index list.
    ///
    /// Bits past `self.row_count()` and trailing words past `ceil(row_count / 64)` are ignored.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`]
    /// ([`RowError::BufferTooSmall`]) or [`CodecError::OffsetOverflow`], or
    /// [`FrseArrowError::Arrow`] if decoded bytes are not valid UTF-8.
    fn mask_to_string_array(&self, mask: &[u64]) -> Result<StringArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`BinaryViewArray`]. For `WholeDictionary`, views reference the deduplicated
    /// dictionary (or a compacted buffer for small selections) without expanding row bytes.
    ///
    /// Bits past `self.row_count()` and trailing words past `ceil(row_count / 64)` are ignored.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`]
    /// ([`RowError::BufferTooSmall`]) or [`CodecError::OffsetOverflow`].
    fn mask_to_binary_view_array(&self, mask: &[u64]) -> Result<BinaryViewArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`StringViewArray`]. For `WholeDictionary`, views reference the deduplicated
    /// dictionary (or a compacted buffer for small selections) without expanding row bytes.
    ///
    /// Bits past `self.row_count()` and trailing words past `ceil(row_count / 64)` are ignored.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`]
    /// ([`RowError::BufferTooSmall`]) or [`CodecError::OffsetOverflow`], or
    /// [`FrseArrowError::Arrow`] if decoded bytes are not valid UTF-8.
    fn mask_to_string_view_array(&self, mask: &[u64]) -> Result<StringViewArray, FrseArrowError>;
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
        validate_utf8_with_offsets(export.dictionary_data(), export.dictionary_offsets())?;
        let values = new_validated_byte_array::<Utf8Type>(
            u32_offsets_to_i32_slice(
                export.dictionary_offsets(),
                export.dictionary_data().len(),
                "WholeDictionary dictionary data exceeds i32::MAX",
            )?,
            Buffer::from_slice_ref(export.dictionary_data()),
            None,
        );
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
        // `whole_dictionary_range_views` and the zero-payload path index the range directly, so
        // check bounds first.
        if range.start > range.end || range.end > self.row_count() {
            return Err(RowError::RangeOutOfBounds {
                start: range.start,
                end: range.end,
            }
            .into());
        }
        let (raw_views, buffers) = if is_zero_payload(self) {
            (vec![0u128; range.len()], Vec::new())
        } else if let Some(export) = self.as_whole_dictionary() {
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
        let (raw_views, buffers) = if is_zero_payload(self) {
            for &row_id in indices {
                if row_id >= self.row_count() {
                    return Err(RowError::IdOutOfBounds { id: row_id }.into());
                }
            }
            (vec![0u128; indices.len()], Vec::new())
        } else if let Some(export) = self.as_whole_dictionary() {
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

    fn mask_to_binary_array(&self, mask: &[u64]) -> Result<BinaryArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode().mask(mask, &mut data, &mut byte_offsets)?;
        let selected_rows = byte_offsets.len() - 1;
        let offset_buffer =
            u32_offsets_to_i32_owned(byte_offsets, data.len(), BINARY_OFFSET_OVERFLOW_DETAIL)?;
        let nulls = if self.has_nulls() && selected_rows > 0 {
            exported_nulls(selected_rows, |validity_bytes| {
                self.decode().validity_mask(mask, validity_bytes)
            })?
        } else {
            None
        };
        Ok(BinaryArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn mask_to_string_array(&self, mask: &[u64]) -> Result<StringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode().mask(mask, &mut data, &mut byte_offsets)?;
        let selected_rows = byte_offsets.len() - 1;
        let nulls = if self.has_nulls() && selected_rows > 0 {
            exported_nulls(selected_rows, |validity_bytes| {
                self.decode().validity_mask(mask, validity_bytes)
            })?
        } else {
            None
        };
        finish_selected_string_array(self, data, byte_offsets, nulls)
    }

    fn mask_to_binary_view_array(&self, mask: &[u64]) -> Result<BinaryViewArray, FrseArrowError> {
        mask_to_byte_view_array::<arrow_array::types::BinaryViewType, false>(self, mask)
    }

    fn mask_to_string_view_array(&self, mask: &[u64]) -> Result<StringViewArray, FrseArrowError> {
        mask_to_byte_view_array::<arrow_array::types::StringViewType, true>(self, mask)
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

/// Bits per 64-bit selection-mask word.
const BITMAP_WORD_BITS: usize = 64;

/// High-bit mask covering the 12 inline value bytes (`bytes[4..16]`) of an Arrow ByteView `u128`.
/// When `(view & INLINE_NON_ASCII_MASK) == 0`, every inline byte is pure ASCII (`< 0x80`).
const INLINE_NON_ASCII_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;

/// Sentinel key in [`CompactedViewCache`] representing an empty slot.
const CACHE_EMPTY_KEY: u32 = u32::MAX;

/// Multiplicative Fibonacci hash constant (`floor(2^32 / phi)`) for 32-bit dictionary IDs.
const FIBONACCI_HASH_32: u32 = 0x9E37_79B9;

/// Maximum set bits in a 64-row mask word for which direct `id_at` lookups beat unpacking the
/// entire 64-row `WholeDictionary` mini-block.
const SPARSE_MASK_WORD_BITS_MAX: u32 = 8;

/// Returns `true` in `O(1)` when every row in `block` is either `NULL` or `""` (zero payload
/// bytes), without triggering lazy `WholeDictionary` group offset initialization.
#[inline]
fn is_zero_payload(block: &FrseBlock) -> bool {
    if let Some(export) = block.as_whole_dictionary() {
        export.dictionary_data().is_empty()
    } else {
        block.total_raw_bytes() == 0
    }
}

#[inline]
const fn word_tail_mask(count: usize) -> u64 {
    if count >= BITMAP_WORD_BITS {
        u64::MAX
    } else {
        (1u64 << count) - 1
    }
}

fn validate_and_count_mask(mask: &[u64], row_count: usize) -> Result<usize, FrseArrowError> {
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    if mask.len() < word_count {
        return Err(RowError::BufferTooSmall {
            required: word_count as u64,
        }
        .into());
    }
    let mut selected = 0usize;
    for (word_index, &raw_word) in mask.iter().take(word_count).enumerate() {
        let count = (row_count - word_index * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
        selected += (raw_word & word_tail_mask(count)).count_ones() as usize;
    }
    Ok(selected)
}

fn mask_to_byte_view_array<T: arrow_array::types::ByteViewType, const VALIDATE_UTF8: bool>(
    block: &FrseBlock,
    mask: &[u64],
) -> Result<arrow_array::GenericByteViewArray<T>, FrseArrowError> {
    let selected_rows = validate_and_count_mask(mask, block.row_count() as usize)?;
    if selected_rows == 0 {
        return Ok(new_validated_byte_view_array::<T>(
            Vec::new(),
            Vec::new(),
            None,
        ));
    }
    let (raw_views, buffers) = if is_zero_payload(block) {
        (vec![0u128; selected_rows], Vec::new())
    } else if let Some(export) = block.as_whole_dictionary() {
        whole_dictionary_mask_views::<VALIDATE_UTF8>(&export, mask, selected_rows)?
    } else {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        block.decode().mask(mask, &mut data, &mut byte_offsets)?;
        flat_views::<VALIDATE_UTF8>(data, &byte_offsets)?
    };
    let nulls = if block.has_nulls() {
        exported_nulls(selected_rows, |validity_bytes| {
            block.decode().validity_mask(mask, validity_bytes)
        })?
    } else {
        None
    };
    Ok(new_validated_byte_view_array::<T>(
        raw_views, buffers, nulls,
    ))
}

/// Validate that `bytes` is valid UTF-8 (SIMD-accelerated via `simdutf8`) and every offset in
/// `offsets` lands on a UTF-8 char boundary, in a single pass over `bytes` plus an
/// `O(offsets.len())` boundary check.
fn validate_utf8_with_offsets(bytes: &[u8], offsets: &[u32]) -> Result<(), FrseArrowError> {
    if bytes.is_empty() && offsets.last().copied().unwrap_or(0) == 0 {
        return Ok(());
    }
    simdutf8::basic::from_utf8(bytes)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    for &offset in offsets {
        let idx = offset as usize;
        let is_boundary =
            idx == bytes.len() || bytes.get(idx).is_some_and(|&byte| (byte & 0xC0) != 0x80);
        if !is_boundary {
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
    simdutf8::basic::from_utf8(bytes)
        .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
    Ok(())
}

/// Build a `StringViewArray` or `BinaryViewArray` from views and buffers already validated by
/// this module (`VALIDATE_UTF8 = true` for `StringViewType`).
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
    // SAFETY: `raw_views` and `buffers` were built by this module's view builders: inline views
    // are <= 12B with zeroed trailing bytes, out-of-line views reference `buffers[0]` in-bounds
    // with matching 4B prefixes, `StringViewType` bytes were UTF-8 validated, and `nulls.len()`
    // was just asserted to match `raw_views.len()`.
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
    if is_zero_payload(block) {
        return Ok((vec![0u128; block.row_count() as usize], Vec::new()));
    }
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

/// Lightweight open-addressed cache mapping out-of-line `dictionary_id -> raw_views index`
/// during `WholeDictionary` view compaction, avoiding SipHash and 16B-aligned value slots.
struct CompactedViewCache {
    slots: Vec<(u32, u32)>,
    shift: u32,
}

impl CompactedViewCache {
    fn new(max_entries: usize) -> Self {
        let cap = max_entries
            .saturating_mul(2)
            .next_power_of_two()
            .clamp(16, 1 << 30);
        Self {
            slots: vec![(CACHE_EMPTY_KEY, 0); cap],
            shift: 32 - cap.trailing_zeros(),
        }
    }

    #[inline]
    fn mask(&self) -> usize {
        self.slots.len() - 1
    }

    #[inline]
    fn lookup(&self, key: u32) -> Option<usize> {
        let mask = self.mask();
        let mut slot = (key.wrapping_mul(FIBONACCI_HASH_32) >> self.shift) as usize;
        loop {
            let (stored_key, view_pos) = self.slots[slot];
            if stored_key == key {
                return Some(view_pos as usize);
            }
            if stored_key == CACHE_EMPTY_KEY {
                return None;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u32, view_pos: u32) {
        let mask = self.mask();
        let mut slot = (key.wrapping_mul(FIBONACCI_HASH_32) >> self.shift) as usize;
        loop {
            if self.slots[slot].0 == CACHE_EMPTY_KEY {
                self.slots[slot] = (key, view_pos);
                return;
            }
            slot = (slot + 1) & mask;
        }
    }
}

#[inline]
fn push_compacted_dictionary_view<const VALIDATE_UTF8: bool>(
    dictionary_data: &[u8],
    dictionary_offsets: &[u32],
    dictionary_id: u32,
    seen_views: &mut Option<CompactedViewCache>,
    raw_views: &mut Vec<u128>,
    out_of_line_data: &mut Vec<u8>,
) -> Result<(), FrseArrowError> {
    let entry_index = dictionary_id as usize;
    let start = dictionary_offsets[entry_index] as usize;
    let end = dictionary_offsets[entry_index + 1] as usize;
    let bytes = &dictionary_data[start..end];
    if bytes.is_empty() {
        raw_views.push(0);
        return Ok(());
    }
    if bytes.len() <= VIEW_INLINE_LEN_MAX {
        let view = encode_inline_byte_view(bytes);
        if VALIDATE_UTF8 && (view & INLINE_NON_ASCII_MASK) != 0 {
            validate_utf8_slice(bytes)?;
        }
        raw_views.push(view);
        return Ok(());
    }
    if let Some(cache) = seen_views.as_ref()
        && let Some(view_pos) = cache.lookup(dictionary_id)
    {
        raw_views.push(raw_views[view_pos]);
        return Ok(());
    }
    // Checking that every appended out-of-line entry begins on a non-continuation byte lets us
    // validate the entire compacted buffer once in bulk via `simdutf8` after the loop.
    if VALIDATE_UTF8 && (bytes[0] & 0xC0) == 0x80 {
        return Err(ArrowError::InvalidArgumentError(
            "invalid utf-8: dictionary entry begins with a UTF-8 continuation byte".to_string(),
        )
        .into());
    }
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
    let len = u32::try_from(bytes.len()).expect("dictionary entry length is bounded by i32::MAX");
    out_of_line_data.extend_from_slice(bytes);
    let view = encode_out_of_line_byte_view(bytes, offset, len);
    if let Some(cache) = seen_views.as_mut() {
        let view_pos = u32::try_from(raw_views.len())
            .expect("selected view count is bounded by block row_count (u32)");
        cache.insert(dictionary_id, view_pos);
    }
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

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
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

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        let mut id_chunk = [0u32; 1024];
        let mut row_offset = self.range.start;
        while row_offset < self.range.end {
            let next_boundary = if (row_offset & 63) != 0 {
                (row_offset & !63).saturating_add(64)
            } else {
                row_offset.saturating_add(1024)
            };
            let chunk_end = next_boundary.min(self.range.end);
            let chunk_len = (chunk_end - row_offset) as usize;
            self.export
                .unpack_ids_range(row_offset..chunk_end, &mut id_chunk[..chunk_len])?;
            raw_views.extend(
                id_chunk[..chunk_len]
                    .iter()
                    .map(|&dictionary_id| dictionary_views[dictionary_id as usize]),
            );
            row_offset = chunk_end;
        }
        Ok(())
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

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        for &row_index in self.indices {
            let dictionary_id = self.export.id_at(row_index)?;
            raw_views.push(dictionary_views[dictionary_id as usize]);
        }
        Ok(())
    }
}

struct DictionaryIdMask<'a> {
    export: &'a WholeDictionaryExport<'a>,
    mask: &'a [u64],
}

impl DictionaryIdSource for DictionaryIdMask<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        let row_count = self.export.row_count() as usize;
        let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
        let mut group_ids = [0u32; BITMAP_WORD_BITS];
        for (word_index, &raw_word) in self.mask.iter().take(word_count).enumerate() {
            let base_row = word_index * BITMAP_WORD_BITS;
            let group_len = (row_count - base_row).min(BITMAP_WORD_BITS);
            let mut active = raw_word & word_tail_mask(group_len);
            if active == 0 {
                continue;
            }
            if active.count_ones() <= SPARSE_MASK_WORD_BITS_MAX {
                while active != 0 {
                    let bit = active.trailing_zeros();
                    active &= active - 1;
                    let row_id = u32::try_from(base_row).expect("row index fits in u32") + bit;
                    visit(self.export.id_at(row_id)?)?;
                }
            } else {
                let start = u32::try_from(base_row).expect("row index fits in u32");
                let end = start + u32::try_from(group_len).expect("group_len <= 64");
                self.export
                    .unpack_ids_range(start..end, &mut group_ids[..group_len])?;
                while active != 0 {
                    let bit = active.trailing_zeros() as usize;
                    active &= active - 1;
                    visit(group_ids[bit])?;
                }
            }
        }
        Ok(())
    }

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        self.for_each_id(|dictionary_id| {
            raw_views.push(dictionary_views[dictionary_id as usize]);
            Ok(())
        })
    }
}

/// Shared view builder for `WholeDictionary` range, take, and mask selections, deduplicating
/// compacted out-of-line entries with a fast open-addressed cache and bulk `simdutf8` validation.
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
        let mut seen_views = (selected_len > 2)
            .then(|| CompactedViewCache::new(selected_len.min(export.dictionary_count() as usize)));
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
        if VALIDATE_UTF8 && !out_of_line_data.is_empty() {
            validate_utf8_slice(&out_of_line_data)?;
        }
        let buffers = if out_of_line_data.is_empty() {
            Vec::new()
        } else {
            vec![Buffer::from_vec(out_of_line_data)]
        };
        return Ok((raw_views, buffers));
    }
    let (dictionary_views, buffers) = dictionary_view_parts::<VALIDATE_UTF8>(export)?;
    let mut raw_views = Vec::with_capacity(selected_len);
    source.fill_views(&dictionary_views, &mut raw_views)?;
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

/// Views for the `WholeDictionary` rows selected by `mask`, pointing into one copy of the
/// dictionary (or a compact buffer of referenced out-of-line entries when `selected_rows` is small).
fn whole_dictionary_mask_views<const VALIDATE_UTF8: bool>(
    export: &WholeDictionaryExport<'_>,
    mask: &[u64],
    selected_rows: usize,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if selected_rows == export.row_count() as usize {
        return whole_dictionary_range_views::<VALIDATE_UTF8>(export, 0..export.row_count());
    }
    whole_dictionary_views::<VALIDATE_UTF8>(
        export,
        selected_rows,
        DictionaryIdMask { export, mask },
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
        data_len: usize,
        _overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, CodecError> {
        Ok(u32_offsets_to_i64(&byte_offsets, data_len))
    }
}

/// Build a `StringArray` or `LargeStringArray` from buffers already UTF-8 validated by this
/// module (`validate_utf8_with_offsets` via `simdutf8`).
#[allow(
    unsafe_code,
    reason = "single-pass simdutf8 validation (or O(|dict|) WholeDictionary validation) avoids scalar std::str::from_utf8 in GenericByteArray::try_new"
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
    // SAFETY: `offsets` was validated by `OffsetBuffer::new` and checked to span `0..values.len()`,
    // every row slice in `values` was UTF-8 validated by `validate_utf8_with_offsets` (either
    // directly over the decoded buffer or over the `WholeDictionary` table it was copied from),
    // and `nulls.len()` was just asserted to match `offsets.len() - 1`.
    unsafe { GenericByteArray::<T>::new_unchecked(offsets, values, nulls) }
}

/// Finish a `range_to_string_array` / `take_to_string_array` / `mask_to_string_array` decode,
/// using `O(|dict|)` `simdutf8` validation on `WholeDictionary` blocks when the decoded selection
/// exceeds the dictionary size (falling back to validating the selected buffer with `simdutf8`
/// otherwise or if an unreferenced dictionary entry is non-UTF-8).
fn finish_selected_string_array(
    block: &FrseBlock,
    data: Vec<u8>,
    byte_offsets: Vec<u32>,
    nulls: Option<NullBuffer>,
) -> Result<StringArray, FrseArrowError> {
    let whole_dict_utf8_checked = block.as_whole_dictionary().is_some_and(|export| {
        data.len() > export.dictionary_data().len()
            && validate_utf8_with_offsets(export.dictionary_data(), export.dictionary_offsets())
                .is_ok()
    });
    if !whole_dict_utf8_checked {
        validate_utf8_with_offsets(&data, &byte_offsets)?;
    }
    let offset_buffer =
        u32_offsets_to_i32_owned(byte_offsets, data.len(), UTF8_OFFSET_OVERFLOW_DETAIL)?;
    Ok(new_validated_byte_array::<Utf8Type>(
        offset_buffer,
        Buffer::from_vec(data),
        nulls,
    ))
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
    if VALIDATE_UTF8 && !whole_dict_utf8_checked {
        validate_utf8_with_offsets(&data, &byte_offsets)?;
    }
    let offset_buffer = T::Offset::from_u32_offsets(byte_offsets, data.len(), overflow_detail)?;
    let nulls = build_arrow_nulls(block.validity_bitmap(), block.row_count() as usize);
    if VALIDATE_UTF8 {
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
    if data_len > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: overflow_detail,
        });
    }
    u32_offsets_to_i32_owned(byte_offsets.to_vec(), data_len, overflow_detail)
}

fn u32_offsets_to_i64(byte_offsets: &[u32], data_len: usize) -> OffsetBuffer<i64> {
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
                b.to_string_array().map(|_| ()),
                b.to_large_string_array().map(|_| ()),
                b.to_string_view_array().map(|_| ()),
                b.range_to_string_array(0..2).map(|_| ()),
                b.range_to_string_view_array(0..2).map(|_| ()),
                b.take_to_string_array(&[0, 1]).map(|_| ()),
                b.take_to_string_view_array(&[0, 1]).map(|_| ()),
                b.mask_to_string_array(&[0b11, 0]).map(|_| ()),
                b.mask_to_string_view_array(&[0b11, 0]).map(|_| ()),
            ] {
                assert!(matches!(
                    r,
                    Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
                ));
            }
        }
    }

    /// Out-of-line (`> 12B`) split codepoints across compacted `WholeDictionary` entries are
    /// rejected even when their concatenation would form valid UTF-8.
    #[test]
    fn compacted_whole_dictionary_rejects_out_of_line_split_codepoints() {
        let codec = FrseCodec::default();
        let mut ool_a = b"prefix_123456".to_vec();
        ool_a.push(0xC3);
        let mut ool_b = vec![0xA9];
        ool_b.extend_from_slice(b"_suffix_123456");
        let ool_rows: Vec<&[u8]> = (0..128)
            .map(|i| match i % 16 {
                0 => ool_a.as_slice(),
                1 => ool_b.as_slice(),
                k => [
                    b"valid_out_of_line_entry_0".as_slice(),
                    b"valid_out_of_line_entry_1".as_slice(),
                    b"valid_out_of_line_entry_2".as_slice(),
                    b"valid_out_of_line_entry_3".as_slice(),
                ][k % 4],
            })
            .collect();
        let ool_dict = codec.encode_arrow(&BinaryArray::from(ool_rows)).unwrap();
        assert_eq!(ool_dict.anchor_mode(), AnchorMode::WholeDictionary);
        assert!(matches!(
            ool_dict.take_to_string_view_array(&[0, 1]),
            Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
        ));
        assert!(matches!(
            ool_dict.mask_to_string_view_array(&[0b11, 0]),
            Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
        ));
    }

    fn verify_zero_payload_block(codec: &FrseCodec, arr: &StringArray, label: &str) {
        let encoded = codec.encode_arrow(arr).unwrap();
        assert_eq!(encoded.anchor_mode(), AnchorMode::Direct, "{label}");
        assert_eq!(
            encoded.residual_mode(),
            frse::ResidualMode::Empty,
            "{label}"
        );
        let wire = encoded.to_bytes();
        let block = FrseBlock::from_bytes(&wire, &frse::ReadOptions::new()).unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Direct, "{label}");
        assert_eq!(block.total_raw_bytes(), 0, "{label}");

        assert_eq!(block.to_string_array().unwrap(), *arr, "{label}");
        let expected: Vec<Option<&str>> = arr.iter().collect();
        let sv = block.to_string_view_array().unwrap();
        assert!(sv.data_buffers().is_empty(), "{label}");
        assert_string_views_match(&sv, &expected);

        let bv = block.to_binary_view_array().unwrap();
        assert!(bv.data_buffers().is_empty(), "{label}");
        assert_eq!(bv.len(), arr.len(), "{label}");

        let rv = block.range_to_string_view_array(10..70).unwrap();
        assert!(rv.data_buffers().is_empty(), "{label}");
        assert_string_views_match(&rv, &expected[10..70]);

        let tv = block.take_to_string_view_array(&[0, 1, 63, 255]).unwrap();
        assert!(tv.data_buffers().is_empty(), "{label}");
        assert_string_views_match(
            &tv,
            &[expected[0], expected[1], expected[63], expected[255]],
        );

        let mask = [0b1010_0101u64, 0, u64::MAX, 1];
        let mv = block.mask_to_string_view_array(&mask).unwrap();
        assert!(mv.data_buffers().is_empty(), "{label}");
        let ms = block.mask_to_string_array(&mask).unwrap();
        let mask_expected: Vec<Option<&str>> = ms.iter().collect();
        assert_string_views_match(&mv, &mask_expected);
    }

    /// All-NULL and all-empty blocks encode as `Direct/Empty` (never `WholeDictionary`), roundtrip
    /// through the wire format, and take zero-payload fast paths in `frse-arrow`.
    #[test]
    fn zero_payload_all_null_and_all_empty_direct_empty_roundtrip() {
        let codec = FrseCodec::default();
        let all_null = StringArray::from(vec![Option::<&str>::None; 256]);
        let all_empty = StringArray::from(vec![Some(""); 256]);
        let mixed_empty: Vec<Option<&str>> = (0..256).map(|i| (i % 3 != 0).then_some("")).collect();
        let mixed_arr = StringArray::from(mixed_empty);

        verify_zero_payload_block(&codec, &all_null, "all_null");
        verify_zero_payload_block(&codec, &all_empty, "all_empty");
        verify_zero_payload_block(&codec, &mixed_arr, "mixed_null_empty");
    }

    fn verify_mask_parity_on_block(block: &FrseBlock, expected: &[Option<&str>], mask: &[u64]) {
        let mut indices = Vec::new();
        for row in 0..expected.len() {
            if (mask[row / 64] >> (row % 64)) & 1 != 0 {
                indices.push(u32::try_from(row).unwrap());
            }
        }
        let expected_sel: Vec<Option<&str>> =
            indices.iter().map(|&i| expected[i as usize]).collect();

        let take_sa = block.take_to_string_array(&indices).unwrap();
        let mask_sa = block.mask_to_string_array(mask).unwrap();
        assert_eq!(mask_sa, take_sa);

        let mask_sv = block.mask_to_string_view_array(mask).unwrap();
        assert_string_views_match(&mask_sv, &expected_sel);

        let expected_bytes: Vec<Option<&[u8]>> = expected_sel
            .iter()
            .map(|opt| opt.map(str::as_bytes))
            .collect();
        assert!(
            block
                .mask_to_binary_array(mask)
                .unwrap()
                .iter()
                .eq(expected_bytes.iter().copied())
        );
        assert!(
            block
                .mask_to_binary_view_array(mask)
                .unwrap()
                .iter()
                .eq(expected_bytes.iter().copied())
        );
    }

    /// `mask_to_binary_array`, `mask_to_string_array`, `mask_to_binary_view_array`, and
    /// `mask_to_string_view_array` match `take_to_*` across `WholeDictionary` and `Framed`
    /// blocks (sparse, dense, empty, full, trailing bits, nulls, empty strings, multibyte UTF-8).
    #[test]
    fn mask_to_arrays_match_take_across_whole_dictionary_and_framed() {
        let codec = FrseCodec::default();
        let row_count = 197usize; // Non-multiple of 64 to exercise tail masking.
        let dict_owned: Vec<Option<String>> = (0..row_count)
            .map(|i| match i % 11 {
                0 => None,
                1 => Some(String::new()),
                2 => Some("café".to_string()),
                3 => Some("123456789012".to_string()),
                _ => Some(format!("héllo_🦀_tenant_{:02}_out_of_line_payload", i % 19)),
            })
            .collect();
        let framed_owned: Vec<Option<String>> = (0..row_count)
            .map(|i| match i % 9 {
                0 => None,
                1 => Some(String::new()),
                2 => Some("🦀hi".to_string()),
                _ => Some(format!(
                    "https://example.org/日本語/row_{i:04}/payload_café"
                )),
            })
            .collect();

        let dict_refs: Vec<Option<&str>> = dict_owned.iter().map(Option::as_deref).collect();
        let framed_refs: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
        let dict_block = codec
            .encode_arrow(&StringArray::from(dict_refs.clone()))
            .unwrap();
        let framed_block = codec
            .encode_arrow(&StringArray::from(framed_refs.clone()))
            .unwrap();
        assert_eq!(dict_block.anchor_mode(), AnchorMode::WholeDictionary);
        assert_ne!(framed_block.anchor_mode(), AnchorMode::WholeDictionary);

        // 4 words cover 197 rows (last word has 5 valid bits + 59 ignored tail bits).
        let masks: Vec<Vec<u64>> = vec![
            vec![0, 0, 0, 0],
            vec![u64::MAX, u64::MAX, u64::MAX, u64::MAX],
            vec![0b1, 0, 0, 1u64 << 4 | (1u64 << 63)],
            vec![0x0001_0001_0001_0001, 0x0101_0000_0000_0000, 0, 31],
            vec![
                0x5555_5555_5555_5555,
                0xAAAA_AAAA_AAAA_AAAA,
                u64::MAX,
                0b10101,
            ],
            vec![0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xDEAD_BEEF],
        ];

        for (block, expected) in [(&dict_block, &dict_refs), (&framed_block, &framed_refs)] {
            for short_res in [
                block.mask_to_binary_array(&[0, 0, 0]).map(|_| ()),
                block.mask_to_string_array(&[0, 0, 0]).map(|_| ()),
                block.mask_to_binary_view_array(&[0, 0, 0]).map(|_| ()),
                block.mask_to_string_view_array(&[0, 0, 0]).map(|_| ()),
            ] {
                assert!(matches!(
                    short_res,
                    Err(FrseArrowError::Codec(CodecError::Row(
                        RowError::BufferTooSmall { required: 4 }
                    )))
                ));
            }
            for mask in &masks {
                verify_mask_parity_on_block(block, expected, mask);
            }
        }
    }

    #[test]
    fn shared_whole_dictionary_arrow_roundtrip_parity() {
        use frse::{EncodeInput, FrseBlock, SharedWholeDictionary};

        let codec = FrseCodec::default();
        let vocab: Vec<String> = std::iter::once(String::new())
            .chain((0..32).map(|i| format!("https://cdn.example.org/assets/v1/item-{i:04}.js")))
            .collect();
        let block0_vals: Vec<Option<&str>> = (0..512)
            .map(|i| (i % 13 != 0).then(|| vocab[i % vocab.len()].as_str()))
            .collect();
        let block0 = codec.encode_arrow(&StringArray::from(block0_vals)).unwrap();
        let dict = SharedWholeDictionary::from_block(&block0).expect("WholeDictionary");
        let dict_loaded = SharedWholeDictionary::from_bytes(&dict.to_bytes()).unwrap();

        let block1_vals: Vec<Option<&str>> = (0..256)
            .map(|i| (i % 11 != 0).then(|| vocab[5 + (i * 3) % 15].as_str()))
            .collect();
        let arr1 = StringArray::from(block1_vals.clone());
        let slices: Vec<&[u8]> = block1_vals
            .iter()
            .map(|v| v.map_or(&b""[..], str::as_bytes))
            .collect();
        let validity = arr1.nulls().unwrap().validity();
        let ext_block = codec
            .try_encode_with_shared_dictionary(
                EncodeInput::slices(&slices).with_validity(validity),
                &dict_loaded,
            )
            .unwrap()
            .expect("covered by shared dictionary");
        assert!(ext_block.uses_external_whole_dictionary());
        let loaded = FrseBlock::from_bytes_trusted_with_shared_dictionary(
            &ext_block.to_bytes(),
            &dict_loaded,
        )
        .unwrap();

        let out_str = loaded.to_string_array().unwrap();
        assert_eq!(out_str, arr1);

        let out_view = loaded.to_string_view_array().unwrap();
        assert_eq!(out_view.len(), arr1.len());
        for i in 0..arr1.len() {
            assert_eq!(out_view.is_null(i), arr1.is_null(i));
            if !arr1.is_null(i) {
                assert_eq!(out_view.value(i), arr1.value(i));
            }
        }

        let out_dict = loaded
            .to_dictionary_array()
            .unwrap()
            .expect("WholeDictionary");
        assert_eq!(out_dict.len(), arr1.len());
        let dict_values = out_dict
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(dict_values.len(), dict_loaded.anchor_count());
        for i in 0..arr1.len() {
            assert_eq!(out_dict.is_null(i), arr1.is_null(i));
            if !arr1.is_null(i) {
                let key = out_dict.keys().value(i) as usize;
                assert_eq!(dict_values.value(key), arr1.value(i));
            }
        }
    }
}
