//! Apache Arrow (`arrow-array` / `arrow-buffer` / `arrow-schema`) integration for [`frse`].
//!
//! Separated into its own crate so breaking `arrow-rs` major upgrades never force a SemVer break
//! in the core `frse` codec crate.
//!
//! # Usage
//!
//! Import the extension traits [`FrseCodecArrowExt`], [`FrseEncoderArrowExt`], and
//! [`FrsePageArrowExt`] to encode and decode Arrow arrays directly on [`FrseCodec`],
//! [`FrseEncoder`], [`FrseBuf`], and [`FrsePage`]:
//!
//! ```
//! use arrow_array::StringArray;
//! use frse::FrseCodec;
//! use frse_arrow::{FrseCodecArrowExt, FrsePageArrowExt};
//!
//! let input = StringArray::from(vec![Some("alpha"), None, Some("beta")]);
//! let buf = FrseCodec::default().encode_arrow(&input)?;
//! let roundtrip = buf.to_string_array()?;
//! assert_eq!(roundtrip, input);
//! # Ok::<(), frse_arrow::FrseArrowError>(())
//! ```

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::fmt;
use std::ops::Range;

use arrow_array::types::{BinaryType, LargeBinaryType, LargeUtf8Type, UInt32Type, Utf8Type};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, LargeBinaryArray, LargeStringArray,
    StringArray, StringViewArray,
};
use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use frse::{EncodeInput, FrseBuf, FrseCodec, FrseEncoder, FrseError, FrsePage, SizeEstimate};

use crate::decode::{
    BINARY_OFFSET_OVERFLOW_DETAIL, UTF8_OFFSET_OVERFLOW_DETAIL, build_page_arrow_nulls,
    exported_nulls, extract_arrow_validity, flat_views, new_validated_byte_view_array,
    page_build_views, page_decode_to_byte_array, page_finish_selected_string_array,
    page_mask_to_byte_view_array, page_to_dictionary_array, page_whole_dict_range_views,
    page_whole_dict_take_views, u32_offsets_to_i32_owned,
};

/// Error returned when converting an [`FrsePage`] or [`FrseBuf`] into an Arrow array.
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

mod sealed {
    use frse::{EncodeInput, FrseBuf, FrseCodec, FrseEncoder, FrsePage};

    pub trait Sealed {}
    impl Sealed for arrow_array::StringArray {}
    impl Sealed for arrow_array::LargeStringArray {}
    impl Sealed for arrow_array::BinaryArray {}
    impl Sealed for arrow_array::LargeBinaryArray {}
    impl Sealed for arrow_array::StringViewArray {}
    impl Sealed for arrow_array::BinaryViewArray {}
    impl Sealed for FrseCodec {}
    impl Sealed for FrseEncoder {}
    impl Sealed for FrsePage<'_> {}
    impl<B: AsRef<[u8]>> Sealed for FrseBuf<B> {}

    pub trait ArrowEncodeInput: Sealed {
        fn with_encode_input<R>(&self, f: impl FnOnce(EncodeInput<'_>) -> R) -> R;
    }
}

/// Sealed trait unifying Arrow string and binary arrays ([`StringArray`], [`LargeStringArray`],
/// [`BinaryArray`], [`LargeBinaryArray`], [`StringViewArray`], [`BinaryViewArray`]) for
/// zero-staging encoding via [`FrseCodecArrowExt::encode_arrow`] and [`FrseEncoderArrowExt`].
pub trait ArrowByteArray: Array + sealed::ArrowEncodeInput {}

macro_rules! impl_arrow_byte_array {
    ($array_type:ty) => {
        impl sealed::ArrowEncodeInput for $array_type {
            #[inline]
            fn with_encode_input<R>(&self, f: impl FnOnce(EncodeInput<'_>) -> R) -> R {
                let mut input = EncodeInput::offsets(self.value_data(), self.value_offsets());
                if let Some((validity, bit_offset)) =
                    extract_arrow_validity(self.nulls(), self.len())
                {
                    input = input.with_validity_at(validity, bit_offset);
                }
                f(input)
            }
        }

        impl ArrowByteArray for $array_type {}
    };
}

impl_arrow_byte_array!(StringArray);
impl_arrow_byte_array!(LargeStringArray);
impl_arrow_byte_array!(BinaryArray);
impl_arrow_byte_array!(LargeBinaryArray);

macro_rules! impl_arrow_byte_view_array {
    ($array_type:ty) => {
        impl sealed::ArrowEncodeInput for $array_type {
            #[inline]
            fn with_encode_input<R>(&self, f: impl FnOnce(EncodeInput<'_>) -> R) -> R {
                let buffer_slices: Vec<&[u8]> =
                    self.data_buffers().iter().map(Buffer::as_slice).collect();
                #[cfg(target_endian = "little")]
                let raw_views = {
                    let (chunks, remainder) = self.views().inner().as_slice().as_chunks::<16>();
                    assert!(
                        remainder.is_empty(),
                        "ScalarBuffer<u128> byte length must be a multiple of 16"
                    );
                    chunks
                };
                #[cfg(not(target_endian = "little"))]
                let raw_views_owned: Vec<[u8; 16]> =
                    self.views().iter().map(|view| view.to_le_bytes()).collect();
                #[cfg(not(target_endian = "little"))]
                let raw_views = raw_views_owned.as_slice();

                let mut input = EncodeInput::views(raw_views, &buffer_slices);
                if let Some((validity, bit_offset)) =
                    extract_arrow_validity(self.nulls(), self.len())
                {
                    input = input.with_validity_at(validity, bit_offset);
                }
                f(input)
            }
        }

        impl ArrowByteArray for $array_type {}
    };
}

impl_arrow_byte_view_array!(StringViewArray);
impl_arrow_byte_view_array!(BinaryViewArray);

/// Extension trait adding direct zero-staging Arrow array encoding to [`FrseCodec`].
pub trait FrseCodecArrowExt: sealed::Sealed {
    /// Encode an Arrow [`StringArray`], [`LargeStringArray`], [`BinaryArray`],
    /// [`LargeBinaryArray`], [`StringViewArray`], or [`BinaryViewArray`] directly from its
    /// backing buffers and null bitmap (including sliced arrays with non-zero `NullBuffer` bit
    /// offsets).
    ///
    /// # Errors
    /// Returns [`FrseError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets or views.
    fn encode_arrow<A: ArrowByteArray>(&self, array: &A) -> Result<FrseBuf<Vec<u8>>, FrseError>;
}

impl FrseCodecArrowExt for FrseCodec {
    fn encode_arrow<A: ArrowByteArray>(&self, array: &A) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        array.with_encode_input(|input| self.encode_with(input))
    }
}

/// Extension trait adding reusable, zero-TLS Arrow array encoding and size estimation to
/// [`FrseEncoder`].
pub trait FrseEncoderArrowExt: sealed::Sealed {
    /// Encode an Arrow byte/string array into a newly owned, right-sized [`FrseBuf<Vec<u8>>`],
    /// reusing this encoder's internal scratch workspace.
    ///
    /// # Errors
    /// Returns [`FrseError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets or views.
    fn encode_arrow<A: ArrowByteArray>(&mut self, array: &A)
    -> Result<FrseBuf<Vec<u8>>, FrseError>;

    /// Clear `out`, encode an Arrow byte/string array directly into `out` without shrinking
    /// `out`'s existing capacity, and return a zero-copy [`FrsePage`] borrowing `out`.
    ///
    /// # Errors
    /// Returns [`FrseError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets or views.
    fn encode_arrow_into<'a, A: ArrowByteArray>(
        &mut self,
        array: &A,
        out: &'a mut Vec<u8>,
    ) -> Result<FrsePage<'a>, FrseError>;

    /// Estimate the compressed wire size and winning modes for an Arrow byte/string array without
    /// emitting payloads.
    ///
    /// # Errors
    /// Returns [`FrseError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets or views.
    fn estimate_arrow<A: ArrowByteArray>(&mut self, array: &A) -> Result<SizeEstimate, FrseError>;
}

impl FrseEncoderArrowExt for FrseEncoder {
    fn encode_arrow<A: ArrowByteArray>(
        &mut self,
        array: &A,
    ) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        array.with_encode_input(|input| self.encode(input))
    }

    fn encode_arrow_into<'a, A: ArrowByteArray>(
        &mut self,
        array: &A,
        out: &'a mut Vec<u8>,
    ) -> Result<FrsePage<'a>, FrseError> {
        array.with_encode_input(|input| self.encode_into(input, out))
    }

    fn estimate_arrow<A: ArrowByteArray>(&mut self, array: &A) -> Result<SizeEstimate, FrseError> {
        array.with_encode_input(|input| self.estimate(input))
    }
}
/// Extension trait adding direct Apache Arrow decoding, late materialization, and
/// `WholeDictionary` dictionary export directly to [`FrsePage`] and [`FrseBuf`].
pub trait FrsePageArrowExt: sealed::Sealed {
    /// Decode the page into an Arrow [`StringArray`] (`Utf8`), validating UTF-8 safely.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError::OffsetOverflow`] if uncompressed
    /// size exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if decoded bytes are not valid UTF-8.
    fn to_string_array(&self) -> Result<StringArray, FrseArrowError>;

    /// Decode the page into an Arrow [`LargeStringArray`] (`LargeUtf8`), validating UTF-8.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Arrow`] if decoded bytes are not valid UTF-8.
    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError>;

    /// Decode the page into an Arrow [`BinaryArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError::OffsetOverflow`] if uncompressed
    /// size exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if Arrow rejects the buffers.
    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError>;

    /// Decode the page into an Arrow [`LargeBinaryArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Arrow`] if Arrow rejects the buffers.
    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError>;

    /// Decode the page into an Arrow [`StringViewArray`] (German Strings).
    ///
    /// For `WholeDictionary` pages, out-of-line views reference one copy of the deduplicated
    /// dictionary buffer and UTF-8 is validated once per dictionary (`O(|dictionary|)`); expanded
    /// row bytes are never materialized.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError::OffsetOverflow`] if the backing
    /// buffer exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if decoded bytes are not valid
    /// UTF-8.
    fn to_string_view_array(&self) -> Result<StringViewArray, FrseArrowError>;

    /// Decode the page into an Arrow [`BinaryViewArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError::OffsetOverflow`] if the backing
    /// buffer exceeds `i32::MAX`, or [`FrseArrowError::Arrow`] if Arrow rejects the views.
    fn to_binary_view_array(&self) -> Result<BinaryViewArray, FrseArrowError>;

    /// Export a `WholeDictionary` page directly as an Arrow `DictionaryArray<UInt32Type>` with
    /// [`StringArray`] values without materializing expanded row strings.
    ///
    /// Returns `Ok(None)` if the page does not use [`frse::AnchorMode::WholeDictionary`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError::OffsetOverflow`] if dictionary
    /// bytes exceed `i32::MAX`, or [`FrseArrowError::Arrow`] if dictionary values are not valid
    /// UTF-8.
    fn to_dictionary_string_array(
        &self,
    ) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError>;

    /// Export a `WholeDictionary` page directly as an Arrow `DictionaryArray<UInt32Type>` with
    /// [`BinaryArray`] values without materializing expanded row byte slices.
    ///
    /// Returns `Ok(None)` if the page does not use [`frse::AnchorMode::WholeDictionary`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError::OffsetOverflow`] if dictionary
    /// bytes exceed `i32::MAX`, or [`FrseArrowError::Arrow`] if Arrow rejects the dictionary.
    fn to_dictionary_binary_array(
        &self,
    ) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError>;

    /// Decode a contiguous row `range` into an Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`] or [`FrseArrowError::Arrow`]
    /// (invalid UTF-8).
    fn range_to_string_array(&self, range: Range<u32>) -> Result<StringArray, FrseArrowError>;

    /// Decode a contiguous row `range` into an Arrow [`StringViewArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`] or [`FrseArrowError::Arrow`]
    /// (invalid UTF-8).
    fn range_to_string_view_array(
        &self,
        range: Range<u32>,
    ) -> Result<StringViewArray, FrseArrowError>;

    /// Vectorized late materialization (`take`) of `indices` into an Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`] or [`FrseArrowError::Arrow`]
    /// (invalid UTF-8).
    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, FrseArrowError>;

    /// Vectorized late materialization (`take`) of `indices` into an Arrow [`StringViewArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`] or [`FrseArrowError::Arrow`]
    /// (invalid UTF-8).
    fn take_to_string_view_array(&self, indices: &[u32])
    -> Result<StringViewArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`BinaryArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`].
    fn mask_to_binary_array(&self, mask: &[u64]) -> Result<BinaryArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`] or [`FrseArrowError::Arrow`]
    /// (invalid UTF-8).
    fn mask_to_string_array(&self, mask: &[u64]) -> Result<StringArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`BinaryViewArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`].
    fn mask_to_binary_view_array(&self, mask: &[u64]) -> Result<BinaryViewArray, FrseArrowError>;

    /// Bitmap-native late materialization of rows selected by a 64-bit LSB-first `mask` into an
    /// Arrow [`StringViewArray`].
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`FrseError`] or [`FrseArrowError::Arrow`]
    /// (invalid UTF-8).
    fn mask_to_string_view_array(&self, mask: &[u64]) -> Result<StringViewArray, FrseArrowError>;
}

impl FrsePageArrowExt for FrsePage<'_> {
    fn to_string_array(&self) -> Result<StringArray, FrseArrowError> {
        page_decode_to_byte_array::<Utf8Type, true>(*self, UTF8_OFFSET_OVERFLOW_DETAIL)
    }

    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError> {
        page_decode_to_byte_array::<LargeUtf8Type, true>(*self, "")
    }

    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError> {
        page_decode_to_byte_array::<BinaryType, false>(*self, BINARY_OFFSET_OVERFLOW_DETAIL)
    }

    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError> {
        page_decode_to_byte_array::<LargeBinaryType, false>(*self, "")
    }

    fn to_string_view_array(&self) -> Result<StringViewArray, FrseArrowError> {
        let (raw_views, buffers) = page_build_views::<true>(*self)?;
        let nulls = build_page_arrow_nulls(*self);
        Ok(new_validated_byte_view_array::<
            arrow_array::types::StringViewType,
        >(raw_views, buffers, nulls))
    }

    fn to_binary_view_array(&self) -> Result<BinaryViewArray, FrseArrowError> {
        let (raw_views, buffers) = page_build_views::<false>(*self)?;
        let nulls = build_page_arrow_nulls(*self);
        Ok(new_validated_byte_view_array::<
            arrow_array::types::BinaryViewType,
        >(raw_views, buffers, nulls))
    }

    fn to_dictionary_string_array(
        &self,
    ) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
        page_to_dictionary_array::<Utf8Type, true>(*self)
    }

    fn to_dictionary_binary_array(
        &self,
    ) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
        page_to_dictionary_array::<BinaryType, false>(*self)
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
        page_finish_selected_string_array(*self, data, byte_offsets, nulls)
    }

    fn range_to_string_view_array(
        &self,
        range: Range<u32>,
    ) -> Result<StringViewArray, FrseArrowError> {
        if range.start > range.end || range.end > self.row_count() {
            return Err(FrseError::RangeOutOfBounds {
                start: range.start,
                end: range.end,
            }
            .into());
        }
        let (raw_views, buffers) = if self.total_raw_bytes() == 0 {
            (vec![0u128; range.len()], Vec::new())
        } else if let Some(wd) = self.whole_dictionary() {
            page_whole_dict_range_views::<true>(&wd, range.clone())?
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
        page_finish_selected_string_array(*self, data, byte_offsets, nulls)
    }

    fn take_to_string_view_array(
        &self,
        indices: &[u32],
    ) -> Result<StringViewArray, FrseArrowError> {
        let (raw_views, buffers) = if self.total_raw_bytes() == 0 {
            for &row_id in indices {
                if row_id >= self.row_count() {
                    return Err(FrseError::IdOutOfBounds { id: row_id }.into());
                }
            }
            (vec![0u128; indices.len()], Vec::new())
        } else if let Some(wd) = self.whole_dictionary() {
            page_whole_dict_take_views::<true>(&wd, indices)?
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
        page_finish_selected_string_array(*self, data, byte_offsets, nulls)
    }

    fn mask_to_binary_view_array(&self, mask: &[u64]) -> Result<BinaryViewArray, FrseArrowError> {
        page_mask_to_byte_view_array::<arrow_array::types::BinaryViewType, false>(*self, mask)
    }

    fn mask_to_string_view_array(&self, mask: &[u64]) -> Result<StringViewArray, FrseArrowError> {
        page_mask_to_byte_view_array::<arrow_array::types::StringViewType, true>(*self, mask)
    }
}

impl<B: AsRef<[u8]>> FrsePageArrowExt for FrseBuf<B> {
    fn to_string_array(&self) -> Result<StringArray, FrseArrowError> {
        self.as_page().to_string_array()
    }

    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError> {
        self.as_page().to_large_string_array()
    }

    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError> {
        self.as_page().to_binary_array()
    }

    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError> {
        self.as_page().to_large_binary_array()
    }

    fn to_string_view_array(&self) -> Result<StringViewArray, FrseArrowError> {
        self.as_page().to_string_view_array()
    }

    fn to_binary_view_array(&self) -> Result<BinaryViewArray, FrseArrowError> {
        self.as_page().to_binary_view_array()
    }

    fn to_dictionary_string_array(
        &self,
    ) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
        self.as_page().to_dictionary_string_array()
    }

    fn to_dictionary_binary_array(
        &self,
    ) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
        self.as_page().to_dictionary_binary_array()
    }

    fn range_to_string_array(&self, range: Range<u32>) -> Result<StringArray, FrseArrowError> {
        self.as_page().range_to_string_array(range)
    }

    fn range_to_string_view_array(
        &self,
        range: Range<u32>,
    ) -> Result<StringViewArray, FrseArrowError> {
        self.as_page().range_to_string_view_array(range)
    }

    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, FrseArrowError> {
        self.as_page().take_to_string_array(indices)
    }

    fn take_to_string_view_array(
        &self,
        indices: &[u32],
    ) -> Result<StringViewArray, FrseArrowError> {
        self.as_page().take_to_string_view_array(indices)
    }

    fn mask_to_binary_array(&self, mask: &[u64]) -> Result<BinaryArray, FrseArrowError> {
        self.as_page().mask_to_binary_array(mask)
    }

    fn mask_to_string_array(&self, mask: &[u64]) -> Result<StringArray, FrseArrowError> {
        self.as_page().mask_to_string_array(mask)
    }

    fn mask_to_binary_view_array(&self, mask: &[u64]) -> Result<BinaryViewArray, FrseArrowError> {
        self.as_page().mask_to_binary_view_array(mask)
    }

    fn mask_to_string_view_array(&self, mask: &[u64]) -> Result<StringViewArray, FrseArrowError> {
        self.as_page().mask_to_string_view_array(mask)
    }
}

mod decode;
#[cfg(test)]
mod tests;
