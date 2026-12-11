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
use std::ops::{ControlFlow, Range};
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
    EncodeInput, FrseBuf, FrseCodec, FrseEncoder, FrseError, FrsePage, SizeEstimate, WholeDictView,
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
        return Err(FrseError::BufferTooSmall {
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
const COMPACTED_VIEW_CACHE_ENTRIES_MAX: usize = 1 << 29;

/// Compact selected rows into their own tight buffer instead of building all dictionary views and
/// copying the entire dictionary when the selection is small relative to the dictionary size.
#[inline]
fn should_compact_dictionary_views(selected_len: usize, dictionary_count: u32) -> bool {
    selected_len < (dictionary_count as usize) / 2
        && selected_len < COMPACTED_VIEW_CACHE_ENTRIES_MAX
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
        return Err(FrseError::OffsetOverflow {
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
fn exported_nulls(
    len: usize,
    fill: impl FnOnce(&mut Vec<u8>) -> Result<bool, FrseError>,
) -> Result<Option<NullBuffer>, FrseError> {
    let mut validity_bytes = Vec::new();
    Ok(fill(&mut validity_bytes)?.then(|| arrow_nulls(Buffer::from_vec(validity_bytes), len)))
}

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
    ) -> Result<(), FrseError>;

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, FrseError>;
}

impl ArrowByteOffset for i32 {
    fn check_total_bytes(
        total_raw_bytes: u32,
        overflow_detail: &'static str,
    ) -> Result<(), FrseError> {
        if total_raw_bytes as usize > i32::MAX as usize {
            return Err(FrseError::OffsetOverflow {
                detail: overflow_detail,
            });
        }
        Ok(())
    }

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, FrseError> {
        u32_offsets_to_i32_owned(byte_offsets, data_len, overflow_detail)
    }
}

impl ArrowByteOffset for i64 {
    fn check_total_bytes(
        _total_raw_bytes: u32,
        _overflow_detail: &'static str,
    ) -> Result<(), FrseError> {
        Ok(())
    }

    fn from_u32_offsets(
        byte_offsets: Vec<u32>,
        data_len: usize,
        _overflow_detail: &'static str,
    ) -> Result<OffsetBuffer<Self>, FrseError> {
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
fn u32_offsets_to_i32_owned(
    byte_offsets: Vec<u32>,
    data_len: usize,
    overflow_detail: &'static str,
) -> Result<OffsetBuffer<i32>, FrseError> {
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
        return Err(FrseError::OffsetOverflow {
            detail: overflow_detail,
        });
    }
    // Every `u32` offset is `<= i32::MAX`, so its bit pattern is an identical non-negative `i32`.
    // Reinterpreting the owned `Vec<u32>` buffer avoids a second allocation and diff/resum pass.
    let offset_count = byte_offsets.len();
    let scalar = ScalarBuffer::<i32>::new(Buffer::from_vec(byte_offsets), 0, offset_count);
    Ok(OffsetBuffer::new(scalar))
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

// ================================================================================================
// ZERO-COPY FrsePage INTERNAL HELPERS
// ================================================================================================

fn build_page_arrow_nulls(page: FrsePage<'_>) -> Option<NullBuffer> {
    if page.all_null() {
        Some(NullBuffer::new_null(page.row_count() as usize))
    } else {
        build_arrow_nulls(page.validity_bitmap(), page.row_count() as usize)
    }
}

fn validate_utf8_whole_dict(wd: &WholeDictView<'_>) -> Result<(), FrseArrowError> {
    if let Some(bytes) = wd.dictionary_data() {
        let count = wd.dictionary_count();
        if bytes.is_empty() && wd.dictionary_offset(count) == Some(0) {
            return Ok(());
        }
        simdutf8::basic::from_utf8(bytes)
            .map_err(|err| ArrowError::InvalidArgumentError(format!("invalid utf-8: {err}")))?;
        for index in 0..=count {
            let offset = wd.dictionary_offset(index).expect("flat dictionary offset");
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
        return Ok(());
    }
    let mut first_err: Option<ArrowError> = None;
    wd.for_each_entry(|_, entry| {
        if first_err.is_none()
            && let Err(err) = simdutf8::basic::from_utf8(entry)
        {
            first_err = Some(ArrowError::InvalidArgumentError(format!(
                "invalid utf-8: {err}"
            )));
        }
    });
    if let Some(err) = first_err {
        return Err(err.into());
    }
    Ok(())
}

fn page_to_dictionary_array<T: ByteArrayType<Offset = i32>, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
    let Some(wd) = page.whole_dictionary() else {
        return Ok(None);
    };
    let (dict_buf, dict_offsets, dict_len) = if let Some(dict_data) = wd.dictionary_data() {
        if VALIDATE_UTF8 {
            validate_utf8_whole_dict(&wd)?;
        }
        let mut dict_offsets = Vec::new();
        let _ = wd.copy_flat_dictionary_offsets(&mut dict_offsets);
        (
            Buffer::from_slice_ref(dict_data),
            dict_offsets,
            dict_data.len(),
        )
    } else {
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        wd.materialize_dict(&mut dict_data, &mut dict_offsets);
        if VALIDATE_UTF8 {
            validate_utf8_with_offsets(&dict_data, &dict_offsets)?;
        }
        let dict_len = dict_data.len();
        (Buffer::from_vec(dict_data), dict_offsets, dict_len)
    };
    let offset_buffer = u32_offsets_to_i32_owned(
        dict_offsets,
        dict_len,
        "WholeDictionary dictionary data exceeds i32::MAX",
    )?;
    let values = if VALIDATE_UTF8 {
        new_validated_byte_array::<T>(offset_buffer, dict_buf, None)
    } else {
        GenericByteArray::<T>::try_new(offset_buffer, dict_buf, None)?
    };
    let mut keys = vec![0u32; wd.row_count() as usize];
    wd.unpack_ids(&mut keys)?;
    let nulls = build_page_arrow_nulls(page);
    let key_array = PrimitiveArray::<UInt32Type>::new(ScalarBuffer::from(keys), nulls);
    Ok(Some(DictionaryArray::try_new(key_array, Arc::new(values))?))
}

fn page_finish_selected_string_array(
    page: FrsePage<'_>,
    data: Vec<u8>,
    byte_offsets: Vec<u32>,
    nulls: Option<NullBuffer>,
) -> Result<StringArray, FrseArrowError> {
    let whole_dict_utf8_checked = page.whole_dictionary().is_some_and(|wd| {
        wd.dictionary_data().is_some_and(|d| data.len() > d.len())
            && validate_utf8_whole_dict(&wd).is_ok()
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

fn page_decode_to_byte_array<T: ByteArrayType, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
    overflow_detail: &'static str,
) -> Result<GenericByteArray<T>, FrseArrowError>
where
    T::Offset: ArrowByteOffset,
{
    T::Offset::check_total_bytes(page.total_raw_bytes(), overflow_detail)?;
    let whole_dict_utf8_checked = if VALIDATE_UTF8 && let Some(wd) = page.whole_dictionary() {
        validate_utf8_whole_dict(&wd)?;
        true
    } else {
        false
    };
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode().all(&mut data, &mut byte_offsets);
    if VALIDATE_UTF8 && !whole_dict_utf8_checked {
        validate_utf8_with_offsets(&data, &byte_offsets)?;
    }
    let offset_buffer = T::Offset::from_u32_offsets(byte_offsets, data.len(), overflow_detail)?;
    let nulls = build_page_arrow_nulls(page);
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

fn page_build_views<const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if page.total_raw_bytes() == 0 {
        return Ok((vec![0u128; page.row_count() as usize], Vec::new()));
    }
    if let Some(wd) = page.whole_dictionary() {
        return page_whole_dict_range_views::<VALIDATE_UTF8>(&wd, 0..wd.row_count());
    }
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    page.decode().all(&mut data, &mut byte_offsets);
    let (raw_views, buffers) = flat_views::<VALIDATE_UTF8>(data, &byte_offsets)?;
    assert_eq!(
        raw_views.len(),
        page.row_count() as usize,
        "one view per page row"
    );
    Ok((raw_views, buffers))
}

fn page_dictionary_view_parts<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let dict_count = wd.dictionary_count();
    if let Some(dictionary_bytes) = wd.dictionary_data() {
        if VALIDATE_UTF8 {
            validate_utf8_whole_dict(wd)?;
        }
        let mut views = Vec::with_capacity(dict_count as usize);
        let mut any_out_of_line = false;
        for id in 0..dict_count {
            let start = wd.dictionary_offset(id).expect("flat dictionary offset");
            let end = wd
                .dictionary_offset(id + 1)
                .expect("flat dictionary offset");
            views.push(encode_byte_view(dictionary_bytes, start..end));
            any_out_of_line |= (end - start) as usize > VIEW_INLINE_LEN_MAX;
        }
        if !any_out_of_line {
            return Ok((views, Vec::new()));
        }
        if dictionary_bytes.len() > i32::MAX as usize {
            return Err(FrseError::OffsetOverflow {
                detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
            }
            .into());
        }
        return Ok((views, vec![Buffer::from_slice_ref(dictionary_bytes)]));
    }

    let mut dict_data = Vec::new();
    let mut dict_offsets = Vec::new();
    wd.materialize_dict(&mut dict_data, &mut dict_offsets);
    if VALIDATE_UTF8 {
        validate_utf8_with_offsets(&dict_data, &dict_offsets)?;
    }
    let (views, any_out_of_line) = build_views_from_u32_offsets(&dict_data, &dict_offsets);
    if !any_out_of_line {
        return Ok((views, Vec::new()));
    }
    if dict_data.len() > i32::MAX as usize {
        return Err(FrseError::OffsetOverflow {
            detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
        }
        .into());
    }
    Ok((views, vec![Buffer::from_vec(dict_data)]))
}

#[inline]
fn page_push_compacted_dictionary_view<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    dictionary_id: u32,
    entry_scratch: &mut Vec<u8>,
    seen_views: &mut Option<CompactedViewCache>,
    raw_views: &mut Vec<u128>,
    out_of_line_data: &mut Vec<u8>,
) -> Result<(), FrseArrowError> {
    let bytes: &[u8] = if let Some(flat_entry) = wd.flat_dictionary_entry(dictionary_id)? {
        flat_entry
    } else {
        wd.dictionary_entry_into(dictionary_id, entry_scratch)?;
        entry_scratch.as_slice()
    };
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
        return Err(FrseError::OffsetOverflow {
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
            .expect("selected view count is bounded by page row_count (u32)");
        cache.insert(dictionary_id, view_pos);
    }
    raw_views.push(view);
    Ok(())
}

struct PageDictIdRange<'a> {
    wd: &'a WholeDictView<'a>,
    range: Range<u32>,
}

impl DictionaryIdSource for PageDictIdRange<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        if let ControlFlow::Break(err) = self.wd.try_for_each_id_chunk(self.range, |id_chunk| {
            for &dictionary_id in id_chunk {
                if let Err(err) = visit(dictionary_id) {
                    return ControlFlow::Break(err);
                }
            }
            ControlFlow::Continue(())
        })? {
            return Err(err);
        }
        Ok(())
    }

    fn fill_views(
        self,
        dictionary_views: &[u128],
        raw_views: &mut Vec<u128>,
    ) -> Result<(), FrseArrowError> {
        let ControlFlow::Continue(()) = self.wd.try_for_each_id_chunk(self.range, |id_chunk| {
            raw_views.extend(
                id_chunk
                    .iter()
                    .map(|&dictionary_id| dictionary_views[dictionary_id as usize]),
            );
            ControlFlow::<std::convert::Infallible>::Continue(())
        })?;
        Ok(())
    }
}

struct PageDictIdTake<'a> {
    wd: &'a WholeDictView<'a>,
    indices: &'a [u32],
}

impl DictionaryIdSource for PageDictIdTake<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        for &row_index in self.indices {
            let dictionary_id = self.wd.id_at(row_index)?;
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
            let dictionary_id = self.wd.id_at(row_index)?;
            raw_views.push(dictionary_views[dictionary_id as usize]);
        }
        Ok(())
    }
}

struct PageDictIdMask<'a> {
    wd: &'a WholeDictView<'a>,
    mask: &'a [u64],
}

impl DictionaryIdSource for PageDictIdMask<'_> {
    fn for_each_id(
        self,
        mut visit: impl FnMut(u32) -> Result<(), FrseArrowError>,
    ) -> Result<(), FrseArrowError> {
        let row_count = self.wd.row_count() as usize;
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
                    visit(self.wd.id_at(row_id)?)?;
                }
            } else {
                let start = u32::try_from(base_row).expect("row index fits in u32");
                let end = start + u32::try_from(group_len).expect("group_len <= 64");
                self.wd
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

fn page_whole_dict_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    selected_len: usize,
    source: impl DictionaryIdSource,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if selected_len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if should_compact_dictionary_views(selected_len, wd.dictionary_count()) {
        let mut raw_views = Vec::with_capacity(selected_len);
        let mut out_of_line_data = Vec::new();
        let mut entry_scratch = Vec::new();
        let mut seen_views = (selected_len > 2)
            .then(|| CompactedViewCache::new(selected_len.min(wd.dictionary_count() as usize)));
        source.for_each_id(|dictionary_id| {
            page_push_compacted_dictionary_view::<VALIDATE_UTF8>(
                wd,
                dictionary_id,
                &mut entry_scratch,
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
    let (dictionary_views, buffers) = page_dictionary_view_parts::<VALIDATE_UTF8>(wd)?;
    let mut raw_views = Vec::with_capacity(selected_len);
    source.fill_views(&dictionary_views, &mut raw_views)?;
    assert_eq!(raw_views.len(), selected_len, "one view per selected row");
    Ok((raw_views, buffers))
}

fn page_whole_dict_range_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    range: Range<u32>,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    let range_len = range.len();
    page_whole_dict_views::<VALIDATE_UTF8>(wd, range_len, PageDictIdRange { wd, range })
}

fn page_whole_dict_take_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    indices: &[u32],
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    page_whole_dict_views::<VALIDATE_UTF8>(wd, indices.len(), PageDictIdTake { wd, indices })
}

fn page_whole_dict_mask_views<const VALIDATE_UTF8: bool>(
    wd: &WholeDictView<'_>,
    mask: &[u64],
    selected_rows: usize,
) -> Result<(Vec<u128>, Vec<Buffer>), FrseArrowError> {
    if selected_rows == wd.row_count() as usize {
        return page_whole_dict_range_views::<VALIDATE_UTF8>(wd, 0..wd.row_count());
    }
    page_whole_dict_views::<VALIDATE_UTF8>(wd, selected_rows, PageDictIdMask { wd, mask })
}

fn page_mask_to_byte_view_array<T: arrow_array::types::ByteViewType, const VALIDATE_UTF8: bool>(
    page: FrsePage<'_>,
    mask: &[u64],
) -> Result<arrow_array::GenericByteViewArray<T>, FrseArrowError> {
    let selected_rows = validate_and_count_mask(mask, page.row_count() as usize)?;
    if selected_rows == 0 {
        return Ok(new_validated_byte_view_array::<T>(
            Vec::new(),
            Vec::new(),
            None,
        ));
    }
    let (raw_views, buffers) = if page.total_raw_bytes() == 0 {
        (vec![0u128; selected_rows], Vec::new())
    } else if let Some(wd) = page.whole_dictionary() {
        page_whole_dict_mask_views::<VALIDATE_UTF8>(&wd, mask, selected_rows)?
    } else {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        page.decode().mask(mask, &mut data, &mut byte_offsets)?;
        flat_views::<VALIDATE_UTF8>(data, &byte_offsets)?
    };
    let nulls = if page.has_nulls() {
        exported_nulls(selected_rows, |validity_bytes| {
            page.decode().validity_mask(mask, validity_bytes)
        })?
    } else {
        None
    };
    Ok(new_validated_byte_view_array::<T>(
        raw_views, buffers, nulls,
    ))
}

#[cfg(test)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_schema::ArrowError;
    use frse::AnchorMode;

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

        let large_binary_input = LargeBinaryArray::from(binary_values.clone());
        let large_binary_block = codec.encode_arrow(&large_binary_input).unwrap();
        assert_eq!(
            large_binary_block.to_large_binary_array().unwrap(),
            large_binary_input
        );

        let binary_view_input = BinaryViewArray::from(binary_values.clone());
        let binary_view_block = codec.encode_arrow(&binary_view_input).unwrap();
        assert_eq!(
            binary_view_block.as_bytes(),
            binary_block.as_bytes(),
            "BinaryViewArray encode_arrow must match BinaryArray bit-for-bit"
        );
        assert!(
            binary_view_block
                .to_binary_view_array()
                .unwrap()
                .iter()
                .eq(binary_values.iter().copied())
        );

        // StringViewArray (full and sliced with unaligned null offset) roundtrip.
        let base_values = sample_nullable_strings();
        let full_views = StringViewArray::from(base_values.clone());
        let full_strings = StringArray::from(base_values.clone());
        assert_eq!(
            codec.encode_arrow(&full_views).unwrap().as_bytes(),
            codec.encode_arrow(&full_strings).unwrap().as_bytes(),
            "StringViewArray encode_arrow must match StringArray bit-for-bit"
        );
        let sliced_views = full_views.slice(5, 100);
        let sliced_strings = full_strings.slice(5, 100);
        let sliced_block = codec.encode_arrow(&sliced_views).unwrap();
        assert_eq!(
            sliced_block.as_bytes(),
            codec.encode_arrow(&sliced_strings).unwrap().as_bytes(),
            "sliced StringViewArray encode_arrow must match sliced StringArray bit-for-bit"
        );
        let expected_sliced: Vec<Option<&str>> =
            base_values[5..105].iter().map(Option::as_deref).collect();
        assert_string_views_match(
            &sliced_block.to_string_view_array().unwrap(),
            &expected_sliced,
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
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);

        let dict_array = block
            .to_dictionary_string_array()
            .unwrap()
            .expect("WholeDictionary exports DictionaryArray");
        let dict_strings = dict_array.values().as_string::<i32>();
        let views = block.to_string_view_array().unwrap();
        let dict_bytes_len = {
            let (mut d, mut o) = (Vec::new(), Vec::new());
            block
                .as_page()
                .whole_dictionary()
                .unwrap()
                .materialize_dict(&mut d, &mut o);
            d.len()
        };
        assert_eq!(views.data_buffers()[0].len(), dict_bytes_len);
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
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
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
        assert_eq!(
            bin_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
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

        // Empty array (0 rows) and empty range/take.
        let empty = StringArray::from(Vec::<Option<&str>>::new());
        let empty_block = codec.encode_arrow(&empty).unwrap();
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
        assert!(cutoff_block.to_dictionary_string_array().unwrap().is_none());

        // Out-of-bounds take on WholeDictionary and Framed blocks.
        let dict_block = codec
            .encode_arrow(&StringArray::from(vec!["same_long_value"; 64]))
            .unwrap();
        assert_eq!(
            dict_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        let err = dict_block
            .take_to_string_view_array(&[64])
            .expect_err("index at row_count must be rejected");
        assert!(matches!(
            err,
            FrseArrowError::Codec(FrseError::IdOutOfBounds { id: 64 })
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
            whole_dictionary_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        let framed_block = codec
            .encode_arrow(&BinaryArray::from(vec![Some(invalid), None]))
            .unwrap();
        assert_ne!(
            framed_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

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
            .to_dictionary_string_array()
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
        assert_eq!(dict_b.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        let framed_owned: Vec<Option<String>> = (0..64)
            .map(|i| (i % 9 != 0).then(|| format!("row_{i:08}")))
            .collect();
        let framed_vals: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
        let framed_b = codec
            .encode_arrow(&StringArray::from(framed_owned.clone()))
            .unwrap();
        assert_ne!(
            framed_b.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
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

    fn assert_empty_selection_has_no_buffers(blk: &FrseBuf<Vec<u8>>) {
        assert!(
            blk.range_to_string_view_array(5..5)
                .unwrap()
                .data_buffers()
                .is_empty()
        );
        assert!(
            blk.take_to_string_view_array(&[])
                .unwrap()
                .data_buffers()
                .is_empty()
        );
        let oob = blk.as_page().row_count();
        assert!(matches!(
            blk.take_to_string_view_array(&[0, oob]),
            Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == oob
        ));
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
        assert_eq!(big_b.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        let full_dict_bytes = {
            let (mut d, mut o) = (Vec::new(), Vec::new());
            big_b
                .as_page()
                .whole_dictionary()
                .unwrap()
                .materialize_dict(&mut d, &mut o);
            d.len()
        };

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
        assert_empty_selection_has_no_buffers(&big_b);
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
                blk.as_page().anchor_mode() == AnchorMode::WholeDictionary,
                expect_dict
            );
            assert!(!blk.as_page().has_nulls());
            let n = blk.as_page().row_count();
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
                Err(FrseArrowError::Codec(FrseError::RangeOutOfBounds { .. }))
            ));
            assert!(matches!(
                blk.range_to_string_view_array(Range { start: 10, end: 5 }),
                Err(FrseArrowError::Codec(FrseError::RangeOutOfBounds { .. }))
            ));
            assert!(matches!(
                blk.take_to_string_array(&[0, n]),
                Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == n
            ));
        }
    }

    fn assert_all_string_decoders_reject_invalid_utf8(b: &FrseBuf<Vec<u8>>) {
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
            assert_eq!(
                b.as_page().anchor_mode() == AnchorMode::WholeDictionary,
                is_dict
            );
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
        assert_ne!(
            split_framed.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        assert_eq!(
            split_dict.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        for b in [&split_framed, &split_dict] {
            assert_all_string_decoders_reject_invalid_utf8(b);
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
        assert_eq!(
            ool_dict.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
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
        assert_eq!(
            encoded.as_page().anchor_mode(),
            AnchorMode::Direct,
            "{label}"
        );
        assert_eq!(
            encoded.as_page().residual_mode(),
            frse::ResidualMode::Empty,
            "{label}"
        );
        let block = FrsePage::open(encoded.as_bytes(), &frse::DecodeOptions::new()).unwrap();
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

    fn verify_mask_parity_on_block(
        block: &FrseBuf<Vec<u8>>,
        expected: &[Option<&str>],
        mask: &[u64],
    ) {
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
        assert_eq!(
            dict_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        assert_ne!(
            framed_block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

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
                    Err(FrseArrowError::Codec(FrseError::BufferTooSmall {
                        required: 4
                    }))
                ));
            }
            for mask in &masks {
                verify_mask_parity_on_block(block, expected, mask);
            }
        }
    }

    /// `FrseEncoderArrowExt` + `FrsePageArrowExt` round-trips across `StringArray`,
    /// `LargeStringArray`, `StringViewArray`, `BinaryArray`, `LargeBinaryArray`,
    /// `BinaryViewArray`, `DictionaryArray` (string & binary), range/take/mask, and NULLs
    /// (both partial NULLs and all-NULL).
    #[test]
    #[allow(
        clippy::cognitive_complexity,
        clippy::too_many_lines,
        reason = "end-to-end Arrow roundtrip test covering all page array targets"
    )]
    fn encoder_arrow_and_page_arrow_ext_roundtrip() {
        let mut encoder = FrseEncoder::new();

        // 1. Framed nullable StringArray (sliced with unaligned NullBuffer bit offset) +
        //    StringViewArray roundtrip, plus range / take / mask.
        let base_values = sample_nullable_strings();
        let full_strings = StringArray::from(base_values.clone());
        let sliced_strings = full_strings.slice(5, 100);
        let expected: Vec<Option<&str>> =
            base_values[5..105].iter().map(Option::as_deref).collect();

        let est = encoder.estimate_arrow(&sliced_strings).unwrap();
        assert!(est.estimated_bytes() >= 80);

        let buf = encoder.encode_arrow(&sliced_strings).unwrap();
        let mut reused_wire = Vec::with_capacity(4096);
        let cap_before = reused_wire.capacity();
        let into_page = encoder
            .encode_arrow_into(&sliced_strings, &mut reused_wire)
            .unwrap();
        assert_eq!(into_page.wire_bytes(), buf.as_bytes());
        assert!(reused_wire.capacity() >= cap_before);
        let page = FrsePage::open(buf.as_bytes(), &frse::DecodeOptions::new()).unwrap();

        // Verify both FrseBuf forwarding and FrsePage direct methods.
        assert!(
            FrsePageArrowExt::to_string_array(&buf)
                .unwrap()
                .iter()
                .eq(expected.iter().copied())
        );
        assert!(
            page.to_large_string_array()
                .unwrap()
                .iter()
                .eq(expected.iter().copied())
        );
        assert_string_views_match(&page.to_string_view_array().unwrap(), &expected);
        assert!(page.to_dictionary_string_array().unwrap().is_none());
        assert!(page.to_dictionary_binary_array().unwrap().is_none());

        // StringViewArray encode_arrow matches StringArray bit-for-bit.
        let full_views = StringViewArray::from(base_values.clone());
        let sliced_views = full_views.slice(5, 100);
        let views_buf = encoder.encode_arrow(&sliced_views).unwrap();
        assert_eq!(views_buf.as_bytes(), buf.as_bytes());

        // Range, take, and mask on FrsePage.
        let range_expected = &expected[7..53];
        assert!(
            page.range_to_string_array(7..53)
                .unwrap()
                .iter()
                .eq(range_expected.iter().copied())
        );
        assert_string_views_match(
            &page.range_to_string_view_array(7..53).unwrap(),
            range_expected,
        );

        let take_indices = [99u32, 0, 2, 7, 2, 50];
        let take_expected: Vec<Option<&str>> = take_indices
            .iter()
            .map(|&idx| expected[idx as usize])
            .collect();
        assert!(
            page.take_to_string_array(&take_indices)
                .unwrap()
                .iter()
                .eq(take_expected.iter().copied())
        );
        assert_string_views_match(
            &page.take_to_string_view_array(&take_indices).unwrap(),
            &take_expected,
        );

        let mask = [0x5555_5555_5555_5555u64, 0x0000_000F_FFFF_FFFFu64];
        let mask_sa = page.mask_to_string_array(&mask).unwrap();
        let mask_sv = page.mask_to_string_view_array(&mask).unwrap();
        let mask_expected: Vec<Option<&str>> = mask_sa.iter().collect();
        assert_string_views_match(&mask_sv, &mask_expected);

        // 2. BinaryArray / LargeBinaryArray / BinaryViewArray with non-UTF-8 bytes & NULLs.
        let binary_values: Vec<Option<&[u8]>> = vec![
            Some(&[0xFF, 0xFE, 0x00, 0x80]),
            None,
            Some(b"valid_ascii_and_more_than_12_bytes"),
            Some(b""),
        ];
        let binary_input = BinaryArray::from(binary_values.clone());
        let bin_buf = encoder.encode_arrow(&binary_input).unwrap();
        let bin_page = FrsePage::open_trusted(bin_buf.as_bytes()).unwrap();
        assert_eq!(bin_page.to_binary_array().unwrap(), binary_input);
        assert_eq!(
            bin_page.to_large_binary_array().unwrap(),
            LargeBinaryArray::from(binary_values.clone())
        );
        assert!(
            bin_page
                .to_binary_view_array()
                .unwrap()
                .iter()
                .eq(binary_values.iter().copied())
        );
        assert!(matches!(
            bin_page.to_string_array(),
            Err(FrseArrowError::Arrow(_))
        ));
        assert!(matches!(
            bin_page.to_string_view_array(),
            Err(FrseArrowError::Arrow(_))
        ));

        // 3. WholeDictionary: to_dictionary_string_array, to_dictionary_binary_array, views, mask.
        let mut dict_vals: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
        for row_index in 0..136usize {
            dict_vals.push(match row_index % 10 {
                0 => None,
                1 | 2 => Some("region_us_east_1_primary"),
                3 | 4 => Some("region_eu_west_1_secondary"),
                _ => Some("short"),
            });
        }
        let dict_buf = encoder
            .encode_arrow(&StringArray::from(dict_vals.clone()))
            .unwrap();
        let dict_page = dict_buf.as_page();
        assert_eq!(dict_page.anchor_mode(), AnchorMode::WholeDictionary);

        let dict_str = dict_page
            .to_dictionary_string_array()
            .unwrap()
            .expect("WholeDictionary exports string DictionaryArray");
        let dict_str_values = dict_str.values().as_string::<i32>();
        for (row_index, &exp) in dict_vals.iter().enumerate() {
            assert_eq!(dict_str.is_valid(row_index), exp.is_some());
            if let Some(s) = exp {
                assert_eq!(
                    dict_str_values.value(dict_str.keys().value(row_index) as usize),
                    s
                );
            }
        }

        let dict_bin = dict_page
            .to_dictionary_binary_array()
            .unwrap()
            .expect("WholeDictionary exports binary DictionaryArray");
        let dict_bin_values = dict_bin.values().as_binary::<i32>();
        for (row_index, &exp) in dict_vals.iter().enumerate() {
            assert_eq!(dict_bin.is_valid(row_index), exp.is_some());
            if let Some(s) = exp {
                assert_eq!(
                    dict_bin_values.value(dict_bin.keys().value(row_index) as usize),
                    s.as_bytes()
                );
            }
        }

        assert_string_views_match(&dict_page.to_string_view_array().unwrap(), &dict_vals);
        assert_string_views_match(
            &dict_page.range_to_string_view_array(60..140).unwrap(),
            &dict_vals[60..140],
        );
        let dict_take = [199u32, 0, 64, 65, 64];
        let dict_take_exp: Vec<Option<&str>> =
            dict_take.iter().map(|&i| dict_vals[i as usize]).collect();
        assert_string_views_match(
            &dict_page.take_to_string_view_array(&dict_take).unwrap(),
            &dict_take_exp,
        );
        let dict_mask = [0b10101u64, u64::MAX, 0b11, 0b1];
        let dict_mask_sa = dict_page.mask_to_string_array(&dict_mask).unwrap();
        let dict_mask_sv = dict_page.mask_to_string_view_array(&dict_mask).unwrap();
        let dict_mask_exp: Vec<Option<&str>> = dict_mask_sa.iter().collect();
        assert_string_views_match(&dict_mask_sv, &dict_mask_exp);

        // 4. All-NULL and empty pages preserve exact null buffers and zero data buffers.
        let all_null = StringArray::from(vec![Option::<&str>::None; 32]);
        let null_buf = encoder.encode_arrow(&all_null).unwrap();
        assert!(null_buf.as_page().all_null());
        assert_eq!(
            FrsePageArrowExt::to_string_array(&null_buf).unwrap(),
            all_null
        );
        let null_views = FrsePageArrowExt::to_string_view_array(&null_buf).unwrap();
        assert_eq!(null_views.len(), 32);
        assert_eq!(null_views.null_count(), 32);
        assert!(null_views.data_buffers().is_empty());

        let empty = StringArray::from(Vec::<Option<&str>>::new());
        let empty_buf = encoder.encode_arrow(&empty).unwrap();
        assert_eq!(
            FrsePageArrowExt::to_string_array(&empty_buf).unwrap().len(),
            0
        );
        assert!(
            FrsePageArrowExt::to_string_view_array(&empty_buf)
                .unwrap()
                .data_buffers()
                .is_empty()
        );
    }
}
