//! Zero-`unsafe` Apache Arrow (`arrow-array` / `arrow-buffer` / `arrow-schema`) integration for
//! [`frse`].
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

use arrow_array::types::UInt32Type;
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, LargeBinaryArray, LargeStringArray,
    PrimitiveArray, StringArray, StringViewArray,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::ArrowError;
use frse::{
    CodecError, ColumnOffset, EncodeOptions, FrseBlock, FrseCodec, RowError, WholeDictionaryExport,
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
        let validity = extract_arrow_validity(array.nulls(), array.len());
        self.encode_offsets_with_options(
            array.flat_values(),
            array.flat_offsets(),
            validity.as_deref(),
            options,
        )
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
    /// dictionary buffer; expanded row bytes are never materialized.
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
    /// views point into one copy of the deduplicated dictionary; row bytes are never expanded.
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
    /// For `WholeDictionary`, views point into one copy of the deduplicated dictionary; row bytes
    /// are never expanded.
    ///
    /// # Errors
    /// Returns [`FrseArrowError::Codec`] wrapping [`CodecError::Row`] or
    /// [`CodecError::OffsetOverflow`], or [`FrseArrowError::Arrow`] (invalid UTF-8).
    fn take_to_string_view_array(&self, indices: &[u32])
    -> Result<StringViewArray, FrseArrowError>;
}

impl FrseBlockArrowExt for FrseBlock {
    fn to_string_array(&self) -> Result<StringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode_all(&mut data, &mut byte_offsets);
        let offset_buffer = u32_offsets_to_i32(byte_offsets, data.len())?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(StringArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode_all(&mut data, &mut byte_offsets);
        let offset_buffer = u32_offsets_to_i64(byte_offsets);
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(LargeStringArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode_all(&mut data, &mut byte_offsets);
        let offset_buffer = u32_offsets_to_i32(byte_offsets, data.len())?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(BinaryArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode_all(&mut data, &mut byte_offsets);
        let offset_buffer = u32_offsets_to_i64(byte_offsets);
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(LargeBinaryArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_string_view_array(&self) -> Result<StringViewArray, FrseArrowError> {
        let (raw_views, buffers) = build_block_views(self)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(StringViewArray::try_new(
            ScalarBuffer::from(raw_views),
            buffers,
            nulls,
        )?)
    }

    fn to_binary_view_array(&self) -> Result<BinaryViewArray, FrseArrowError> {
        let (raw_views, buffers) = build_block_views(self)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(BinaryViewArray::try_new(
            ScalarBuffer::from(raw_views),
            buffers,
            nulls,
        )?)
    }

    fn to_dictionary_array(&self) -> Result<Option<DictionaryArray<UInt32Type>>, FrseArrowError> {
        let Some(export) = self.as_whole_dictionary() else {
            return Ok(None);
        };
        if export.dictionary_data().len() > i32::MAX as usize {
            return Err(CodecError::OffsetOverflow {
                detail: "WholeDictionary dictionary data exceeds i32::MAX",
            }
            .into());
        }
        // The length check above bounds every offset only if the offsets end at the data length.
        assert_eq!(
            export
                .dictionary_offsets()
                .last()
                .map(|&offset| offset as usize),
            Some(export.dictionary_data().len()),
            "WholeDictionary offsets end at the dictionary data length"
        );
        let dictionary_offsets: Vec<i32> = export
            .dictionary_offsets()
            .iter()
            .map(|&offset| {
                i32::try_from(offset).expect("offsets end at the data length checked above")
            })
            .collect();
        let values = StringArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(dictionary_offsets)),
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
        self.decode_range(range.clone(), &mut data, &mut byte_offsets)?;
        let offset_buffer = u32_offsets_to_i32(byte_offsets, data.len())?;
        let nulls = exported_nulls(range.len(), move |validity_bytes| {
            self.copy_validity_range(range, validity_bytes)
        })?;
        Ok(StringArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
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
            whole_dictionary_range_views(&export, range.clone())?
        } else {
            let mut data = Vec::new();
            let mut byte_offsets = Vec::new();
            self.decode_range(range.clone(), &mut data, &mut byte_offsets)?;
            flat_views(data, &byte_offsets)?
        };
        let nulls = exported_nulls(range.len(), move |validity_bytes| {
            self.copy_validity_range(range, validity_bytes)
        })?;
        Ok(StringViewArray::try_new(
            ScalarBuffer::from(raw_views),
            buffers,
            nulls,
        )?)
    }

    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut byte_offsets = Vec::new();
        self.decode_indices(indices, &mut data, &mut byte_offsets)?;
        let offset_buffer = u32_offsets_to_i32(byte_offsets, data.len())?;
        let nulls = exported_nulls(indices.len(), |validity_bytes| {
            self.copy_validity_indices(indices, validity_bytes)
        })?;
        Ok(StringArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn take_to_string_view_array(
        &self,
        indices: &[u32],
    ) -> Result<StringViewArray, FrseArrowError> {
        let (raw_views, buffers) = if let Some(export) = self.as_whole_dictionary() {
            whole_dictionary_take_views(&export, indices)?
        } else {
            let mut data = Vec::new();
            let mut byte_offsets = Vec::new();
            self.decode_indices(indices, &mut data, &mut byte_offsets)?;
            flat_views(data, &byte_offsets)?
        };
        let nulls = exported_nulls(indices.len(), |validity_bytes| {
            self.copy_validity_indices(indices, validity_bytes)
        })?;
        Ok(StringViewArray::try_new(
            ScalarBuffer::from(raw_views),
            buffers,
            nulls,
        )?)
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
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&(range.end - range.start).to_le_bytes());
    if bytes.len() <= VIEW_INLINE_LEN_MAX {
        raw[4..4 + bytes.len()].copy_from_slice(bytes);
    } else {
        // Bytes 8..12 hold the buffer index, which is always 0 and already zeroed.
        raw[4..8].copy_from_slice(&bytes[0..4]);
        raw[12..16].copy_from_slice(&range.start.to_le_bytes());
    }
    u128::from_le_bytes(raw)
}

fn build_dictionary_views(export: &WholeDictionaryExport<'_>) -> Vec<u128> {
    let data = export.dictionary_data();
    let byte_offsets = export.dictionary_offsets();
    let dictionary_count = export.dictionary_count() as usize;
    assert_eq!(
        byte_offsets.len(),
        dictionary_count + 1,
        "the dictionary has one offset per entry plus the end"
    );
    let mut views = Vec::with_capacity(dictionary_count);
    for entry_index in 0..dictionary_count {
        views.push(encode_byte_view(
            data,
            byte_offsets[entry_index]..byte_offsets[entry_index + 1],
        ));
    }
    views
}

fn build_views_from_u32_offsets(data: &[u8], byte_offsets: &[u32]) -> Vec<u128> {
    let row_count = byte_offsets
        .len()
        .checked_sub(1)
        .expect("decoded row offsets are a prefix-sum array that starts with offsets[0]");
    let mut views = Vec::with_capacity(row_count);
    for row_index in 0..row_count {
        views.push(encode_byte_view(
            data,
            byte_offsets[row_index]..byte_offsets[row_index + 1],
        ));
    }
    assert_eq!(views.len(), row_count, "one view per decoded row");
    views
}

fn build_block_views(block: &FrseBlock) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    if let Some(export) = block.as_whole_dictionary() {
        return whole_dictionary_range_views(&export, 0..export.row_count());
    }
    let mut data = Vec::new();
    let mut byte_offsets = Vec::new();
    block.decode_all(&mut data, &mut byte_offsets);
    let (raw_views, buffers) = flat_views(data, &byte_offsets)?;
    assert_eq!(
        raw_views.len(),
        block.row_count() as usize,
        "one view per block row"
    );
    Ok((raw_views, buffers))
}

/// Views for every `WholeDictionary` entry, plus the buffers they point into (the one dictionary
/// buffer).
fn dictionary_view_parts(
    export: &WholeDictionaryExport<'_>,
) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    let dictionary_bytes = export.dictionary_data();
    if dictionary_bytes.len() > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
        });
    }
    Ok((
        build_dictionary_views(export),
        view_buffers(Buffer::from_slice_ref(dictionary_bytes)),
    ))
}

/// Views for the `WholeDictionary` rows in `range`, pointing into one copy of the dictionary.
fn whole_dictionary_range_views(
    export: &WholeDictionaryExport<'_>,
    range: Range<u32>,
) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    let (dictionary_views, buffers) = dictionary_view_parts(export)?;
    let mut raw_views = Vec::with_capacity(range.len());
    let mut id_chunk = [0u32; 64];
    let mut row_offset = range.start;
    while row_offset < range.end {
        // Saturating is exact here: the chunk end is clamped to `range.end` anyway.
        let chunk_end = row_offset.saturating_add(64).min(range.end);
        let chunk_len = (chunk_end - row_offset) as usize;
        export.unpack_ids_range(row_offset..chunk_end, &mut id_chunk[..chunk_len])?;
        for &dictionary_id in &id_chunk[..chunk_len] {
            raw_views.push(dictionary_views[dictionary_id as usize]);
        }
        row_offset = chunk_end;
    }
    assert_eq!(
        raw_views.len(),
        range.len(),
        "one view per row in the range"
    );
    Ok((raw_views, buffers))
}

/// Views for the `WholeDictionary` rows at `indices`, pointing into one copy of the dictionary.
fn whole_dictionary_take_views(
    export: &WholeDictionaryExport<'_>,
    indices: &[u32],
) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    let (dictionary_views, buffers) = dictionary_view_parts(export)?;
    let row_count = export.row_count();
    for &row_index in indices {
        if row_index >= row_count {
            return Err(RowError::IdOutOfBounds { id: row_index }.into());
        }
    }
    let mut raw_views = Vec::with_capacity(indices.len());
    for &row_index in indices {
        let dictionary_id = export.id_at(row_index)? as usize;
        raw_views.push(dictionary_views[dictionary_id]);
    }
    assert_eq!(raw_views.len(), indices.len(), "one view per index");
    Ok((raw_views, buffers))
}

/// Views for decoded rows (`data` split at `offsets`), plus the buffers they point into (`data`).
fn flat_views(data: Vec<u8>, byte_offsets: &[u32]) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    if data.len() > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "Arrow ByteView buffer exceeds i32::MAX",
        });
    }
    let raw_views = build_views_from_u32_offsets(&data, byte_offsets);
    Ok((raw_views, view_buffers(Buffer::from_vec(data))))
}

/// The data buffers of a view array whose views all point into buffer 0: none when `buffer` is
/// empty (every view is then inline), otherwise just `buffer`.
fn view_buffers(buffer: Buffer) -> Vec<Buffer> {
    if buffer.is_empty() {
        Vec::new()
    } else {
        vec![buffer]
    }
}

/// The validity bits of an Arrow array with at least one NULL, as a bitmap starting at bit 0:
/// zero-copy when the array's bit offset is byte-aligned, one word-wise copy otherwise.
fn extract_arrow_validity(nulls: Option<&NullBuffer>, len: usize) -> Option<Buffer> {
    let null_buffer = nulls?;
    assert_eq!(
        null_buffer.len(),
        len,
        "an Arrow array's null buffer has one bit per element"
    );
    if null_buffer.null_count() == 0 {
        return None;
    }
    let validity = null_buffer.inner().sliced();
    assert_eq!(
        validity.len(),
        len.div_ceil(8),
        "a sliced Arrow bitmap holds exactly ceil(len / 8) bytes"
    );
    Some(validity)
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

fn u32_offsets_to_i32(
    byte_offsets: Vec<u32>,
    data_len: usize,
) -> Result<OffsetBuffer<i32>, CodecError> {
    // The `data_len <= i32::MAX` check below bounds every offset only if the offsets end at
    // `data_len`, which the decoder guarantees.
    assert_eq!(
        byte_offsets.last().map(|&offset| offset as usize),
        Some(data_len),
        "decoded offsets end at the decoded byte length"
    );
    if data_len > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "decoded byte length exceeds Arrow Utf8 i32::MAX",
        });
    }
    let i32_offsets: Vec<i32> = byte_offsets
        .into_iter()
        .map(|offset| i32::try_from(offset).expect("offsets end at data_len, checked above"))
        .collect();
    Ok(OffsetBuffer::new(ScalarBuffer::from(i32_offsets)))
}

fn u32_offsets_to_i64(byte_offsets: Vec<u32>) -> OffsetBuffer<i64> {
    let i64_offsets: Vec<i64> = byte_offsets.into_iter().map(i64::from).collect();
    OffsetBuffer::new(ScalarBuffer::from(i64_offsets))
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

    /// Codec failures (here an out-of-range row range) stay typed `CodecError`s with the codec
    /// error as the source.
    #[test]
    fn codec_failures_keep_their_codec_error() {
        let block = FrseCodec::default()
            .encode_arrow(&StringArray::from(vec!["a", "b"]))
            .unwrap();
        let err = block
            .range_to_string_array(1..5)
            .expect_err("range past the block");
        assert!(matches!(
            err,
            FrseArrowError::Codec(CodecError::Row(RowError::RangeOutOfBounds { .. }))
        ));
        let source = std::error::Error::source(&err).expect("codec error is the source");
        assert!(source.is::<CodecError>());
    }
}
