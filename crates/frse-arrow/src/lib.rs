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
    CodecError, ColumnOffset, FrseBlock, FrseCodec, RowError, SeedDictionary, WholeDictionaryExport,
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

    /// Optional Arrow validity bitmap.
    fn null_buffer(&self) -> Option<&NullBuffer>;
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

            #[inline]
            fn null_buffer(&self) -> Option<&NullBuffer> {
                self.nulls()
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
        self.encode_arrow_with_seed(array, None)
    }

    /// Encode an Arrow byte/string array using an optional external [`SeedDictionary`].
    ///
    /// # Errors
    /// Returns [`CodecError`] if the array exceeds block limits (`> 4 GiB`) or has invalid
    /// offsets.
    fn encode_arrow_with_seed<A: ArrowByteArray>(
        &self,
        array: &A,
        seed: Option<&SeedDictionary>,
    ) -> Result<FrseBlock, CodecError>;
}

impl FrseCodecArrowExt for FrseCodec {
    fn encode_arrow_with_seed<A: ArrowByteArray>(
        &self,
        array: &A,
        seed: Option<&SeedDictionary>,
    ) -> Result<FrseBlock, CodecError> {
        let validity = extract_arrow_validity(array.null_buffer(), array.len());
        self.encode_offsets_with_seed_and_scratch(
            array.flat_values(),
            array.flat_offsets(),
            validity.as_deref(),
            seed,
            None,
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
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buffer = u32_offsets_to_i32(offsets, data.len())?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(StringArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_large_string_array(&self) -> Result<LargeStringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buffer = u32_offsets_to_i64(offsets);
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(LargeStringArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_binary_array(&self) -> Result<BinaryArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buffer = u32_offsets_to_i32(offsets, data.len())?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.row_count() as usize);
        Ok(BinaryArray::try_new(
            offset_buffer,
            Buffer::from_vec(data),
            nulls,
        )?)
    }

    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buffer = u32_offsets_to_i64(offsets);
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
        let mut offsets = Vec::new();
        self.decode_range(range.clone(), &mut data, &mut offsets)?;
        let offset_buffer = u32_offsets_to_i32(offsets, data.len())?;
        let mut validity_bytes = Vec::new();
        let has_nulls = self.copy_validity_range(range.clone(), &mut validity_bytes)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&validity_bytes), range.len())
        } else {
            None
        };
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
        if range.start > range.end || range.end > self.row_count() {
            return Err(RowError::RangeOutOfBounds {
                start: range.start,
                end: range.end,
            }
            .into());
        }
        let (raw_views, buffers) = if let Some(export) = self.as_whole_dictionary() {
            let dictionary_bytes = export.dictionary_data();
            if dictionary_bytes.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
                }
                .into());
            }
            let dictionary_views = build_dictionary_views(&export);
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
            let buffers = if dictionary_bytes.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_slice_ref(dictionary_bytes)]
            };
            (raw_views, buffers)
        } else {
            let mut data = Vec::new();
            let mut offsets = Vec::new();
            self.decode_range(range.clone(), &mut data, &mut offsets)?;
            if data.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView buffer exceeds i32::MAX",
                }
                .into());
            }
            let raw_views = build_views_from_u32_offsets(&data, &offsets);
            let buffers = if data.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_vec(data)]
            };
            (raw_views, buffers)
        };
        let mut validity_bytes = Vec::new();
        let has_nulls = self.copy_validity_range(range.clone(), &mut validity_bytes)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&validity_bytes), range.len())
        } else {
            None
        };
        Ok(StringViewArray::try_new(
            ScalarBuffer::from(raw_views),
            buffers,
            nulls,
        )?)
    }

    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, FrseArrowError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_indices(indices, &mut data, &mut offsets)?;
        let offset_buffer = u32_offsets_to_i32(offsets, data.len())?;
        let mut validity_bytes = Vec::new();
        let has_nulls = self.copy_validity_indices(indices, &mut validity_bytes)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&validity_bytes), indices.len())
        } else {
            None
        };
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
            let dictionary_bytes = export.dictionary_data();
            if dictionary_bytes.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
                }
                .into());
            }
            let row_count = self.row_count();
            for &row_index in indices {
                if row_index >= row_count {
                    return Err(RowError::IdOutOfBounds { id: row_index }.into());
                }
            }
            let dictionary_views = build_dictionary_views(&export);
            let mut raw_views = Vec::with_capacity(indices.len());
            for &row_index in indices {
                let dictionary_id = export.id_at(row_index)? as usize;
                raw_views.push(dictionary_views[dictionary_id]);
            }
            assert_eq!(raw_views.len(), indices.len(), "one view per index");
            let buffers = if dictionary_bytes.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_slice_ref(dictionary_bytes)]
            };
            (raw_views, buffers)
        } else {
            let mut data = Vec::new();
            let mut offsets = Vec::new();
            self.decode_indices(indices, &mut data, &mut offsets)?;
            if data.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView buffer exceeds i32::MAX",
                }
                .into());
            }
            let raw_views = build_views_from_u32_offsets(&data, &offsets);
            let buffers = if data.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_vec(data)]
            };
            (raw_views, buffers)
        };
        let mut validity_bytes = Vec::new();
        let has_nulls = self.copy_validity_indices(indices, &mut validity_bytes)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&validity_bytes), indices.len())
        } else {
            None
        };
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

const VIEW_INLINE_LEN_MAX: usize = 12;

/// View of `data[start..end]` in Arrow buffer `buffer_index`; `start`/`end` are the `u32` offsets
/// FRSE already produced, so the view length needs no narrowing.
#[inline]
fn encode_byte_view(data: &[u8], buffer_index: u32, start: u32, end: u32) -> u128 {
    assert!(start <= end, "decoded offsets are non-decreasing");
    assert!(
        end as usize <= data.len(),
        "decoded offsets end inside the decoded bytes"
    );
    let bytes = &data[start as usize..end as usize];
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&(end - start).to_le_bytes());
    if bytes.len() <= VIEW_INLINE_LEN_MAX {
        raw[4..4 + bytes.len()].copy_from_slice(bytes);
    } else {
        raw[4..8].copy_from_slice(&bytes[0..4]);
        raw[8..12].copy_from_slice(&buffer_index.to_le_bytes());
        raw[12..16].copy_from_slice(&start.to_le_bytes());
    }
    u128::from_le_bytes(raw)
}

fn build_dictionary_views(export: &WholeDictionaryExport<'_>) -> Vec<u128> {
    let data = export.dictionary_data();
    let offsets = export.dictionary_offsets();
    let dictionary_count = export.dictionary_count() as usize;
    assert_eq!(
        offsets.len(),
        dictionary_count + 1,
        "the dictionary has one offset per entry plus the end"
    );
    let mut views = Vec::with_capacity(dictionary_count);
    for entry_index in 0..dictionary_count {
        views.push(encode_byte_view(
            data,
            0,
            offsets[entry_index],
            offsets[entry_index + 1],
        ));
    }
    views
}

fn build_views_from_u32_offsets(data: &[u8], offsets: &[u32]) -> Vec<u128> {
    let row_count = offsets
        .len()
        .checked_sub(1)
        .expect("decoded row offsets are a prefix-sum array that starts with offsets[0]");
    let mut views = Vec::with_capacity(row_count);
    for row_index in 0..row_count {
        views.push(encode_byte_view(
            data,
            0,
            offsets[row_index],
            offsets[row_index + 1],
        ));
    }
    assert_eq!(views.len(), row_count, "one view per decoded row");
    views
}

fn build_block_views(block: &FrseBlock) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    if let Some(export) = block.as_whole_dictionary() {
        let dictionary_bytes = export.dictionary_data();
        if dictionary_bytes.len() > i32::MAX as usize {
            return Err(CodecError::OffsetOverflow {
                detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
            });
        }
        let dictionary_views = build_dictionary_views(&export);
        let row_count = export.row_count();
        let mut raw_views = Vec::with_capacity(row_count as usize);
        let mut id_chunk = [0u32; 64];
        let mut row_offset = 0u32;
        while row_offset < row_count {
            // Saturating is exact here: the chunk end is clamped to `row_count` anyway.
            let chunk_end = row_offset.saturating_add(64).min(row_count);
            let chunk_len = (chunk_end - row_offset) as usize;
            export.unpack_ids_range(row_offset..chunk_end, &mut id_chunk[..chunk_len])?;
            for &dictionary_id in &id_chunk[..chunk_len] {
                raw_views.push(dictionary_views[dictionary_id as usize]);
            }
            row_offset = chunk_end;
        }
        assert_eq!(
            raw_views.len(),
            row_count as usize,
            "one view per block row"
        );
        let buffers = if dictionary_bytes.is_empty() {
            Vec::new()
        } else {
            vec![Buffer::from_slice_ref(dictionary_bytes)]
        };
        return Ok((raw_views, buffers));
    }

    let mut data = Vec::new();
    let mut offsets = Vec::new();
    block.decode_all(&mut data, &mut offsets);
    if data.len() > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "Arrow ByteView buffer exceeds i32::MAX",
        });
    }
    let raw_views = build_views_from_u32_offsets(&data, &offsets);
    assert_eq!(
        raw_views.len(),
        block.row_count() as usize,
        "one view per block row"
    );
    let buffers = if data.is_empty() {
        Vec::new()
    } else {
        vec![Buffer::from_vec(data)]
    };
    Ok((raw_views, buffers))
}

fn extract_arrow_validity(nulls: Option<&NullBuffer>, len: usize) -> Option<Vec<u8>> {
    let null_buffer = nulls?;
    assert_eq!(
        null_buffer.len(),
        len,
        "an Arrow array's null buffer has one bit per element"
    );
    if null_buffer.null_count() == 0 {
        return None;
    }
    let inner = null_buffer.inner();
    if inner.offset() == 0 {
        let byte_len = len.div_ceil(8);
        return Some(inner.values()[..byte_len].to_vec());
    }
    let byte_len = len.div_ceil(8);
    let mut packed = vec![0u8; byte_len];
    for row_index in 0..len {
        if null_buffer.is_valid(row_index) {
            packed[row_index / 8] |= 1u8 << (row_index % 8);
        }
    }
    Some(packed)
}

fn build_arrow_nulls(validity: Option<&[u8]>, len: usize) -> Option<NullBuffer> {
    let validity_bytes = validity?;
    assert_eq!(
        validity_bytes.len(),
        len.div_ceil(8),
        "FRSE validity bitmaps hold exactly one bit per row"
    );
    let boolean_buffer = BooleanBuffer::new(Buffer::from_slice_ref(validity_bytes), 0, len);
    Some(NullBuffer::new(boolean_buffer))
}

fn u32_offsets_to_i32(offsets: Vec<u32>, data_len: usize) -> Result<OffsetBuffer<i32>, CodecError> {
    // The `data_len <= i32::MAX` check below bounds every offset only if the offsets end at
    // `data_len`, which the decoder guarantees.
    assert_eq!(
        offsets.last().map(|&offset| offset as usize),
        Some(data_len),
        "decoded offsets end at the decoded byte length"
    );
    if data_len > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "decoded byte length exceeds Arrow Utf8 i32::MAX",
        });
    }
    let i32_offsets: Vec<i32> = offsets
        .into_iter()
        .map(|offset| i32::try_from(offset).expect("offsets end at data_len, checked above"))
        .collect();
    Ok(OffsetBuffer::new(ScalarBuffer::from(i32_offsets)))
}

fn u32_offsets_to_i64(offsets: Vec<u32>) -> OffsetBuffer<i64> {
    let i64_offsets: Vec<i64> = offsets.into_iter().map(i64::from).collect();
    OffsetBuffer::new(ScalarBuffer::from(i64_offsets))
}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "integration-style unit test covers all Arrow array types in one roundtrip"
)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_schema::ArrowError;
    use frse::AnchorMode;

    use super::*;

    #[test]
    fn arrow_roundtrip_all_array_types_sliced_nulls_range_and_take() {
        let codec = FrseCodec::default();

        // 1. Nullable StringArray, including a sliced array with non-zero NullBuffer bit offset.
        let base_values: Vec<Option<String>> = (0..120usize)
            .map(|row_index| match row_index % 7 {
                0 => None,
                1 => Some(String::new()),
                2 => Some("short".to_string()),
                _ => Some(format!(
                    "https://arrow.example.org/v1/partition={:02}/item_{row_index:04}",
                    row_index % 5
                )),
            })
            .collect();
        let full_strings = StringArray::from(base_values.clone());
        let sliced_strings = full_strings.slice(5, 100);
        let block = codec.encode_arrow(&sliced_strings).unwrap();

        let decoded_strings = block.to_string_array().unwrap();
        let decoded_large_strings = block.to_large_string_array().unwrap();
        let decoded_string_views = block.to_string_view_array().unwrap();
        assert_eq!(decoded_strings.len(), 100);
        for row_index in 0..100 {
            let expected = base_values[5 + row_index].as_deref();
            assert_eq!(decoded_strings.is_valid(row_index), expected.is_some());
            assert_eq!(
                decoded_large_strings.is_valid(row_index),
                expected.is_some()
            );
            assert_eq!(decoded_string_views.is_valid(row_index), expected.is_some());
            if let Some(expected_string) = expected {
                assert_eq!(decoded_strings.value(row_index), expected_string);
                assert_eq!(decoded_large_strings.value(row_index), expected_string);
                assert_eq!(decoded_string_views.value(row_index), expected_string);
            }
        }

        // Range & take decodes into StringArray and StringViewArray.
        let range_strings = block.range_to_string_array(7..53).unwrap();
        let range_views = block.range_to_string_view_array(7..53).unwrap();
        assert_eq!(range_strings.len(), 46);
        for offset in 0..46 {
            let expected = base_values[5 + 7 + offset].as_deref();
            assert_eq!(range_strings.is_valid(offset), expected.is_some());
            assert_eq!(range_views.is_valid(offset), expected.is_some());
            if let Some(expected_string) = expected {
                assert_eq!(range_strings.value(offset), expected_string);
                assert_eq!(range_views.value(offset), expected_string);
            }
        }
        let take_indices = [99u32, 0, 2, 7, 2, 50];
        let taken_strings = block.take_to_string_array(&take_indices).unwrap();
        let taken_views = block.take_to_string_view_array(&take_indices).unwrap();
        for (position, &row_index) in take_indices.iter().enumerate() {
            let expected = base_values[5 + row_index as usize].as_deref();
            assert_eq!(taken_strings.is_valid(position), expected.is_some());
            assert_eq!(taken_views.is_valid(position), expected.is_some());
            if let Some(expected_string) = expected {
                assert_eq!(taken_strings.value(position), expected_string);
                assert_eq!(taken_views.value(position), expected_string);
            }
        }

        // 2. LargeStringArray roundtrip.
        let large_input = LargeStringArray::from(base_values);
        let large_block = codec.encode_arrow(&large_input).unwrap();
        assert_eq!(large_block.to_large_string_array().unwrap(), large_input);

        // 3. BinaryArray & LargeBinaryArray with non-UTF-8 bytes.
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
        for (row_index, expected) in binary_values.iter().enumerate() {
            assert_eq!(binary_views.is_valid(row_index), expected.is_some());
            if let Some(expected_bytes) = expected {
                assert_eq!(binary_views.value(row_index), *expected_bytes);
            }
        }
        let large_binary_input = LargeBinaryArray::from(binary_values);
        let large_binary_block = codec.encode_arrow(&large_binary_input).unwrap();
        assert_eq!(
            large_binary_block.to_large_binary_array().unwrap(),
            large_binary_input
        );

        // 4. WholeDictionary direct DictionaryArray<UInt32Type> + zero-copy StringViewArray.
        let mut dictionary_values: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
        for row_index in 0..136usize {
            dictionary_values.push(match row_index % 10 {
                0 => None,
                1 | 2 => Some("region_us_east_1_primary"),
                3 | 4 => Some("region_eu_west_1_secondary"),
                _ => Some("short"),
            });
        }
        let dictionary_input = StringArray::from(dictionary_values.clone());
        let whole_dictionary_block = codec.encode_arrow(&dictionary_input).unwrap();
        assert_eq!(
            whole_dictionary_block.anchor_mode(),
            AnchorMode::WholeDictionary
        );
        let dictionary_array = whole_dictionary_block
            .to_dictionary_array()
            .unwrap()
            .expect("WholeDictionary exports DictionaryArray");
        let dictionary_strings = dictionary_array.values().as_string::<i32>();
        let string_views = whole_dictionary_block.to_string_view_array().unwrap();
        assert_eq!(
            string_views.data_buffers()[0].len(),
            whole_dictionary_block
                .as_whole_dictionary()
                .unwrap()
                .dictionary_data()
                .len()
        );
        for (row_index, expected) in dictionary_values.iter().enumerate() {
            assert_eq!(dictionary_array.is_valid(row_index), expected.is_some());
            assert_eq!(string_views.is_valid(row_index), expected.is_some());
            if let Some(expected_string) = expected {
                let key = dictionary_array.keys().value(row_index) as usize;
                assert_eq!(dictionary_strings.value(key), *expected_string);
                assert_eq!(string_views.value(row_index), *expected_string);
            }
        }
        let whole_dictionary_range = whole_dictionary_block
            .range_to_string_view_array(60..140)
            .unwrap();
        for offset in 0..80 {
            let expected = dictionary_values[60 + offset];
            assert_eq!(whole_dictionary_range.is_valid(offset), expected.is_some());
            if let Some(expected_string) = expected {
                assert_eq!(whole_dictionary_range.value(offset), expected_string);
            }
        }
        let whole_dictionary_take = whole_dictionary_block
            .take_to_string_view_array(&[199, 0, 64, 65, 64])
            .unwrap();
        for (position, &row_index) in [199usize, 0, 64, 65, 64].iter().enumerate() {
            let expected = dictionary_values[row_index];
            assert_eq!(whole_dictionary_take.is_valid(position), expected.is_some());
            if let Some(expected_string) = expected {
                assert_eq!(whole_dictionary_take.value(position), expected_string);
            }
        }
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
