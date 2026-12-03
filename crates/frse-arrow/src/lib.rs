//! Zero-`unsafe` Apache Arrow (`arrow-array` / `arrow-buffer`) integration for [`frse`].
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
//! # Ok::<(), frse::CodecError>(())
//! ```

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::ops::Range;
use std::sync::Arc;

use arrow_array::types::UInt32Type;
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, DictionaryArray, LargeBinaryArray, LargeStringArray,
    PrimitiveArray, StringArray, StringViewArray,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use frse::{CodecError, ColumnOffset, FrseBlock, FrseCodec, SeedDictionary, WholeDictExport};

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
pub trait ArrowByteArray: sealed::Sealed {
    /// Offset element type (`i32` for standard arrays, `i64` for large arrays).
    type Offset: ColumnOffset;

    /// Number of rows (including `NULL`s).
    fn array_len(&self) -> usize;

    /// Contiguous flat values buffer.
    fn flat_values(&self) -> &[u8];

    /// Monotonic `array_len() + 1` offsets into [`Self::flat_values`].
    fn flat_offsets(&self) -> &[Self::Offset];

    /// Optional Arrow validity bitmap.
    fn null_buffer(&self) -> Option<&NullBuffer>;
}

macro_rules! impl_arrow_byte_array {
    ($ty:ty, $off:ty) => {
        impl ArrowByteArray for $ty {
            type Offset = $off;

            #[inline]
            fn array_len(&self) -> usize {
                self.len()
            }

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
        let val = extract_arrow_validity(array.null_buffer(), array.array_len());
        self.encode_offsets_with_seed_and_scratch(
            array.flat_values(),
            array.flat_offsets(),
            val.as_deref(),
            seed,
            None,
        )
    }
}

/// Extension trait adding Apache Arrow decode, range decode, late materialization (`take`), and
/// `WholeDict` dictionary export directly to [`FrseBlock`].
pub trait FrseBlockArrowExt: sealed::Sealed {
    /// Decode the block into an Arrow [`StringArray`] (`Utf8`), validating UTF-8 safely.
    ///
    /// # Errors
    /// Returns [`CodecError::OffsetOverflow`] if uncompressed size exceeds `i32::MAX`, or
    /// [`CodecError::InvalidInput`] if decoded bytes are not valid UTF-8.
    fn to_string_array(&self) -> Result<StringArray, CodecError>;

    /// Decode the block into an Arrow [`LargeStringArray`] (`LargeUtf8`), validating UTF-8.
    ///
    /// # Errors
    /// Returns [`CodecError::InvalidInput`] if decoded bytes are not valid UTF-8.
    fn to_large_string_array(&self) -> Result<LargeStringArray, CodecError>;

    /// Decode the block into an Arrow [`BinaryArray`].
    ///
    /// # Errors
    /// Returns [`CodecError::OffsetOverflow`] if uncompressed size exceeds `i32::MAX`.
    fn to_binary_array(&self) -> Result<BinaryArray, CodecError>;

    /// Decode the block into an Arrow [`LargeBinaryArray`].
    ///
    /// # Errors
    /// Returns [`CodecError::CorruptBlock`] if Arrow buffer invariants fail.
    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, CodecError>;

    /// Decode the block into an Arrow [`StringViewArray`] (German Strings).
    ///
    /// For `WholeDict` blocks, out-of-line views reference the deduplicated dictionary buffer
    /// directly without materializing expanded row bytes.
    ///
    /// # Errors
    /// Returns [`CodecError::OffsetOverflow`] if the backing buffer exceeds `i32::MAX`, or
    /// [`CodecError::InvalidInput`] if decoded bytes are not valid UTF-8.
    fn to_string_view_array(&self) -> Result<StringViewArray, CodecError>;

    /// Decode the block into an Arrow [`BinaryViewArray`].
    ///
    /// # Errors
    /// Returns [`CodecError::OffsetOverflow`] if the backing buffer exceeds `i32::MAX`.
    fn to_binary_view_array(&self) -> Result<BinaryViewArray, CodecError>;

    /// Export a `WholeDict` block directly as an Arrow `DictionaryArray<UInt32Type>` with
    /// `StringArray` values without materializing expanded row strings.
    ///
    /// Returns `Ok(None)` if the block does not use [`frse::AnchorMode::WholeDict`].
    ///
    /// # Errors
    /// Returns [`CodecError::OffsetOverflow`] if dictionary bytes exceed `i32::MAX` or
    /// [`CodecError::InvalidInput`] if dictionary values are not valid UTF-8.
    fn to_dictionary_array(&self) -> Result<Option<DictionaryArray<UInt32Type>>, CodecError>;

    /// Decode a contiguous row `range` (e.g. 1024/2048-row batch) into an Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`], [`CodecError::OffsetOverflow`], or
    /// [`CodecError::InvalidInput`] (invalid UTF-8).
    fn range_to_string_array(&self, range: Range<usize>) -> Result<StringArray, CodecError>;

    /// Decode a contiguous row `range` into an Arrow [`StringViewArray`] (zero string-byte
    /// copying for `WholeDict`).
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`], [`CodecError::OffsetOverflow`], or
    /// [`CodecError::InvalidInput`] (invalid UTF-8).
    fn range_to_string_view_array(
        &self,
        range: Range<usize>,
    ) -> Result<StringViewArray, CodecError>;

    /// Vectorized late materialization (`take`) of `indices` into an Arrow [`StringArray`].
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`], [`CodecError::OffsetOverflow`], or
    /// [`CodecError::InvalidInput`] (invalid UTF-8).
    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, CodecError>;

    /// Vectorized late materialization (`take`) of `indices` into an Arrow [`StringViewArray`]
    /// (zero string-byte copying for `WholeDict`).
    ///
    /// # Errors
    /// Returns [`CodecError::IndexOutOfBounds`], [`CodecError::OffsetOverflow`], or
    /// [`CodecError::InvalidInput`] (invalid UTF-8).
    fn take_to_string_view_array(&self, indices: &[u32]) -> Result<StringViewArray, CodecError>;
}

impl FrseBlockArrowExt for FrseBlock {
    fn to_string_array(&self) -> Result<StringArray, CodecError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buf = u32_offsets_to_i32(offsets, data.len())?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        StringArray::try_new(offset_buf, Buffer::from_vec(data), nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded block contains invalid UTF-8 bytes",
            }
        })
    }

    fn to_large_string_array(&self) -> Result<LargeStringArray, CodecError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buf = u32_offsets_to_i64(offsets);
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        LargeStringArray::try_new(offset_buf, Buffer::from_vec(data), nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded block contains invalid UTF-8 bytes",
            }
        })
    }

    fn to_binary_array(&self) -> Result<BinaryArray, CodecError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buf = u32_offsets_to_i32(offsets, data.len())?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        BinaryArray::try_new(offset_buf, Buffer::from_vec(data), nulls).map_err(|_| {
            CodecError::CorruptBlock {
                detail: "Arrow BinaryArray construction failed",
            }
        })
    }

    fn to_large_binary_array(&self) -> Result<LargeBinaryArray, CodecError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_all(&mut data, &mut offsets);
        let offset_buf = u32_offsets_to_i64(offsets);
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        LargeBinaryArray::try_new(offset_buf, Buffer::from_vec(data), nulls).map_err(|_| {
            CodecError::CorruptBlock {
                detail: "Arrow LargeBinaryArray construction failed",
            }
        })
    }

    fn to_string_view_array(&self) -> Result<StringViewArray, CodecError> {
        let (raw_views, buffers) = build_block_views(self)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        StringViewArray::try_new(ScalarBuffer::from(raw_views), buffers, nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded block contains invalid UTF-8 bytes for StringViewArray",
            }
        })
    }

    fn to_binary_view_array(&self) -> Result<BinaryViewArray, CodecError> {
        let (raw_views, buffers) = build_block_views(self)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        BinaryViewArray::try_new(ScalarBuffer::from(raw_views), buffers, nulls).map_err(|_| {
            CodecError::CorruptBlock {
                detail: "Arrow BinaryViewArray construction failed",
            }
        })
    }

    fn to_dictionary_array(&self) -> Result<Option<DictionaryArray<UInt32Type>>, CodecError> {
        let Some(export) = self.as_whole_dict() else {
            return Ok(None);
        };
        if export.dict_data().len() > i32::MAX as usize {
            return Err(CodecError::OffsetOverflow {
                detail: "WholeDict dictionary data exceeds i32::MAX",
            });
        }
        let dict_offsets: Vec<i32> = export.dict_offsets().iter().map(|&o| o as i32).collect();
        let values = StringArray::try_new(
            OffsetBuffer::new(ScalarBuffer::from(dict_offsets)),
            Buffer::from_slice_ref(export.dict_data()),
            None,
        )
        .map_err(|_| CodecError::InvalidInput {
            detail: "WholeDict dictionary contains invalid UTF-8 bytes",
        })?;
        let mut keys = vec![0u32; export.num_rows()];
        export.unpack_ids(&mut keys)?;
        let nulls = build_arrow_nulls(self.validity_bitmap(), self.num_rows());
        let key_arr = PrimitiveArray::<UInt32Type>::new(ScalarBuffer::from(keys), nulls);
        DictionaryArray::try_new(key_arr, Arc::new(values))
            .map(Some)
            .map_err(|_| CodecError::CorruptBlock {
                detail: "Arrow DictionaryArray construction failed",
            })
    }

    fn range_to_string_array(&self, range: Range<usize>) -> Result<StringArray, CodecError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_range(range.clone(), &mut data, &mut offsets)?;
        let offset_buf = u32_offsets_to_i32(offsets, data.len())?;
        let mut val = Vec::new();
        let has_nulls = self.copy_validity_range(range.clone(), &mut val)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&val), range.len())
        } else {
            None
        };
        StringArray::try_new(offset_buf, Buffer::from_vec(data), nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded range contains invalid UTF-8 bytes",
            }
        })
    }

    fn range_to_string_view_array(
        &self,
        range: Range<usize>,
    ) -> Result<StringViewArray, CodecError> {
        if range.start > range.end || range.end > self.num_rows() {
            return Err(CodecError::IndexOutOfBounds {
                index: u32::try_from(range.end.max(range.start)).unwrap_or(u32::MAX),
                num_rows: self.num_rows(),
            });
        }
        let (raw_views, buffers) = if let Some(export) = self.as_whole_dict() {
            let dict_bytes = export.dict_data();
            if dict_bytes.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
                });
            }
            let dict_views = build_dict_views(&export);
            let mut raw_views = Vec::with_capacity(range.len());
            let mut id_chunk = [0u32; 64];
            let mut pos = range.start;
            while pos < range.end {
                let end = (pos + 64).min(range.end);
                let len = end - pos;
                export.unpack_ids_range(pos..end, &mut id_chunk[..len])?;
                for &id in &id_chunk[..len] {
                    raw_views.push(dict_views[id as usize]);
                }
                pos = end;
            }
            let buffers = if dict_bytes.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_slice_ref(dict_bytes)]
            };
            (raw_views, buffers)
        } else {
            let mut data = Vec::new();
            let mut offsets = Vec::new();
            self.decode_range(range.clone(), &mut data, &mut offsets)?;
            if data.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView buffer exceeds i32::MAX",
                });
            }
            let raw_views = build_views_from_u32_offsets(&data, &offsets);
            let buffers = if data.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_vec(data)]
            };
            (raw_views, buffers)
        };
        let mut val = Vec::new();
        let has_nulls = self.copy_validity_range(range.clone(), &mut val)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&val), range.len())
        } else {
            None
        };
        StringViewArray::try_new(ScalarBuffer::from(raw_views), buffers, nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded range contains invalid UTF-8 bytes for StringViewArray",
            }
        })
    }

    fn take_to_string_array(&self, indices: &[u32]) -> Result<StringArray, CodecError> {
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        self.decode_indices(indices, &mut data, &mut offsets)?;
        let offset_buf = u32_offsets_to_i32(offsets, data.len())?;
        let mut val = Vec::new();
        let has_nulls = self.copy_validity_indices(indices, &mut val)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&val), indices.len())
        } else {
            None
        };
        StringArray::try_new(offset_buf, Buffer::from_vec(data), nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded indices contain invalid UTF-8 bytes",
            }
        })
    }

    fn take_to_string_view_array(&self, indices: &[u32]) -> Result<StringViewArray, CodecError> {
        let (raw_views, buffers) = if let Some(export) = self.as_whole_dict() {
            let dict_bytes = export.dict_data();
            if dict_bytes.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
                });
            }
            let n = self.num_rows();
            for &idx in indices {
                if (idx as usize) >= n {
                    return Err(CodecError::IndexOutOfBounds {
                        index: idx,
                        num_rows: n,
                    });
                }
            }
            let dict_views = build_dict_views(&export);
            let mut raw_views = Vec::with_capacity(indices.len());
            for &idx in indices {
                let id = export.id_at(idx as usize)? as usize;
                raw_views.push(dict_views[id]);
            }
            let buffers = if dict_bytes.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_slice_ref(dict_bytes)]
            };
            (raw_views, buffers)
        } else {
            let mut data = Vec::new();
            let mut offsets = Vec::new();
            self.decode_indices(indices, &mut data, &mut offsets)?;
            if data.len() > i32::MAX as usize {
                return Err(CodecError::OffsetOverflow {
                    detail: "Arrow ByteView buffer exceeds i32::MAX",
                });
            }
            let raw_views = build_views_from_u32_offsets(&data, &offsets);
            let buffers = if data.is_empty() {
                Vec::new()
            } else {
                vec![Buffer::from_vec(data)]
            };
            (raw_views, buffers)
        };
        let mut val = Vec::new();
        let has_nulls = self.copy_validity_indices(indices, &mut val)?;
        let nulls = if has_nulls {
            build_arrow_nulls(Some(&val), indices.len())
        } else {
            None
        };
        StringViewArray::try_new(ScalarBuffer::from(raw_views), buffers, nulls).map_err(|_| {
            CodecError::InvalidInput {
                detail: "decoded indices contain invalid UTF-8 bytes for StringViewArray",
            }
        })
    }
}

// ================================================================================================
// INTERNAL HELPERS
// ================================================================================================

const MAX_INLINE_VIEW_LEN: usize = 12;

#[inline]
fn encode_byte_view(bytes: &[u8], buf_index: u32, offset: u32) -> u128 {
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    if bytes.len() <= MAX_INLINE_VIEW_LEN {
        raw[4..4 + bytes.len()].copy_from_slice(bytes);
    } else {
        raw[4..8].copy_from_slice(&bytes[0..4]);
        raw[8..12].copy_from_slice(&buf_index.to_le_bytes());
        raw[12..16].copy_from_slice(&offset.to_le_bytes());
    }
    u128::from_le_bytes(raw)
}

fn build_dict_views(export: &WholeDictExport<'_>) -> Vec<u128> {
    let data = export.dict_data();
    let offs = export.dict_offsets();
    let mut views = Vec::with_capacity(export.dict_count());
    for a in 0..export.dict_count() {
        let s = offs[a] as usize;
        let e = offs[a + 1] as usize;
        views.push(encode_byte_view(&data[s..e], 0, s as u32));
    }
    views
}

fn build_views_from_u32_offsets(data: &[u8], offsets: &[u32]) -> Vec<u128> {
    let n = offsets.len().saturating_sub(1);
    let mut views = Vec::with_capacity(n);
    for r in 0..n {
        let s = offsets[r] as usize;
        let e = offsets[r + 1] as usize;
        views.push(encode_byte_view(&data[s..e], 0, s as u32));
    }
    views
}

fn build_block_views(block: &FrseBlock) -> Result<(Vec<u128>, Vec<Buffer>), CodecError> {
    if let Some(export) = block.as_whole_dict() {
        let dict_bytes = export.dict_data();
        if dict_bytes.len() > i32::MAX as usize {
            return Err(CodecError::OffsetOverflow {
                detail: "Arrow ByteView dictionary buffer exceeds i32::MAX",
            });
        }
        let dict_views = build_dict_views(&export);
        let n = export.num_rows();
        let mut raw_views = Vec::with_capacity(n);
        let mut id_chunk = [0u32; 64];
        let mut pos = 0usize;
        while pos < n {
            let end = (pos + 64).min(n);
            let len = end - pos;
            export.unpack_ids_range(pos..end, &mut id_chunk[..len])?;
            for &id in &id_chunk[..len] {
                raw_views.push(dict_views[id as usize]);
            }
            pos = end;
        }
        let buffers = if dict_bytes.is_empty() {
            Vec::new()
        } else {
            vec![Buffer::from_slice_ref(dict_bytes)]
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
    let buffers = if data.is_empty() {
        Vec::new()
    } else {
        vec![Buffer::from_vec(data)]
    };
    Ok((raw_views, buffers))
}

fn extract_arrow_validity(nulls: Option<&NullBuffer>, len: usize) -> Option<Vec<u8>> {
    let nb = nulls?;
    if nb.null_count() == 0 {
        return None;
    }
    let inner = nb.inner();
    if inner.offset() == 0 {
        let byte_len = len.div_ceil(8);
        return Some(inner.values()[..byte_len].to_vec());
    }
    let byte_len = len.div_ceil(8);
    let mut packed = vec![0u8; byte_len];
    for i in 0..len {
        if nb.is_valid(i) {
            packed[i >> 3] |= 1u8 << (i & 7);
        }
    }
    Some(packed)
}

fn build_arrow_nulls(validity: Option<&[u8]>, len: usize) -> Option<NullBuffer> {
    let val = validity?;
    let bb = BooleanBuffer::new(Buffer::from_slice_ref(val), 0, len);
    Some(NullBuffer::new(bb))
}

fn u32_offsets_to_i32(offsets: Vec<u32>, data_len: usize) -> Result<OffsetBuffer<i32>, CodecError> {
    if data_len > i32::MAX as usize {
        return Err(CodecError::OffsetOverflow {
            detail: "decoded byte length exceeds Arrow Utf8 i32::MAX",
        });
    }
    let i32_offs: Vec<i32> = offsets.into_iter().map(|o| o as i32).collect();
    Ok(OffsetBuffer::new(ScalarBuffer::from(i32_offs)))
}

fn u32_offsets_to_i64(offsets: Vec<u32>) -> OffsetBuffer<i64> {
    let i64_offs: Vec<i64> = offsets.into_iter().map(i64::from).collect();
    OffsetBuffer::new(ScalarBuffer::from(i64_offs))
}

#[cfg(test)]
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "integration-style unit test covers all Arrow array types in one roundtrip"
)]
mod tests {
    use arrow_array::cast::AsArray;
    use frse::AnchorMode;

    use super::*;

    #[test]
    fn arrow_roundtrip_all_array_types_sliced_nulls_range_and_take() {
        let codec = FrseCodec::default();

        // 1. Nullable StringArray, including a sliced array with non-zero NullBuffer bit offset.
        let base_vals: Vec<Option<String>> = (0..120usize)
            .map(|i| match i % 7 {
                0 => None,
                1 => Some(String::new()),
                2 => Some("short".to_string()),
                _ => Some(format!(
                    "https://arrow.example.org/v1/partition={:02}/item_{i:04}",
                    i % 5
                )),
            })
            .collect();
        let full_str = StringArray::from(base_vals.clone());
        let sliced_str = full_str.slice(5, 100);
        let blk = codec.encode_arrow(&sliced_str).unwrap();

        let dec_str = blk.to_string_array().unwrap();
        let dec_large = blk.to_large_string_array().unwrap();
        let dec_view = blk.to_string_view_array().unwrap();
        assert_eq!(dec_str.len(), 100);
        for i in 0..100 {
            let want = base_vals[5 + i].as_deref();
            assert_eq!(dec_str.is_valid(i), want.is_some());
            assert_eq!(dec_large.is_valid(i), want.is_some());
            assert_eq!(dec_view.is_valid(i), want.is_some());
            if let Some(w) = want {
                assert_eq!(dec_str.value(i), w);
                assert_eq!(dec_large.value(i), w);
                assert_eq!(dec_view.value(i), w);
            }
        }

        // Range & take decodes into StringArray and StringViewArray.
        let rng_str = blk.range_to_string_array(7..53).unwrap();
        let rng_view = blk.range_to_string_view_array(7..53).unwrap();
        assert_eq!(rng_str.len(), 46);
        for k in 0..46 {
            let want = base_vals[5 + 7 + k].as_deref();
            assert_eq!(rng_str.is_valid(k), want.is_some());
            assert_eq!(rng_view.is_valid(k), want.is_some());
            if let Some(w) = want {
                assert_eq!(rng_str.value(k), w);
                assert_eq!(rng_view.value(k), w);
            }
        }
        let take_idx = [99u32, 0, 2, 7, 2, 50];
        let take_str = blk.take_to_string_array(&take_idx).unwrap();
        let take_view = blk.take_to_string_view_array(&take_idx).unwrap();
        for (k, &idx) in take_idx.iter().enumerate() {
            let want = base_vals[5 + idx as usize].as_deref();
            assert_eq!(take_str.is_valid(k), want.is_some());
            assert_eq!(take_view.is_valid(k), want.is_some());
            if let Some(w) = want {
                assert_eq!(take_str.value(k), w);
                assert_eq!(take_view.value(k), w);
            }
        }

        // 2. LargeStringArray roundtrip.
        let large_in = LargeStringArray::from(base_vals);
        let blk_l = codec.encode_arrow(&large_in).unwrap();
        assert_eq!(blk_l.to_large_string_array().unwrap(), large_in);

        // 3. BinaryArray & LargeBinaryArray with non-UTF-8 bytes.
        let bin_vals: Vec<Option<&[u8]>> = vec![
            Some(&[0xFF, 0xFE, 0x00, 0x80]),
            None,
            Some(b"valid_ascii_and_more_than_12_bytes"),
            Some(b""),
        ];
        let bin_in = BinaryArray::from(bin_vals.clone());
        let blk_bin = codec.encode_arrow(&bin_in).unwrap();
        assert!(matches!(
            blk_bin.to_string_array(),
            Err(CodecError::InvalidInput { .. })
        ));
        assert!(matches!(
            blk_bin.to_string_view_array(),
            Err(CodecError::InvalidInput { .. })
        ));
        assert_eq!(blk_bin.to_binary_array().unwrap(), bin_in);
        let bv = blk_bin.to_binary_view_array().unwrap();
        for (i, want) in bin_vals.iter().enumerate() {
            assert_eq!(bv.is_valid(i), want.is_some());
            if let Some(w) = want {
                assert_eq!(bv.value(i), *w);
            }
        }
        let lbin_in = LargeBinaryArray::from(bin_vals);
        let blk_lbin = codec.encode_arrow(&lbin_in).unwrap();
        assert_eq!(blk_lbin.to_large_binary_array().unwrap(), lbin_in);

        // 4. WholeDict direct DictionaryArray<UInt32Type> + zero-copy StringViewArray.
        let mut dict_vals: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
        for i in 0..136usize {
            dict_vals.push(match i % 10 {
                0 => None,
                1 | 2 => Some("region_us_east_1_primary"),
                3 | 4 => Some("region_eu_west_1_secondary"),
                _ => Some("short"),
            });
        }
        let dict_in = StringArray::from(dict_vals.clone());
        let blk_wd = codec.encode_arrow(&dict_in).unwrap();
        assert_eq!(blk_wd.anchor_mode(), AnchorMode::WholeDict);
        let dict_arr = blk_wd
            .to_dictionary_array()
            .unwrap()
            .expect("WholeDict exports DictionaryArray");
        let values = dict_arr.values().as_string::<i32>();
        let sv = blk_wd.to_string_view_array().unwrap();
        assert_eq!(
            sv.data_buffers()[0].len(),
            blk_wd.as_whole_dict().unwrap().dict_data().len()
        );
        for (i, want) in dict_vals.iter().enumerate() {
            assert_eq!(dict_arr.is_valid(i), want.is_some());
            assert_eq!(sv.is_valid(i), want.is_some());
            if let Some(w) = want {
                let key = dict_arr.keys().value(i) as usize;
                assert_eq!(values.value(key), *w);
                assert_eq!(sv.value(i), *w);
            }
        }
        let wd_rng = blk_wd.range_to_string_view_array(60..140).unwrap();
        for k in 0..80 {
            let want = dict_vals[60 + k];
            assert_eq!(wd_rng.is_valid(k), want.is_some());
            if let Some(w) = want {
                assert_eq!(wd_rng.value(k), w);
            }
        }
        let wd_take = blk_wd
            .take_to_string_view_array(&[199, 0, 64, 65, 64])
            .unwrap();
        for (k, &idx) in [199usize, 0, 64, 65, 64].iter().enumerate() {
            let want = dict_vals[idx];
            assert_eq!(wd_take.is_valid(k), want.is_some());
            if let Some(w) = want {
                assert_eq!(wd_take.value(k), w);
            }
        }
    }
}
