//! Zero-copy columnar row input sources (`&[&[u8]]`, Arrow-style flat-buffer offset arrays
//! over `i32`, `u32`, `i64`, and 16-byte German-string views with optional LSB-first validity
//! bitmaps).

use crate::config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX};
use crate::errors::FrseError;
use crate::util::bitmap::{is_valid_bit, normalize_validity_at};
use crate::util::narrow;

mod private {
    /// Erased borrowed offset slice for [`EncodeInput`](crate::EncodeInput).
    #[derive(Debug, Clone, Copy)]
    pub enum OffsetSlice<'a> {
        I32(&'a [i32]),
        U32(&'a [u32]),
        I64(&'a [i64]),
    }

    pub trait Sealed: Sized {
        fn as_offset_slice(slice: &[Self]) -> OffsetSlice<'_>;
        /// Convert this offset to `usize`, returning `None` if negative or out of `usize` range.
        ///
        /// The implementations map `try_from`'s error to `None` with `.ok()`: the only failure is
        /// "does not fit", which `FlatRows::new` reports as [`FrseError::InvalidInput`].
        fn to_usize_checked(self) -> Option<usize>;
    }
    impl Sealed for i32 {
        #[inline(always)]
        fn as_offset_slice(slice: &[Self]) -> OffsetSlice<'_> {
            OffsetSlice::I32(slice)
        }
        #[inline(always)]
        fn to_usize_checked(self) -> Option<usize> {
            usize::try_from(self).ok()
        }
    }
    impl Sealed for u32 {
        #[inline(always)]
        fn as_offset_slice(slice: &[Self]) -> OffsetSlice<'_> {
            OffsetSlice::U32(slice)
        }
        #[inline(always)]
        fn to_usize_checked(self) -> Option<usize> {
            usize::try_from(self).ok()
        }
    }
    impl Sealed for i64 {
        #[inline(always)]
        fn as_offset_slice(slice: &[Self]) -> OffsetSlice<'_> {
            OffsetSlice::I64(slice)
        }
        #[inline(always)]
        fn to_usize_checked(self) -> Option<usize> {
            usize::try_from(self).ok()
        }
    }
}

pub(crate) use private::OffsetSlice;

/// Sealed offset integer type supported by flat-buffer columnar encode inputs
/// ([`EncodeInput::offsets`](crate::EncodeInput::offsets)):
/// - `i32` (Apache Arrow `Utf8` / `Binary`)
/// - `u32` (FRSE / DuckDB / compact unsigned offsets)
/// - `i64` (Apache Arrow `LargeUtf8` / `LargeBinary`)
pub trait ColumnOffset: Copy + private::Sealed {}

pub(crate) fn erase_offsets<O: ColumnOffset>(slice: &[O]) -> OffsetSlice<'_> {
    O::as_offset_slice(slice)
}

impl ColumnOffset for i32 {}
impl ColumnOffset for u32 {}
impl ColumnOffset for i64 {}

/// Zero-copy indexed row source supporting both `&[&[u8]]` and flat-buffer offset arrays without
/// allocating a 16 B/row `Vec<&[u8]>` staging vector.
pub(crate) trait RowSource<'a> {
    /// Total number of rows (including `NULL` rows).
    fn len(&self) -> usize;

    /// True iff this source contains at least one `NULL` row.
    fn has_nulls(&self) -> bool;

    /// Number of `NULL` rows (`0` iff `!self.has_nulls()`).
    fn null_count(&self) -> usize;

    /// Borrow the byte slice of row `index` (always `&[]` for `NULL` rows).
    fn row(&self, index: usize) -> &'a [u8];

    /// Borrow the byte slice of row `index` if valid, or `None` if `NULL` (checking bounds and
    /// validity once).
    fn row_opt(&self, index: usize) -> Option<&'a [u8]>;

    /// Exact total uncompressed byte length across valid rows when already known in `O(1)`.
    fn total_raw_bytes(&self) -> Option<u32> {
        None
    }

    /// Borrow the normalized LSB-first validity bitmap (`1` = valid, `0` = `NULL`) when present.
    fn validity_bitmap(&self) -> Option<&[u8]> {
        None
    }

    /// Materialize 0-based cumulative `u32` byte offsets (`len() + 1` entries) and total raw byte
    /// length across valid rows (`NULL` rows contribute length `0`).
    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        let mut row_out_offsets = Vec::with_capacity(self.len() + 1);
        row_out_offsets.push(0u32);
        let mut running_offset = 0u32;
        for row_index in 0..self.len() {
            if let Some(row) = self.row_opt(row_index) {
                running_offset += narrow::<u32, _>(row.len());
            }
            row_out_offsets.push(running_offset);
        }
        (row_out_offsets, running_offset as usize)
    }

    /// True iff every byte across all valid (non-null) rows is ASCII (`<= 0x7F`).
    /// Empty and all-`NULL` inputs are vacuously `true`.
    fn all_ascii(&self) -> bool {
        if self.null_count() == self.len() {
            return true;
        }
        if !self.has_nulls() {
            return (0..self.len()).all(|i| self.row(i).is_ascii());
        }
        (0..self.len()).all(|i| self.row_opt(i).is_none_or(<[u8]>::is_ascii))
    }
}

impl<'a> RowSource<'a> for &[&'a [u8]] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[&'a [u8]]>::len(self)
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        false
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        0
    }

    #[inline(always)]
    fn row(&self, index: usize) -> &'a [u8] {
        self[index]
    }

    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        Some(self[index])
    }
}

/// Check a source's row count against [`BLOCK_ROWS_MAX`] and convert it to `u32` once, here at
/// the encode boundary.
fn checked_row_count(row_count: usize) -> Result<u32, FrseError> {
    const LIMIT_EXCEEDED: FrseError = FrseError::LimitExceeded {
        detail: "block row count exceeds BLOCK_ROWS_MAX",
    };
    let row_count = u32::try_from(row_count).map_err(|_| LIMIT_EXCEEDED)?;
    if u64::from(row_count) > u64::from(BLOCK_ROWS_MAX) {
        return Err(LIMIT_EXCEEDED);
    }
    Ok(row_count)
}

/// Add one valid row's `row_len` to the block's running `total_bytes`, rejecting a row or a block
/// over [`BLOCK_UNCOMPRESSED_BYTES_MAX`].
#[inline]
fn add_row_len(total_bytes: u64, row_len: usize) -> Result<u64, FrseError> {
    let bytes_max = u64::from(BLOCK_UNCOMPRESSED_BYTES_MAX);
    if row_len as u64 > bytes_max {
        return Err(FrseError::LimitExceeded {
            detail: "row byte length exceeds BLOCK_UNCOMPRESSED_BYTES_MAX",
        });
    }
    // Cannot overflow: both terms are at most `bytes_max` (a `u32`).
    let new_total = total_bytes + row_len as u64;
    if new_total > bytes_max {
        return Err(FrseError::LimitExceeded {
            detail: "block uncompressed size exceeds BLOCK_UNCOMPRESSED_BYTES_MAX",
        });
    }
    Ok(new_total)
}

/// Post-conditions every row source constructor establishes: the block fits the byte limit, the
/// NULL rows are a subset of the rows, and an all-valid input carries no bitmap.
fn assert_source_checked(
    total_bytes: u64,
    row_count: u32,
    null_count: u32,
    validity: Option<&[u8]>,
) {
    assert!(
        total_bytes <= u64::from(BLOCK_UNCOMPRESSED_BYTES_MAX),
        "the loop rejects oversized blocks"
    );
    assert!(
        null_count <= row_count,
        "NULL rows are a subset of the rows"
    );
    if null_count == 0 {
        assert!(
            validity.is_none(),
            "all-valid inputs normalize to no bitmap"
        );
    }
}

/// Slice-of-slices row source with validated canonical nullability.
pub(crate) struct SliceRows<'a> {
    rows: &'a [&'a [u8]],
    validity: Option<Vec<u8>>,
    null_count: u32,
    total_raw_bytes: u32,
}

impl<'a> SliceRows<'a> {
    #[cfg(test)]
    pub(crate) fn new(rows: &'a [&'a [u8]], validity: Option<&[u8]>) -> Result<Self, FrseError> {
        Self::new_at(rows, validity, 0)
    }

    pub(crate) fn new_at(
        rows: &'a [&'a [u8]],
        validity: Option<&[u8]>,
        validity_bit_offset: u64,
    ) -> Result<Self, FrseError> {
        let row_count = checked_row_count(rows.len())?;
        let (norm_validity, null_count) =
            normalize_validity_at(validity, validity_bit_offset, row_count)?;
        let validity_ref = norm_validity.as_deref();
        let mut total_bytes = 0u64;
        for (row_index, &row) in rows.iter().enumerate() {
            if is_valid_bit(validity_ref, row_index) {
                total_bytes = add_row_len(total_bytes, row.len())?;
            }
        }
        assert_source_checked(total_bytes, row_count, null_count, validity_ref);
        Ok(Self {
            rows,
            validity: norm_validity,
            null_count,
            total_raw_bytes: narrow(total_bytes),
        })
    }

    #[inline]
    pub(crate) fn take_validity(self) -> (Option<Vec<u8>>, u32) {
        (self.validity, self.null_count)
    }
}

impl<'a> RowSource<'a> for SliceRows<'a> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        self.null_count as usize
    }

    #[inline(always)]
    fn row(&self, index: usize) -> &'a [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }

    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        assert!(index < self.len(), "encoders only visit rows of the source");
        is_valid_bit(self.validity.as_deref(), index).then(|| self.rows[index])
    }

    #[inline(always)]
    fn total_raw_bytes(&self) -> Option<u32> {
        Some(self.total_raw_bytes)
    }

    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }
}

/// Zero-copy flat-buffer + offset-array row source (`i32` / `u32` / `i64`) with optional
/// Arrow-compatible validity bitmap.
pub(crate) struct FlatRows<'a, O: ColumnOffset> {
    data: &'a [u8],
    byte_offsets: &'a [O],
    row_count: u32,
    validity: Option<Vec<u8>>,
    null_count: u32,
    total_raw_bytes: u32,
}

impl<'a, O: ColumnOffset> FlatRows<'a, O> {
    #[cfg(test)]
    pub(crate) fn new(
        data: &'a [u8],
        byte_offsets: &'a [O],
        validity: Option<&[u8]>,
    ) -> Result<Self, FrseError> {
        Self::new_at(data, byte_offsets, validity, 0)
    }

    pub(crate) fn new_at(
        data: &'a [u8],
        byte_offsets: &'a [O],
        validity: Option<&[u8]>,
        validity_bit_offset: u64,
    ) -> Result<Self, FrseError> {
        if byte_offsets.is_empty() {
            return Ok(Self {
                data,
                byte_offsets,
                row_count: 0,
                validity: None,
                null_count: 0,
                total_raw_bytes: 0,
            });
        }
        let row_count = checked_row_count(byte_offsets.len() - 1)?;
        let first = byte_offsets[0]
            .to_usize_checked()
            .ok_or(FrseError::InvalidInput {
                detail: "negative or out-of-range offset",
            })?;
        if first > data.len() {
            return Err(FrseError::InvalidInput {
                detail: "offset exceeds data buffer length",
            });
        }
        let (norm_validity, null_count) =
            normalize_validity_at(validity, validity_bit_offset, row_count)?;
        let validity_ref = norm_validity.as_deref();
        let (previous_offset, total_bytes) = if validity_ref.is_none() {
            validate_flat_offsets_nonnull(data.len(), first, &byte_offsets[1..])?
        } else {
            validate_flat_offsets_nullable(data.len(), first, &byte_offsets[1..], validity_ref)?
        };
        assert!(
            previous_offset <= data.len(),
            "every offset was checked against data"
        );
        assert_source_checked(total_bytes, row_count, null_count, validity_ref);
        Ok(Self {
            data,
            byte_offsets,
            row_count,
            validity: norm_validity,
            null_count,
            total_raw_bytes: narrow(total_bytes),
        })
    }

    #[inline]
    pub(crate) fn take_validity(self) -> (Option<Vec<u8>>, u32) {
        (self.validity, self.null_count)
    }
}

impl<'a, O: ColumnOffset> RowSource<'a> for FlatRows<'a, O> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.row_count as usize
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        self.null_count as usize
    }

    #[inline]
    fn all_ascii(&self) -> bool {
        let len = self.len();
        if len == 0 || self.null_count as usize == len {
            return true;
        }
        if !self.has_nulls() {
            let start = self.byte_offsets[0]
                .to_usize_checked()
                .expect("FlatRows::new_at validated every offset");
            let end = self.byte_offsets[len]
                .to_usize_checked()
                .expect("FlatRows::new_at validated every offset");
            return self.data[start..end].is_ascii();
        }
        (0..len).all(|i| self.row_opt(i).is_none_or(<[u8]>::is_ascii))
    }

    #[inline(always)]
    fn row(&self, index: usize) -> &'a [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }

    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        assert!(index < self.len(), "encoders only visit rows of the source");
        if !is_valid_bit(self.validity.as_deref(), index) {
            return None;
        }
        const VALIDATED: &str = "FlatRows::new converted and bounds-checked every offset";
        let start = self.byte_offsets[index]
            .to_usize_checked()
            .expect(VALIDATED);
        let end = self.byte_offsets[index + 1]
            .to_usize_checked()
            .expect(VALIDATED);
        Some(&self.data[start..end])
    }

    #[inline(always)]
    fn total_raw_bytes(&self) -> Option<u32> {
        Some(self.total_raw_bytes)
    }

    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }

    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        if self.byte_offsets.is_empty() {
            return (vec![0u32], 0);
        }
        if !self.has_nulls() {
            let first = self.byte_offsets[0]
                .to_usize_checked()
                .expect("FlatRows::new validated every offset");
            let mut out = Vec::with_capacity(self.byte_offsets.len());
            for &offset in self.byte_offsets {
                let pos = offset
                    .to_usize_checked()
                    .expect("FlatRows::new validated every offset");
                out.push(narrow::<u32, _>(pos - first));
            }
            let total = *out.last().expect("non-empty byte_offsets") as usize;
            return (out, total);
        }
        let mut row_out_offsets = Vec::with_capacity(self.len() + 1);
        row_out_offsets.push(0u32);
        let mut running_offset = 0u32;
        for row_index in 0..self.len() {
            if let Some(row) = self.row_opt(row_index) {
                running_offset += narrow::<u32, _>(row.len());
            }
            row_out_offsets.push(running_offset);
        }
        (row_out_offsets, running_offset as usize)
    }
}

fn validate_flat_offsets_nonnull<O: ColumnOffset>(
    data_len: usize,
    first: usize,
    tail_offsets: &[O],
) -> Result<(usize, u64), FrseError> {
    let mut previous_offset = first;
    for &offset in tail_offsets {
        let current_offset = offset.to_usize_checked().ok_or(FrseError::InvalidInput {
            detail: "negative or out-of-range offset",
        })?;
        if current_offset < previous_offset {
            return Err(FrseError::InvalidInput {
                detail: "offsets must be monotonically non-decreasing",
            });
        }
        previous_offset = current_offset;
    }
    if previous_offset > data_len {
        return Err(FrseError::InvalidInput {
            detail: "offset exceeds data buffer length",
        });
    }
    let total_bytes = add_row_len(0, previous_offset - first)?;
    Ok((previous_offset, total_bytes))
}

fn validate_flat_offsets_nullable<O: ColumnOffset>(
    data_len: usize,
    first: usize,
    tail_offsets: &[O],
    validity_ref: Option<&[u8]>,
) -> Result<(usize, u64), FrseError> {
    let mut previous_offset = first;
    let mut total_bytes = 0u64;
    for (row_index, &offset) in tail_offsets.iter().enumerate() {
        let current_offset = offset.to_usize_checked().ok_or(FrseError::InvalidInput {
            detail: "negative or out-of-range offset",
        })?;
        if current_offset < previous_offset {
            return Err(FrseError::InvalidInput {
                detail: "offsets must be monotonically non-decreasing",
            });
        }
        if current_offset > data_len {
            return Err(FrseError::InvalidInput {
                detail: "offset exceeds data buffer length",
            });
        }
        if is_valid_bit(validity_ref, row_index) {
            total_bytes = add_row_len(total_bytes, current_offset - previous_offset)?;
        }
        previous_offset = current_offset;
    }
    Ok((previous_offset, total_bytes))
}

/// Maximum byte length stored inline in a 16-byte German-string view (`len <= 12`).
const VIEW_INLINE_LEN_MAX: usize = 12;

/// Zero-copy 16-byte German-string view row source (Apache Arrow / Vortex / DuckDB layout) with
/// validated buffer bounds and canonical nullability.
pub(crate) struct ViewRows<'a> {
    views: &'a [[u8; 16]],
    buffers: &'a [&'a [u8]],
    validity: Option<Vec<u8>>,
    null_count: u32,
    total_raw_bytes: u32,
}

impl<'a> ViewRows<'a> {
    pub(crate) fn new_at(
        views: &'a [[u8; 16]],
        buffers: &'a [&'a [u8]],
        validity: Option<&[u8]>,
        validity_bit_offset: u64,
    ) -> Result<Self, FrseError> {
        let row_count = checked_row_count(views.len())?;
        let (norm_validity, null_count) =
            normalize_validity_at(validity, validity_bit_offset, row_count)?;
        let validity_ref = norm_validity.as_deref();
        let mut total_bytes = 0u64;
        for (row_index, view) in views.iter().enumerate() {
            if !is_valid_bit(validity_ref, row_index) {
                continue;
            }
            let len = u32::from_le_bytes([view[0], view[1], view[2], view[3]]) as usize;
            if len > VIEW_INLINE_LEN_MAX {
                let buf_idx = u32::from_le_bytes([view[8], view[9], view[10], view[11]]) as usize;
                let offset = u32::from_le_bytes([view[12], view[13], view[14], view[15]]) as usize;
                let Some(buf) = buffers.get(buf_idx) else {
                    return Err(FrseError::InvalidInput {
                        detail: "view buffer_index out of bounds",
                    });
                };
                let Some(end) = offset.checked_add(len) else {
                    return Err(FrseError::InvalidInput {
                        detail: "view offset + length overflows",
                    });
                };
                if end > buf.len() {
                    return Err(FrseError::InvalidInput {
                        detail: "view range exceeds data buffer length",
                    });
                }
            }
            total_bytes = add_row_len(total_bytes, len)?;
        }
        assert_source_checked(total_bytes, row_count, null_count, validity_ref);
        Ok(Self {
            views,
            buffers,
            validity: norm_validity,
            null_count,
            total_raw_bytes: narrow(total_bytes),
        })
    }

    #[inline]
    pub(crate) fn take_validity(self) -> (Option<Vec<u8>>, u32) {
        (self.validity, self.null_count)
    }
}

impl<'a> RowSource<'a> for ViewRows<'a> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.views.len()
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        self.null_count as usize
    }

    #[inline(always)]
    fn row(&self, index: usize) -> &'a [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }

    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        assert!(index < self.len(), "encoders only visit rows of the source");
        if !is_valid_bit(self.validity.as_deref(), index) {
            return None;
        }
        let view = &self.views[index];
        let len = u32::from_le_bytes([view[0], view[1], view[2], view[3]]) as usize;
        if len <= VIEW_INLINE_LEN_MAX {
            Some(&view[4..4 + len])
        } else {
            let buf_idx = u32::from_le_bytes([view[8], view[9], view[10], view[11]]) as usize;
            let offset = u32::from_le_bytes([view[12], view[13], view[14], view[15]]) as usize;
            Some(&self.buffers[buf_idx][offset..offset + len])
        }
    }

    #[inline(always)]
    fn total_raw_bytes(&self) -> Option<u32> {
        Some(self.total_raw_bytes)
    }

    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }
}
