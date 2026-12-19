//! Zero-copy columnar row input sources (`&[&[u8]]`, Arrow-style flat-buffer offset arrays
//! over `i32`, `u32`, `i64`, and 16-byte German-string views with optional LSB-first validity
//! bitmaps).

use std::ops::ControlFlow;

use crate::config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX};
use crate::errors::FrseError;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, is_valid_bit, normalize_validity_at,
    validity_word, word_tail_mask,
};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

/// Number of rows populated per [`RowSource::fill_batch`] call (`64`), matching
/// [`PACKED_GROUP_SIZE`] so grouped emitters (`Raw`, `Radix`, `Symbol`) pay one virtual call per
/// 64-row group with zero heap allocation.
pub(crate) const ROW_BATCH_SIZE: usize = PACKED_GROUP_SIZE;
const _: () = assert!(ROW_BATCH_SIZE == BITMAP_WORD_BITS);

mod private {
    /// Erased borrowed offset slice for [`EncodeInput`](crate::EncodeInput).
    #[derive(Debug, Clone, Copy)]
    pub enum OffsetSlice<'a> {
        I32(&'a [i32]),
        U32(&'a [u32]),
        I64(&'a [i64]),
    }

    pub trait Sealed: Copy + Ord + Sized {
        fn as_offset_slice(slice: &[Self]) -> OffsetSlice<'_>;
        /// Convert this offset to `usize`, returning `None` if negative or out of `usize` range.
        ///
        /// The implementations map `try_from`'s error to `None` with `.ok()`: the only failure is
        /// "does not fit", which `FlatRows::new` reports as [`FrseError::InvalidInput`].
        fn to_usize_checked(self) -> Option<usize>;
        /// Convert a non-negative offset already validated by [`FlatRows::new_at`] to `usize`
        /// without per-element error branches.
        fn to_usize_validated(self) -> usize;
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
        #[inline(always)]
        fn to_usize_validated(self) -> usize {
            // Non-negative `i32` has the exact same bit pattern as `u32` (lossless widening to 64-bit `usize`).
            u32::from_ne_bytes(self.to_ne_bytes()) as usize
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
        #[inline(always)]
        fn to_usize_validated(self) -> usize {
            self as usize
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
        #[inline(always)]
        fn to_usize_validated(self) -> usize {
            // Non-negative `i64` has the exact same bit pattern as `u64` (lossless under 64-bit `usize`).
            super::u64_to_usize(u64::from_ne_bytes(self.to_ne_bytes()))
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

    /// True iff row `index` begins at byte 0 of an original row (as opposed to a mid-row tile
    /// emitted by subsampled estimation). Always `true` for real columnar inputs.
    #[inline(always)]
    fn row_is_head(&self, _index: usize) -> bool {
        true
    }

    /// True iff [`Self::row_is_head`] returns `true` for every row (`0..self.len()`).
    ///
    /// Allows sequential scanners over `&dyn RowSource<'a>` to skip per-row virtual `row_is_head`
    /// calls on all real columnar inputs.
    #[inline(always)]
    fn all_rows_are_heads(&self) -> bool {
        true
    }

    /// Populate `out[..count]` with `self.row_opt(start..start + count)` in a single monomorphic
    /// pass, returning `count = self.len().saturating_sub(start).min(out.len())`.
    ///
    /// Concrete sources override this so type-erased `&dyn RowSource<'a>` sequential loops pay one
    /// virtual call per [`ROW_BATCH_SIZE`] rows while keeping offset decoding and validity checks
    /// specialized per input representation.
    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let count = self.len().saturating_sub(start).min(out.len());
        for (i, slot) in out[..count].iter_mut().enumerate() {
            *slot = self.row_opt(start + i);
        }
        count
    }

    /// Materialize 0-based cumulative `u32` byte offsets (`len() + 1` entries) and total raw byte
    /// length across valid rows (`NULL` rows contribute length `0`).
    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        let row_count = self.len();
        let mut row_out_offsets = Vec::with_capacity(row_count + 1);
        row_out_offsets.push(0u32);
        let mut running_offset = 0u32;
        let mut batch = [None; ROW_BATCH_SIZE];
        let mut start = 0usize;
        while start < row_count {
            let count = self.fill_batch(start, &mut batch);
            for row_opt in &batch[..count] {
                if let Some(row) = row_opt {
                    running_offset += narrow::<u32, _>(row.len());
                }
                row_out_offsets.push(running_offset);
            }
            start += count;
        }
        (row_out_offsets, running_offset as usize)
    }
}

/// Visit all rows of `rows` in contiguous chunks of up to [`ROW_BATCH_SIZE`] (`64`) rows,
/// passing `(start_row_index, batch)` to `visit`.
#[inline(always)]
pub(crate) fn for_each_row_batch<'a>(
    rows: &dyn RowSource<'a>,
    mut visit: impl FnMut(usize, &[Option<&'a [u8]>]),
) {
    let row_count = rows.len();
    let mut batch = [None; ROW_BATCH_SIZE];
    let mut start = 0usize;
    while start < row_count {
        let count = rows.fill_batch(start, &mut batch);
        visit(start, &batch[..count]);
        start += count;
    }
}

/// Visit rows of `rows` in chunks of up to [`ROW_BATCH_SIZE`] (`64`) rows until `visit` returns
/// `ControlFlow::Break(value)` or all rows are visited.
#[inline(always)]
pub(crate) fn try_for_each_row_batch<'a, B>(
    rows: &dyn RowSource<'a>,
    mut visit: impl FnMut(usize, &[Option<&'a [u8]>]) -> ControlFlow<B>,
) -> ControlFlow<B> {
    let row_count = rows.len();
    let mut batch = [None; ROW_BATCH_SIZE];
    let mut start = 0usize;
    while start < row_count {
        let count = rows.fill_batch(start, &mut batch);
        visit(start, &batch[..count])?;
        start += count;
    }
    ControlFlow::Continue(())
}

/// Load a single 64-bit validity word for `start..start + count` when `start` is 64-row aligned
/// and `count <= 64`, returning `Some(word)` on the fast aligned path or `None` otherwise.
#[inline(always)]
fn aligned_batch_validity_word(
    bm: &[u8],
    start: usize,
    count: usize,
    row_count: usize,
) -> Option<u64> {
    if (start & BITMAP_WORD_MASK) == 0 && count <= BITMAP_WORD_BITS {
        Some(validity_word(Some(bm), start >> BITMAP_WORD_SHIFT, row_count) & word_tail_mask(count))
    } else {
        None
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

    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let count = self.len().saturating_sub(start).min(out.len());
        if count == 0 {
            return 0;
        }
        for (dst, &row) in out[..count].iter_mut().zip(&self[start..start + count]) {
            *dst = Some(row);
        }
        count
    }

    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        let mut row_out_offsets = Vec::with_capacity(self.len() + 1);
        row_out_offsets.push(0u32);
        let mut running_offset = 0u32;
        row_out_offsets.extend(self.iter().map(|row| {
            running_offset += narrow::<u32, _>(row.len());
            running_offset
        }));
        (row_out_offsets, running_offset as usize)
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

    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let row_count = self.rows.len();
        let count = row_count.saturating_sub(start).min(out.len());
        if count == 0 {
            return 0;
        }
        let src = &self.rows[start..start + count];
        let dst = &mut out[..count];
        match self.validity.as_deref() {
            None => {
                for (d, &row) in dst.iter_mut().zip(src) {
                    *d = Some(row);
                }
            }
            Some(bm) => {
                if let Some(word) = aligned_batch_validity_word(bm, start, count, row_count) {
                    if word == 0 {
                        dst.fill(None);
                    } else if word == word_tail_mask(count) {
                        for (d, &row) in dst.iter_mut().zip(src) {
                            *d = Some(row);
                        }
                    } else {
                        for (i, (d, &row)) in dst.iter_mut().zip(src).enumerate() {
                            *d = (((word >> i) & 1) != 0).then_some(row);
                        }
                    }
                } else {
                    for (i, (d, &row)) in dst.iter_mut().zip(src).enumerate() {
                        *d = is_valid_bit(Some(bm), start + i).then_some(row);
                    }
                }
            }
        }
        count
    }

    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        let row_count = self.rows.len();
        let mut row_out_offsets = Vec::with_capacity(row_count + 1);
        row_out_offsets.push(0u32);
        let mut running_offset = 0u32;
        match self.validity.as_deref() {
            None => {
                // `SliceRows::new_at` verified `total_raw_bytes <= BLOCK_UNCOMPRESSED_BYTES_MAX
                // <= u32::MAX`, so every row length and cumulative offset fits losslessly in `u32`.
                row_out_offsets.extend(self.rows.iter().map(|row| {
                    let b = row.len().to_le_bytes();
                    running_offset =
                        running_offset.wrapping_add(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    running_offset
                }));
            }
            Some(bm) => {
                for (word_idx, row_chunk) in self.rows.chunks(BITMAP_WORD_BITS).enumerate() {
                    let tail_mask = word_tail_mask(row_chunk.len());
                    let word = validity_word(Some(bm), word_idx, row_count) & tail_mask;
                    if word == 0 {
                        row_out_offsets
                            .extend(std::iter::repeat_n(running_offset, row_chunk.len()));
                    } else if word == tail_mask {
                        row_out_offsets.extend(row_chunk.iter().map(|row| {
                            let b = row.len().to_le_bytes();
                            running_offset = running_offset
                                .wrapping_add(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                            running_offset
                        }));
                    } else {
                        row_out_offsets.extend(row_chunk.iter().enumerate().map(|(i, row)| {
                            if ((word >> i) & 1) != 0 {
                                let b = row.len().to_le_bytes();
                                running_offset = running_offset
                                    .wrapping_add(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                            }
                            running_offset
                        }));
                    }
                }
            }
        }
        (row_out_offsets, self.total_raw_bytes as usize)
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
            validate_flat_offsets_nonnull(data.len(), first, byte_offsets)?
        } else {
            validate_flat_offsets_nullable(data.len(), first, byte_offsets, validity_ref)?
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
        let start = self.byte_offsets[index].to_usize_validated();
        let end = self.byte_offsets[index + 1].to_usize_validated();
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

    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let row_count = self.row_count as usize;
        let count = row_count.saturating_sub(start).min(out.len());
        if count == 0 {
            return 0;
        }
        let offsets = &self.byte_offsets[start..start + count + 1];
        let dst = &mut out[..count];
        let data = self.data;
        match self.validity.as_deref() {
            None => {
                let mut prev = offsets[0].to_usize_validated();
                for (d, &next_off) in dst.iter_mut().zip(&offsets[1..]) {
                    let next = next_off.to_usize_validated();
                    *d = Some(&data[prev..next]);
                    prev = next;
                }
            }
            Some(bm) => {
                if let Some(word) = aligned_batch_validity_word(bm, start, count, row_count) {
                    if word == 0 {
                        dst.fill(None);
                    } else if word == word_tail_mask(count) {
                        let mut prev = offsets[0].to_usize_validated();
                        for (d, &next_off) in dst.iter_mut().zip(&offsets[1..]) {
                            let next = next_off.to_usize_validated();
                            *d = Some(&data[prev..next]);
                            prev = next;
                        }
                    } else {
                        let mut prev = offsets[0].to_usize_validated();
                        for (i, (d, &next_off)) in dst.iter_mut().zip(&offsets[1..]).enumerate() {
                            let next = next_off.to_usize_validated();
                            *d = if ((word >> i) & 1) != 0 {
                                Some(&data[prev..next])
                            } else {
                                None
                            };
                            prev = next;
                        }
                    }
                } else {
                    let mut prev = offsets[0].to_usize_validated();
                    for (i, (d, &next_off)) in dst.iter_mut().zip(&offsets[1..]).enumerate() {
                        let next = next_off.to_usize_validated();
                        *d = if is_valid_bit(Some(bm), start + i) {
                            Some(&data[prev..next])
                        } else {
                            None
                        };
                        prev = next;
                    }
                }
            }
        }
        count
    }

    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        if self.byte_offsets.is_empty() {
            return (vec![0u32], 0);
        }
        if !self.has_nulls() {
            let first = self.byte_offsets[0].to_usize_validated();
            // `FlatRows::new_at` verified `0 <= pos - first <= total_raw_bytes <= u32::MAX`, so
            // low 4 little-endian bytes are exact and auto-vectorize without per-element checks.
            let out: Vec<u32> = self
                .byte_offsets
                .iter()
                .map(|&offset| {
                    let b = (offset.to_usize_validated() - first).to_le_bytes();
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                })
                .collect();
            return (out, self.total_raw_bytes as usize);
        }
        let row_count = self.len();
        let mut row_out_offsets = vec![0u32; row_count + 1];
        let validity = self.validity.as_deref();
        let mut running_offset = 0u32;
        for (row_index, dst) in row_out_offsets[1..].iter_mut().enumerate() {
            if is_valid_bit(validity, row_index) {
                let start = self.byte_offsets[row_index].to_usize_validated();
                let end = self.byte_offsets[row_index + 1].to_usize_validated();
                let b = (end - start).to_le_bytes();
                running_offset += u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            *dst = running_offset;
        }
        (row_out_offsets, running_offset as usize)
    }
}

/// Branchless chunked monotonicity check (`offsets[i] <= offsets[i + 1]` for all `i`),
/// auto-vectorizing cleanly without early-exit branches inside chunks.
#[inline]
fn is_monotonic_slice<O: Copy + Ord>(offsets: &[O]) -> bool {
    if offsets.len() <= 1 {
        return true;
    }
    const CHUNK: usize = 32;
    let lhs = &offsets[..offsets.len() - 1];
    let rhs = &offsets[1..];
    let (lhs_chunks, lhs_rem) = lhs.as_chunks::<CHUNK>();
    let (rhs_chunks, rhs_rem) = rhs.as_chunks::<CHUNK>();
    for (a, b) in lhs_chunks.iter().zip(rhs_chunks) {
        let mut bad = false;
        for i in 0..CHUNK {
            bad |= a[i] > b[i];
        }
        if bad {
            return false;
        }
    }
    let mut bad = false;
    for (&a, &b) in lhs_rem.iter().zip(rhs_rem) {
        bad |= a > b;
    }
    !bad
}

fn validate_flat_offsets_nonnull<O: ColumnOffset>(
    data_len: usize,
    first: usize,
    byte_offsets: &[O],
) -> Result<(usize, u64), FrseError> {
    // Since `byte_offsets[0] >= 0` was already checked, monotonicity implies every offset is
    // non-negative and `<= byte_offsets.last()`.
    if is_monotonic_slice(byte_offsets) {
        let last = byte_offsets[byte_offsets.len() - 1].to_usize_validated();
        if last > data_len {
            return Err(FrseError::InvalidInput {
                detail: "offset exceeds data buffer length",
            });
        }
        let total_bytes = add_row_len(0, last - first)?;
        return Ok((last, total_bytes));
    }
    // Cold error path: report the exact first invalid offset (negative vs non-monotonic).
    let mut previous_offset = first;
    for &offset in &byte_offsets[1..] {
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
    unreachable!("is_monotonic_slice returned false so the scalar scan must fail")
}

fn validate_flat_offsets_nullable<O: ColumnOffset>(
    data_len: usize,
    first: usize,
    byte_offsets: &[O],
    validity_ref: Option<&[u8]>,
) -> Result<(usize, u64), FrseError> {
    if is_monotonic_slice(byte_offsets) {
        let last = byte_offsets[byte_offsets.len() - 1].to_usize_validated();
        if last <= data_len {
            let row_count = byte_offsets.len() - 1;
            let span_fits_limit = last - first <= BLOCK_UNCOMPRESSED_BYTES_MAX as usize;
            if span_fits_limit && let Some(validity_bytes) = validity_ref {
                // Every valid row sum is bounded by `last - first <= BLOCK_UNCOMPRESSED_BYTES_MAX`.
                let mut total_bytes = 0u64;
                let full_groups = row_count >> 3;
                for (byte_idx, &vbyte) in validity_bytes[..full_groups].iter().enumerate() {
                    let base = byte_idx << 3;
                    if vbyte == u8::MAX {
                        total_bytes += (byte_offsets[base + 8].to_usize_validated()
                            - byte_offsets[base].to_usize_validated())
                            as u64;
                    } else if vbyte != 0 {
                        let mut bits = vbyte;
                        while bits != 0 {
                            let lane = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let r = base + lane;
                            total_bytes += (byte_offsets[r + 1].to_usize_validated()
                                - byte_offsets[r].to_usize_validated())
                                as u64;
                        }
                    }
                }
                let rem_base = full_groups << 3;
                for r in rem_base..row_count {
                    if is_valid_bit(Some(validity_bytes), r) {
                        total_bytes += (byte_offsets[r + 1].to_usize_validated()
                            - byte_offsets[r].to_usize_validated())
                            as u64;
                    }
                }
                return Ok((last, total_bytes));
            }
            let mut total_bytes = 0u64;
            let mut previous_offset = first;
            for (row_index, &offset) in byte_offsets[1..].iter().enumerate() {
                let current_offset = offset.to_usize_validated();
                if is_valid_bit(validity_ref, row_index) {
                    total_bytes = add_row_len(total_bytes, current_offset - previous_offset)?;
                }
                previous_offset = current_offset;
            }
            return Ok((last, total_bytes));
        }
    }
    let mut previous_offset = first;
    let mut total_bytes = 0u64;
    for (row_index, &offset) in byte_offsets[1..].iter().enumerate() {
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
}

/// Decode one already-validated 16-byte German-string view to its borrowed byte slice.
#[inline(always)]
fn decode_validated_view<'a>(view: &'a [u8; 16], buffers: &'a [&'a [u8]]) -> &'a [u8] {
    let len = u32::from_le_bytes([view[0], view[1], view[2], view[3]]) as usize;
    if len <= VIEW_INLINE_LEN_MAX {
        &view[4..4 + len]
    } else {
        let buf_idx = u32::from_le_bytes([view[8], view[9], view[10], view[11]]) as usize;
        let offset = u32::from_le_bytes([view[12], view[13], view[14], view[15]]) as usize;
        &buffers[buf_idx][offset..offset + len]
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
        Some(decode_validated_view(&self.views[index], self.buffers))
    }

    #[inline(always)]
    fn total_raw_bytes(&self) -> Option<u32> {
        Some(self.total_raw_bytes)
    }

    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.validity.as_deref()
    }

    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let row_count = self.views.len();
        let count = row_count.saturating_sub(start).min(out.len());
        if count == 0 {
            return 0;
        }
        let views = &self.views[start..start + count];
        let dst = &mut out[..count];
        let buffers = self.buffers;
        match self.validity.as_deref() {
            None => {
                for (d, view) in dst.iter_mut().zip(views) {
                    *d = Some(decode_validated_view(view, buffers));
                }
            }
            Some(bm) => {
                if let Some(word) = aligned_batch_validity_word(bm, start, count, row_count) {
                    if word == 0 {
                        dst.fill(None);
                    } else if word == word_tail_mask(count) {
                        for (d, view) in dst.iter_mut().zip(views) {
                            *d = Some(decode_validated_view(view, buffers));
                        }
                    } else {
                        for (i, (d, view)) in dst.iter_mut().zip(views).enumerate() {
                            *d = if ((word >> i) & 1) != 0 {
                                Some(decode_validated_view(view, buffers))
                            } else {
                                None
                            };
                        }
                    }
                } else {
                    for (i, (d, view)) in dst.iter_mut().zip(views).enumerate() {
                        *d = if is_valid_bit(Some(bm), start + i) {
                            Some(decode_validated_view(view, buffers))
                        } else {
                            None
                        };
                    }
                }
            }
        }
        count
    }

    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        let row_count = self.views.len();
        let mut row_out_offsets = Vec::with_capacity(row_count + 1);
        row_out_offsets.push(0u32);
        let mut running_offset = 0u32;
        match self.validity.as_deref() {
            None => {
                // `ViewRows::new_at` verified `total_raw_bytes <= BLOCK_UNCOMPRESSED_BYTES_MAX
                // <= u32::MAX`, so reading the 4-byte view length avoids touching out-of-line
                // buffers and never overflows `u32`.
                row_out_offsets.extend(self.views.iter().map(|view| {
                    running_offset = running_offset
                        .wrapping_add(u32::from_le_bytes([view[0], view[1], view[2], view[3]]));
                    running_offset
                }));
            }
            Some(bm) => {
                for (word_idx, view_chunk) in self.views.chunks(BITMAP_WORD_BITS).enumerate() {
                    let tail_mask = word_tail_mask(view_chunk.len());
                    let word = validity_word(Some(bm), word_idx, row_count) & tail_mask;
                    if word == 0 {
                        row_out_offsets
                            .extend(std::iter::repeat_n(running_offset, view_chunk.len()));
                    } else if word == tail_mask {
                        row_out_offsets.extend(view_chunk.iter().map(|view| {
                            running_offset = running_offset.wrapping_add(u32::from_le_bytes([
                                view[0], view[1], view[2], view[3],
                            ]));
                            running_offset
                        }));
                    } else {
                        row_out_offsets.extend(view_chunk.iter().enumerate().map(|(i, view)| {
                            if ((word >> i) & 1) != 0 {
                                running_offset = running_offset.wrapping_add(u32::from_le_bytes([
                                    view[0], view[1], view[2], view[3],
                                ]));
                            }
                            running_offset
                        }));
                    }
                }
            }
        }
        (row_out_offsets, self.total_raw_bytes as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_flat_data(row_count: usize) -> (Vec<u8>, Vec<i32>, Vec<u32>, Vec<i64>) {
        // Prepend 7 unused bytes so `first > 0` is exercised as well.
        let mut data = b"prefix!".to_vec();
        let mut i32_offs = vec![7i32];
        let mut u32_offs = vec![7u32];
        let mut i64_offs = vec![7i64];
        for i in 0..row_count {
            let s = format!("row_{i:04}");
            data.extend_from_slice(s.as_bytes());
            let end = data.len();
            i32_offs.push(i32::try_from(end).expect("fits"));
            u32_offs.push(u32::try_from(end).expect("fits"));
            i64_offs.push(i64::try_from(end).expect("fits"));
        }
        (data, i32_offs, u32_offs, i64_offs)
    }

    #[test]
    fn flat_rows_collect_offsets_nonnull_and_nullable() {
        let row_count = 105usize;
        let (data, i32_offs, u32_offs, i64_offs) = build_flat_data(row_count);
        let expected_nonnull: Vec<u32> = u32_offs.iter().map(|&o| o - 7).collect();
        let expected_total = *expected_nonnull.last().expect("non-empty") as usize;

        let f_i32 = FlatRows::new(&data, &i32_offs, None).expect("valid i32");
        let f_u32 = FlatRows::new(&data, &u32_offs, None).expect("valid u32");
        let f_i64 = FlatRows::new(&data, &i64_offs, None).expect("valid i64");
        assert_eq!(
            f_i32.collect_row_offsets(),
            (expected_nonnull.clone(), expected_total)
        );
        assert_eq!(
            f_u32.collect_row_offsets(),
            (expected_nonnull.clone(), expected_total)
        );
        assert_eq!(
            f_i64.collect_row_offsets(),
            (expected_nonnull, expected_total)
        );

        let mut validity = vec![0u8; row_count.div_ceil(8)];
        validity[0] = 0xFF;
        validity[1] = 0x00;
        for r in 16..row_count {
            if r % 3 != 0 {
                validity[r >> 3] |= 1u8 << (r & 7);
            }
        }
        let f_null = FlatRows::new(&data, &i32_offs, Some(&validity)).expect("valid nullable");
        let (offs, total) = f_null.collect_row_offsets();
        let mut exp_offs = vec![0u32];
        let mut run = 0u32;
        for r in 0..row_count {
            if is_valid_bit(Some(&validity), r) {
                run += u32_offs[r + 1] - u32_offs[r];
                assert_eq!(
                    f_null.row_opt(r),
                    Some(&data[u32_offs[r] as usize..u32_offs[r + 1] as usize])
                );
            } else {
                assert_eq!(f_null.row_opt(r), None);
            }
            exp_offs.push(run);
        }
        assert_eq!((offs, total), (exp_offs, run as usize));
        assert_eq!(f_null.total_raw_bytes(), Some(run));
    }

    #[test]
    fn flat_rows_rejects_negative_non_monotonic_and_oob_offsets() {
        let row_count = 105usize;
        let (data, i32_offs, u32_offs, i64_offs) = build_flat_data(row_count);
        let validity = vec![0xAAu8; row_count.div_ceil(8)];

        for bad_idx in [1usize, 33, 104] {
            let mut neg_i32 = i32_offs.clone();
            neg_i32[bad_idx] = -1;
            assert!(matches!(
                FlatRows::new(&data, &neg_i32, None),
                Err(FrseError::InvalidInput {
                    detail: "negative or out-of-range offset"
                })
            ));
            let mut neg_i64 = i64_offs.clone();
            neg_i64[bad_idx] = -5;
            assert!(matches!(
                FlatRows::new(&data, &neg_i64, Some(&validity)),
                Err(FrseError::InvalidInput {
                    detail: "negative or out-of-range offset"
                })
            ));
        }

        for bad_idx in [2usize, 35, 103] {
            let mut bad_u32 = u32_offs.clone();
            bad_u32[bad_idx] = bad_u32[bad_idx - 1] - 1;
            for val in [None, Some(validity.as_slice())] {
                assert!(matches!(
                    FlatRows::new(&data, &bad_u32, val),
                    Err(FrseError::InvalidInput {
                        detail: "offsets must be monotonically non-decreasing"
                    })
                ));
            }
        }

        let mut oob = u32_offs;
        *oob.last_mut().expect("non-empty") += 1;
        for val in [None, Some(validity.as_slice())] {
            assert!(matches!(
                FlatRows::new(&data, &oob, val),
                Err(FrseError::InvalidInput {
                    detail: "offset exceeds data buffer length"
                })
            ));
        }
    }

    fn assert_fill_batch_matches(src: &dyn RowSource<'_>) {
        let mut visited = 0usize;
        for_each_row_batch(src, |start, batch| {
            assert_eq!(start, visited);
            for (i, &got) in batch.iter().enumerate() {
                assert_eq!(got, src.row_opt(start + i), "row {}", start + i);
            }
            visited += batch.len();
        });
        assert_eq!(visited, src.len());

        let mut small = [None; 17];
        for start in [0usize, 1, 63, 64, 65, 127, 195, src.len(), src.len() + 5] {
            let n = src.fill_batch(start, &mut small);
            let expected_n = src.len().saturating_sub(start).min(small.len());
            assert_eq!(n, expected_n);
            for (i, &got) in small[..n].iter().enumerate() {
                assert_eq!(got, src.row_opt(start + i));
            }
        }
    }

    #[test]
    fn fill_batch_matches_row_opt_across_all_sources_and_null_patterns() {
        let row_count = 205usize;
        let owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| match i % 5 {
                0 => Vec::new(),
                1 => format!("s{i}").into_bytes(),
                2 => format!("inline_{i:04}").into_bytes(),
                _ => format!("long_outline_string_payload_{i:05}").into_bytes(),
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let mut data = b"pad".to_vec();
        let (mut i32_offs, mut u32_offs, mut i64_offs) = (vec![3i32], vec![3u32], vec![3i64]);
        let mut views = Vec::with_capacity(row_count);
        for &row in &refs {
            let off = data.len();
            data.extend_from_slice(row);
            let end = data.len();
            i32_offs.push(i32::try_from(end).expect("fits"));
            u32_offs.push(u32::try_from(end).expect("fits"));
            i64_offs.push(i64::try_from(end).expect("fits"));
            let mut v = [0u8; 16];
            v[0..4].copy_from_slice(&u32::try_from(row.len()).expect("fits").to_le_bytes());
            if row.len() <= VIEW_INLINE_LEN_MAX {
                v[4..4 + row.len()].copy_from_slice(row);
            } else {
                v[4..8].copy_from_slice(&row[..4]);
                v[8..12].copy_from_slice(&0u32.to_le_bytes());
                v[12..16].copy_from_slice(&u32::try_from(off).expect("fits").to_le_bytes());
            }
            views.push(v);
        }
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        validity[..8].fill(0xFF);
        validity[8..16].fill(0x00);
        for r in 128..row_count {
            if r % 3 != 0 {
                validity[r >> 3] |= 1u8 << (r & 7);
            }
        }
        let mut null_views = views.clone();
        for (r, view) in null_views.iter_mut().enumerate() {
            if !is_valid_bit(Some(&validity), r) {
                *view = [0xFFu8; 16];
            }
        }
        let buffers = [data.as_slice()];
        let slice_plain = refs.as_slice();
        assert_fill_batch_matches(&slice_plain);
        let (plain_offs, plain_total) = slice_plain.collect_row_offsets();
        let expected_plain: Vec<u32> = u32_offs.iter().map(|&o| o - 3).collect();
        assert_eq!(plain_offs, expected_plain);
        assert_eq!(
            plain_total,
            *expected_plain.last().expect("non-empty") as usize
        );
        for val in [None, Some(validity.as_slice())] {
            let sr = SliceRows::new(&refs, val).expect("valid SliceRows");
            let f32 = FlatRows::new(&data, &i32_offs, val).expect("valid FlatRows<i32>");
            let fu32 = FlatRows::new(&data, &u32_offs, val).expect("valid FlatRows<u32>");
            let f64 = FlatRows::new(&data, &i64_offs, val).expect("valid FlatRows<i64>");
            let vr_views = if val.is_some() { &null_views } else { &views };
            let vr = ViewRows::new_at(vr_views, &buffers, val, 0).expect("valid ViewRows");
            let expected = f32.collect_row_offsets();
            for src in [&sr as &dyn RowSource<'_>, &f32, &fu32, &f64, &vr] {
                assert_fill_batch_matches(src);
                assert_eq!(src.collect_row_offsets(), expected);
            }
        }
    }
}
