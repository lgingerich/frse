//! Zero-copy columnar row input sources (`&[&[u8]]` and Arrow-style flat-buffer offset arrays
//! over `i32`, `u32`, `i64` with optional LSB-first validity bitmaps).

use crate::config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX};
use crate::errors::CodecError;
use crate::util::bitmap::{is_valid_bit, normalize_validity};

mod private {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
    impl Sealed for i64 {}
}

/// Sealed offset integer type supported by flat-buffer columnar encode inputs
/// ([`FrseCodec::encode_offsets`](crate::FrseCodec::encode_offsets)):
/// - `i32` (Apache Arrow `Utf8` / `Binary`)
/// - `u32` (FRSE / DuckDB / compact unsigned offsets)
/// - `i64` (Apache Arrow `LargeUtf8` / `LargeBinary`)
pub trait ColumnOffset: Copy + private::Sealed {
    /// Convert this offset to `usize`, returning `None` if negative or out of `usize` range.
    ///
    /// The implementations map `try_from`'s error to `None` with `.ok()`: the only failure is
    /// "does not fit", which `FlatRows::new` reports as [`CodecError::InvalidInput`].
    fn to_usize_checked(self) -> Option<usize>;
}

impl ColumnOffset for i32 {
    #[inline(always)]
    fn to_usize_checked(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl ColumnOffset for u32 {
    #[inline(always)]
    fn to_usize_checked(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

impl ColumnOffset for i64 {
    #[inline(always)]
    fn to_usize_checked(self) -> Option<usize> {
        usize::try_from(self).ok()
    }
}

/// Zero-copy indexed row source supporting both `&[&[u8]]` and flat-buffer offset arrays without
/// allocating a 16 B/row `Vec<&[u8]>` staging vector.
pub(crate) trait RowSource<'a> {
    /// Total number of rows (including `NULL` rows).
    fn len(&self) -> usize;

    /// True iff row `idx` is non-null.
    fn is_valid(&self, idx: usize) -> bool;

    /// True iff this source contains at least one `NULL` row.
    fn has_nulls(&self) -> bool;

    /// Number of `NULL` rows (`0` iff `!self.has_nulls()`).
    fn null_count(&self) -> usize;

    /// Borrow the byte slice of row `idx` (always `&[]` for `NULL` rows).
    fn row(&self, idx: usize) -> &'a [u8];
}

impl<'a> RowSource<'a> for &[&'a [u8]] {
    #[inline(always)]
    fn len(&self) -> usize {
        <[&'a [u8]]>::len(self)
    }

    #[inline(always)]
    fn is_valid(&self, _idx: usize) -> bool {
        true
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
    fn row(&self, idx: usize) -> &'a [u8] {
        self[idx]
    }
}

/// Check a source's row count against [`BLOCK_ROWS_MAX`] and convert it to `u32` once, here at
/// the encode boundary.
fn checked_row_count(num_rows: usize) -> Result<u32, CodecError> {
    const LIMIT_EXCEEDED: CodecError = CodecError::LimitExceeded {
        detail: "block row count exceeds BLOCK_ROWS_MAX",
    };
    let num_rows = u32::try_from(num_rows).map_err(|_| LIMIT_EXCEEDED)?;
    if u64::from(num_rows) > u64::from(BLOCK_ROWS_MAX) {
        return Err(LIMIT_EXCEEDED);
    }
    Ok(num_rows)
}

/// Slice-of-slices row source with validated canonical nullability.
pub(crate) struct SliceRows<'a> {
    rows: &'a [&'a [u8]],
    validity: Option<Vec<u8>>,
    null_count: u32,
}

impl<'a> SliceRows<'a> {
    pub(crate) fn new(rows: &'a [&'a [u8]], validity: Option<&[u8]>) -> Result<Self, CodecError> {
        let num_rows = checked_row_count(rows.len())?;
        let (norm_validity, null_count) = normalize_validity(validity, num_rows)?;
        let validity_ref = norm_validity.as_deref();
        let max_bytes = BLOCK_UNCOMPRESSED_BYTES_MAX as u64;
        let mut total_bytes = 0u64;
        for (row_idx, &row) in rows.iter().enumerate() {
            if !is_valid_bit(validity_ref, row_idx) {
                continue;
            }
            let row_len = row.len() as u64;
            if row_len > max_bytes {
                return Err(CodecError::LimitExceeded {
                    detail: "row byte length exceeds BLOCK_UNCOMPRESSED_BYTES_MAX",
                });
            }
            // Cannot overflow: both terms are at most `max_bytes` (a `u32`).
            total_bytes += row_len;
            if total_bytes > max_bytes {
                return Err(CodecError::LimitExceeded {
                    detail: "block uncompressed size exceeds BLOCK_UNCOMPRESSED_BYTES_MAX",
                });
            }
        }
        assert!(
            total_bytes <= max_bytes,
            "the loop rejects oversized blocks"
        );
        assert!(null_count <= num_rows, "NULL rows are a subset of the rows");
        if null_count == 0 {
            assert!(
                norm_validity.is_none(),
                "all-valid inputs normalize to no bitmap"
            );
        }
        Ok(Self {
            rows,
            validity: norm_validity,
            null_count,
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
    fn is_valid(&self, idx: usize) -> bool {
        assert!(idx < self.len(), "encoders only visit rows of the source");
        is_valid_bit(self.validity.as_deref(), idx)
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
    fn row(&self, idx: usize) -> &'a [u8] {
        if self.is_valid(idx) {
            self.rows[idx]
        } else {
            &[]
        }
    }
}

/// Zero-copy flat-buffer + offset-array row source (`i32` / `u32` / `i64`) with optional
/// Arrow-compatible validity bitmap.
pub(crate) struct FlatRows<'a, O: ColumnOffset> {
    data: &'a [u8],
    offsets: &'a [O],
    num_rows: u32,
    validity: Option<Vec<u8>>,
    null_count: u32,
}

impl<'a, O: ColumnOffset> FlatRows<'a, O> {
    pub(crate) fn new(
        data: &'a [u8],
        offsets: &'a [O],
        validity: Option<&[u8]>,
    ) -> Result<Self, CodecError> {
        if offsets.is_empty() {
            return Ok(Self {
                data,
                offsets,
                num_rows: 0,
                validity: None,
                null_count: 0,
            });
        }
        let num_rows = checked_row_count(offsets.len() - 1)?;
        let first = offsets[0]
            .to_usize_checked()
            .ok_or(CodecError::InvalidInput {
                detail: "negative or out-of-range offset",
            })?;
        if first > data.len() {
            return Err(CodecError::InvalidInput {
                detail: "offset exceeds data buffer length",
            });
        }
        let (norm_validity, null_count) = normalize_validity(validity, num_rows)?;
        let validity_ref = norm_validity.as_deref();
        let mut prev_offset = first;
        let max_bytes = BLOCK_UNCOMPRESSED_BYTES_MAX as u64;
        let mut total_bytes = 0u64;
        for (row_idx, &offset) in offsets[1..].iter().enumerate() {
            let current_offset = offset.to_usize_checked().ok_or(CodecError::InvalidInput {
                detail: "negative or out-of-range offset",
            })?;
            if current_offset < prev_offset {
                return Err(CodecError::InvalidInput {
                    detail: "offsets must be monotonically non-decreasing",
                });
            }
            if current_offset > data.len() {
                return Err(CodecError::InvalidInput {
                    detail: "offset exceeds data buffer length",
                });
            }
            if is_valid_bit(validity_ref, row_idx) {
                let row_len = (current_offset - prev_offset) as u64;
                if row_len > max_bytes {
                    return Err(CodecError::LimitExceeded {
                        detail: "row byte length exceeds BLOCK_UNCOMPRESSED_BYTES_MAX",
                    });
                }
                // Cannot overflow: both terms are at most `max_bytes` (a `u32`).
                total_bytes += row_len;
                if total_bytes > max_bytes {
                    return Err(CodecError::LimitExceeded {
                        detail: "block uncompressed size exceeds BLOCK_UNCOMPRESSED_BYTES_MAX",
                    });
                }
            }
            prev_offset = current_offset;
        }
        assert!(
            prev_offset <= data.len(),
            "every offset was checked against data"
        );
        assert!(
            total_bytes <= max_bytes,
            "the loop rejects oversized blocks"
        );
        assert!(null_count <= num_rows, "NULL rows are a subset of the rows");
        if null_count == 0 {
            assert!(
                norm_validity.is_none(),
                "all-valid inputs normalize to no bitmap"
            );
        }
        Ok(Self {
            data,
            offsets,
            num_rows,
            validity: norm_validity,
            null_count,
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
        self.num_rows as usize
    }

    #[inline(always)]
    fn is_valid(&self, idx: usize) -> bool {
        assert!(idx < self.len(), "encoders only visit rows of the source");
        is_valid_bit(self.validity.as_deref(), idx)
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
    fn row(&self, idx: usize) -> &'a [u8] {
        if !self.is_valid(idx) {
            return &[];
        }
        const VALIDATED: &str = "FlatRows::new converted and bounds-checked every offset";
        let start = self.offsets[idx].to_usize_checked().expect(VALIDATED);
        let end = self.offsets[idx + 1].to_usize_checked().expect(VALIDATED);
        &self.data[start..end]
    }
}
