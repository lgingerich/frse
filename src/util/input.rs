//! Zero-copy columnar row input sources (`&[&[u8]]` and Arrow-style flat-buffer offset arrays
//! over `i32`, `u32`, `i64` with optional LSB-first validity bitmaps).

use crate::config::{MAX_BLOCK_ROWS, MAX_BLOCK_UNCOMPRESSED_BYTES};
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

/// Slice-of-slices row source with validated canonical nullability.
pub(crate) struct SliceRows<'a> {
    rows: &'a [&'a [u8]],
    validity: Option<Vec<u8>>,
    null_count: usize,
}

impl<'a> SliceRows<'a> {
    pub(crate) fn new(rows: &'a [&'a [u8]], validity: Option<&[u8]>) -> Result<Self, CodecError> {
        let num_rows = rows.len();
        if (num_rows as u64) > (MAX_BLOCK_ROWS as u64) {
            return Err(CodecError::LimitExceeded {
                detail: "block row count exceeds MAX_BLOCK_ROWS",
            });
        }
        let (norm_validity, null_count) = normalize_validity(validity, num_rows)?;
        let val_ref = norm_validity.as_deref();
        let max_bytes = MAX_BLOCK_UNCOMPRESSED_BYTES as u64;
        let mut total_bytes = 0u64;
        for (i, &r) in rows.iter().enumerate() {
            if !is_valid_bit(val_ref, i) {
                continue;
            }
            let rlen = r.len() as u64;
            if rlen > max_bytes {
                return Err(CodecError::LimitExceeded {
                    detail: "row byte length exceeds MAX_BLOCK_UNCOMPRESSED_BYTES",
                });
            }
            total_bytes = total_bytes.saturating_add(rlen);
            if total_bytes > max_bytes {
                return Err(CodecError::LimitExceeded {
                    detail: "block uncompressed size exceeds MAX_BLOCK_UNCOMPRESSED_BYTES",
                });
            }
        }
        Ok(Self {
            rows,
            validity: norm_validity,
            null_count,
        })
    }

    #[inline]
    pub(crate) fn take_validity(self) -> (Option<Vec<u8>>, usize) {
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
        is_valid_bit(self.validity.as_deref(), idx)
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        self.null_count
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
    num_rows: usize,
    validity: Option<Vec<u8>>,
    null_count: usize,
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
        let num_rows = offsets.len() - 1;
        if (num_rows as u64) > (MAX_BLOCK_ROWS as u64) {
            return Err(CodecError::LimitExceeded {
                detail: "block row count exceeds MAX_BLOCK_ROWS",
            });
        }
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
        let val_ref = norm_validity.as_deref();
        let mut prev = first;
        let max_bytes = MAX_BLOCK_UNCOMPRESSED_BYTES as u64;
        let mut total_bytes = 0u64;
        for (i, &off) in offsets[1..].iter().enumerate() {
            let cur = off.to_usize_checked().ok_or(CodecError::InvalidInput {
                detail: "negative or out-of-range offset",
            })?;
            if cur < prev {
                return Err(CodecError::InvalidInput {
                    detail: "offsets must be monotonically non-decreasing",
                });
            }
            if cur > data.len() {
                return Err(CodecError::InvalidInput {
                    detail: "offset exceeds data buffer length",
                });
            }
            if is_valid_bit(val_ref, i) {
                let rlen = (cur - prev) as u64;
                if rlen > max_bytes {
                    return Err(CodecError::LimitExceeded {
                        detail: "row byte length exceeds MAX_BLOCK_UNCOMPRESSED_BYTES",
                    });
                }
                total_bytes = total_bytes.saturating_add(rlen);
                if total_bytes > max_bytes {
                    return Err(CodecError::LimitExceeded {
                        detail: "block uncompressed size exceeds MAX_BLOCK_UNCOMPRESSED_BYTES",
                    });
                }
            }
            prev = cur;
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
    pub(crate) fn take_validity(self) -> (Option<Vec<u8>>, usize) {
        (self.validity, self.null_count)
    }
}

impl<'a, O: ColumnOffset> RowSource<'a> for FlatRows<'a, O> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.num_rows
    }

    #[inline(always)]
    fn is_valid(&self, idx: usize) -> bool {
        is_valid_bit(self.validity.as_deref(), idx)
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.null_count > 0
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        self.null_count
    }

    #[inline(always)]
    fn row(&self, idx: usize) -> &'a [u8] {
        if !self.is_valid(idx) {
            return &[];
        }
        // Bounds and monotonicity were validated in `FlatRows::new`.
        let s = self.offsets[idx].to_usize_checked().unwrap_or(0);
        let e = self.offsets[idx + 1].to_usize_checked().unwrap_or(s);
        &self.data[s..e]
    }
}
