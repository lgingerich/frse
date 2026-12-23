//! Reusable decoder handle ([`FrsePinnedPage`]) over a borrowed [`FrsePage`].

use std::ops::Range;

use crate::errors::FrseError;
use crate::page::repr::FrsePage;

/// Reusable decoder handle over a borrowed [`FrsePage`].
///
/// Created via [`FrsePage::into_pinned`]. Delegates to [`PageDecoder`](super::PageDecoder),
/// which caches unpacked `SymbolTable` and `RadixExceptions` metadata in a per-thread LRU cache.
#[derive(Debug, Clone, Copy)]
pub struct FrsePinnedPage<'a> {
    page: FrsePage<'a>,
}

impl<'a> FrsePinnedPage<'a> {
    /// Prepare a decoder handle from `page`.
    ///
    /// # Errors
    /// Returns [`FrseError`] if page preparation fails.
    pub(crate) const fn new(page: FrsePage<'a>) -> Result<Self, FrseError> {
        Ok(Self { page })
    }

    /// Borrow the underlying [`FrsePage`].
    #[inline(always)]
    #[must_use]
    pub const fn page(&self) -> FrsePage<'a> {
        self.page
    }

    /// Decode the entire page sequentially into reusable `output` and `row_offsets`.
    ///
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all(&self, output: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        self.page.decode().all(output, row_offsets);
    }

    /// Decode a contiguous slice `range` of rows into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `page.row_count()`.
    pub fn range(
        &self,
        range: Range<u32>,
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.page.decode().range(range, output, row_offsets)
    }

    /// Decode the entire page directly into `output` and 16-byte little-endian German-string views
    /// (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// # Panics
    /// Panics only if a trusted wire buffer contains corrupt inner payloads.
    pub fn all_views(
        &self,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> bool {
        self.page.decode().all_views(buffer_id, output, out_views)
    }

    /// Decode a contiguous slice `range` of rows directly into `output` and 16-byte little-endian
    /// German-string views (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] if `range` is inverted or exceeds
    /// `page.row_count()`.
    pub fn range_views(
        &self,
        range: Range<u32>,
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        self.page
            .decode()
            .range_views(range, buffer_id, output, out_views)
    }

    /// Strict `O(|row_i|)` random-access decode of a single row into a reusable `Vec<u8>`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`.
    #[inline]
    pub fn row(&self, row_id: u32, output: &mut Vec<u8>) -> Result<bool, FrseError> {
        self.page.decode().row(row_id, output)
    }

    /// Strict `O(|row_i|)` exact-slice random-access decode directly into `output`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if `row_id >= page.row_count()`, or
    /// [`FrseError::BufferTooSmall`] if `output.len() < byte_len(row_id)`.
    #[inline]
    pub fn row_into(&self, row_id: u32, output: &mut [u8]) -> Result<Option<u32>, FrseError> {
        self.page.decode().row_into(row_id, output)
    }

    /// Gather-decode arbitrary `row_ids` into reusable flat `output` and `row_offsets`.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    pub fn indices(
        &self,
        row_ids: &[u32],
        output: &mut Vec<u8>,
        row_offsets: &mut Vec<u32>,
    ) -> Result<(), FrseError> {
        self.page.decode().indices(row_ids, output, row_offsets)
    }

    /// Gather-decode arbitrary `row_ids` directly into `output` and 16-byte little-endian
    /// German-string views (`out_views`), using `buffer_id` for out-of-line (`len > 12`) entries.
    ///
    /// # Errors
    /// Returns [`FrseError::IdOutOfBounds`] if any id is `>= page.row_count()`, or
    /// [`FrseError::OffsetOverflow`] if the gathered bytes exceed `u32::MAX`.
    pub fn indices_views(
        &self,
        row_ids: &[u32],
        buffer_id: u32,
        output: &mut Vec<u8>,
        out_views: &mut Vec<u128>,
    ) -> Result<bool, FrseError> {
        self.page
            .decode()
            .indices_views(row_ids, buffer_id, output, out_views)
    }
}
