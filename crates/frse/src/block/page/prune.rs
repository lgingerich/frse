//! Strictly `O(1)` / `O(log D)` non-materializing pruning ([`PagePruner`]) and explicit full-scan
//! [`compute_min_max`] statistics over [`FrsePage`].

use std::ops::Bound;

use super::{
    FrsePage, ParsedRadixMeta, sorted_binary_search, sorted_partition_point_le,
    sorted_partition_point_lt, with_page_symbol_table,
};
use crate::block::layout::{FramedLayout, ResidualLayout, SectionSpan, ValidatedLayout};
use crate::block::like::LikePattern;
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::util::bitmap::is_valid_bit;
use crate::util::bytes::next_prefix_upper_bound;

/// Strictly `O(1)` / `O(log D)` non-materializing pruning view returned by [`FrsePage::prune`].
///
/// Every method guarantees **zero false negatives**: returning `false` proves no valid (non-null)
/// row in the page can satisfy the predicate, without scanning rows or decoding payloads.
#[derive(Debug, Clone, Copy)]
pub struct PagePruner<'a> {
    page: FrsePage<'a>,
}

impl<'a> PagePruner<'a> {
    #[inline(always)]
    pub(super) const fn new(page: FrsePage<'a>) -> Self {
        Self { page }
    }

    #[inline(always)]
    fn has_valid_rows(&self) -> bool {
        self.page.row_count() > 0 && !self.page.all_null()
    }

    /// Zero-false-negative point pruning for `= needle`.
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        if !self.has_valid_rows() {
            return false;
        }
        if self.page.is_ascii() && !needle.is_ascii() {
            return false;
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                dict_page: dict_span,
                dict_layout,
                ..
            } => {
                if dict_layout.header.num_rows == 0 {
                    return false;
                }
                let dict_page = self.page.dict_page(dict_span, dict_layout);
                // Safe conservative fallback to `true` on malformed trusted buffers.
                sorted_binary_search(dict_page, needle).map_or(true, |r| r.is_ok())
            }
            ValidatedLayout::Framed(framed) => self.framed_might_contain(framed, needle),
        }
    }

    fn framed_might_contain(&self, framed: FramedLayout, needle: &[u8]) -> bool {
        let is_delta16 = framed.delta16_prefix_lens.is_some();
        match framed.residuals {
            ResidualLayout::Empty => needle.is_empty(),
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions: None,
                ..
            } => {
                let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)) else {
                    return true;
                };
                match &parsed {
                    ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(needle),
                    ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(needle),
                    ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                        if is_delta16 {
                            // Under Delta16, `skeleton` describes suffixes only; check byte-set
                            // membership across alphabet + constant template bytes.
                            needle
                                .iter()
                                .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte(b))
                        } else {
                            needle.is_empty() || skeleton.matches_row(needle, alphabet)
                        }
                    }
                }
            }
            ResidualLayout::Symbol { symbol_table, .. } if !needle.is_empty() => {
                // Sound for both Direct and Delta16: every byte of every row appears in RESIDUALS.
                with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                    table.might_contain_bytes(needle)
                })
            }
            _ => true,
        }
    }

    /// Zero-false-negative range pruning for `lower..upper`.
    #[must_use]
    pub fn might_contain_range(&self, lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
        if !self.has_valid_rows() {
            return false;
        }
        if is_empty_range(lower, upper) {
            return false;
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                dict_page: dict_span,
                dict_layout,
                ..
            } => {
                let count = dict_layout.header.num_rows;
                if count == 0 {
                    return false;
                }
                let dict_page = self.page.dict_page(dict_span, dict_layout);
                let start = match lower {
                    Bound::Unbounded => Ok(0),
                    Bound::Included(lo) => sorted_partition_point_lt(dict_page, lo),
                    Bound::Excluded(lo) => sorted_partition_point_le(dict_page, lo),
                };
                let end = match upper {
                    Bound::Unbounded => Ok(count),
                    Bound::Included(hi) => sorted_partition_point_le(dict_page, hi),
                    Bound::Excluded(hi) => sorted_partition_point_lt(dict_page, hi),
                };
                match (start, end) {
                    (Ok(s), Ok(e)) => s < e,
                    // Conservative fallback on malformed trusted buffers.
                    _ => true,
                }
            }
            ValidatedLayout::Framed(FramedLayout {
                residuals: ResidualLayout::Empty,
                ..
            }) => bounds_overlap_min_max(lower, upper, b"", b""),
            ValidatedLayout::Framed(_) => true,
        }
    }

    /// Zero-false-negative prefix pruning for `LIKE 'prefix%'`.
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        if !self.has_valid_rows() {
            return false;
        }
        if prefix.is_empty() {
            return true;
        }
        if self.page.is_ascii() && !prefix.is_ascii() {
            return false;
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                dict_page: dict_span,
                dict_layout,
                ..
            } => {
                let count = dict_layout.header.num_rows;
                if count == 0 {
                    return false;
                }
                let dict_page = self.page.dict_page(dict_span, dict_layout);
                let mut upper_buf = Vec::new();
                let start = sorted_partition_point_lt(dict_page, prefix);
                let end = match next_prefix_upper_bound(prefix, &mut upper_buf) {
                    Some(hi) => sorted_partition_point_lt(dict_page, hi),
                    None => Ok(count),
                };
                match (start, end) {
                    (Ok(s), Ok(e)) => s < e,
                    // Conservative fallback on malformed trusted buffers.
                    _ => true,
                }
            }
            ValidatedLayout::Framed(framed) => self.framed_might_contain_prefix(framed, prefix),
        }
    }

    fn framed_might_contain_prefix(&self, framed: FramedLayout, prefix: &[u8]) -> bool {
        let is_delta16 = framed.delta16_prefix_lens.is_some();
        match framed.residuals {
            ResidualLayout::Empty => false,
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions: None,
                ..
            } => {
                let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)) else {
                    return true;
                };
                match &parsed {
                    ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(prefix),
                    ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(prefix),
                    ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                        if is_delta16 {
                            prefix
                                .iter()
                                .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte(b))
                        } else {
                            skeleton.matches_prefix(prefix, alphabet)
                        }
                    }
                }
            }
            ResidualLayout::Symbol { symbol_table, .. } => {
                with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                    table.might_contain_bytes(prefix)
                })
            }
            _ => true,
        }
    }

    /// Zero-false-negative substring pruning helper used by [`Self::might_contain_like`].
    fn might_contain_substring(&self, needle: &[u8]) -> bool {
        if !self.has_valid_rows() {
            return false;
        }
        if needle.is_empty() {
            return true;
        }
        if self.page.is_ascii() && !needle.is_ascii() {
            return false;
        }
        match self.page.layout {
            ValidatedLayout::WholeDictionary {
                dict_page: dict_span,
                dict_layout,
                ..
            } => self
                .page
                .dict_page(dict_span, dict_layout)
                .prune()
                .might_contain_substring(needle),
            ValidatedLayout::Framed(framed) => self.framed_might_contain_substring(framed, needle),
        }
    }

    fn framed_might_contain_substring(&self, framed: FramedLayout, needle: &[u8]) -> bool {
        let is_delta16 = framed.delta16_prefix_lens.is_some();
        match framed.residuals {
            ResidualLayout::Empty => false,
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions: None,
                ..
            } => {
                let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)) else {
                    return true;
                };
                match &parsed {
                    ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(needle),
                    ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(needle),
                    ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                        if is_delta16 {
                            needle
                                .iter()
                                .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte(b))
                        } else {
                            skeleton.might_contain_substring(needle, alphabet)
                        }
                    }
                }
            }
            ResidualLayout::Symbol { symbol_table, .. } => {
                with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                    table.might_contain_bytes(needle)
                })
            }
            _ => true,
        }
    }

    /// Zero-false-negative SQL `LIKE` pattern pruning.
    #[must_use]
    pub fn might_contain_like(&self, pattern: &[u8]) -> bool {
        let parsed = LikePattern::parse(pattern);
        parsed.might_match(
            self.has_valid_rows(),
            |lit| self.might_contain(lit),
            |lit| self.might_contain_prefix(lit),
            |lit| self.might_contain_substring(lit),
        )
    }
}

fn is_empty_range(lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    match (lower, upper) {
        (Bound::Included(lo), Bound::Included(hi)) => lo > hi,
        (Bound::Included(lo), Bound::Excluded(hi))
        | (Bound::Excluded(lo), Bound::Included(hi))
        | (Bound::Excluded(lo), Bound::Excluded(hi)) => lo >= hi,
        _ => false,
    }
}

fn bounds_overlap_min_max(
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    min_val: &[u8],
    max_val: &[u8],
) -> bool {
    let lower_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => max_val >= lo,
        Bound::Excluded(lo) => max_val > lo,
    };
    let upper_ok = match upper {
        Bound::Unbounded => true,
        Bound::Included(hi) => min_val <= hi,
        Bound::Excluded(hi) => min_val < hi,
    };
    lower_ok && upper_ok
}

/// Explicitly scan valid rows to compute exact `(min, max)` bounds.
pub(super) fn compute_min_max(page: FrsePage<'_>) -> Option<(Vec<u8>, Vec<u8>)> {
    let row_count = page.row_count() as usize;
    if row_count == 0 || page.all_null() {
        return None;
    }
    match page.layout {
        ValidatedLayout::WholeDictionary {
            header,
            dict_page,
            dict_layout,
            ids,
            ..
        } => compute_min_max_whole_dict(page, header, dict_page, dict_layout, ids),
        ValidatedLayout::Framed(FramedLayout {
            residuals: ResidualLayout::Empty,
            ..
        }) => Some((Vec::new(), Vec::new())),
        ValidatedLayout::Framed(_) => compute_min_max_framed(page, row_count),
    }
}

fn compute_min_max_whole_dict(
    page: FrsePage<'_>,
    header: crate::block::layout::BlockHeader,
    dict_span: SectionSpan,
    dict_layout: FramedLayout,
    ids: SectionSpan,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let dict_count = dict_layout.header.num_rows;
    if dict_count == 0 {
        return None;
    }
    let dict_page = page.dict_page(dict_span, dict_layout);
    let (min_id, max_id) = if !header.has_nulls() {
        (0, dict_count - 1)
    } else {
        let ids_view =
            MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, dict_count)
                .ok()?;
        let validity = page.validity_bitmap();
        let mut min_id = u32::MAX;
        let mut max_id = 0u32;
        let mut found = false;
        let mut id_buf = [0u32; MINI_BLOCK_ROWS];
        for g in 0..ids_view.group_count() {
            let base = g * MINI_BLOCK_ROWS;
            let glen = ids_view.unpack_group(g, &mut id_buf);
            for (lane, &id) in id_buf[..glen].iter().enumerate() {
                if is_valid_bit(validity, base + lane) {
                    min_id = min_id.min(id);
                    max_id = max_id.max(id);
                    found = true;
                }
            }
        }
        if !found {
            return None;
        }
        (min_id, max_id)
    };
    let mut min_val = Vec::new();
    let mut max_val = Vec::new();
    dict_page.decode().row(min_id, &mut min_val).ok()?;
    dict_page.decode().row(max_id, &mut max_val).ok()?;
    Some((min_val, max_val))
}

fn compute_min_max_framed(page: FrsePage<'_>, row_count: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    page.decode().all(&mut data, &mut offsets);
    let validity = page.validity_bitmap();
    let mut min_val: Option<&[u8]> = None;
    let mut max_val: Option<&[u8]> = None;
    for r in 0..row_count {
        if !is_valid_bit(validity, r) {
            continue;
        }
        let slice = &data[offsets[r] as usize..offsets[r + 1] as usize];
        min_val = Some(match min_val {
            None => slice,
            Some(cur) => cur.min(slice),
        });
        max_val = Some(match max_val {
            None => slice,
            Some(cur) => cur.max(slice),
        });
    }
    min_val
        .zip(max_val)
        .map(|(lo, hi)| (lo.to_vec(), hi.to_vec()))
}
