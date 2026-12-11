//! Strictly `O(1)` / `O(log D)` non-materializing pruning ([`PagePruner`]) and explicit full-scan
//! [`compute_min_max`] statistics over [`FrsePage`].

use std::ops::Bound;

use super::{FrsePage, ParsedRadixMeta, with_page_symbol_table};
use crate::block::anchor_view::AnchorView;
use crate::block::layout::{AnchorEncoding, ResidualLayout, SectionSpan, ValidatedLayout};
use crate::block::query::LikePattern;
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
                header,
                symbol_table,
                anchors,
                ..
            } => {
                let Ok(view) =
                    self.page
                        .open_anchors(header.anchor_encoding(), symbol_table, anchors)
                else {
                    return true;
                };
                if view.is_empty() {
                    return false;
                }
                if let Some(flat) = view.as_flat()
                    && (needle < flat.entry(0) || needle > flat.entry(flat.len() - 1))
                {
                    return false;
                }
                view.binary_search(needle).is_ok()
            }
            ValidatedLayout::Framed {
                prefix: None,
                residuals,
                ..
            } => match residuals {
                ResidualLayout::Empty => needle.is_empty(),
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions: None,
                    ..
                } => {
                    let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes))
                    else {
                        return true;
                    };
                    match &parsed {
                        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(needle),
                        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(needle),
                        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                            needle.is_empty() || skeleton.matches_row(needle, alphabet)
                        }
                    }
                }
                ResidualLayout::Symbol { symbol_table, .. } if !needle.is_empty() => {
                    with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                        table.might_contain_bytes(needle)
                    })
                }
                _ => true,
            },
            ValidatedLayout::Framed {
                prefix: Some(_), ..
            } => true,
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
                header,
                symbol_table,
                anchors,
                ..
            } => {
                let Ok(view) =
                    self.page
                        .open_anchors(header.anchor_encoding(), symbol_table, anchors)
                else {
                    return true;
                };
                if view.is_empty() {
                    return false;
                }
                if let Some(flat) = view.as_flat() {
                    let min_val = flat.entry(0);
                    let max_val = flat.entry(flat.len() - 1);
                    if !bounds_overlap_min_max(lower, upper, min_val, max_val) {
                        return false;
                    }
                }
                let start = match lower {
                    Bound::Unbounded => 0,
                    Bound::Included(lo) => view.partition_point(|e| e < lo),
                    Bound::Excluded(lo) => view.partition_point(|e| e <= lo),
                };
                let end = match upper {
                    Bound::Unbounded => view.len(),
                    Bound::Included(hi) => view.partition_point(|e| e <= hi),
                    Bound::Excluded(hi) => view.partition_point(|e| e < hi),
                };
                start < end
            }
            ValidatedLayout::Framed {
                prefix: None,
                residuals: ResidualLayout::Empty,
                ..
            } => bounds_overlap_min_max(lower, upper, b"", b""),
            ValidatedLayout::Framed { .. } => true,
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
                header,
                symbol_table,
                anchors,
                ..
            } => self.whole_dict_might_contain_prefix(
                header.anchor_encoding(),
                symbol_table,
                anchors,
                prefix,
            ),
            ValidatedLayout::Framed {
                prefix: None,
                residuals,
                ..
            } => match residuals {
                ResidualLayout::Empty => false,
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions: None,
                    ..
                } => {
                    let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes))
                    else {
                        return true;
                    };
                    match &parsed {
                        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(prefix),
                        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(prefix),
                        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                            skeleton.matches_prefix(prefix, alphabet)
                        }
                    }
                }
                ResidualLayout::Symbol { symbol_table, .. } => {
                    with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                        table.might_contain_bytes(prefix)
                    })
                }
                _ => true,
            },
            ValidatedLayout::Framed {
                prefix: Some(_), ..
            } => true,
        }
    }

    fn whole_dict_might_contain_prefix(
        &self,
        encoding: AnchorEncoding,
        symbol_table: Option<SectionSpan>,
        anchors: SectionSpan,
        prefix: &[u8],
    ) -> bool {
        let Ok(view) = self.page.open_anchors(encoding, symbol_table, anchors) else {
            return true;
        };
        if view.is_empty() {
            return false;
        }
        let mut upper_buf = Vec::new();
        let upper = match next_prefix_upper_bound(prefix, &mut upper_buf) {
            Some(hi) => Bound::Excluded(hi),
            None => Bound::Unbounded,
        };
        let start = view.partition_point(|e| e < prefix);
        let end = match upper {
            Bound::Unbounded => view.len(),
            Bound::Excluded(hi) => view.partition_point(|e| e < hi),
            Bound::Included(_) => unreachable!(),
        };
        start < end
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
            ValidatedLayout::WholeDictionary { .. } => true,
            ValidatedLayout::Framed {
                prefix: None,
                residuals,
                ..
            } => match residuals {
                ResidualLayout::Empty => false,
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions: None,
                    ..
                } => {
                    let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes))
                    else {
                        return true;
                    };
                    match &parsed {
                        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(needle),
                        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(needle),
                        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
                            skeleton.might_contain_substring(needle, alphabet)
                        }
                    }
                }
                ResidualLayout::Symbol { symbol_table, .. } => {
                    with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                        table.might_contain_bytes(needle)
                    })
                }
                _ => true,
            },
            ValidatedLayout::Framed {
                prefix: Some(_), ..
            } => true,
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
            symbol_table,
            anchors,
            ids,
            ..
        } => compute_min_max_whole_dict(page, header, symbol_table, anchors, ids),
        ValidatedLayout::Framed {
            prefix: None,
            residuals: ResidualLayout::Empty,
            ..
        } => Some((Vec::new(), Vec::new())),
        ValidatedLayout::Framed { .. } => compute_min_max_framed(page, row_count),
    }
}

fn compute_min_max_whole_dict(
    page: FrsePage<'_>,
    header: crate::block::layout::BlockHeader,
    symbol_table: Option<crate::block::layout::SectionSpan>,
    anchors: crate::block::layout::SectionSpan,
    ids: crate::block::layout::SectionSpan,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let anchor_view = AnchorView::open_trusted(
        header.anchor_encoding(),
        anchors.slice(page.bytes),
        symbol_table.map(|s| s.slice(page.bytes)),
    )
    .ok()?;
    if anchor_view.is_empty() {
        return None;
    }
    if !header.has_nulls() {
        return Some((
            anchor_view.entry_to_vec(0),
            anchor_view.entry_to_vec(anchor_view.len() - 1),
        ));
    }
    let ids_view =
        MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, anchor_view.len())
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
    found.then(|| {
        (
            anchor_view.entry_to_vec(min_id),
            anchor_view.entry_to_vec(max_id),
        )
    })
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
