//! Strictly `O(1)` / `O(log D)` non-materializing pruning ([`PagePruner`]) and explicit full-scan
//! [`compute_min_max`] statistics over [`FrsePage`].

use std::ops::Bound;

use super::{
    FrsePage, ParsedRadixMeta, RadixMultiPrefixView, sorted_binary_search,
    sorted_partition_point_le, sorted_partition_point_lt, with_page_symbol_table,
};
use crate::block::layout::{FramedLayout, ResidualLayout, SectionSpan, ValidatedLayout};
use crate::block::like::LikePattern;
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, MiniBlockIdsView};
use crate::codecs::symbol::SymbolTable;
use crate::util::bitmap::is_valid_bit;
use crate::util::bytes::{ByteMask, next_prefix_upper_bound};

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
        let cp = framed.const_prefix_slice(self.page.bytes);
        if !cp.is_empty() {
            if needle.is_empty() {
                return framed.header.const_prefix_allows_empty();
            }
            if !needle.starts_with(cp) {
                return false;
            }
            let body_needle = &needle[cp.len()..];
            if body_needle.is_empty() {
                return true;
            }
            return self.framed_body_might_contain(framed, body_needle);
        }
        if let Some(rmp_span) = framed.radix_multi_prefix() {
            let Ok(rmp) = RadixMultiPrefixView::open_trusted(
                rmp_span.slice(self.page.bytes),
                framed.header.num_rows,
            ) else {
                return true;
            };
            if needle.is_empty() {
                return (0..rmp.prefix_count()).any(|id| rmp.prefix_len(id) == 0);
            }
            let clean_radix = match framed.residuals {
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions: None,
                    ..
                } => ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)).ok(),
                _ => None,
            };
            return (0..rmp.prefix_count()).any(|id| {
                let p = rmp.prefix(id);
                if !needle.starts_with(p) {
                    return false;
                }
                let tail = &needle[p.len()..];
                match &clean_radix {
                    None => true,
                    Some(parsed) => clean_radix_might_contain_body(parsed, false, tail),
                }
            });
        }
        self.framed_body_might_contain(framed, needle)
    }

    fn framed_body_might_contain(&self, framed: FramedLayout, body_needle: &[u8]) -> bool {
        let is_delta16 = framed.delta16_prefix_lens().is_some();
        match framed.residuals {
            ResidualLayout::Empty => body_needle.is_empty(),
            ResidualLayout::Radix {
                mode,
                meta,
                exceptions: None,
                ..
            } => {
                let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)) else {
                    return true;
                };
                clean_radix_might_contain_body(&parsed, is_delta16, body_needle)
            }
            ResidualLayout::Symbol { symbol_table, .. } if !body_needle.is_empty() => {
                // Sound for both Direct and Delta16: every byte of every body appears in RESIDUALS.
                // Under Direct, token 0 (body or LongPrefix) must also match the start of body_needle.
                with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                    table.might_contain_bytes(body_needle)
                        && (is_delta16 || symbol_any_first_token_matches(table, body_needle))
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
            ValidatedLayout::Framed(framed) => {
                self.framed_might_contain_range(framed, lower, upper)
            }
        }
    }

    fn framed_might_contain_range(
        &self,
        framed: FramedLayout,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
    ) -> bool {
        let cp = framed.const_prefix_slice(self.page.bytes);
        if !cp.is_empty() {
            if framed.header.const_prefix_allows_empty()
                && bounds_overlap_min_max(lower, upper, b"", b"")
            {
                return true;
            }
            return prefix_domain_overlaps_range(cp, lower, upper);
        }
        if let Some(rmp_span) = framed.radix_multi_prefix() {
            let Ok(rmp) = RadixMultiPrefixView::open_trusted(
                rmp_span.slice(self.page.bytes),
                framed.header.num_rows,
            ) else {
                return true;
            };
            return (0..rmp.prefix_count()).any(|id| {
                let p = rmp.prefix(id);
                if p.is_empty() {
                    true
                } else {
                    prefix_domain_overlaps_range(p, lower, upper)
                }
            });
        }
        true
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
        let cp = framed.const_prefix_slice(self.page.bytes);
        if !cp.is_empty() {
            // `prefix` is non-empty, so empty rows cannot match even when ALLOWS_EMPTY == 1.
            if prefix.len() <= cp.len() {
                return cp.starts_with(prefix);
            }
            if !prefix.starts_with(cp) {
                return false;
            }
            return self.framed_body_might_contain_prefix(framed, &prefix[cp.len()..]);
        }
        if let Some(rmp_span) = framed.radix_multi_prefix() {
            let Ok(rmp) = RadixMultiPrefixView::open_trusted(
                rmp_span.slice(self.page.bytes),
                framed.header.num_rows,
            ) else {
                return true;
            };
            let clean_radix = match framed.residuals {
                ResidualLayout::Radix {
                    mode,
                    meta,
                    exceptions: None,
                    ..
                } => ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)).ok(),
                _ => None,
            };
            return (0..rmp.prefix_count()).any(|id| {
                let p = rmp.prefix(id);
                if prefix.len() <= p.len() {
                    return p.starts_with(prefix);
                }
                if !prefix.starts_with(p) {
                    return false;
                }
                let tail_prefix = &prefix[p.len()..];
                match &clean_radix {
                    None => true,
                    Some(parsed) => clean_radix_might_contain_prefix(parsed, false, tail_prefix),
                }
            });
        }
        self.framed_body_might_contain_prefix(framed, prefix)
    }

    fn framed_body_might_contain_prefix(&self, framed: FramedLayout, body_prefix: &[u8]) -> bool {
        let is_delta16 = framed.delta16_prefix_lens().is_some();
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
                clean_radix_might_contain_prefix(&parsed, is_delta16, body_prefix)
            }
            ResidualLayout::Symbol { symbol_table, .. } => {
                with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                    table.might_contain_bytes(body_prefix)
                        && (is_delta16 || symbol_any_first_token_matches(table, body_prefix))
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
        let is_delta16 = framed.delta16_prefix_lens().is_some();
        let cp = framed.const_prefix_slice(self.page.bytes);
        if let Some(rmp_span) = framed.radix_multi_prefix() {
            return self.rmp_might_contain_substring(framed, rmp_span, needle);
        }
        let cp_mask = ByteMask::from_slice(cp);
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
                radix_might_contain_substring(&parsed, cp, &cp_mask, is_delta16, needle)
            }
            ResidualLayout::Symbol { symbol_table, .. } => {
                with_page_symbol_table(symbol_table.slice(self.page.bytes), |table| {
                    if cp.is_empty() {
                        table.might_contain_bytes(needle)
                    } else {
                        let sym_mask = table.present_bytes();
                        needle
                            .iter()
                            .all(|&b| cp_mask.contains(b) || sym_mask.contains(b))
                    }
                })
            }
            _ => true,
        }
    }

    fn rmp_might_contain_substring(
        &self,
        framed: FramedLayout,
        rmp_span: SectionSpan,
        needle: &[u8],
    ) -> bool {
        let Ok(rmp) = RadixMultiPrefixView::open_trusted(
            rmp_span.slice(self.page.bytes),
            framed.header.num_rows,
        ) else {
            return true;
        };
        let ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } = framed.residuals
        else {
            return true;
        };
        let Ok(parsed) = ParsedRadixMeta::parse(mode, meta.slice(self.page.bytes)) else {
            return true;
        };
        let prefix_mask = rmp.byte_mask();
        needle
            .iter()
            .all(|&b| prefix_mask.contains(b) || clean_radix_has_byte(&parsed, b))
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

#[inline]
fn clean_radix_has_byte(parsed: &ParsedRadixMeta, b: u8) -> bool {
    match parsed {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(&[b]),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(&[b]),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            alphabet.covers(&[b]) || skeleton.has_constant_byte(b)
        }
    }
}

#[inline]
fn clean_radix_might_contain_body(
    parsed: &ParsedRadixMeta,
    is_delta16: bool,
    body_needle: &[u8],
) -> bool {
    match parsed {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(body_needle),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(body_needle),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            if is_delta16 {
                body_needle
                    .iter()
                    .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte(b))
            } else {
                body_needle.is_empty() || skeleton.matches_row(body_needle, alphabet)
            }
        }
    }
}

#[inline]
fn clean_radix_might_contain_prefix(
    parsed: &ParsedRadixMeta,
    is_delta16: bool,
    body_prefix: &[u8],
) -> bool {
    match parsed {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(body_prefix),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(body_prefix),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            if is_delta16 {
                body_prefix
                    .iter()
                    .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte(b))
            } else {
                skeleton.matches_prefix(body_prefix, alphabet)
            }
        }
    }
}

/// True iff at least one active symbol (`0..symbol_count`, including token-0 `LongPrefix`es) can
/// begin a row matching `prefix`.
#[inline]
fn symbol_any_first_token_matches(table: &SymbolTable, prefix: &[u8]) -> bool {
    (0..usize::from(table.symbol_count())).any(|id| {
        let p = table.any_phrase(id);
        let check = p.len().min(prefix.len());
        p[..check] == prefix[..check]
    })
}

/// True iff the set of all strings starting with non-empty `prefix` (`[prefix, next_prefix_ub)`)
/// has non-empty intersection with `(lower, upper)`.
fn prefix_domain_overlaps_range(prefix: &[u8], lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    let upper_ok = match upper {
        Bound::Unbounded => true,
        Bound::Included(hi) => prefix <= hi,
        Bound::Excluded(hi) => prefix < hi,
    };
    if !upper_ok {
        return false;
    }
    let mut ub_buf = Vec::new();
    let Some(hi_cp) = next_prefix_upper_bound(prefix, &mut ub_buf) else {
        // `prefix` is all `0xFF` bytes: strings starting with `prefix` are unbounded above.
        return true;
    };
    match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) | Bound::Excluded(lo) => lo < hi_cp,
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
    let ids_view =
        MiniBlockIdsView::open_trusted(ids.slice(page.bytes), header.num_rows, dict_count)
            .expect("validated WholeDictionary DICT_IDS section");
    let has_nulls = header.has_nulls();
    let validity = page.validity_bitmap();
    let mut min_id = u32::MAX;
    let mut max_id = 0u32;
    let mut found = false;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for g in 0..ids_view.group_count() {
        let base = g * MINI_BLOCK_ROWS;
        let glen = ids_view.unpack_group(g, &mut id_buf);
        if !has_nulls {
            for &id in &id_buf[..glen] {
                min_id = min_id.min(id);
                max_id = max_id.max(id);
            }
            found |= glen > 0;
        } else {
            for (lane, &id) in id_buf[..glen].iter().enumerate() {
                if is_valid_bit(validity, base + lane) {
                    min_id = min_id.min(id);
                    max_id = max_id.max(id);
                    found = true;
                }
            }
        }
        if found && min_id == 0 && max_id == dict_count - 1 {
            break;
        }
    }
    if !found {
        return None;
    }
    let mut min_val = Vec::new();
    let mut max_val = Vec::new();
    dict_page
        .decode()
        .row(min_id, &mut min_val)
        .expect("validated WholeDictionary min_id is in bounds");
    dict_page
        .decode()
        .row(max_id, &mut max_val)
        .expect("validated WholeDictionary max_id is in bounds");
    Some((min_val, max_val))
}

fn radix_might_contain_substring(
    parsed: &ParsedRadixMeta,
    cp: &[u8],
    cp_mask: &ByteMask,
    is_delta16: bool,
    needle: &[u8],
) -> bool {
    if !cp.is_empty() {
        if cp.len() >= needle.len() && cp.windows(needle.len()).any(|w| w == needle) {
            return true;
        }
        if let ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } = parsed
            && !is_delta16
        {
            if skeleton.might_contain_substring(needle, alphabet) {
                return true;
            }
            // Check cross-boundary matches `cp[cp.len() - k..] || skeleton[..needle.len() - k]`.
            let max_k = cp.len().min(needle.len() - 1);
            return (1..=max_k).any(|k| {
                cp[cp.len() - k..] == needle[..k] && skeleton.matches_prefix(&needle[k..], alphabet)
            });
        }
        return needle
            .iter()
            .all(|&b| cp_mask.contains(b) || clean_radix_has_byte(parsed, b));
    }
    match parsed {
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
