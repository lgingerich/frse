//! Strictly `O(1)` / `O(log D)` non-materializing pruning ([`PagePruner`]) and explicit full-scan
//! [`compute_min_max`] statistics over [`FrsePage`].

use std::cmp::Ordering;
use std::ops::Bound;

use super::decode::PageDecoder;
use super::layout::ResidualLayout;
use super::pattern::LikePattern;
use super::repr::{
    FramedPage, FrsePage, PageKind, ParsedRadixMeta, RadixMultiPrefixView, WholeDictPage,
};
use crate::codecs::mini_block::MINI_BLOCK_ROWS;
use crate::codecs::radix::{Alphabet16, SkeletonTemplate};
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                if wd.dict_count() == 0 {
                    return false;
                }
                // Safe conservative fallback to `true` on malformed trusted buffers.
                wd.dict_page()
                    .sorted_binary_search(needle)
                    .map_or(true, |r| r.is_ok())
            }
            PageKind::Framed(fp) => framed_might_match(fp, needle, false),
        }
    }

    /// Zero-false-negative range pruning for `lower..upper`.
    #[must_use]
    pub fn might_contain_range(&self, lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
        if !self.has_valid_rows() || is_empty_range(lower, upper) {
            return false;
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let count = wd.dict_count();
                if count == 0 {
                    return false;
                }
                let dict_page = wd.dict_page();
                let start = match lower {
                    Bound::Unbounded => Ok(0),
                    Bound::Included(lo) => dict_page.sorted_partition_point_lt(lo),
                    Bound::Excluded(lo) => dict_page.sorted_partition_point_le(lo),
                };
                let end = match upper {
                    Bound::Unbounded => Ok(count),
                    Bound::Included(hi) => dict_page.sorted_partition_point_le(hi),
                    Bound::Excluded(hi) => dict_page.sorted_partition_point_lt(hi),
                };
                // Conservative fallback on malformed trusted buffers.
                match (start, end) {
                    (Ok(s), Ok(e)) => s < e,
                    _ => true,
                }
            }
            PageKind::Framed(fp) if matches!(fp.layout.residuals, ResidualLayout::Empty) => {
                bounds_overlap_min_max(lower, upper, b"", b"")
            }
            PageKind::Framed(fp) => framed_might_contain_range(fp, lower, upper),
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                let count = wd.dict_count();
                if count == 0 {
                    return false;
                }
                let dict_page = wd.dict_page();
                let mut upper_buf = Vec::new();
                let start = dict_page.sorted_partition_point_lt(prefix);
                let end = match next_prefix_upper_bound(prefix, &mut upper_buf) {
                    Some(hi) => dict_page.sorted_partition_point_lt(hi),
                    None => Ok(count),
                };
                // Conservative fallback on malformed trusted buffers.
                match (start, end) {
                    (Ok(s), Ok(e)) => s < e,
                    _ => true,
                }
            }
            PageKind::Framed(fp) => framed_might_match(fp, prefix, true),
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
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                PagePruner::new(wd.dict_page()).might_contain_substring(needle)
            }
            PageKind::Framed(fp) => framed_might_contain_substring(fp, needle),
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

#[inline]
fn parse_clean_radix(fp: FramedPage<'_>) -> Option<ParsedRadixMeta> {
    match fp.layout.residuals {
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => ParsedRadixMeta::parse(mode, fp.slice(meta)).ok(),
        _ => None,
    }
}

fn framed_might_match(fp: FramedPage<'_>, query: &[u8], is_prefix: bool) -> bool {
    if let Some(const_len) = fp.row_lens().ok().and_then(|l| l.constant_value()) {
        let clen = const_len as usize;
        if (!is_prefix && query.len() != clen) || (is_prefix && query.len() > clen) {
            return false;
        }
    }
    let cp = fp.const_prefix();
    if !cp.is_empty() {
        if query.is_empty() {
            return fp.layout.header.const_prefix_allows_empty();
        }
        if is_prefix && query.len() <= cp.len() {
            return cp.starts_with(query);
        }
        if !query.starts_with(cp) {
            return false;
        }
        let body = &query[cp.len()..];
        if !is_prefix && body.is_empty() {
            return true;
        }
        return framed_body_might_match(fp, body, is_prefix);
    }
    if let Some(rmp_span) = fp.layout.radix_multi_prefix() {
        let Ok(rmp) = RadixMultiPrefixView::open_trusted(fp.slice(rmp_span), fp.num_rows()) else {
            return true;
        };
        if !is_prefix && query.is_empty() {
            return (0..rmp.prefix_count()).any(|id| rmp.prefix_len(id) == 0);
        }
        let clean_radix = parse_clean_radix(fp);
        return (0..rmp.prefix_count()).any(|id| {
            let p = rmp.prefix(id);
            if is_prefix && query.len() <= p.len() {
                return p.starts_with(query);
            }
            if !query.starts_with(p) {
                return false;
            }
            let tail = &query[p.len()..];
            clean_radix
                .as_ref()
                .is_none_or(|parsed| clean_radix_body_matches(parsed, false, tail, is_prefix))
        });
    }
    framed_body_might_match(fp, query, is_prefix)
}

fn framed_body_might_match(fp: FramedPage<'_>, body: &[u8], is_prefix: bool) -> bool {
    let is_delta16 = fp.layout.delta16_prefix_lens().is_some();
    match fp.layout.residuals {
        ResidualLayout::Empty => !is_prefix && body.is_empty(),
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => ParsedRadixMeta::parse(mode, fp.slice(meta)).map_or(true, |parsed| {
            clean_radix_body_matches(&parsed, is_delta16, body, is_prefix)
        }),
        ResidualLayout::Symbol { symbol_table, .. } if !body.is_empty() => {
            // Sound for both Direct and Delta16: every byte of every body appears in RESIDUALS.
            // Under Direct, token 0 (body or LongPrefix) must also match the start of `body`.
            fp.with_symbol_table(symbol_table, |table| {
                table.might_contain_bytes(body)
                    && (is_delta16 || symbol_any_first_token_matches(table, body))
            })
        }
        _ => true,
    }
}

fn first_byte_domain_overlaps(
    (min_b, max_b): (u8, u8),
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let min_slice = [min_b];
    let upper_ok = match upper {
        Bound::Unbounded => true,
        Bound::Included(hi) => &min_slice[..] <= hi,
        Bound::Excluded(hi) => &min_slice[..] < hi,
    };
    if !upper_ok {
        return false;
    }
    let Some(next_b) = max_b.checked_add(1) else {
        return true;
    };
    let hi_next = [next_b];
    match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) | Bound::Excluded(lo) => lo < &hi_next[..],
    }
}

fn body_first_byte_bounds(fp: FramedPage<'_>) -> Option<(u8, u8)> {
    let is_delta16 = fp.layout.delta16_prefix_lens().is_some();
    match fp.layout.residuals {
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => {
            let parsed = ParsedRadixMeta::parse(mode, fp.slice(meta)).ok()?;
            match parsed {
                ParsedRadixMeta::Nibble16 { alphabet } => Some(alphabet.min_max_byte()),
                ParsedRadixMeta::Radix64 { alphabet } => Some(alphabet.min_max_byte()),
                ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } if !is_delta16 => {
                    skeleton.first_byte_bounds(&alphabet)
                }
                ParsedRadixMeta::SkeletonNibble16 { .. } => None,
            }
        }
        ResidualLayout::Symbol { symbol_table, .. } => {
            fp.with_symbol_table(symbol_table, |table| table.present_bytes().min_max_byte())
        }
        _ => None,
    }
}

fn framed_might_contain_range(
    fp: FramedPage<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let cp = fp.const_prefix();
    let (body_lo, body_hi) = if !cp.is_empty() {
        if fp.layout.header.const_prefix_allows_empty()
            && bounds_overlap_min_max(lower, upper, b"", b"")
        {
            return true;
        }
        if !prefix_domain_overlaps_range(cp, lower, upper) {
            return false;
        }
        let Some(stripped) = strip_prefix_from_bounds(cp, lower, upper) else {
            return false;
        };
        stripped
    } else if let Some(rmp_span) = fp.layout.radix_multi_prefix() {
        let Ok(rmp) = RadixMultiPrefixView::open_trusted(fp.slice(rmp_span), fp.num_rows()) else {
            return true;
        };
        return (0..rmp.prefix_count()).any(|id| {
            let p = rmp.prefix(id);
            p.is_empty() || prefix_domain_overlaps_range(p, lower, upper)
        });
    } else {
        (lower, upper)
    };
    let const_len = fp.row_lens().ok().and_then(|l| l.constant_value());
    let body_can_be_empty = const_len.is_none_or(|c| (c as usize) <= cp.len());
    if body_can_be_empty && bounds_overlap_min_max(body_lo, body_hi, b"", b"") {
        return true;
    }
    let Some(byte_bounds) = body_first_byte_bounds(fp) else {
        return true;
    };
    first_byte_domain_overlaps(byte_bounds, body_lo, body_hi)
}

fn framed_might_contain_substring(fp: FramedPage<'_>, needle: &[u8]) -> bool {
    if let Some(const_len) = fp.row_lens().ok().and_then(|l| l.constant_value())
        && needle.len() > const_len as usize
    {
        return false;
    }
    let is_delta16 = fp.layout.delta16_prefix_lens().is_some();
    if let Some(rmp_span) = fp.layout.radix_multi_prefix() {
        let Ok(rmp) = RadixMultiPrefixView::open_trusted(fp.slice(rmp_span), fp.num_rows()) else {
            return true;
        };
        let Some(parsed) = parse_clean_radix(fp) else {
            return true;
        };
        let prefix_mask = rmp.byte_mask();
        return needle
            .iter()
            .all(|&b| prefix_mask.contains(b) || clean_radix_has_byte(&parsed, b));
    }
    let cp = fp.const_prefix();
    let cp_mask = ByteMask::from_slice(cp);
    match fp.layout.residuals {
        ResidualLayout::Empty => false,
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => {
            let Ok(parsed) = ParsedRadixMeta::parse(mode, fp.slice(meta)) else {
                return true;
            };
            radix_might_contain_substring(&parsed, cp, &cp_mask, is_delta16, needle)
        }
        ResidualLayout::Symbol { symbol_table, .. } => {
            fp.with_symbol_table(symbol_table, |table| {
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

#[inline]
fn clean_radix_matches(
    parsed: &ParsedRadixMeta,
    is_delta16: bool,
    bytes: &[u8],
    skel_direct: impl FnOnce(&SkeletonTemplate, &Alphabet16, &[u8]) -> bool,
) -> bool {
    match parsed {
        ParsedRadixMeta::Nibble16 { alphabet } => alphabet.covers(bytes),
        ParsedRadixMeta::Radix64 { alphabet } => alphabet.covers(bytes),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            if is_delta16 {
                bytes
                    .iter()
                    .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte_case::<false>(b))
            } else {
                skel_direct(skeleton, alphabet, bytes)
            }
        }
    }
}

#[inline]
fn clean_radix_has_byte(parsed: &ParsedRadixMeta, b: u8) -> bool {
    clean_radix_matches(parsed, true, &[b], |_, _, _| unreachable!())
}

#[inline]
fn clean_radix_body_matches(
    parsed: &ParsedRadixMeta,
    is_delta16: bool,
    body: &[u8],
    is_prefix: bool,
) -> bool {
    clean_radix_matches(parsed, is_delta16, body, |skeleton, alphabet, b| {
        if is_prefix {
            skeleton.matches_prefix(b, alphabet)
        } else {
            b.is_empty() || skeleton.matches_row(b, alphabet)
        }
    })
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
    clean_radix_matches(parsed, is_delta16, needle, |skeleton, alphabet, b| {
        skeleton.might_contain_substring(b, alphabet)
    })
}

/// Explicitly scan valid rows to compute exact `(min, max)` bounds.
pub(super) fn compute_min_max(page: FrsePage<'_>) -> Option<(Vec<u8>, Vec<u8>)> {
    let row_count = page.row_count() as usize;
    if row_count == 0 || page.all_null() {
        return None;
    }
    match page.kind() {
        PageKind::WholeDict(wd) => compute_min_max_whole_dict(wd),
        PageKind::Framed(fp) if matches!(fp.layout.residuals, ResidualLayout::Empty) => {
            Some((Vec::new(), Vec::new()))
        }
        PageKind::Framed(_) => compute_min_max_framed(page, row_count),
    }
}

fn compute_min_max_whole_dict(wd: WholeDictPage<'_>) -> Option<(Vec<u8>, Vec<u8>)> {
    let dict_count = wd.dict_count();
    if dict_count == 0 {
        return None;
    }
    let ids_view = wd
        .ids_view()
        .expect("validated WholeDictionary DICT_IDS section");
    let has_nulls = wd.page.has_nulls();
    let validity = wd.page.validity_bitmap();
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
    let dict_page = wd.dict_page();
    let mut min_val = Vec::new();
    let mut max_val = Vec::new();
    PageDecoder::new(dict_page)
        .row(min_id, &mut min_val)
        .expect("validated WholeDictionary min_id is in bounds");
    PageDecoder::new(dict_page)
        .row(max_id, &mut max_val)
        .expect("validated WholeDictionary max_id is in bounds");
    Some((min_val, max_val))
}

fn compute_min_max_framed(page: FrsePage<'_>, row_count: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    const TILE_ROWS: u32 = 256;
    let validity = page.validity_bitmap();
    let total_rows = page.row_count();
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    let mut min_val: Option<Vec<u8>> = None;
    let mut max_val: Option<Vec<u8>> = None;
    let mut tile_start = 0u32;
    while tile_start < total_rows {
        let tile_end = tile_start.saturating_add(TILE_ROWS).min(total_rows);
        PageDecoder::new(page)
            .range(tile_start..tile_end, &mut data, &mut offsets)
            .expect("validated framed page tile range is in bounds");
        let tile_len = (tile_end - tile_start) as usize;
        for local in 0..tile_len {
            let r = tile_start as usize + local;
            if r >= row_count || !is_valid_bit(validity, r) {
                continue;
            }
            let slice = &data[offsets[local] as usize..offsets[local + 1] as usize];
            match &mut min_val {
                None => min_val = Some(slice.to_vec()),
                Some(cur) if slice < cur.as_slice() => {
                    cur.clear();
                    cur.extend_from_slice(slice);
                }
                Some(_) => {}
            }
            match &mut max_val {
                None => max_val = Some(slice.to_vec()),
                Some(cur) if slice > cur.as_slice() => {
                    cur.clear();
                    cur.extend_from_slice(slice);
                }
                Some(_) => {}
            }
        }
        tile_start = tile_end;
    }
    min_val.zip(max_val)
}

pub(super) type ByteBounds<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

pub(super) fn is_empty_range(lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    match (lower, upper) {
        (Bound::Included(lo), Bound::Included(hi)) => lo > hi,
        (Bound::Included(lo), Bound::Excluded(hi))
        | (Bound::Excluded(lo), Bound::Included(hi))
        | (Bound::Excluded(lo), Bound::Excluded(hi)) => lo >= hi,
        _ => false,
    }
}

pub(super) fn strip_prefix_from_bounds<'a>(
    prefix: &[u8],
    lower: Bound<&'a [u8]>,
    upper: Bound<&'a [u8]>,
) -> Option<ByteBounds<'a>> {
    let body_lower = match lower {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(lo) => {
            let m = prefix.len().min(lo.len());
            match prefix[..m].cmp(&lo[..m]) {
                Ordering::Less => return None,
                Ordering::Greater => Bound::Unbounded,
                Ordering::Equal if lo.len() <= prefix.len() => Bound::Unbounded,
                Ordering::Equal => Bound::Included(&lo[prefix.len()..]),
            }
        }
        Bound::Excluded(lo) => {
            let m = prefix.len().min(lo.len());
            match prefix[..m].cmp(&lo[..m]) {
                Ordering::Less => return None,
                Ordering::Greater => Bound::Unbounded,
                Ordering::Equal if lo.len() < prefix.len() => Bound::Unbounded,
                Ordering::Equal if lo.len() == prefix.len() => Bound::Excluded(b"".as_slice()),
                Ordering::Equal => Bound::Excluded(&lo[prefix.len()..]),
            }
        }
    };
    let body_upper = match upper {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(hi) => {
            let m = prefix.len().min(hi.len());
            match prefix[..m].cmp(&hi[..m]) {
                Ordering::Greater => return None,
                Ordering::Less => Bound::Unbounded,
                Ordering::Equal if hi.len() < prefix.len() => return None,
                Ordering::Equal if hi.len() == prefix.len() => Bound::Included(b"".as_slice()),
                Ordering::Equal => Bound::Included(&hi[prefix.len()..]),
            }
        }
        Bound::Excluded(hi) => {
            let m = prefix.len().min(hi.len());
            match prefix[..m].cmp(&hi[..m]) {
                Ordering::Greater => return None,
                Ordering::Less => Bound::Unbounded,
                Ordering::Equal if hi.len() <= prefix.len() => return None,
                Ordering::Equal => Bound::Excluded(&hi[prefix.len()..]),
            }
        }
    };
    Some((body_lower, body_upper))
}
