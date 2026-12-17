//! Strictly `O(1)` / `O(log D)` non-materializing pruning ([`PagePruner`]) and explicit full-scan
//! [`compute_min_max`] statistics over [`FrsePage`].

use std::cmp::Ordering;
use std::ops::Bound;

use super::decode::PageDecoder;
use super::layout::ResidualLayout;
use super::pattern::{LikeLenBounds, eval_like_prune};
use super::repr::{
    FramedPage, FrsePage, GroupLens, PageKind, PageValidity, ParsedRadixMeta, RadixMultiPrefixView,
    RawPayloadView, WholeDictPage,
};
use crate::codecs::mini_block::MINI_BLOCK_ROWS;
use crate::codecs::radix::{Alphabet16, SkeletonTemplate};
use crate::codecs::symbol::{SymbolTable, SymbolWidth, read_u12_token};
use crate::util::bytes::{ByteMask, next_prefix_upper_bound};
use crate::util::wire::PACKED_GROUP_SIZE;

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
                if wd.dict_count() == 0 {
                    return false;
                }
                // Conservative fallback on malformed trusted buffers.
                wd.dict_page()
                    .sorted_range_overlaps(lower, upper)
                    .unwrap_or(true)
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
                if wd.dict_count() == 0 {
                    return false;
                }
                // Conservative fallback on malformed trusted buffers.
                wd.dict_page()
                    .sorted_prefix_overlaps(prefix)
                    .unwrap_or(true)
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
        if !self.has_valid_rows() {
            return false;
        }
        match self.page.kind() {
            PageKind::Framed(fp) => {
                if let ResidualLayout::Symbol { symbol_table, .. } = fp.layout.residuals {
                    return framed_symbol_might_contain_like(
                        fp,
                        symbol_table,
                        self.page.is_ascii(),
                        pattern,
                    );
                }
                let all_ascii = self.page.is_ascii();
                let const_len = framed_const_len(fp);
                eval_like_prune(
                    pattern,
                    |lit| {
                        if all_ascii && !lit.is_ascii() {
                            return false;
                        }
                        framed_might_match(fp, lit, false)
                    },
                    |seg, is_prefix| {
                        if all_ascii && !seg.is_ascii() {
                            return false;
                        }
                        if is_prefix {
                            framed_might_match(fp, seg, true)
                        } else {
                            framed_might_contain_substring(fp, seg)
                        }
                    },
                    |bounds| like_len_bounds_ok(const_len, all_ascii, bounds),
                )
            }
            PageKind::WholeDict(wd) => {
                if wd.dict_count() == 0 {
                    return false;
                }
                let dict_pruner = PagePruner::new(wd.dict_page());
                let all_ascii = self.page.is_ascii();
                let dict_const_len = match wd.dict_page().kind() {
                    PageKind::Framed(dfp) => framed_const_len(dfp),
                    PageKind::WholeDict(_) => None,
                };
                eval_like_prune(
                    pattern,
                    |lit| self.might_contain(lit),
                    |seg, is_prefix| {
                        if is_prefix {
                            self.might_contain_prefix(seg)
                        } else {
                            dict_pruner.might_contain_substring(seg)
                        }
                    },
                    |bounds| like_len_bounds_ok(dict_const_len, all_ascii, bounds),
                )
            }
        }
    }
}

#[inline(always)]
fn framed_const_len(fp: FramedPage<'_>) -> Option<u32> {
    // Conservative fallback on malformed trusted buffers: returning `None` skips length pruning.
    fp.row_lens().ok().and_then(|l| l.constant_value())
}

#[inline(always)]
fn like_len_bounds_ok(const_len: Option<u32>, all_ascii: bool, bounds: LikeLenBounds) -> bool {
    let Some(clen) = const_len else {
        return true;
    };
    let clen = u64::from(clen);
    if bounds.min_bytes > clen {
        return false;
    }
    if !bounds.saw_percent && all_ascii && bounds.min_bytes != clen {
        return false;
    }
    true
}

/// Strip `cp` from `query` for exact (`!is_prefix`) or prefix (`is_prefix`) pruning, returning
/// `ControlFlow::Break(verdict)` when the answer is already determined or `ControlFlow::Continue(body)`
/// with the residual slice to test against the page body.
#[inline(always)]
fn strip_const_prefix_query<'a>(
    fp: FramedPage<'_>,
    cp: &[u8],
    query: &'a [u8],
    is_prefix: bool,
) -> std::ops::ControlFlow<bool, &'a [u8]> {
    if cp.is_empty() {
        return std::ops::ControlFlow::Continue(query);
    }
    if query.is_empty() {
        return std::ops::ControlFlow::Break(fp.layout.header.const_prefix_allows_empty());
    }
    if is_prefix && query.len() <= cp.len() {
        return std::ops::ControlFlow::Break(cp.starts_with(query));
    }
    if !query.starts_with(cp) {
        return std::ops::ControlFlow::Break(false);
    }
    let body = &query[cp.len()..];
    if !is_prefix && body.is_empty() {
        return std::ops::ControlFlow::Break(true);
    }
    std::ops::ControlFlow::Continue(body)
}

/// Single-open, zero-allocation `LIKE` pruner for `Framed` + `ResidualLayout::Symbol` pages:
/// enters `with_symbol_table` at most once across all literal segments of `pattern`.
fn framed_symbol_might_contain_like(
    fp: FramedPage<'_>,
    symbol_table: super::layout::SectionSpan,
    all_ascii: bool,
    pattern: &[u8],
) -> bool {
    let const_len = framed_const_len(fp);
    let cp = fp.const_prefix();
    let cp_mask = if cp.is_empty() {
        ByteMask::EMPTY
    } else {
        ByteMask::from_slice(cp)
    };
    let is_delta16 = fp.layout.delta16_prefix_lens().is_some();
    fp.with_symbol_table(symbol_table, |table| {
        let sym_mask = *table.present_bytes();
        let combined_mask = if cp.is_empty() {
            sym_mask
        } else {
            cp_mask.union(sym_mask)
        };
        eval_like_prune(
            pattern,
            |lit| {
                if all_ascii && !lit.is_ascii() {
                    return false;
                }
                if let Some(clen) = const_len
                    && lit.len() != clen as usize
                {
                    return false;
                }
                framed_symbol_matches_with_table(fp, cp, is_delta16, table, lit, false)
            },
            |seg, is_prefix| {
                if all_ascii && !seg.is_ascii() {
                    return false;
                }
                if let Some(clen) = const_len
                    && seg.len() > clen as usize
                {
                    return false;
                }
                if is_prefix {
                    framed_symbol_matches_with_table(fp, cp, is_delta16, table, seg, true)
                } else {
                    combined_mask.covers(seg, false)
                }
            },
            |bounds| like_len_bounds_ok(const_len, all_ascii, bounds),
        )
    })
}

#[inline]
fn framed_symbol_matches_with_table(
    fp: FramedPage<'_>,
    cp: &[u8],
    is_delta16: bool,
    table: &SymbolTable,
    query: &[u8],
    is_prefix: bool,
) -> bool {
    let body = match strip_const_prefix_query(fp, cp, query, is_prefix) {
        std::ops::ControlFlow::Break(verdict) => return verdict,
        std::ops::ControlFlow::Continue(body) => body,
    };
    body.is_empty()
        || (table.might_contain_bytes(body) && (is_delta16 || table.any_first_token_matches(body)))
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
    if let Some(const_len) = framed_const_len(fp) {
        let clen = const_len as usize;
        if (!is_prefix && query.len() != clen) || (is_prefix && query.len() > clen) {
            return false;
        }
    }
    let cp = fp.const_prefix();
    if !cp.is_empty() {
        return match strip_const_prefix_query(fp, cp, query, is_prefix) {
            std::ops::ControlFlow::Break(verdict) => verdict,
            std::ops::ControlFlow::Continue(body) => framed_body_might_match(fp, body, is_prefix),
        };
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
                    && (is_delta16 || table.any_first_token_matches(body))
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
                let mask = if cp.is_empty() {
                    *table.present_bytes()
                } else {
                    cp_mask.union(*table.present_bytes())
                };
                mask.covers(needle, false)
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

/// First 8 bytes of `slice` as a big-endian `u64` (zero-padded on the right when `slice.len() < 8`).
///
/// Exact order-preserving prefix key: `head(a) < head(b)` strictly implies `a < b`, and
/// `head(a) > head(b)` strictly implies `a > b` (even with embedded `0x00` bytes and short slices).
#[inline(always)]
fn head_u64_be(slice: &[u8]) -> u64 {
    if let Some(chunk) = slice.first_chunk::<8>() {
        u64::from_be_bytes(*chunk)
    } else {
        let mut buf = [0u8; 8];
        buf[..slice.len()].copy_from_slice(slice);
        u64::from_be_bytes(buf)
    }
}

struct MinMaxTracker {
    min_val: Vec<u8>,
    max_val: Vec<u8>,
    min_head: u64,
    max_head: u64,
    has_any: bool,
}

impl MinMaxTracker {
    #[inline]
    const fn new() -> Self {
        Self {
            min_val: Vec::new(),
            max_val: Vec::new(),
            min_head: 0,
            max_head: 0,
            has_any: false,
        }
    }

    #[inline(always)]
    fn update(&mut self, slice: &[u8]) {
        let head = head_u64_be(slice);
        if !self.has_any {
            self.min_val.extend_from_slice(slice);
            self.max_val.extend_from_slice(slice);
            self.min_head = head;
            self.max_head = head;
            self.has_any = true;
            return;
        }
        if head > self.min_head && head < self.max_head {
            return;
        }
        if head < self.min_head || (head == self.min_head && slice < self.min_val.as_slice()) {
            self.min_val.clear();
            self.min_val.extend_from_slice(slice);
            self.min_head = head;
        }
        if head > self.max_head || (head == self.max_head && slice > self.max_val.as_slice()) {
            self.max_val.clear();
            self.max_val.extend_from_slice(slice);
            self.max_head = head;
        }
    }

    #[inline]
    fn finish_with_prefix(
        self,
        cp: &[u8],
        has_empty_row: bool,
        has_cp_only: bool,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        if !self.has_any && !has_empty_row && !has_cp_only {
            return None;
        }
        if cp.is_empty() {
            let min = if has_empty_row || has_cp_only {
                Vec::new()
            } else {
                self.min_val
            };
            let max = if self.has_any {
                self.max_val
            } else {
                Vec::new()
            };
            return Some((min, max));
        }
        let prepend = |body: Vec<u8>| -> Vec<u8> {
            let mut out = Vec::with_capacity(cp.len() + body.len());
            out.extend_from_slice(cp);
            out.extend_from_slice(&body);
            out
        };
        let min = if has_empty_row {
            Vec::new()
        } else if has_cp_only {
            cp.to_vec()
        } else {
            prepend(self.min_val)
        };
        let max = if self.has_any {
            prepend(self.max_val)
        } else if has_cp_only {
            cp.to_vec()
        } else {
            Vec::new()
        };
        Some((min, max))
    }

    #[inline]
    fn into_pair(self) -> Option<(Vec<u8>, Vec<u8>)> {
        self.has_any.then_some((self.min_val, self.max_val))
    }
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
        PageKind::Framed(fp) => {
            if fp.layout.delta16_prefix_lens().is_none() {
                match fp.layout.residuals {
                    ResidualLayout::Raw { payload } => {
                        return compute_min_max_direct_raw(fp, payload);
                    }
                    ResidualLayout::Symbol {
                        symbol_table,
                        payload,
                    } => {
                        return compute_min_max_direct_symbol(fp, symbol_table, payload);
                    }
                    _ => {}
                }
            }
            compute_min_max_framed_fallback(page, row_count)
        }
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
    let row_count = wd.page.row_count() as usize;
    let validity = wd.page.page_validity();
    let mut min_id = u32::MAX;
    let mut max_id = 0u32;
    let mut found = false;
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for g in 0..ids_view.group_count() {
        let vword = validity.word(g, row_count);
        if vword == 0 {
            continue;
        }
        let glen = ids_view.unpack_group(g, &mut id_buf);
        if matches!(validity, PageValidity::AllValid) {
            for &id in &id_buf[..glen] {
                min_id = min_id.min(id);
                max_id = max_id.max(id);
            }
            found |= glen > 0;
        } else {
            let mut mask = vword;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let id = id_buf[lane];
                min_id = min_id.min(id);
                max_id = max_id.max(id);
                found = true;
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

fn compute_min_max_direct_raw(
    fp: FramedPage<'_>,
    payload: super::layout::SectionSpan,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let row_count = fp.num_rows() as usize;
    let row_lens = fp.row_lens().expect("validated Direct+Raw ROW_LENS");
    let raw_view = fp.raw_view(payload).expect("validated Direct+Raw payload");
    let cp = fp.const_prefix();
    let validity = fp.validity();
    let mut tracker = MinMaxTracker::new();
    let mut has_empty_row = false;
    let mut has_cp_only = false;

    if cp.is_empty()
        && let Some(clen) = row_lens.constant_value()
    {
        let stride = clen as usize;
        if stride == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        if matches!(validity, PageValidity::AllValid) {
            for slice in raw_view.data.chunks_exact(stride).take(row_count) {
                tracker.update(slice);
            }
        } else {
            let num_groups = row_count.div_ceil(PACKED_GROUP_SIZE);
            for g in 0..num_groups {
                let mut mask = validity.word(g, row_count);
                let base = g * PACKED_GROUP_SIZE;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let off = (base + lane) * stride;
                    tracker.update(&raw_view.data[off..off + stride]);
                }
            }
        }
        return tracker.into_pair();
    }

    let mut gbuf = GroupLens::new();
    let mut raw_offs = [0usize; PACKED_GROUP_SIZE + 1];
    for g in 0..row_lens.group_count() {
        let mut mask = validity.word(g, row_count);
        if mask == 0 {
            continue;
        }
        let _ = raw_view.unpack_group_offsets(g, row_lens, None, &mut gbuf, &mut raw_offs);
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let start = raw_offs[lane];
            let end = raw_offs[lane + 1];
            if start == end {
                if gbuf.rlens[lane] == 0 {
                    has_empty_row = true;
                } else {
                    has_cp_only = true;
                }
            } else {
                tracker.update(&raw_view.data[start..end]);
            }
        }
    }
    tracker.finish_with_prefix(cp, has_empty_row, has_cp_only)
}

#[inline(always)]
fn tok0_strictly_between(
    table: &SymbolTable,
    is_u8: bool,
    stream: &[u8],
    tstart: usize,
    tracker: &MinMaxTracker,
) -> bool {
    let tok0 = if is_u8 {
        usize::from(stream[tstart])
    } else {
        read_u12_token(stream, tstart)
    };
    let p = table.any_phrase(tok0);
    let b0 = p[0];
    if b0 > tracker.min_val[0] && b0 < tracker.max_val[0] {
        return true;
    }
    let min_check = p.len().min(tracker.min_val.len());
    let max_check = p.len().min(tracker.max_val.len());
    p[..min_check] > tracker.min_val[..min_check] && p[..max_check] < tracker.max_val[..max_check]
}

fn compute_min_max_direct_symbol(
    fp: FramedPage<'_>,
    symbol_table: super::layout::SectionSpan,
    payload: super::layout::SectionSpan,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let row_count = fp.num_rows() as usize;
    let row_lens = fp.row_lens().expect("validated Direct+Symbol ROW_LENS");
    let sym_view = fp
        .symbol_view(payload)
        .expect("validated Direct+Symbol RESIDUALS");
    let cp = fp.const_prefix();
    let cp_len = fp.cp_len();
    let cp_allows_empty = fp.layout.header.const_prefix_allows_empty();
    let validity = fp.validity();

    fp.with_symbol_table(symbol_table, |table| {
        let is_u8 = matches!(table.width(), SymbolWidth::U8);
        let stream = sym_view.stream;
        let mut tracker = MinMaxTracker::new();
        let mut has_empty_row = false;
        let mut has_cp_only = false;
        let mut tok_offs = [0usize; PACKED_GROUP_SIZE + 1];
        let mut rlens = [0u32; PACKED_GROUP_SIZE];
        let mut row_buf = Vec::new();

        for g in 0..sym_view.tok_counts.group_count() {
            let mut mask = validity.word(g, row_count);
            if mask == 0 {
                continue;
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offs);
            let mut rlens_unpacked = false;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let tstart = tok_offs[lane];
                let tend = tok_offs[lane + 1];
                if tstart == tend {
                    if cp.is_empty() {
                        has_empty_row = true;
                    } else if !cp_allows_empty {
                        has_cp_only = true;
                    } else {
                        if !rlens_unpacked {
                            let _ = row_lens.unpack_group(g, &mut rlens);
                            rlens_unpacked = true;
                        }
                        if rlens[lane] == 0 {
                            has_empty_row = true;
                        } else {
                            has_cp_only = true;
                        }
                    }
                    continue;
                }
                if tracker.has_any && tok0_strictly_between(table, is_u8, stream, tstart, &tracker)
                {
                    continue;
                }
                if !rlens_unpacked {
                    let _ = row_lens.unpack_group(g, &mut rlens);
                    rlens_unpacked = true;
                }
                let body_len = RawPayloadView::row_res_len(rlens[lane], cp_len, 0);
                if row_buf.len() < body_len {
                    row_buf.resize(body_len, 0);
                }
                let written = table.decode_random_access_tokens::<true>(
                    stream,
                    tstart..tend,
                    &mut row_buf[..body_len],
                );
                tracker.update(&row_buf[..written]);
            }
        }
        tracker.finish_with_prefix(cp, has_empty_row, has_cp_only)
    })
}

fn compute_min_max_framed_fallback(
    page: FrsePage<'_>,
    row_count: usize,
) -> Option<(Vec<u8>, Vec<u8>)> {
    const TILE_ROWS: u32 = 256;
    let validity = page.page_validity();
    let total_rows = page.row_count();
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    let mut tracker = MinMaxTracker::new();
    let mut tile_start = 0u32;
    while tile_start < total_rows {
        let tile_end = tile_start.saturating_add(TILE_ROWS).min(total_rows);
        PageDecoder::new(page)
            .range(tile_start..tile_end, &mut data, &mut offsets)
            .expect("validated framed page tile range is in bounds");
        let tile_len = (tile_end - tile_start) as usize;
        if matches!(validity, PageValidity::AllValid) {
            for local in 0..tile_len {
                let slice = &data[offsets[local] as usize..offsets[local + 1] as usize];
                tracker.update(slice);
            }
        } else {
            for local in 0..tile_len {
                let r = tile_start as usize + local;
                if r >= row_count || !validity.is_valid(r) {
                    continue;
                }
                let slice = &data[offsets[local] as usize..offsets[local + 1] as usize];
                tracker.update(slice);
            }
        }
        tile_start = tile_end;
    }
    tracker.into_pair()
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
