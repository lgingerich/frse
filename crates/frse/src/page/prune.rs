//! Strictly `O(1)` / `O(log D)` non-materializing pruning ([`PagePruner`]) and explicit full-scan
//! [`compute_min_max`] statistics over [`FrsePage`].

use std::ops::{Bound, ControlFlow};

use super::decode::PageDecoder;
use super::layout::ResidualLayout;
use super::pattern::eval_like_prune;
use super::repr::{
    FramedPage, FrsePage, PageKind, ParsedRadixMeta, WholeDictPage, with_decode_scratch,
};
use crate::codecs::mini_block::MINI_BLOCK_ROWS;
use crate::codecs::radix::{Alphabet16, SkeletonTemplate};
use crate::util::bytes::{ByteMask, is_empty_range, strip_prefix_from_bounds};

/// Strictly `O(1)` / `O(log D)` non-materializing pruning view returned by [`FrsePage::prune`].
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

    #[inline]
    fn prune_bytes(
        &self,
        needle: &[u8],
        empty_matches: bool,
        on_wd: impl FnOnce(WholeDictPage<'a>) -> bool,
        on_const: impl FnOnce(&'a [u8]) -> bool,
        on_framed: impl FnOnce(FramedPage<'a>) -> bool,
    ) -> bool {
        if !self.has_valid_rows() {
            return false;
        }
        if empty_matches && needle.is_empty() {
            return true;
        }
        if self.page.is_ascii() && !needle.is_ascii() {
            return false;
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => wd.dict_count() > 0 && on_wd(wd),
            PageKind::Constant(cp) => on_const(cp.value()),
            PageKind::Framed(fp) => on_framed(fp),
        }
    }

    /// Zero-false-negative point pruning for `= needle`.
    #[must_use]
    pub fn might_contain(&self, needle: &[u8]) -> bool {
        // Conservative fallback to `true` on malformed trusted buffers.
        self.prune_bytes(
            needle,
            false,
            |wd| {
                wd.dict_page()
                    .sorted_binary_search(needle)
                    .map_or(true, |r| r.is_ok())
            },
            |val| val == needle,
            |fp| framed_might_match(fp, needle, false),
        )
    }

    /// Zero-false-negative range pruning for `lower..upper`.
    #[must_use]
    pub fn might_contain_range(&self, lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
        if !self.has_valid_rows() || is_empty_range(lower, upper) {
            return false;
        }
        match self.page.kind() {
            PageKind::WholeDict(wd) => {
                wd.dict_count() > 0
                    && sorted_range_overlaps(wd.dict_page(), lower, upper).unwrap_or(true)
            }
            PageKind::Constant(cp) => bounds_overlap_min_max(lower, upper, cp.value(), cp.value()),
            PageKind::Framed(fp) if matches!(fp.layout.residuals, ResidualLayout::Empty) => {
                bounds_overlap_min_max(lower, upper, b"", b"")
            }
            PageKind::Framed(fp) => framed_might_contain_range(fp, lower, upper),
        }
    }

    /// Zero-false-negative prefix pruning for `LIKE 'prefix%'`.
    #[must_use]
    pub fn might_contain_prefix(&self, prefix: &[u8]) -> bool {
        self.prune_bytes(
            prefix,
            true,
            |wd| sorted_prefix_overlaps(wd.dict_page(), prefix).unwrap_or(true),
            |val| val.starts_with(prefix),
            |fp| framed_might_match(fp, prefix, true),
        )
    }

    fn might_contain_substring(&self, needle: &[u8]) -> bool {
        self.prune_bytes(
            needle,
            true,
            |wd| PagePruner::new(wd.dict_page()).might_contain_substring(needle),
            |val| val.windows(needle.len()).any(|w| w == needle),
            |fp| framed_might_contain_substring(fp, needle),
        )
    }

    /// Zero-false-negative SQL `LIKE` pattern pruning.
    #[must_use]
    pub fn might_contain_like(&self, pattern: &[u8]) -> bool {
        if !self.has_valid_rows() {
            return false;
        }
        if let PageKind::Constant(cp) = self.page.kind() {
            let matcher = super::pattern::CompiledLikeMatcher::<false>::compile(
                pattern,
                self.page.is_ascii(),
            );
            return fearless_simd::dispatch!(crate::util::slop::simd_level(), simd => {
                matcher.scanner(simd).matches(cp.value())
            });
        }
        let all_ascii = self.page.is_ascii();
        if let PageKind::Framed(fp) = self.page.kind()
            && let ResidualLayout::Symbol { symbol_table, .. } = fp.layout.residuals
        {
            return framed_symbol_might_contain_like(fp, symbol_table, all_ascii, pattern);
        }
        let const_len = match self.page.kind() {
            PageKind::Framed(fp) => framed_const_len(fp),
            PageKind::WholeDict(wd) if wd.dict_count() == 0 => return false,
            PageKind::WholeDict(wd) => framed_const_len(wd.dict_framed()),
            PageKind::Constant(_) => unreachable!(),
        };
        eval_like_prune(
            pattern,
            |lit| self.might_contain(lit),
            |seg, is_prefix| {
                if is_prefix {
                    self.might_contain_prefix(seg)
                } else {
                    self.might_contain_substring(seg)
                }
            },
            |bounds| like_const_len_ok(const_len, all_ascii, bounds),
        )
    }
}

#[inline(always)]
fn like_const_len_ok(
    const_len: Option<u32>,
    all_ascii: bool,
    bounds: super::pattern::LikeLenBounds,
) -> bool {
    const_len.map(u64::from).is_none_or(|clen| {
        bounds.min_bytes <= clen && (bounds.saw_percent || !all_ascii || bounds.min_bytes == clen)
    })
}

#[inline(always)]
fn symbol_table_might_match_body(
    table: &crate::codecs::symbol::SymbolTable,
    is_delta16: bool,
    body: &[u8],
    is_prefix: bool,
) -> bool {
    body.is_empty()
        || (table.might_contain_bytes(body, false)
            && (is_delta16
                || !if is_prefix {
                    table.build_lex_tok0_plan::<true>(body)
                } else {
                    table.build_lex_tok0_plan::<false>(body)
                }
                .is_empty()))
}

fn row_matches_at(
    page: FrsePage<'_>,
    row_id: u32,
    pred: impl FnOnce(&[u8]) -> bool,
) -> Result<bool, crate::errors::FrseError> {
    with_decode_scratch(|buf| {
        PageDecoder::new(page).row(row_id, buf)?;
        Ok(pred(buf.as_slice()))
    })
}

fn sorted_range_overlaps(
    page: FrsePage<'_>,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> Result<bool, crate::errors::FrseError> {
    let count = page.row_count();
    if count == 0 || is_empty_range(lower, upper) {
        return Ok(false);
    }
    let lo = match lower {
        Bound::Unbounded => 0,
        Bound::Included(k) => match page.sorted_binary_search(k)? {
            // `is_empty_range` already verified `k` satisfies `upper`, so an exact hit proves overlap.
            Ok(_) => return Ok(true),
            Err(i) => i,
        },
        Bound::Excluded(k) => page.sorted_partition_point_le(k)?,
    };
    if lo >= count {
        return Ok(false);
    }
    match upper {
        Bound::Unbounded => Ok(true),
        Bound::Included(hi) => row_matches_at(page, lo, |row| row <= hi),
        Bound::Excluded(hi) => row_matches_at(page, lo, |row| row < hi),
    }
}

fn sorted_prefix_overlaps(
    page: FrsePage<'_>,
    prefix: &[u8],
) -> Result<bool, crate::errors::FrseError> {
    let count = page.row_count();
    if count == 0 || prefix.is_empty() {
        return Ok(count != 0);
    }
    let pos = match page.sorted_binary_search(prefix)? {
        Ok(_) => return Ok(true),
        Err(i) => i,
    };
    if pos >= count {
        return Ok(false);
    }
    row_matches_at(page, pos, |row| row.starts_with(prefix))
}

#[inline(always)]
fn framed_const_len(fp: FramedPage<'_>) -> Option<u32> {
    // Conservative fallback on malformed trusted buffers: returning `None` skips length pruning.
    fp.row_lens().ok().and_then(|l| l.constant_value())
}

#[inline(always)]
const fn const_len_matches_query(
    const_len: Option<u32>,
    query_len: usize,
    is_prefix: bool,
) -> bool {
    let Some(clen) = const_len else {
        return true;
    };
    let clen = clen as usize;
    if is_prefix {
        query_len <= clen
    } else {
        query_len == clen
    }
}

#[inline(always)]
fn strip_const_prefix_query<'a>(
    fp: FramedPage<'_>,
    cp: &[u8],
    query: &'a [u8],
    is_prefix: bool,
) -> ControlFlow<bool, &'a [u8]> {
    if cp.is_empty() {
        return ControlFlow::Continue(query);
    }
    if query.is_empty() {
        return ControlFlow::Break(is_prefix || fp.layout.header.const_prefix_allows_empty());
    }
    if is_prefix && query.len() <= cp.len() {
        return ControlFlow::Break(cp.starts_with(query));
    }
    if !query.starts_with(cp) {
        return ControlFlow::Break(false);
    }
    let body = &query[cp.len()..];
    if !is_prefix && body.is_empty() {
        return ControlFlow::Break(true);
    }
    ControlFlow::Continue(body)
}

fn framed_symbol_might_contain_like(
    fp: FramedPage<'_>,
    symbol_table: super::layout::SectionSpan,
    all_ascii: bool,
    pattern: &[u8],
) -> bool {
    let const_len = framed_const_len(fp);
    let cp = fp.const_prefix();
    let is_delta16 = fp.layout.delta16_prefix_lens.is_some();
    fp.with_symbol_table(symbol_table, |table| {
        let mut sub_mask: Option<ByteMask> = None;
        let check_match = |query: &[u8], is_prefix: bool| -> bool {
            if is_prefix && query.is_empty() {
                return true;
            }
            if (all_ascii && !query.is_ascii())
                || !const_len_matches_query(const_len, query.len(), is_prefix)
            {
                return false;
            }
            match strip_const_prefix_query(fp, cp, query, is_prefix) {
                ControlFlow::Break(verdict) => verdict,
                ControlFlow::Continue(body) => {
                    symbol_table_might_match_body(table, is_delta16, body, is_prefix)
                }
            }
        };
        eval_like_prune(
            pattern,
            |lit| check_match(lit, false),
            |seg, is_prefix| {
                if is_prefix {
                    check_match(seg, true)
                } else {
                    if all_ascii && !seg.is_ascii() {
                        return false;
                    }
                    if const_len.is_some_and(|c| seg.len() > c as usize) {
                        return false;
                    }
                    let mask = sub_mask.get_or_insert_with(|| {
                        ByteMask::from_slice(cp).union(*table.present_bytes())
                    });
                    mask.covers(seg, false)
                }
            },
            |bounds| like_const_len_ok(const_len, all_ascii, bounds),
        )
    })
}

fn framed_might_match(fp: FramedPage<'_>, query: &[u8], is_prefix: bool) -> bool {
    if !const_len_matches_query(framed_const_len(fp), query.len(), is_prefix) {
        return false;
    }
    let body = match strip_const_prefix_query(fp, fp.const_prefix(), query, is_prefix) {
        ControlFlow::Break(verdict) => return verdict,
        ControlFlow::Continue(body) => body,
    };
    let is_delta16 = fp.layout.delta16_prefix_lens.is_some();
    match fp.layout.residuals {
        ResidualLayout::Empty => !is_prefix && body.is_empty(),
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => ParsedRadixMeta::parse(mode, fp.slice(meta)).map_or(true, |parsed| {
            clean_radix_matches(&parsed, is_delta16, body, |skeleton, alphabet, b| {
                if is_prefix {
                    skeleton.matches_prefix(b, alphabet)
                } else {
                    b.is_empty() || skeleton.matches_row(b, alphabet)
                }
            })
        }),
        ResidualLayout::Symbol { symbol_table, .. } if !body.is_empty() => fp
            .with_symbol_table(symbol_table, |table| {
                symbol_table_might_match_body(table, is_delta16, body, is_prefix)
            }),
        _ => true,
    }
}

fn first_byte_domain_overlaps(
    (min_b, max_b): (u8, u8),
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> bool {
    let upper_ok = match upper {
        Bound::Unbounded => true,
        Bound::Included(hi) => [min_b].as_slice() <= hi,
        Bound::Excluded(hi) => [min_b].as_slice() < hi,
    };
    upper_ok
        && max_b.checked_add(1).is_none_or(|next_b| match lower {
            Bound::Unbounded => true,
            Bound::Included(lo) | Bound::Excluded(lo) => lo < [next_b].as_slice(),
        })
}

fn body_first_byte_bounds(fp: FramedPage<'_>) -> Option<(u8, u8)> {
    let is_delta16 = fp.layout.delta16_prefix_lens.is_some();
    match fp.layout.residuals {
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => match ParsedRadixMeta::parse(mode, fp.slice(meta)).ok()? {
            ParsedRadixMeta::Nibble16 { alphabet } => Some(alphabet.min_max_byte()),
            ParsedRadixMeta::Radix64 { alphabet } => Some(alphabet.min_max_byte()),
            ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } if !is_delta16 => {
                skeleton.first_byte_bounds(&alphabet)
            }
            ParsedRadixMeta::SkeletonNibble16 { .. } => None,
        },
        ResidualLayout::Symbol { symbol_table, .. } => {
            fp.with_symbol_table(symbol_table, |t| t.present_bytes().min_max_byte())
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
        let Some(stripped) = strip_prefix_from_bounds(cp, lower, upper) else {
            return false;
        };
        if is_empty_range(stripped.0, stripped.1) {
            return false;
        }
        stripped
    } else {
        (lower, upper)
    };
    let body_can_be_empty = framed_const_len(fp).is_none_or(|c| (c as usize) <= cp.len());
    if body_can_be_empty && bounds_overlap_min_max(body_lo, body_hi, b"", b"") {
        return true;
    }
    body_first_byte_bounds(fp).is_none_or(|b| first_byte_domain_overlaps(b, body_lo, body_hi))
}

fn framed_might_contain_substring(fp: FramedPage<'_>, needle: &[u8]) -> bool {
    if let Some(clen) = framed_const_len(fp)
        && needle.len() > clen as usize
    {
        return false;
    }
    let is_delta16 = fp.layout.delta16_prefix_lens.is_some();
    let cp = fp.const_prefix();
    let cp_mask = ByteMask::from_slice(cp);
    match fp.layout.residuals {
        ResidualLayout::Empty => false,
        ResidualLayout::Radix {
            mode,
            meta,
            exceptions: None,
            ..
        } => ParsedRadixMeta::parse(mode, fp.slice(meta)).map_or(true, |p| {
            radix_might_contain_substring(&p, cp, &cp_mask, is_delta16, needle)
        }),
        ResidualLayout::Symbol { symbol_table, .. } => fp.with_symbol_table(symbol_table, |t| {
            cp_mask.union(*t.present_bytes()).covers(needle, false)
        }),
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
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } if is_delta16 => bytes
            .iter()
            .all(|&b| alphabet.covers(&[b]) || skeleton.has_constant_byte_case::<false>(b)),
        ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } => {
            skel_direct(skeleton, alphabet, bytes)
        }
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
    lower_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => min_val <= hi,
            Bound::Excluded(hi) => min_val < hi,
        }
}

fn radix_might_contain_substring(
    parsed: &ParsedRadixMeta,
    cp: &[u8],
    cp_mask: &ByteMask,
    is_delta16: bool,
    needle: &[u8],
) -> bool {
    if cp.is_empty() {
        return clean_radix_matches(parsed, is_delta16, needle, |skel, alpha, b| {
            skel.might_contain_substring(b, alpha)
        });
    }
    if cp.len() >= needle.len() && cp.windows(needle.len()).any(|w| w == needle) {
        return true;
    }
    if let ParsedRadixMeta::SkeletonNibble16 { alphabet, skeleton } = parsed
        && !is_delta16
    {
        let max_k = cp.len().min(needle.len() - 1);
        return skeleton.might_contain_substring(needle, alphabet)
            || (1..=max_k).any(|k| {
                cp[cp.len() - k..] == needle[..k] && skeleton.matches_prefix(&needle[k..], alphabet)
            });
    }
    needle.iter().all(|&b| {
        cp_mask.contains(b) || clean_radix_matches(parsed, true, &[b], |_, _, _| unreachable!())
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
        PageKind::Constant(cp) => Some((cp.value().to_vec(), cp.value().to_vec())),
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
    let ids = wd
        .ids_view()
        .expect("validated WholeDictionary DICT_IDS section");
    let row_count = wd.page.row_count() as usize;
    let validity = wd.page.page_validity();
    let (mut min_id, mut max_id, mut found) = (u32::MAX, 0u32, false);
    let mut id_buf = [0u32; MINI_BLOCK_ROWS];
    for g in 0..ids.group_count() {
        let mut mask = validity.word(g, row_count);
        if mask == 0 {
            continue;
        }
        let glen = ids.unpack_group(g, &mut id_buf);
        let (mut lo, mut hi) = (min_id, max_id);
        while mask != 0 {
            let id = id_buf[mask.trailing_zeros() as usize];
            (lo, hi) = (lo.min(id), hi.max(id));
            mask &= mask - 1;
        }
        let _ = glen;
        (min_id, max_id, found) = (lo, hi, true);
        if found && min_id == 0 && max_id == dict_count - 1 {
            break;
        }
    }
    if !found {
        return None;
    }
    let dec = PageDecoder::new(wd.dict_page());
    let (mut min_val, mut max_val) = (Vec::new(), Vec::new());
    dec.row(min_id, &mut min_val)
        .expect("validated WholeDictionary min_id is in bounds");
    dec.row(max_id, &mut max_val)
        .expect("validated WholeDictionary max_id is in bounds");
    Some((min_val, max_val))
}

fn compute_min_max_framed(page: FrsePage<'_>, row_count: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    const TILE_ROWS: u32 = 256;
    let validity = page.page_validity();
    let total_rows = page.row_count();
    let (mut data, mut offsets) = (Vec::new(), Vec::new());
    let mut bounds: Option<(Vec<u8>, Vec<u8>)> = None;
    let mut tile_start = 0u32;
    while tile_start < total_rows {
        let tile_end = tile_start.saturating_add(TILE_ROWS).min(total_rows);
        PageDecoder::new(page)
            .range(tile_start..tile_end, &mut data, &mut offsets)
            .expect("validated framed page tile range is in bounds");
        for local in 0..(tile_end - tile_start) as usize {
            let r = tile_start as usize + local;
            if r >= row_count || !validity.is_valid(r) {
                continue;
            }
            let slice = &data[offsets[local] as usize..offsets[local + 1] as usize];
            match &mut bounds {
                None => bounds = Some((slice.to_vec(), slice.to_vec())),
                Some((min_v, _)) if slice < min_v.as_slice() => slice.clone_into(min_v),
                Some((_, max_v)) if slice > max_v.as_slice() => slice.clone_into(max_v),
                Some(_) => {}
            }
        }
        tile_start = tile_end;
    }
    bounds
}
