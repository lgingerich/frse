//! Shared scan context ([`FilterScope`], [`PageScan`], [`FramedScan`]), length-range prefilter
//! ([`LenRange`]), per-thread query scratch buffers, and byte comparison primitives for
//! [`super::PageFilter`] submodules.

use std::cell::Cell;
use std::cmp::Ordering;
use std::num::NonZeroU64;
use std::ops::{Bound, Range};

use crate::codecs::mini_block::MiniBlockIdsView;
use crate::codecs::symbol::{
    NFA_PATTERN_LEN_MAX, NfaFilter, SymbolTable, SymbolWidth, read_u12_token,
};
use crate::codecs::{BetweenVerdict, Verdict};
use crate::errors::FrseError;
use crate::page::layout::ResidualLayout;
use crate::page::repr::{FramedPage, FrsePage, PageValidity, WholeDictPage};
use crate::util::bitmap::{
    ActiveRows, BITMAP_WORD_BITS, BITMAP_WORD_MASK, BITMAP_WORD_SHIFT, pack_mask64_u32,
    validity_word_raw, word_tail_mask,
};
use crate::util::bytes::PreparedSubstring;
use crate::util::indexed_packed::{GroupRangeMatch, IndexedPackedU32};
use crate::util::wire::PACKED_GROUP_SIZE;

/// Per-thread reusable scratch buffers for [`super::PageFilter`] calls.
///
/// Every slot uses [`Cell::take`] / [`Cell::set`] so re-entrant and unwinding calls are safe.
pub(super) struct QueryScratch {
    pub(super) packed_needle: Cell<Vec<u8>>,
    pub(super) decode_buf: Cell<Vec<u8>>,
    pub(super) nfa_start: Cell<Vec<u8>>,
    pub(super) nfa_state: Cell<Vec<u32>>,
    pub(super) verdicts: Cell<Vec<Verdict>>,
    pub(super) tail_verdicts: Cell<Vec<Verdict>>,
    pub(super) between_verdicts: Cell<Vec<BetweenVerdict>>,
    pub(super) like_cand: Cell<Vec<u64>>,
    pub(super) like_scratch: Cell<Vec<u64>>,
    pub(super) dict_hits: Cell<Vec<u64>>,
}

impl QueryScratch {
    const fn new() -> Self {
        Self {
            packed_needle: Cell::new(Vec::new()),
            decode_buf: Cell::new(Vec::new()),
            nfa_start: Cell::new(Vec::new()),
            nfa_state: Cell::new(Vec::new()),
            verdicts: Cell::new(Vec::new()),
            tail_verdicts: Cell::new(Vec::new()),
            between_verdicts: Cell::new(Vec::new()),
            like_cand: Cell::new(Vec::new()),
            like_scratch: Cell::new(Vec::new()),
            dict_hits: Cell::new(Vec::new()),
        }
    }
}

thread_local! {
    static QUERY_SCRATCH: QueryScratch = const { QueryScratch::new() };
    /// Small 4-slot per-thread LRU cache of compiled [`NfaFilter`]s keyed by exact
    /// `(symbol_table_id, ignore_ascii_case, pattern_window)` (`<= 4 × 37 KiB = 148 KiB` max
    /// footprint per thread). Eliminates repeated `O(S)` NFA rebuilds across `with_row_range`
    /// batches and across consecutive pages sharing `FrseEncoder`'s cached `SymbolTable`.
    static PAGE_NFA_CACHE: Cell<Vec<NfaCacheEntry>> = const { Cell::new(Vec::new()) };
}

const NFA_CACHE_SLOTS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
struct NfaCacheKey {
    table_id: NonZeroU64,
    pattern: [u8; NFA_PATTERN_LEN_MAX],
    pattern_len: u8,
    ignore_ascii_case: bool,
}

impl NfaCacheKey {
    #[inline(always)]
    fn new(table_id: NonZeroU64, pattern: &[u8], ignore_ascii_case: bool) -> Self {
        let tail = &pattern[pattern.len().saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let mut buf = [0u8; NFA_PATTERN_LEN_MAX];
        buf[..tail.len()].copy_from_slice(tail);
        Self {
            table_id,
            pattern: buf,
            pattern_len: crate::util::narrow(tail.len()),
            ignore_ascii_case,
        }
    }
}

struct NfaCacheEntry {
    key: NfaCacheKey,
    nfa: NfaFilter,
}

/// Returns `true` iff any compiled [`NfaFilter`] for `(table_id, ignore_ascii_case)` is currently
/// resident in the per-thread LRU cache (used to skip `O(S)` `select_rarest_nfa_window` scans on
/// cold small-window queries with `> 16 B` needles).
#[inline]
pub(super) fn has_cached_nfa_for_table(
    table_id: Option<NonZeroU64>,
    ignore_ascii_case: bool,
) -> bool {
    let Some(id) = table_id else {
        return false;
    };
    let cache = PAGE_NFA_CACHE.take();
    let hit = cache
        .iter()
        .any(|e| e.key.table_id == id && e.key.ignore_ascii_case == ignore_ascii_case);
    PAGE_NFA_CACHE.set(cache);
    hit
}

/// Borrow a compiled [`NfaFilter`] for `(table, pattern, ignore_ascii_case)` in a single
/// `PAGE_NFA_CACHE` probe: hits run immediately with zero build cost and zero metadata copy,
/// while misses build only when `allow_cold_build()` returns `true` (returning `None` otherwise).
#[inline]
pub(super) fn with_cached_nfa_if<R>(
    table_id: Option<NonZeroU64>,
    table: &SymbolTable,
    pattern: &[u8],
    ignore_ascii_case: bool,
    allow_cold_build: impl FnOnce() -> bool,
    body: impl FnOnce(&NfaFilter) -> R,
) -> Option<R> {
    let Some(id) = table_id else {
        if !allow_cold_build() {
            return None;
        }
        let mut nfa = NfaFilter::new();
        table.rebuild_nfa_filter(pattern, ignore_ascii_case, &mut nfa);
        return Some(body(&nfa));
    };
    let key = NfaCacheKey::new(id, pattern, ignore_ascii_case);
    let mut cache = PAGE_NFA_CACHE.take();
    let hit_first = cache.first().is_some_and(|e| e.key == key);
    if !hit_first {
        if let Some(pos) = cache.iter().skip(1).position(|e| e.key == key) {
            cache[..=pos + 1].rotate_right(1);
        } else {
            if !allow_cold_build() {
                PAGE_NFA_CACHE.set(cache);
                return None;
            }
            let mut entry = if cache.len() < NFA_CACHE_SLOTS {
                NfaCacheEntry {
                    key,
                    nfa: NfaFilter::new(),
                }
            } else {
                cache.pop().expect("cache non-empty")
            };
            entry.key = key;
            table.rebuild_nfa_filter(pattern, ignore_ascii_case, &mut entry.nfa);
            cache.insert(0, entry);
        }
    }
    let result = body(&cache[0].nfa);
    PAGE_NFA_CACHE.set(cache);
    Some(result)
}

/// Maximum per-slot byte capacity retained in [`QUERY_SCRATCH`] TLS after a call (`64 KiB` covers
/// bitmaps for up to 524K-row pages with zero re-allocation while releasing multi-million-row
/// transient spikes).
const QUERY_SCRATCH_RETAIN_BYTES_MAX: usize = 64 * 1024;

#[inline]
pub(super) fn with_query_scratch<T, R>(
    select: impl FnOnce(&QueryScratch) -> &Cell<Vec<T>>,
    body: impl FnOnce(&mut Vec<T>) -> R,
) -> R {
    QUERY_SCRATCH.with(|scratch| {
        let cell = select(scratch);
        let mut buffer = cell.take();
        let result = body(&mut buffer);
        if buffer.capacity().saturating_mul(size_of::<T>()) > QUERY_SCRATCH_RETAIN_BYTES_MAX {
            buffer = Vec::new();
        }
        cell.set(buffer);
        result
    })
}

/// Inclusive row-length range prefilter applied before touching compressed residual payloads.
#[derive(Clone, Copy)]
pub(super) struct LenRange {
    pub(super) min: u32,
    pub(super) max_incl: u32,
}

impl LenRange {
    pub(super) const ANY: Self = Self {
        min: 0,
        max_incl: u32::MAX,
    };

    #[inline(always)]
    pub(super) const fn exact(len: u32) -> Self {
        Self {
            min: len,
            max_incl: len,
        }
    }

    #[inline(always)]
    pub(super) const fn at_least_u32(min: u32) -> Self {
        Self {
            min,
            max_incl: u32::MAX,
        }
    }

    #[inline(always)]
    pub(super) fn at_least(min: usize) -> Option<Self> {
        Some(Self::at_least_u32(u32::try_from(min).ok()?))
    }

    #[inline(always)]
    pub(super) fn between(min: usize, max_incl: usize) -> Option<Self> {
        let min = u32::try_from(min).ok()?;
        let max_incl = u32::try_from(max_incl).unwrap_or(u32::MAX);
        (min <= max_incl).then_some(Self { min, max_incl })
    }

    #[inline(always)]
    pub(super) const fn is_any(self) -> bool {
        self.min == 0 && self.max_incl == u32::MAX
    }

    #[inline(always)]
    pub(super) const fn matches(self, rlen: u32) -> bool {
        rlen >= self.min && rlen <= self.max_incl
    }

    #[inline(always)]
    pub(super) fn filter_active(self, active: u64, rlen_buf: &[u32; PACKED_GROUP_SIZE]) -> u64 {
        if self.is_any() {
            return active;
        }
        if active == 0 {
            return 0;
        }
        let lo = self.min;
        let span = self.max_incl - lo;
        let bits = if span == 0 {
            crate::util::bitmap::pack_mask64_u32(rlen_buf, |v| v == lo)
        } else {
            crate::util::bitmap::pack_mask64_u32(rlen_buf, |v| v.wrapping_sub(lo) <= span)
        };
        bits & active
    }
}

/// Validated `start..end` row window plus optional caller `selection_mask` aligned to
/// `0..(end - start)`. Drives true `O(range.len())` scanning across all framed and dictionary
/// paths without allocating or zeroing full-page bitmaps.
#[derive(Clone, Copy)]
pub(super) struct FilterScope<'a> {
    pub(super) selection_mask: Option<&'a [u64]>,
    pub(super) start: u32,
    pub(super) end: u32,
}

impl<'a> FilterScope<'a> {
    #[inline(always)]
    pub(super) const fn start_word(self) -> usize {
        (self.start as usize) >> BITMAP_WORD_SHIFT
    }

    #[inline(always)]
    pub(super) const fn end_word(self) -> usize {
        (self.end as usize).div_ceil(BITMAP_WORD_BITS)
    }

    #[inline(always)]
    pub(super) const fn group_range(self) -> Range<usize> {
        self.start_word()..self.end_word()
    }

    #[inline(always)]
    pub(super) const fn out_words(self) -> usize {
        self.end_word() - self.start_word()
    }

    /// Bind an intermediate word-aligned `PageScan` bitmap whose `mask[0]` bit 0 corresponds to
    /// `start_word() * 64` (unshifted until `run_filter` shifts by `start & 63`).
    #[inline(always)]
    pub(super) const fn with_aligned_mask<'b>(self, mask: &'b [u64]) -> FilterScope<'b> {
        FilterScope {
            selection_mask: Some(mask),
            start: self.start & !(u64::BITS - 1),
            end: self.end,
        }
    }

    /// Exact active row count capped at `limit` (early-exits as soon as `total >= limit`, so dense
    /// masks touch `<= ceil(limit / 64)` words while sparse/empty masks return the exact count).
    #[inline]
    pub(super) fn active_rows_capped(self, limit: usize) -> usize {
        let range_len = (self.end - self.start) as usize;
        let Some(m) = self.selection_mask else {
            return range_len.min(limit);
        };
        let range_words = range_len.div_ceil(BITMAP_WORD_BITS);
        let mut total = 0usize;
        for (i, &w) in m.iter().enumerate().take(range_words) {
            let count = (range_len - i * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            total += (w & word_tail_mask(count)).count_ones() as usize;
            if total >= limit {
                return limit;
            }
        }
        total
    }

    /// Upper bound on active rows in this window (exact popcount for small masked windows `<= 4`
    /// words so small-page and sparse-mask heuristics stay tight).
    #[inline]
    pub(super) fn max_active_rows(self) -> usize {
        let range_len = (self.end - self.start) as usize;
        if self.selection_mask.is_some() && range_len.div_ceil(BITMAP_WORD_BITS) <= 4 {
            self.active_rows_capped(usize::MAX)
        } else {
            range_len
        }
    }

    /// 64-bit mask of rows in group `word_idx` enabled by `start..end` and `selection_mask`
    /// (ignoring NULL validity; used by `is_null`).
    #[inline(always)]
    pub(super) fn selected_word(self, word_idx: usize) -> u64 {
        crate::util::bitmap::selected_range_word(
            self.selection_mask,
            self.start,
            self.end,
            word_idx,
        )
    }

    #[inline(always)]
    pub(super) fn active_word(self, word_idx: usize, validity: PageValidity<'_>) -> u64 {
        self.selected_word(word_idx) & validity.word_in_range(word_idx)
    }

    #[inline(always)]
    const fn boundary_masks(self) -> (u64, u64) {
        let lo_mask = u64::MAX << (self.start & (u64::BITS - 1));
        let end_rem = (self.end as usize) & BITMAP_WORD_MASK;
        let hi_mask = if end_rem != 0 {
            word_tail_mask(end_rem)
        } else {
            u64::MAX
        };
        (lo_mask, hi_mask)
    }

    /// Split `self.start_word()..self.end_word()` over a validity byte slice into full 8-byte
    /// chunks (`&[[u8; 8]]`) plus an optional single partial final word index.
    #[inline(always)]
    fn validity_chunks(self, bm: &[u8]) -> (&[[u8; 8]], Option<usize>) {
        let start_word = self.start_word();
        let end_word = self.end_word();
        let full_end = end_word.min(bm.len() / 8);
        let chunks = if start_word < full_end {
            bm[start_word * 8..full_end * 8].as_chunks::<8>().0
        } else {
            &[]
        };
        let tail_word = (full_end < end_word).then_some(full_end);
        (chunks, tail_word)
    }

    /// Write `selected(w) & valid(w)` into `out` (replaces `out` without pre-zeroing).
    pub(super) fn write_active_valid(self, validity: PageValidity<'_>, out: &mut Vec<u64>) {
        if self.start >= self.end {
            out.clear();
            return;
        }
        let out_words = self.out_words();
        let (lo_mask, hi_mask) = self.boundary_masks();
        let bit_shift = (self.start as usize) & BITMAP_WORD_MASK;
        out.clear();
        match validity {
            PageValidity::AllNull => {
                out.resize(out_words, 0);
            }
            PageValidity::AllValid => match self.selection_mask {
                None => {
                    out.resize(out_words, u64::MAX);
                    out[0] &= lo_mask;
                    out[out_words - 1] &= hi_mask;
                }
                Some(mask) if bit_shift == 0 => {
                    out.extend_from_slice(&mask[..out_words]);
                    out[out_words - 1] &= hi_mask;
                }
                Some(_) => {
                    out.reserve(out_words);
                    out.extend(self.group_range().map(|w| self.selected_word(w)));
                }
            },
            PageValidity::Bitmap(bm) => {
                let (chunks, tail_word) = self.validity_chunks(bm);
                match self.selection_mask {
                    None => {
                        out.reserve(out_words);
                        out.extend(chunks.iter().map(|&c| u64::from_le_bytes(c)));
                        if let Some(tw) = tail_word {
                            out.push(validity_word_raw(bm, tw));
                        }
                        out[0] &= lo_mask;
                        out[out_words - 1] &= hi_mask;
                    }
                    Some(mask) if bit_shift == 0 => {
                        let full_len = chunks.len();
                        out.reserve(out_words);
                        out.extend(
                            chunks
                                .iter()
                                .zip(&mask[..full_len])
                                .map(|(&c, &m)| m & u64::from_le_bytes(c)),
                        );
                        if let Some(tw) = tail_word {
                            out.push(mask[full_len] & validity_word_raw(bm, tw));
                        }
                        out[out_words - 1] &= hi_mask;
                    }
                    Some(_) => {
                        out.reserve(out_words);
                        out.extend(self.group_range().map(|w| self.active_word(w, validity)));
                    }
                }
            }
            PageValidity::Folded(_) => {
                out.reserve(out_words);
                out.extend(self.group_range().map(|w| self.active_word(w, validity)));
            }
        }
    }

    /// Write `selected(w) & !valid(w)` (`IS NULL`) into `out` (replaces `out` without pre-zeroing).
    pub(super) fn write_nulls(self, validity: PageValidity<'_>, out: &mut Vec<u64>) {
        if self.start >= self.end {
            out.clear();
            return;
        }
        let out_words = self.out_words();
        let (lo_mask, hi_mask) = self.boundary_masks();
        let bit_shift = (self.start as usize) & BITMAP_WORD_MASK;
        out.clear();
        match validity {
            PageValidity::AllValid => {
                out.resize(out_words, 0);
            }
            PageValidity::AllNull => match self.selection_mask {
                None => {
                    out.resize(out_words, u64::MAX);
                    out[0] &= lo_mask;
                    out[out_words - 1] &= hi_mask;
                }
                Some(mask) if bit_shift == 0 => {
                    out.extend_from_slice(&mask[..out_words]);
                    out[out_words - 1] &= hi_mask;
                }
                Some(_) => {
                    out.reserve(out_words);
                    out.extend(self.group_range().map(|w| self.selected_word(w)));
                }
            },
            PageValidity::Bitmap(bm) => {
                let (chunks, tail_word) = self.validity_chunks(bm);
                match self.selection_mask {
                    None => {
                        out.reserve(out_words);
                        out.extend(chunks.iter().map(|&c| !u64::from_le_bytes(c)));
                        if let Some(tw) = tail_word {
                            out.push(!validity_word_raw(bm, tw));
                        }
                        out[0] &= lo_mask;
                        out[out_words - 1] &= hi_mask;
                    }
                    Some(mask) if bit_shift == 0 => {
                        let full_len = chunks.len();
                        out.reserve(out_words);
                        out.extend(
                            chunks
                                .iter()
                                .zip(&mask[..full_len])
                                .map(|(&c, &m)| m & !u64::from_le_bytes(c)),
                        );
                        if let Some(tw) = tail_word {
                            out.push(mask[full_len] & !validity_word_raw(bm, tw));
                        }
                        out[out_words - 1] &= hi_mask;
                    }
                    Some(_) => {
                        out.reserve(out_words);
                        out.extend(
                            self.group_range()
                                .map(|w| self.selected_word(w) & !validity.word_in_range(w)),
                        );
                    }
                }
            }
            PageValidity::Folded(_) => {
                out.reserve(out_words);
                out.extend(
                    self.group_range()
                        .map(|w| self.selected_word(w) & !validity.word_in_range(w)),
                );
            }
        }
    }

    /// Fill `out[..out_words]` with `selected(w) & valid(w)`.
    pub(super) fn fill_active_valid(self, validity: PageValidity<'_>, out: &mut [u64]) {
        let out_words = self.out_words().min(out.len());
        if out_words == 0 {
            return;
        }
        let out = &mut out[..out_words];
        let (lo_mask, hi_mask) = self.boundary_masks();
        let bit_shift = (self.start as usize) & BITMAP_WORD_MASK;
        match validity {
            PageValidity::AllNull => out.fill(0),
            PageValidity::AllValid => match self.selection_mask {
                None => {
                    out.fill(u64::MAX);
                    out[0] &= lo_mask;
                    out[out_words - 1] &= hi_mask;
                }
                Some(mask) if bit_shift == 0 => {
                    out.copy_from_slice(&mask[..out_words]);
                    out[out_words - 1] &= hi_mask;
                }
                Some(_) => {
                    for (w, dst) in self.group_range().zip(out.iter_mut()) {
                        *dst = self.selected_word(w);
                    }
                }
            },
            PageValidity::Bitmap(bm) => {
                let (chunks, tail_word) = self.validity_chunks(bm);
                let full_len = chunks.len().min(out_words);
                match self.selection_mask {
                    None => {
                        for (&c, dst) in chunks[..full_len].iter().zip(&mut out[..full_len]) {
                            *dst = u64::from_le_bytes(c);
                        }
                        if let Some(tw) = tail_word
                            && full_len < out_words
                        {
                            out[full_len] = validity_word_raw(bm, tw);
                        }
                        out[0] &= lo_mask;
                        out[out_words - 1] &= hi_mask;
                    }
                    Some(mask) if bit_shift == 0 => {
                        for ((&c, &m), dst) in chunks[..full_len]
                            .iter()
                            .zip(&mask[..full_len])
                            .zip(&mut out[..full_len])
                        {
                            *dst = m & u64::from_le_bytes(c);
                        }
                        if let Some(tw) = tail_word
                            && full_len < out_words
                        {
                            out[full_len] = mask[full_len] & validity_word_raw(bm, tw);
                        }
                        out[out_words - 1] &= hi_mask;
                    }
                    Some(_) => {
                        for (w, dst) in self.group_range().zip(out.iter_mut()) {
                            *dst = self.active_word(w, validity);
                        }
                    }
                }
            }
            PageValidity::Folded(_) => {
                for (w, dst) in self.group_range().zip(out.iter_mut()) {
                    *dst = self.active_word(w, validity);
                }
            }
        }
    }

    /// Replace each word of `out[..out_words]` with `active(w) & !out[i]`.
    pub(super) fn invert_within_active(self, validity: PageValidity<'_>, out: &mut [u64]) {
        let out_words = self.out_words().min(out.len());
        if out_words == 0 {
            return;
        }
        let out = &mut out[..out_words];
        let (lo_mask, hi_mask) = self.boundary_masks();
        let bit_shift = (self.start as usize) & BITMAP_WORD_MASK;
        match validity {
            PageValidity::AllNull => out.fill(0),
            PageValidity::AllValid => match self.selection_mask {
                None => {
                    for dst in out.iter_mut() {
                        *dst = !*dst;
                    }
                    out[0] &= lo_mask;
                    out[out_words - 1] &= hi_mask;
                }
                Some(mask) if bit_shift == 0 => {
                    for (dst, &m) in out.iter_mut().zip(&mask[..out_words]) {
                        *dst = m & !*dst;
                    }
                    out[out_words - 1] &= hi_mask;
                }
                Some(_) => {
                    for (w, dst) in self.group_range().zip(out.iter_mut()) {
                        *dst = self.selected_word(w) & !*dst;
                    }
                }
            },
            PageValidity::Bitmap(bm) => {
                self.invert_within_active_bitmap(bm, bit_shift, (lo_mask, hi_mask), out);
            }
            PageValidity::Folded(_) => {
                for (w, dst) in self.group_range().zip(out.iter_mut()) {
                    *dst = self.active_word(w, validity) & !*dst;
                }
            }
        }
    }

    fn invert_within_active_bitmap(
        self,
        bm: &[u8],
        bit_shift: usize,
        (lo_mask, hi_mask): (u64, u64),
        out: &mut [u64],
    ) {
        let out_words = out.len();
        let (chunks, tail_word) = self.validity_chunks(bm);
        let full_len = chunks.len().min(out_words);
        match self.selection_mask {
            None => {
                for (&c, dst) in chunks[..full_len].iter().zip(&mut out[..full_len]) {
                    *dst = u64::from_le_bytes(c) & !*dst;
                }
                if let Some(tw) = tail_word
                    && full_len < out_words
                {
                    out[full_len] = validity_word_raw(bm, tw) & !out[full_len];
                }
                out[0] &= lo_mask;
                out[out_words - 1] &= hi_mask;
            }
            Some(mask) if bit_shift == 0 => {
                for ((&c, &m), dst) in chunks[..full_len]
                    .iter()
                    .zip(&mask[..full_len])
                    .zip(&mut out[..full_len])
                {
                    *dst = m & u64::from_le_bytes(c) & !*dst;
                }
                if let Some(tw) = tail_word
                    && full_len < out_words
                {
                    out[full_len] = mask[full_len] & validity_word_raw(bm, tw) & !out[full_len];
                }
                out[out_words - 1] &= hi_mask;
            }
            Some(_) => {
                for (w, dst) in self.group_range().zip(out.iter_mut()) {
                    *dst = self.active_word(w, PageValidity::Bitmap(bm)) & !*dst;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum DictHitShape {
    Empty,
    All,
    Single(u32),
    Range(u32, u32),
    Set,
}

/// Classify a dictionary hit bitset (`0..entry_count`) so projection can use SIMD
/// `filter_id_eq` (1 hit), `filter_id_range` (contiguous span), or bulk `fill_active_valid` (all
/// hits) instead of falling back to general `filter_hit_set`.
fn classify_dict_hits(hit_bits: &[u64], entry_count: u32) -> DictHitShape {
    let mut total = 0u32;
    let mut first = u32::MAX;
    let mut last = 0u32;
    for (wi, &w) in hit_bits.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let base = u32::try_from(wi << BITMAP_WORD_SHIFT).expect("dict word offset fits u32");
        if first == u32::MAX {
            first = base + w.trailing_zeros();
        }
        last = base + (u64::BITS - 1 - w.leading_zeros());
        total += w.count_ones();
    }
    if total == 0 {
        DictHitShape::Empty
    } else if total == entry_count {
        DictHitShape::All
    } else if total == 1 {
        DictHitShape::Single(first)
    } else if total == last - first + 1 {
        DictHitShape::Range(first, last + 1)
    } else {
        DictHitShape::Set
    }
}

/// Validated page-level filter context bundling [`FrsePage`], [`FilterScope`], and case mode.
#[derive(Clone, Copy)]
pub(super) struct PageScan<'a> {
    pub(super) page: FrsePage<'a>,
    pub(super) scope: FilterScope<'a>,
    pub(super) ignore_ascii_case: bool,
}

impl<'a> PageScan<'a> {
    #[inline]
    pub(super) fn prepare_output(self, out: &mut Vec<u64>) -> bool {
        out.clear();
        out.resize(self.scope.out_words(), 0);
        self.scope.start < self.scope.end && !self.page.all_null()
    }

    #[inline]
    pub(super) fn all_active_valid(self, out: &mut Vec<u64>) -> Result<(), FrseError> {
        self.scope
            .write_active_valid(self.page.page_validity(), out);
        Ok(())
    }

    #[inline]
    pub(super) fn fill_if(self, matched: bool, out: &mut Vec<u64>) -> Result<(), FrseError> {
        if matched {
            self.all_active_valid(out)
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(super) fn invert_within_active(self, out: &mut [u64]) {
        self.scope
            .invert_within_active(self.page.page_validity(), out);
    }

    #[inline(always)]
    pub(super) const fn with_aligned_mask<'b>(self, mask: &'b [u64]) -> PageScan<'b>
    where
        'a: 'b,
    {
        PageScan {
            page: self.page,
            scope: self.scope.with_aligned_mask(mask),
            ignore_ascii_case: self.ignore_ascii_case,
        }
    }

    #[inline(always)]
    pub(super) const fn framed(self, fp: FramedPage<'a>) -> FramedScan<'a> {
        FramedScan::new(fp, self.scope)
    }

    /// Open `MiniBlockIdsView` + `ActiveRows` for a `WholeDictionary` page and project matching IDs.
    pub(super) fn project_whole_dict(
        self,
        wd: WholeDictPage<'_>,
        project: impl FnOnce(MiniBlockIdsView<'_>, ActiveRows<'_>),
    ) -> Result<(), FrseError> {
        let ids = wd.ids_view()?;
        let active = ActiveRows::new(
            self.scope.selection_mask,
            wd.page.page_validity(),
            wd.page.row_count(),
            self.scope.start..self.scope.end,
        )?;
        project(ids, active);
        Ok(())
    }

    /// Evaluate a filter on `WholeDictionary`'s embedded `Framed` `DICT_PAGE` to produce matching
    /// dictionary IDs, then project those hits through `MiniBlockIdsView`.
    pub(super) fn project_whole_dict_hits(
        self,
        wd: WholeDictPage<'_>,
        hit_bits: &[u64],
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        match classify_dict_hits(hit_bits, wd.dict_count()) {
            DictHitShape::Empty => Ok(()),
            DictHitShape::All => {
                self.scope.fill_active_valid(wd.page.page_validity(), out);
                Ok(())
            }
            DictHitShape::Single(id) => self.project_whole_dict(wd, |ids, active| {
                ids.filter_id_eq(id, active, out);
            }),
            DictHitShape::Range(lo, hi) => self.project_whole_dict(wd, |ids, active| {
                ids.filter_id_range(lo..hi, active, out);
            }),
            DictHitShape::Set => self.project_whole_dict(wd, |ids, active| {
                ids.filter_hit_set(hit_bits, active, out);
            }),
        }
    }

    pub(super) fn filter_whole_dict_delegated(
        self,
        wd: WholeDictPage<'_>,
        out: &mut [u64],
        eval_dict: impl FnOnce(PageScan<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
    ) -> Result<(), FrseError> {
        let dict_scan = PageScan {
            page: wd.dict_page(),
            scope: FilterScope {
                selection_mask: None,
                start: 0,
                end: wd.dict_count(),
            },
            ignore_ascii_case: self.ignore_ascii_case,
        };
        with_query_scratch(
            |s| &s.dict_hits,
            |hit_bits| {
                eval_dict(dict_scan, hit_bits)?;
                self.project_whole_dict_hits(wd, hit_bits, out)
            },
        )
    }
}

/// Borrowed `Copy` context bundling a `FramedPage` with its validated [`FilterScope`].
#[derive(Clone, Copy)]
pub(super) struct FramedScan<'a> {
    pub(super) fp: FramedPage<'a>,
    pub(super) scope: FilterScope<'a>,
}

/// Read a single `U8` or `U12` token code at `idx` from `stream` with width hoisted into `IS_U8`.
#[inline(always)]
pub(super) fn read_sym_tok<const IS_U8: bool>(stream: &[u8], idx: usize) -> usize {
    if IS_U8 {
        usize::from(stream[idx])
    } else {
        read_u12_token(stream, idx)
    }
}

/// Returns `true` when building an `O(S)` first/last-token verdict table is expected to amortize
/// over `max_active` candidate rows: each verdict entry costs roughly half a direct token probe,
/// so `2 * active >= S` is the break-even point against per-row early-exit probing (skipping the
/// table on small pages, narrow `with_row_range`, and sparse masks).
#[inline(always)]
pub(super) fn should_build_symbol_verdicts(max_active: usize, symbol_count: u16) -> bool {
    max_active.saturating_mul(2) >= usize::from(symbol_count)
}

impl<'a> FramedScan<'a> {
    #[inline(always)]
    pub(super) const fn new(fp: FramedPage<'a>, scope: FilterScope<'a>) -> Self {
        Self { fp, scope }
    }

    #[inline(always)]
    pub(super) const fn start_word(self) -> usize {
        self.scope.start_word()
    }

    #[inline(always)]
    pub(super) const fn group_count(self) -> usize {
        self.scope.out_words()
    }

    #[inline(always)]
    pub(super) const fn row_range(self) -> (u32, u32) {
        (self.scope.start, self.scope.end)
    }

    #[inline(always)]
    pub(super) fn max_active_rows(self) -> usize {
        self.scope.max_active_rows()
    }

    #[inline(always)]
    pub(super) fn active_rows_capped(self, limit: usize) -> usize {
        self.scope.active_rows_capped(limit)
    }

    #[inline(always)]
    pub(super) fn groups(self, out: &mut [u64]) -> impl Iterator<Item = (usize, &mut u64)> {
        self.scope.group_range().zip(out.iter_mut())
    }

    #[inline(always)]
    pub(super) fn active_word(self, word_idx: usize) -> u64 {
        self.scope.active_word(word_idx, self.fp.validity())
    }

    #[inline]
    pub(super) fn fill_all_active(self, out: &mut [u64]) {
        self.scope.fill_active_valid(self.fp.validity(), out);
    }

    #[inline]
    pub(super) fn any_active_row_matches_len(
        self,
        lens: IndexedPackedU32<'_>,
        mut pred: impl FnMut(u32) -> bool,
    ) -> bool {
        if let Some(val) = lens.constant_value() {
            return pred(val) && self.scope.group_range().any(|g| self.active_word(g) != 0);
        }
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for g in self.scope.group_range() {
            let mut active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                active &= active - 1;
                if pred(rlen_buf[lane]) {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn filter_by_len_range(
        self,
        len_range: LenRange,
        out: &mut [u64],
    ) -> Result<(), FrseError> {
        if len_range.is_any() {
            self.fill_all_active(out);
            return Ok(());
        }
        let lens = self.fp.row_lens()?;
        if let Some(val) = lens.constant_value() {
            if len_range.matches(val) {
                self.fill_all_active(out);
            }
            return Ok(());
        }
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            match lens.unpack_group_for_range(
                g,
                len_range.min,
                len_range.max_incl,
                false,
                &mut rlen_buf,
            ) {
                GroupRangeMatch::None => {}
                GroupRangeMatch::AllConst(_) | GroupRangeMatch::All => {
                    *out_word = active;
                }
                GroupRangeMatch::Partial => {
                    *out_word = len_range.filter_active(active, &rlen_buf);
                }
            }
        }
        Ok(())
    }

    pub(super) fn filter_by_row_len(
        self,
        out: &mut [u64],
        mut pred: impl FnMut(u32) -> bool,
    ) -> Result<(), FrseError> {
        let lens = self.fp.row_lens()?;
        if let Some(val) = lens.constant_value() {
            if pred(val) {
                self.fill_all_active(out);
            }
            return Ok(());
        }
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let _ = lens.unpack_group(g, &mut rlen_buf);
            *out_word = pack_mask64_u32(&rlen_buf, &mut pred) & active;
        }
        Ok(())
    }

    pub(super) fn filter_nonempty_active(self, out: &mut [u64]) -> Result<(), FrseError> {
        if self.fp.layout.const_prefix.is_some()
            && !self.fp.layout.header.const_prefix_allows_empty()
        {
            self.fill_all_active(out);
            return Ok(());
        }
        self.filter_by_len_range(LenRange::at_least_u32(1), out)
    }

    pub(super) fn scan_direct_symbol_last_verdicts(
        self,
        out: &mut [u64],
        len_range: LenRange,
        build_verdicts: impl FnOnce(&SymbolTable, &mut Vec<Verdict>),
        mut precheck: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> Option<bool>,
        mut check_undecided: impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> bool,
    ) -> Result<(), FrseError> {
        let ResidualLayout::Symbol {
            symbol_table,
            payload,
        } = self.fp.layout.residuals
        else {
            unreachable!("scan_direct_symbol_last_verdicts requires ResidualLayout::Symbol");
        };
        let lens = self.fp.row_lens()?;
        if !len_range.is_any()
            && let Some(const_len) = lens.constant_value()
            && !len_range.matches(const_len)
        {
            return Ok(());
        }
        let sym_view = self.fp.symbol_view(payload)?;
        let max_active = self.max_active_rows();
        self.fp.with_symbol_table(symbol_table, |table| {
            if !should_build_symbol_verdicts(max_active, table.symbol_count()) {
                self.scan_direct_symbol_last_no_verdicts(
                    (lens, sym_view, table),
                    len_range,
                    out,
                    (&mut precheck, &mut check_undecided),
                );
                return;
            }
            with_query_scratch(
                |s| &s.verdicts,
                |vbuf| {
                    build_verdicts(table, vbuf);
                    match table.width() {
                        SymbolWidth::U8 => self.scan_direct_symbol_last_verdicts_width::<true>(
                            (lens, sym_view, table, vbuf),
                            len_range,
                            out,
                            (&mut precheck, &mut check_undecided),
                        ),
                        SymbolWidth::U12 => self.scan_direct_symbol_last_verdicts_width::<false>(
                            (lens, sym_view, table, vbuf),
                            len_range,
                            out,
                            (&mut precheck, &mut check_undecided),
                        ),
                    }
                },
            );
        });
        Ok(())
    }

    #[inline(never)]
    fn scan_direct_symbol_last_no_verdicts(
        self,
        (lens, sym_view, table): (
            IndexedPackedU32<'_>,
            crate::page::repr::SymbolPayloadView<'_>,
            &SymbolTable,
        ),
        len_range: LenRange,
        out: &mut [u64],
        (precheck, check_undecided): (
            &mut impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> Option<bool>,
            &mut impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> bool,
        ),
    ) {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let mut cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
            if cand == 0 {
                continue;
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
            let mut bits = 0u64;
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let rlen = rlen_buf[lane];
                let toks = tok_offsets[lane]..tok_offsets[lane + 1];
                let matched = match precheck(table, sym_view.stream, rlen, toks.clone()) {
                    Some(decided) => decided,
                    None => check_undecided(table, sym_view.stream, rlen, toks),
                };
                bits |= u64::from(matched) << lane;
            }
            *out_word = bits;
        }
    }

    #[inline(never)]
    fn scan_direct_symbol_last_verdicts_width<const IS_U8: bool>(
        self,
        (lens, sym_view, table, vbuf): (
            IndexedPackedU32<'_>,
            crate::page::repr::SymbolPayloadView<'_>,
            &SymbolTable,
            &[Verdict],
        ),
        len_range: LenRange,
        out: &mut [u64],
        (precheck, check_undecided): (
            &mut impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> Option<bool>,
            &mut impl FnMut(&SymbolTable, &[u8], u32, Range<usize>) -> bool,
        ),
    ) {
        let mut rlen_buf = [0u32; PACKED_GROUP_SIZE];
        let mut tok_offsets = [0usize; PACKED_GROUP_SIZE + 1];
        for (g, out_word) in self.groups(out) {
            let active = self.active_word(g);
            if active == 0 {
                continue;
            }
            let mut cand = unpack_group_and_filter_len(lens, len_range, g, active, &mut rlen_buf);
            if cand == 0 {
                continue;
            }
            let _ = sym_view.unpack_group_tok_offsets(g, &mut tok_offsets);
            let (mut bits, mut undecided) = (0u64, 0u64);
            while cand != 0 {
                let lane = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let rlen = rlen_buf[lane];
                let toks = tok_offsets[lane]..tok_offsets[lane + 1];
                match precheck(table, sym_view.stream, rlen, toks.clone()) {
                    Some(decided) => bits |= u64::from(decided) << lane,
                    None => {
                        // Hot inner loop: debug-only guard for `precheck` handling all 0-token rows.
                        debug_assert!(
                            !toks.is_empty(),
                            "precheck must decide all 0-token rows before last-token probe"
                        );
                        let (acc, und) = vbuf[read_sym_tok::<IS_U8>(sym_view.stream, toks.end - 1)]
                            .accept_undecided_bits();
                        bits |= acc << lane;
                        undecided |= und << lane;
                    }
                }
            }
            while undecided != 0 {
                let lane = undecided.trailing_zeros() as usize;
                undecided &= undecided - 1;
                let toks = tok_offsets[lane]..tok_offsets[lane + 1];
                if check_undecided(table, sym_view.stream, rlen_buf[lane], toks) {
                    bits |= 1u64 << lane;
                }
            }
            *out_word = bits;
        }
    }
}

#[inline(always)]
pub(super) fn unpack_group_and_filter_len(
    lens: IndexedPackedU32<'_>,
    len_range: LenRange,
    g: usize,
    active: u64,
    rlen_buf: &mut [u32; PACKED_GROUP_SIZE],
) -> u64 {
    if len_range.is_any() {
        let _ = lens.unpack_group(g, rlen_buf);
        return active;
    }
    match lens.unpack_group_for_range(g, len_range.min, len_range.max_incl, true, rlen_buf) {
        GroupRangeMatch::None => 0,
        GroupRangeMatch::AllConst(_) | GroupRangeMatch::All => active,
        GroupRangeMatch::Partial => len_range.filter_active(active, rlen_buf),
    }
}

#[inline(always)]
pub(super) fn cmp_matches_bounds(
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    mut cmp: impl FnMut(&[u8]) -> Ordering,
) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(lo) => cmp(lo) != Ordering::Less,
        Bound::Excluded(lo) => cmp(lo) == Ordering::Greater,
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(hi) => cmp(hi) != Ordering::Greater,
            Bound::Excluded(hi) => cmp(hi) == Ordering::Less,
        }
}

#[inline(always)]
pub(super) fn matches_bounds(slice: &[u8], lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    let lo_ok = match lower {
        Bound::Unbounded => true,
        Bound::Included(b) => slice >= b,
        Bound::Excluded(b) => slice > b,
    };
    lo_ok
        && match upper {
            Bound::Unbounded => true,
            Bound::Included(b) => slice <= b,
            Bound::Excluded(b) => slice < b,
        }
}

#[inline(always)]
pub(super) fn bytes_eq(a: &[u8], b: &[u8], ignore_ascii_case: bool) -> bool {
    if ignore_ascii_case {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[inline]
pub(super) fn bytes_contains(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    if ignore_ascii_case {
        PreparedSubstring::<true>::new(needle).contains(haystack)
    } else {
        PreparedSubstring::<false>::new(needle).contains(haystack)
    }
}

/// For any 4-byte slice `c`:
/// `(u32::from_ne_bytes(c) | alpha_mask) == target_word` holds iff `c.eq_ignore_ascii_case(&word)`.
/// Proof: for ASCII letters `A..=Z`/`a..=z`, setting bit 5 (`0x20`) maps both cases (and no other
/// byte value in `0..=255`) to the lowercase byte; for all other bytes, mask is `0` so equality is
/// exact.
#[inline(always)]
pub(super) fn ascii_ci_word4(word: [u8; 4]) -> (u32, u32) {
    let mut mask = [0u8; 4];
    let mut target = [0u8; 4];
    let mut i = 0usize;
    while i < 4 {
        let b = word[i];
        let m = if b.is_ascii_alphabetic() { 0x20 } else { 0 };
        mask[i] = m;
        target[i] = b | m;
        i += 1;
    }
    (u32::from_ne_bytes(mask), u32::from_ne_bytes(target))
}

/// For any 8-byte slice `c`:
/// `(u64::from_ne_bytes(c) | alpha_mask) == target_word` holds iff `c.eq_ignore_ascii_case(&word)`.
#[inline(always)]
pub(super) fn ascii_ci_word8(word: [u8; 8]) -> (u64, u64) {
    let mut mask = [0u8; 8];
    let mut target = [0u8; 8];
    let mut i = 0usize;
    while i < 8 {
        let b = word[i];
        let m = if b.is_ascii_alphabetic() { 0x20 } else { 0 };
        mask[i] = m;
        target[i] = b | m;
        i += 1;
    }
    (u64::from_ne_bytes(mask), u64::from_ne_bytes(target))
}

/// True iff some non-empty suffix of `cp` equals a strict prefix of `needle`, so `needle` could
/// span across the `cp | body` boundary.
#[inline]
pub(super) fn has_prefix_needle_overlap(cp: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    let max_k = cp.len().min(needle.len().saturating_sub(1));
    (1..=max_k).any(|k| bytes_eq(&cp[cp.len() - k..], &needle[..k], ignore_ascii_case))
}
