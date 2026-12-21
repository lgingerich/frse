//! Zero-copy vectorized compressed-domain bitmap filter view ([`PageFilter`]) over [`FrsePage`].
//!
//! Features:
//! - Selection-mask pushdown ([`PageFilter::with_selection_mask`]) and row-range restriction
//!   ([`PageFilter::with_row_range`]).
//! - ASCII case-insensitive mode ([`PageFilter::ignore_ascii_case`]).
//! - `O(log D)` binary-search and recursive `DICT_PAGE`-delegated `WholeDictionary` filters.
//! - Unified `<= 16B` exact and `> 16B` 16-byte-window `NfaFilter` compressed-domain prefilter
//!   for `Direct + Symbol` and `Delta16 + Symbol` residuals, compressed-domain SIMD filters for
//!   `Direct + Radix`, and quarter-skipping in-place chaining for `Delta16`.

mod contains;
mod delta16;
mod eq_in;
mod fallback;
mod like;
mod needle_set;
mod prefix_suffix;
mod radix;
mod range;
mod scan;

use std::ops::{Bound, Range};

use scan::{FilterScope, PageScan};

/// Borrow the per-thread reusable decode scratch buffer (`QUERY_SCRATCH.decode_buf`) with
/// bounded high-water retention on exit, shared with [`super::rows::PageRows::eq`] for long
/// `RowLz` rows.
#[inline]
pub(super) fn with_decode_scratch<R>(body: impl FnOnce(&mut Vec<u8>) -> R) -> R {
    scan::with_query_scratch(|s| &s.decode_buf, body)
}

use super::repr::FrsePage;
use crate::errors::FrseError;
use crate::util::bitmap::{BITMAP_WORD_BITS, BITMAP_WORD_MASK, word_tail_mask};

/// Vectorized compressed-domain bitmap filter view returned by [`FrsePage::filter`].
#[derive(Debug, Clone, Copy)]
pub struct PageFilter<'a> {
    page: FrsePage<'a>,
    selection_mask: Option<&'a [u64]>,
    row_range: Option<(u32, u32)>,
    ignore_ascii_case: bool,
}

impl<'a> PageFilter<'a> {
    #[inline(always)]
    pub(super) const fn new(page: FrsePage<'a>) -> Self {
        Self {
            page,
            selection_mask: None,
            row_range: None,
            ignore_ascii_case: false,
        }
    }

    /// Restrict evaluation to rows whose bit is set in `selection_mask`.
    #[inline(always)]
    #[must_use]
    pub const fn with_selection_mask(mut self, selection_mask: &'a [u64]) -> Self {
        self.selection_mask = Some(selection_mask);
        self
    }

    /// Restrict evaluation to rows in `range`.
    #[inline(always)]
    #[must_use]
    pub const fn with_row_range(mut self, range: Range<u32>) -> Self {
        self.row_range = Some((range.start, range.end));
        self
    }

    /// Enable ASCII case-insensitive matching for `eq`, `ne`, `in_values`, `starts_with`,
    /// `ends_with`, `contains`, and `like`.
    #[inline(always)]
    #[must_use]
    pub const fn ignore_ascii_case(mut self) -> Self {
        self.ignore_ascii_case = true;
        self
    }

    fn run_filter(
        &self,
        output_bitmap: &mut Vec<u64>,
        run: impl FnOnce(PageScan<'_>, &mut Vec<u64>) -> Result<(), FrseError>,
    ) -> Result<(), FrseError> {
        let row_count = self.page.row_count();
        let (start, end) = match self.row_range {
            None => (0, row_count),
            Some((s, e)) => {
                FrseError::check_range(&(s..e), row_count)?;
                (s, e)
            }
        };
        let range_len = (end - start) as usize;
        let range_words = range_len.div_ceil(BITMAP_WORD_BITS);
        if let Some(mask) = self.selection_mask
            && mask.len() < range_words
        {
            return Err(FrseError::buffer_too_small(range_words as u64));
        }
        if range_len == 0 {
            output_bitmap.clear();
            return Ok(());
        }
        let scan = PageScan {
            page: self.page,
            scope: FilterScope {
                selection_mask: self.selection_mask,
                start,
                end,
            },
            ignore_ascii_case: self.ignore_ascii_case,
        };
        run(scan, output_bitmap)?;
        let bit_shift = (start as usize) & BITMAP_WORD_MASK;
        if bit_shift != 0 {
            shift_window_bitmap_in_place(output_bitmap, bit_shift, range_len);
        }
        Ok(())
    }

    /// Vectorized `= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn eq(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.eq(needle, out))
    }

    /// Vectorized `!= needle` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ne(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| {
            scan.eq(needle, out)?;
            scan.invert_within_active(out);
            Ok(())
        })
    }

    /// Vectorized `< bound` filter (unsigned byte lexicographic order).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn lt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Unbounded, Bound::Excluded(bound), output_bitmap)
    }

    /// Vectorized `<= bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn le(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Unbounded, Bound::Included(bound), output_bitmap)
    }

    /// Vectorized `> bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn gt(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Excluded(bound), Bound::Unbounded, output_bitmap)
    }

    /// Vectorized `>= bound` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ge(&self, bound: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.between(Bound::Included(bound), Bound::Unbounded, output_bitmap)
    }

    /// Vectorized range filter (`lower..upper` with inclusive, exclusive, or unbounded endpoints).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn between(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.between(lower, upper, out))
    }

    /// Vectorized `IN (needles...)` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn in_values(
        &self,
        needles: &[&[u8]],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.in_values(needles, out))
    }

    /// Vectorized `LIKE 'prefix%'` prefix filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn starts_with(
        &self,
        prefix: &[u8],
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.starts_with(prefix, out))
    }

    /// Vectorized `LIKE '%suffix'` suffix filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn ends_with(&self, suffix: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.ends_with(suffix, out))
    }

    /// Vectorized `LIKE '%needle%'` substring filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// Uses `NfaFilter` directly for `<= 16B` needles on `Direct + Symbol` and `Delta16 + Symbol`
    /// residuals, and runs `NfaFilter` on the rarest 16B window as a compressed-domain prefilter
    /// for `> 16B` needles before verifying candidate rows.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn contains(&self, needle: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.contains(needle, out))
    }

    /// Vectorized SQL `LIKE` filter (honors [`Self::ignore_ascii_case`]).
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn like(&self, pattern: &[u8], output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| scan.like(pattern, out))
    }

    /// Vectorized `IS NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn is_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| {
            scan.scope.write_nulls(scan.page.page_validity(), out);
            Ok(())
        })
    }

    /// Vectorized `IS NOT NULL` filter.
    ///
    /// # Errors
    /// Returns [`FrseError::RangeOutOfBounds`] or [`FrseError::BufferTooSmall`].
    pub fn is_not_null(&self, output_bitmap: &mut Vec<u64>) -> Result<(), FrseError> {
        self.run_filter(output_bitmap, |scan, out| {
            scan.scope
                .write_active_valid(scan.page.page_validity(), out);
            Ok(())
        })
    }
}

fn shift_window_bitmap_in_place(bitmap: &mut Vec<u64>, bit_shift: usize, range_len: usize) {
    let out_words = range_len.div_ceil(BITMAP_WORD_BITS);
    let src_len = bitmap.len();
    assert!(
        out_words <= src_len,
        "window bitmap must hold at least out_words ({out_words} > {src_len})"
    );
    let inv_shift = BITMAP_WORD_BITS - bit_shift;
    let pair_words = out_words.min(src_len - 1);
    if pair_words > 0 {
        let s = &mut bitmap[..=pair_words];
        for i in 0..pair_words {
            s[i] = (s[i] >> bit_shift) | (s[i + 1] << inv_shift);
        }
    }
    if pair_words < out_words {
        bitmap[pair_words] >>= bit_shift;
    }
    bitmap.truncate(out_words);
    let tail_bits = range_len & BITMAP_WORD_MASK;
    if tail_bits != 0 {
        bitmap[out_words - 1] &= word_tail_mask(tail_bits);
    }
}

#[cfg(test)]
mod tests {
    use crate::{EncodeInput, FrseCodec};

    fn bit_is_set(bitmap: &[u64], idx: usize) -> bool {
        ((bitmap[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    pub(super) fn expected_bitmap(
        rows: &[Option<Vec<u8>>],
        range: std::ops::Range<usize>,
        mask: Option<&[u64]>,
        pred: impl Fn(Option<&[u8]>) -> bool,
    ) -> Vec<u64> {
        let len = range.len();
        let mut out = vec![0u64; len.div_ceil(64)];
        for (rel, row_idx) in range.enumerate() {
            let selected = mask.is_none_or(|m| bit_is_set(m, rel));
            if selected && pred(rows[row_idx].as_deref()) {
                out[rel >> 6] |= 1u64 << (rel & 63);
            }
        }
        out
    }

    fn verify_scope_filters(
        page: crate::FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        r: std::ops::Range<usize>,
        mask: Option<&[u64]>,
        out: &mut Vec<u64>,
    ) {
        let r_u32 = u32::try_from(r.start).expect("fits")..u32::try_from(r.end).expect("fits");
        let build = || {
            let mut f = page.filter().with_row_range(r_u32.clone());
            if let Some(m) = mask {
                f = f.with_selection_mask(m);
            }
            f
        };

        out.fill(u64::MAX);
        build().is_null(out).expect("is_null");
        assert_eq!(
            out,
            &expected_bitmap(rows, r.clone(), mask, |v| v.is_none())
        );

        out.fill(u64::MAX);
        build().is_not_null(out).expect("is_not_null");
        assert_eq!(
            out,
            &expected_bitmap(rows, r.clone(), mask, |v| v.is_some())
        );

        let needle = b"k00001";
        out.fill(u64::MAX);
        build().ne(needle, out).expect("ne");
        assert_eq!(
            out,
            &expected_bitmap(rows, r.clone(), mask, |v| v.is_some_and(|s| s != needle))
        );

        out.fill(u64::MAX);
        build().like(b"______", out).expect("like exact 6");
        assert_eq!(
            out,
            &expected_bitmap(rows, r.clone(), mask, |v| v.is_some_and(|s| s.len() == 6))
        );

        out.fill(u64::MAX);
        build().like(b"________%", out).expect("like >= 8");
        assert_eq!(
            out,
            &expected_bitmap(rows, r, mask, |v| v.is_some_and(|s| s.len() >= 8))
        );
    }

    struct TestRows {
        rows: Vec<Option<Vec<u8>>>,
        raw_slices: Vec<Vec<u8>>,
        validity: Vec<u8>,
    }

    fn build_test_rows(n: usize, null_mode: u8, const_len: bool) -> TestRows {
        let mut rows = Vec::with_capacity(n);
        let mut raw_slices = Vec::with_capacity(n);
        let mut validity = vec![0u8; n.div_ceil(8)];
        for i in 0..n {
            let is_valid = match null_mode {
                0 => true,
                1 => (i % 3 != 0) && (i % 7 != 2),
                _ => false,
            };
            if is_valid {
                validity[i >> 3] |= 1u8 << (i & 7);
                let s = if const_len {
                    format!("k{:05}", i % 1000).into_bytes()
                } else if i % 11 == 0 {
                    Vec::new()
                } else {
                    format!("row-{i}-{}", "x".repeat(i % 13)).into_bytes()
                };
                raw_slices.push(s.clone());
                rows.push(Some(s));
            } else {
                raw_slices.push(Vec::new());
                rows.push(None);
            }
        }
        TestRows {
            rows,
            raw_slices,
            validity,
        }
    }

    #[test]
    fn scope_is_null_is_not_null_ne_and_len_filters_cover_all_boundaries() {
        let codec = FrseCodec::default();
        let row_counts = [0usize, 1, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 200];
        let mut out = vec![u64::MAX; 16];

        for &n in &row_counts {
            for null_mode in 0..3u8 {
                for const_len in [false, true] {
                    let TestRows {
                        rows,
                        raw_slices,
                        validity,
                    } = build_test_rows(n, null_mode, const_len);
                    let slice_refs: Vec<&[u8]> = raw_slices.iter().map(Vec::as_slice).collect();
                    let input = if null_mode == 0 {
                        EncodeInput::slices(&slice_refs)
                    } else {
                        EncodeInput::slices(&slice_refs).with_validity(&validity)
                    };
                    let buf = codec.encode_with(input).expect("encode");
                    let page = buf.as_page();

                    let mut ranges = Vec::with_capacity(11);
                    ranges.push(0..n);
                    for (s, e) in [
                        (0, 0),
                        (0, 1),
                        (1, 2),
                        (5, 19),
                        (63, 64),
                        (63, 65),
                        (13, 77),
                        (13, 78),
                        (64, 128),
                        (7, 193),
                    ] {
                        if s <= e && e <= n {
                            ranges.push(s..e);
                        }
                    }

                    for r in ranges {
                        let words = r.len().div_ceil(64);
                        let mask_dense = vec![0xAAAA_5555_AAAA_5555u64; words];
                        let mut mask_sparse = vec![0u64; words];
                        for idx in [0usize, 3, 63] {
                            if idx < r.len() {
                                mask_sparse[idx >> 6] |= 1u64 << (idx & 63);
                            }
                        }
                        for mask in [
                            None,
                            Some(mask_dense.as_slice()),
                            Some(mask_sparse.as_slice()),
                        ] {
                            verify_scope_filters(page, &rows, r.clone(), mask, &mut out);
                        }
                    }
                }
            }
        }
    }

    fn assert_contains_chunks_match_oracle(
        page: crate::FrsePage<'_>,
        rows: &[Vec<u8>],
        needle: &[u8],
        ci: bool,
        out: &mut Vec<u64>,
    ) {
        let expected: Vec<bool> = rows
            .iter()
            .map(|r| {
                if ci {
                    r.windows(needle.len())
                        .any(|w| w.eq_ignore_ascii_case(needle))
                } else {
                    r.windows(needle.len()).any(|w| w == needle)
                }
            })
            .collect();
        let f = if ci {
            page.filter().ignore_ascii_case()
        } else {
            page.filter()
        };
        f.contains(needle, out).expect("full contains");
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(bit_is_set(out, i), exp, "full mismatch row {i}");
        }
        for chunk in [7u32, 64u32] {
            let mut start = 0u32;
            while start < page.row_count() {
                let end = (start + chunk).min(page.row_count());
                let cf = if ci {
                    page.filter().with_row_range(start..end).ignore_ascii_case()
                } else {
                    page.filter().with_row_range(start..end)
                };
                cf.contains(needle, out).expect("chunk contains");
                for row in start..end {
                    assert_eq!(
                        bit_is_set(out, (row - start) as usize),
                        expected[row as usize],
                        "chunk {chunk} mismatch at row {row}"
                    );
                }
                start = end;
            }
        }
    }

    #[test]
    fn nfa_cache_lru_and_chunked_contains_match_oracle() {
        let codec = FrseCodec::default();
        // 6 distinct Symbol pages (> 4-slot PAGE_NFA_CACHE) to exercise LRU eviction and exact
        // per-table identity isolation across needles, case modes, and row-range chunks.
        let mut pages = Vec::new();
        for p in 0..6u32 {
            let mut rows = Vec::with_capacity(260);
            for i in 0..260u32 {
                let mut s = format!(
                    "otel.page{p}.row{i:04}: service=checkout-{:02} trace={:08x} payload=",
                    i % 13,
                    i.wrapping_mul(2_654_435_761) ^ p
                );
                for k in 0..8u32 {
                    s.push_str(&format!(
                        "seg{}_{:02x}_",
                        (i + k + p) % 19,
                        (i * 7 + k) & 0xFF
                    ));
                }
                if i % 17 == p % 17 {
                    s.push_str("Order Processing Failed!");
                } else if i % 23 == 0 {
                    s.push_str("order processing failed!");
                }
                rows.push(s.into_bytes());
            }
            let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
            let buf = codec.encode(&refs).expect("encode");
            pages.push((buf, rows));
        }

        let needles: &[&[u8]] = &[
            b"er",
            b"failed",
            b"Order",
            b"Order Processing Failed!",
            b"nonexistent_xyz",
        ];
        let mut out = Vec::new();
        for (buf, rows) in &pages {
            let page = buf.as_page();
            for &needle in needles {
                for ci in [false, true] {
                    assert_contains_chunks_match_oracle(page, rows, needle, ci, &mut out);
                }
            }
        }
    }

    #[test]
    fn delta16_symbol_simd_tail_contains_matches_oracle() {
        let codec = FrseCodec::default();
        let prefixes = [
            "https://otel.prod.us-east-1.internal/v1/logs/checkout-service/",
            "https://otel.prod.us-east-1.internal/v1/logs/payment-gateway/",
            "https://otel.prod.us-west-2.internal/v1/logs/inventory-service/",
        ];
        let mut rows: Vec<Vec<u8>> = (0..512u32)
            .map(|i| {
                let pre = prefixes[(i as usize) % prefixes.len()];
                let mut s = format!("{pre}2026/12/20/row_{i:04}_");
                // Long variable suffix (> 16 tokens) to exercise SIMD Delta16 tail scanning.
                for k in 0..24u32 {
                    s.push_str(&format!("field{k}={:04x};", (i * 31 + k * 17) & 0xFFFF));
                }
                if i % 19 == 0 {
                    s.push_str("Order Processing Failed!");
                }
                s.into_bytes()
            })
            .collect();
        rows.sort_unstable();
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let buf = codec.encode(&refs).expect("encode delta16");
        let page = buf.as_page();
        assert_eq!(page.anchor_mode(), crate::AnchorMode::Delta16);
        assert_eq!(page.residual_mode(), crate::ResidualMode::Symbol);

        let mut out = Vec::new();
        for needle in [
            b"failed".as_slice(),
            b"order".as_slice(),
            b"payment-gateway".as_slice(),
            b"Order Processing Failed!".as_slice(),
            b"missing_needle".as_slice(),
        ] {
            for ci in [false, true] {
                let f = if ci {
                    page.filter().ignore_ascii_case()
                } else {
                    page.filter()
                };
                f.contains(needle, &mut out).expect("delta16 contains");
                for (i, row) in rows.iter().enumerate() {
                    let exp = if ci {
                        row.windows(needle.len())
                            .any(|w| w.eq_ignore_ascii_case(needle))
                    } else {
                        row.windows(needle.len()).any(|w| w == needle)
                    };
                    assert_eq!(bit_is_set(&out, i), exp, "delta16 mismatch row {i}");
                }
            }
        }
    }
}
