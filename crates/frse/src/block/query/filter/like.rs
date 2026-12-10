//! Compressed-domain SQL `LIKE` / `ILIKE` parsing, block-level pruning, multi-segment pre-filter
//! chaining, and exact non-backtracking candidate verification.

use std::cmp::Reverse;

use crate::block::{BlockData, FrseBlock};
use crate::errors::FrseError;
use crate::util::bitmap::init_bitmap;
use crate::util::bytes::PreparedSubstring;
use crate::util::{narrow, u64_to_usize};

/// Maximum number of compressed-domain pre-filter passes chained in [`FrseBlock::filter_like_complex`]
/// so patterns with many `%`-separated segments stay `O(B_raw)` instead of `O(S * B_raw)`.
const LIKE_PREFILTER_STAGES_MAX: usize = 4;

/// Necessary literal condition extracted from a complex SQL `LIKE` pattern.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::block) enum LikePreFilter {
    StartsWith(Vec<u8>),
    EndsWith(Vec<u8>),
    Contains(Vec<u8>),
}

impl LikePreFilter {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::StartsWith(lit) | Self::EndsWith(lit) | Self::Contains(lit) => lit,
        }
    }
}

/// Parsed SQL `LIKE` pattern classified into direct fast paths or a complex pattern with
/// ordered necessary literal pre-filters.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::block) enum LikePattern {
    /// Only `%`: every non-null row matches.
    Any,
    /// No wildcards: exact byte equality.
    Equals(Vec<u8>),
    /// `literal%`.
    StartsWith(Vec<u8>),
    /// `%literal`.
    EndsWith(Vec<u8>),
    /// `%literal%`.
    Contains(Vec<u8>),
    /// Multi-wildcard or `_` pattern with zero or more ordered necessary literal pre-filters.
    Complex(Vec<LikePreFilter>),
}

impl LikePattern {
    /// Parse `pattern` under SQL `LIKE` semantics (`%` matches 0+ characters/bytes, `_` matches
    /// 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte; trailing `\` is literal).
    pub(in crate::block) fn parse(pattern: &[u8]) -> Self {
        let mut current = Vec::new();
        let mut segments: Vec<Vec<u8>> = Vec::new();
        let mut has_underscore = false;
        let mut saw_wildcard = false;
        let mut leading_wildcard = false;
        let mut trailing_wildcard = false;

        let mut bytes = pattern.iter().copied();
        while let Some(byte) = bytes.next() {
            match byte {
                b'%' | b'_' => {
                    has_underscore |= byte == b'_';
                    if !saw_wildcard && current.is_empty() {
                        leading_wildcard = true;
                    }
                    saw_wildcard = true;
                    trailing_wildcard = true;
                    if !current.is_empty() {
                        segments.push(std::mem::take(&mut current));
                    }
                }
                b'\\' => {
                    trailing_wildcard = false;
                    current.push(bytes.next().unwrap_or(b'\\'));
                }
                _ => {
                    trailing_wildcard = false;
                    current.push(byte);
                }
            }
        }
        if !current.is_empty() {
            segments.push(current);
        }

        if !has_underscore {
            if !saw_wildcard {
                return Self::Equals(segments.into_iter().next().unwrap_or_default());
            }
            if segments.is_empty() {
                return Self::Any;
            }
            if segments.len() == 1 {
                let lit = segments.into_iter().next().unwrap_or_default();
                return match (leading_wildcard, trailing_wildcard) {
                    (false, true) => Self::StartsWith(lit),
                    (true, false) => Self::EndsWith(lit),
                    (true, true) => Self::Contains(lit),
                    (false, false) => Self::Equals(lit),
                };
            }
        }

        Self::Complex(build_prefilters(
            segments,
            leading_wildcard,
            trailing_wildcard,
        ))
    }

    /// Evaluate zero-false-negative block pruning against caller-supplied point, prefix, and
    /// substring pruning predicates.
    pub(in crate::block) fn might_match(
        &self,
        has_valid_rows: bool,
        might_contain: impl Fn(&[u8]) -> bool,
        might_contain_prefix: impl Fn(&[u8]) -> bool,
        might_contain_substring: impl Fn(&[u8]) -> bool,
    ) -> bool {
        if !has_valid_rows {
            return false;
        }
        match self {
            Self::Any => true,
            Self::Equals(lit) => might_contain(lit),
            Self::StartsWith(lit) => might_contain_prefix(lit),
            Self::EndsWith(lit) | Self::Contains(lit) => might_contain_substring(lit),
            Self::Complex(prefilters) => prefilters.iter().all(|pf| match pf {
                LikePreFilter::StartsWith(lit) => might_contain_prefix(lit),
                LikePreFilter::EndsWith(lit) | LikePreFilter::Contains(lit) => {
                    might_contain_substring(lit)
                }
            }),
        }
    }
}

/// Build ordered necessary literal pre-filters: anchored `StartsWith` / `EndsWith` first, then
/// deduplicated `Contains` segments sorted longest-first for maximum selectivity.
fn build_prefilters(
    mut segments: Vec<Vec<u8>>,
    leading_wildcard: bool,
    trailing_wildcard: bool,
) -> Vec<LikePreFilter> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut prefilters = Vec::with_capacity(segments.len());
    let mut middle_start = 0usize;
    let mut middle_end = segments.len();

    if !leading_wildcard {
        prefilters.push(LikePreFilter::StartsWith(std::mem::take(&mut segments[0])));
        middle_start = 1;
    }
    if !trailing_wildcard && middle_end > middle_start {
        middle_end -= 1;
        prefilters.push(LikePreFilter::EndsWith(std::mem::take(
            &mut segments[middle_end],
        )));
    }

    let mut contains: Vec<Vec<u8>> = Vec::with_capacity(middle_end - middle_start);
    for seg in &mut segments[middle_start..middle_end] {
        let lit = std::mem::take(seg);
        if !prefilters.iter().any(|pf| pf.as_bytes() == lit.as_slice()) {
            contains.push(lit);
        }
    }
    contains.sort_unstable();
    contains.dedup();
    contains.sort_by_key(|seg| Reverse(seg.len()));
    prefilters.extend(contains.into_iter().map(LikePreFilter::Contains));
    prefilters
}

/// Tokenized SQL `LIKE` pattern element for exact matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LikeToken {
    /// `%`: 0 or more characters/bytes.
    AnySeq,
    /// `_`: 1 UTF-8 character (or 1 byte on invalid UTF-8).
    AnyChar,
    /// Unescaped literal byte.
    Byte(u8),
}

/// Tokenize `pattern` into collapsed [`LikeToken`]s and return `(tokens, min_byte_len)`.
fn tokenize_like(pattern: &[u8]) -> (Vec<LikeToken>, usize) {
    let mut tokens = Vec::with_capacity(pattern.len());
    let mut min_len = 0usize;
    let mut bytes = pattern.iter().copied();
    while let Some(byte) = bytes.next() {
        match byte {
            b'%' => {
                if tokens.last() != Some(&LikeToken::AnySeq) {
                    tokens.push(LikeToken::AnySeq);
                }
            }
            b'_' => {
                tokens.push(LikeToken::AnyChar);
                min_len += 1;
            }
            b'\\' => {
                tokens.push(LikeToken::Byte(bytes.next().unwrap_or(b'\\')));
                min_len += 1;
            }
            other => {
                tokens.push(LikeToken::Byte(other));
                min_len += 1;
            }
        }
    }
    (tokens, min_len)
}

/// Byte width of the next UTF-8 character in non-empty `bytes`, or `1` if invalid UTF-8.
#[inline]
fn next_char_len(bytes: &[u8]) -> usize {
    let first = bytes[0];
    if first < 0x80 {
        return 1;
    }
    let width = match first {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 1,
    };
    if bytes.len() >= width && std::str::from_utf8(&bytes[..width]).is_ok() {
        width
    } else {
        1
    }
}

/// Parsed `%`-only (underscore-free) SQL `LIKE` literal segments for `O(|haystack| + |pattern|)`
/// exact matching via greedy earliest-match [`PreparedNeedle`] / [`PreparedAsciiCiNeedle`].
struct LiteralSegments {
    anchored_start: bool,
    anchored_end: bool,
    segments: Vec<Vec<u8>>,
    min_len: u64,
}

impl LiteralSegments {
    /// Returns `Some` when `pattern` contains no unescaped `_`, extracting the ordered literal
    /// segments between `%` wildcards.
    fn try_from_pattern(pattern: &[u8]) -> Option<Self> {
        let mut segments = Vec::new();
        let mut current = Vec::new();
        let mut min_len = 0usize;
        let mut leading_wildcard = false;
        let mut trailing_wildcard = false;
        let mut saw_any = false;
        let mut bytes = pattern.iter().copied();
        while let Some(byte) = bytes.next() {
            match byte {
                b'_' => return None,
                b'%' => {
                    if !saw_any {
                        leading_wildcard = true;
                    }
                    saw_any = true;
                    trailing_wildcard = true;
                    if !current.is_empty() {
                        segments.push(std::mem::take(&mut current));
                    }
                }
                b'\\' => {
                    saw_any = true;
                    trailing_wildcard = false;
                    current.push(bytes.next().unwrap_or(b'\\'));
                    min_len += 1;
                }
                other => {
                    saw_any = true;
                    trailing_wildcard = false;
                    current.push(other);
                    min_len += 1;
                }
            }
        }
        if !current.is_empty() {
            segments.push(current);
        }
        Some(Self {
            anchored_start: !leading_wildcard,
            anchored_end: !trailing_wildcard,
            segments,
            min_len: narrow(min_len),
        })
    }
}

/// Match `haystack` against `%`-separated literal segments in `O(|haystack| + |pattern|)` time
/// using precomputed linear-time [`PreparedSubstring`] matchers.
fn match_literal_segments<const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    anchored_start: bool,
    anchored_end: bool,
    matchers: &[PreparedSubstring<'_, IGNORE_ASCII_CASE>],
) -> bool {
    let slice_eq = |left: &[u8], right: &[u8]| {
        if IGNORE_ASCII_CASE {
            left.eq_ignore_ascii_case(right)
        } else {
            left == right
        }
    };
    if matchers.is_empty() {
        return !(anchored_start && anchored_end) || haystack.is_empty();
    }
    let mut start = 0usize;
    let mut end = haystack.len();
    let mut first_idx = 0usize;
    let mut last_idx = matchers.len();

    if anchored_start {
        let lit = matchers[0].as_bytes();
        if haystack.len() < lit.len() || !slice_eq(&haystack[..lit.len()], lit) {
            return false;
        }
        start = lit.len();
        first_idx = 1;
    }
    if anchored_end && last_idx > first_idx {
        let lit = matchers[last_idx - 1].as_bytes();
        if end - start < lit.len() || !slice_eq(&haystack[end - lit.len()..end], lit) {
            return false;
        }
        end -= lit.len();
        last_idx -= 1;
    } else if anchored_end && first_idx == last_idx {
        return start == end;
    }

    for matcher in &matchers[first_idx..last_idx] {
        let Some(rel) = matcher.find(&haystack[start..end]) else {
            return false;
        };
        start += rel + matcher.as_bytes().len();
    }
    true
}

/// Exact non-backtracking two-pointer SQL `LIKE` matcher (`O(|haystack| * |tokens|)` worst-case
/// time, `O(1)` stack space, never exponential on `%a%a%a...%b`). Used when the pattern contains
/// `_` wildcards; underscore-free patterns use the linear-time [`LiteralSegments`] matcher.
fn like_tokens_match<const IGNORE_ASCII_CASE: bool>(haystack: &[u8], tokens: &[LikeToken]) -> bool {
    let mut si = 0usize;
    let mut pi = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;

    while si < haystack.len() {
        if pi < tokens.len() {
            match tokens[pi] {
                LikeToken::AnySeq => {
                    star_pi = Some(pi);
                    star_si = si;
                    pi += 1;
                    continue;
                }
                LikeToken::AnyChar => {
                    si += next_char_len(&haystack[si..]);
                    pi += 1;
                    continue;
                }
                LikeToken::Byte(expected) => {
                    let matched = if IGNORE_ASCII_CASE {
                        haystack[si].eq_ignore_ascii_case(&expected)
                    } else {
                        haystack[si] == expected
                    };
                    if matched {
                        si += 1;
                        pi += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(sp) = star_pi {
            star_si += next_char_len(&haystack[star_si..]);
            si = star_si;
            pi = sp + 1;
        } else {
            return false;
        }
    }

    while pi < tokens.len() && tokens[pi] == LikeToken::AnySeq {
        pi += 1;
    }
    pi == tokens.len()
}

impl FrseBlock {
    /// Vectorized SQL `LIKE` filter with fast-path dispatch, multi-segment compressed-domain
    /// pre-filtering, and exact in-place candidate verification.
    pub(in crate::block) fn filter_like_impl(
        &self,
        pattern: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.filter_like_inner::<false>(pattern, selection_mask, output_bitmap)
    }

    /// Vectorized ASCII case-insensitive SQL `ILIKE` filter.
    pub(in crate::block) fn filter_like_ignore_ascii_case_impl(
        &self,
        pattern: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        self.filter_like_inner::<true>(pattern, selection_mask, output_bitmap)
    }

    fn filter_like_inner<const IGNORE_ASCII_CASE: bool>(
        &self,
        pattern: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        match LikePattern::parse(pattern) {
            LikePattern::Any => self.filter_is_not_null_impl(selection_mask, output_bitmap),
            LikePattern::Equals(lit) => {
                if IGNORE_ASCII_CASE {
                    self.filter_eq_ignore_ascii_case_impl(&lit, selection_mask, output_bitmap)
                } else {
                    self.filter_eq_impl(&lit, selection_mask, output_bitmap)
                }
            }
            LikePattern::StartsWith(lit) => self.run_like_prefilter::<IGNORE_ASCII_CASE>(
                &LikePreFilter::StartsWith(lit),
                selection_mask,
                output_bitmap,
            ),
            LikePattern::EndsWith(lit) => self.run_like_prefilter::<IGNORE_ASCII_CASE>(
                &LikePreFilter::EndsWith(lit),
                selection_mask,
                output_bitmap,
            ),
            LikePattern::Contains(lit) => self.run_like_prefilter::<IGNORE_ASCII_CASE>(
                &LikePreFilter::Contains(lit),
                selection_mask,
                output_bitmap,
            ),
            LikePattern::Complex(prefilters) => self.filter_like_complex::<IGNORE_ASCII_CASE>(
                pattern,
                &prefilters,
                selection_mask,
                output_bitmap,
            ),
        }
    }

    fn filter_like_verify<const IGNORE_ASCII_CASE: bool>(
        &self,
        pattern: &[u8],
        active_rows: crate::util::bitmap::ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        if let Some(lit_segs) = LiteralSegments::try_from_pattern(pattern) {
            let min_len = u64_to_usize(lit_segs.min_len);
            let matchers: Vec<PreparedSubstring<'_, IGNORE_ASCII_CASE>> = lit_segs
                .segments
                .iter()
                .map(|seg| PreparedSubstring::<IGNORE_ASCII_CASE>::new(seg))
                .collect();
            self.filter_predicate_rows(active_rows, min_len, output_bitmap, |row| {
                match_literal_segments(
                    row,
                    lit_segs.anchored_start,
                    lit_segs.anchored_end,
                    &matchers,
                )
            });
        } else {
            let (tokens, min_len) = tokenize_like(pattern);
            self.filter_predicate_rows(active_rows, min_len, output_bitmap, |row| {
                like_tokens_match::<IGNORE_ASCII_CASE>(row, &tokens)
            });
        }
    }

    fn filter_like_complex<const IGNORE_ASCII_CASE: bool>(
        &self,
        pattern: &[u8],
        prefilters: &[LikePreFilter],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if matches!(self.data, BlockData::WholeDictionary { .. }) || prefilters.is_empty() {
            if let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? {
                self.filter_like_verify::<IGNORE_ASCII_CASE>(pattern, active_rows, output_bitmap);
            }
            return Ok(());
        }

        let mut candidates = Vec::new();
        let mut next = Vec::new();
        for (stage, prefilter) in prefilters
            .iter()
            .take(LIKE_PREFILTER_STAGES_MAX)
            .enumerate()
        {
            let (mask, target) = if stage == 0 {
                (selection_mask, &mut candidates)
            } else {
                (Some(candidates.as_slice()), &mut next)
            };
            self.run_like_prefilter::<IGNORE_ASCII_CASE>(prefilter, mask, target)?;
            if target.iter().all(|&word| word == 0) {
                init_bitmap(output_bitmap, self.row_count as usize);
                return Ok(());
            }
            if stage > 0 {
                std::mem::swap(&mut candidates, &mut next);
            }
        }

        if let Some(active_rows) = self.begin_filter(Some(candidates.as_slice()), output_bitmap)? {
            self.filter_like_verify::<IGNORE_ASCII_CASE>(pattern, active_rows, output_bitmap);
        }
        Ok(())
    }

    fn run_like_prefilter<const IGNORE_ASCII_CASE: bool>(
        &self,
        prefilter: &LikePreFilter,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        if IGNORE_ASCII_CASE {
            match prefilter {
                LikePreFilter::StartsWith(lit) => self.filter_starts_with_ignore_ascii_case_impl(
                    lit,
                    selection_mask,
                    output_bitmap,
                ),
                LikePreFilter::EndsWith(lit) => {
                    self.filter_ends_with_ignore_ascii_case_impl(lit, selection_mask, output_bitmap)
                }
                LikePreFilter::Contains(lit) => {
                    self.filter_contains_ignore_ascii_case_impl(lit, selection_mask, output_bitmap)
                }
            }
        } else {
            match prefilter {
                LikePreFilter::StartsWith(lit) => {
                    self.filter_starts_with_impl(lit, selection_mask, output_bitmap)
                }
                LikePreFilter::EndsWith(lit) => {
                    self.filter_ends_with_impl(lit, selection_mask, output_bitmap)
                }
                LikePreFilter::Contains(lit) => {
                    self.filter_contains_impl(lit, selection_mask, output_bitmap)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnchorMode, DecodeOptions, EncodeInput, FrseBlockRef, FrseCodec};

    fn encode_opt(rows: &[Option<&[u8]>]) -> FrseBlock {
        let mut validity = vec![0u8; rows.len().div_ceil(8)];
        let slices: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| match row {
                Some(bytes) => {
                    validity[i / 8] |= 1u8 << (i % 8);
                    *bytes
                }
                None => b"",
            })
            .collect();
        let input = if rows.iter().any(Option::is_none) {
            EncodeInput::slices(&slices).with_validity(&validity)
        } else {
            EncodeInput::slices(&slices)
        };
        FrseCodec::default().encode_with(input).expect("encode")
    }

    fn expected_bitmap(
        rows: &[Option<&[u8]>],
        mask: Option<&[u64]>,
        pattern: &[u8],
        ignore_ascii_case: bool,
    ) -> Vec<u64> {
        let (tokens, _) = tokenize_like(pattern);
        let mut out = vec![0u64; rows.len().div_ceil(64)];
        for (i, row) in rows.iter().enumerate() {
            if mask.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0)
                && row.is_some_and(|bytes| {
                    if ignore_ascii_case {
                        like_tokens_match::<true>(bytes, &tokens)
                    } else {
                        like_tokens_match::<false>(bytes, &tokens)
                    }
                })
            {
                out[i / 64] |= 1u64 << (i % 64);
            }
        }
        out
    }

    #[test]
    fn pattern_parse_direct_multi_segment_and_escapes() {
        assert_eq!(LikePattern::parse(b""), LikePattern::Equals(vec![]));
        assert_eq!(LikePattern::parse(b"%"), LikePattern::Any);
        assert_eq!(LikePattern::parse(b"%%%"), LikePattern::Any);
        assert_eq!(LikePattern::parse(b"_"), LikePattern::Complex(vec![]));
        assert_eq!(LikePattern::parse(b"%_%"), LikePattern::Complex(vec![]));
        assert_eq!(
            LikePattern::parse(b"abc"),
            LikePattern::Equals(b"abc".to_vec())
        );
        assert_eq!(
            LikePattern::parse(b"abc%"),
            LikePattern::StartsWith(b"abc".to_vec())
        );
        assert_eq!(
            LikePattern::parse(b"%abc"),
            LikePattern::EndsWith(b"abc".to_vec())
        );
        assert_eq!(
            LikePattern::parse(b"%abc%"),
            LikePattern::Contains(b"abc".to_vec())
        );
        assert_eq!(
            LikePattern::parse(b"%special%requests%"),
            LikePattern::Complex(vec![
                LikePreFilter::Contains(b"requests".to_vec()),
                LikePreFilter::Contains(b"special".to_vec()),
            ])
        );
        assert_eq!(
            LikePattern::parse(b"pre%x%middle%suf"),
            LikePattern::Complex(vec![
                LikePreFilter::StartsWith(b"pre".to_vec()),
                LikePreFilter::EndsWith(b"suf".to_vec()),
                LikePreFilter::Contains(b"middle".to_vec()),
                LikePreFilter::Contains(b"x".to_vec()),
            ])
        );
        assert_eq!(
            LikePattern::parse(b"%foo%foo%"),
            LikePattern::Complex(vec![LikePreFilter::Contains(b"foo".to_vec())])
        );
        assert_eq!(
            LikePattern::parse(b"foo%foo%"),
            LikePattern::Complex(vec![LikePreFilter::StartsWith(b"foo".to_vec())])
        );
        assert_eq!(
            LikePattern::parse(b"foo%foo"),
            LikePattern::Complex(vec![
                LikePreFilter::StartsWith(b"foo".to_vec()),
                LikePreFilter::EndsWith(b"foo".to_vec()),
            ])
        );
        assert_eq!(
            LikePattern::parse(br"%100\%\_done\%"),
            LikePattern::EndsWith(b"100%_done%".to_vec())
        );
        assert_eq!(
            LikePattern::parse(br"trail\"),
            LikePattern::Equals(br"trail\".to_vec())
        );
        assert_eq!(
            LikePattern::parse(br"%a\\b%c%"),
            LikePattern::Complex(vec![
                LikePreFilter::Contains(br"a\b".to_vec()),
                LikePreFilter::Contains(b"c".to_vec()),
            ])
        );
    }

    #[test]
    fn underscore_utf8_and_invalid_bytes() {
        let check = |haystack: &[u8], pattern: &[u8], expected: bool| {
            let (tokens, _) = tokenize_like(pattern);
            assert_eq!(
                like_tokens_match::<false>(haystack, &tokens),
                expected,
                "haystack={haystack:?} pattern={pattern:?}"
            );
        };
        // Multi-byte UTF-8 characters each count as a single `_`.
        check("é".as_bytes(), b"_", true);
        check("é".as_bytes(), b"__", false);
        check("€".as_bytes(), b"_", true);
        check("€".as_bytes(), b"%_", true);
        check("€".as_bytes(), b"%__", false);
        check("🦀".as_bytes(), b"_", true);
        check("🦀".as_bytes(), b"__", false);
        check("a🦀b".as_bytes(), b"a_b", true);
        check("a🦀b".as_bytes(), b"a__b", false);
        check("café".as_bytes(), b"caf_", true);
        check("café".as_bytes(), b"%_f_", true);
        // Invalid UTF-8 bytes fall back to 1 byte per `_`.
        check(&[0xFF, 0xFE], b"__", true);
        check(&[0xFF, 0xFE], b"_", false);
        check(&[b'a', 0xFF, b'b'], b"a_b", true);
        // Overlapping prefix/suffix must not double-count bytes.
        check(b"foo", b"foo%foo", false);
        check(b"foofoo", b"foo%foo", true);
        check(b"fooxfoo", b"foo%foo", true);
    }

    #[test]
    fn pathological_pattern_runs_in_linear_time() {
        // 40 `%a` segments followed by `%b` against 512 `'a'`s would be O(2^40) with naive
        // backtracking; two-pointer matching finishes in microseconds.
        let mut pattern = Vec::new();
        for _ in 0..40 {
            pattern.extend_from_slice(b"%a");
        }
        pattern.extend_from_slice(b"%b");
        let haystack = vec![b'a'; 512];
        let (tokens, _) = tokenize_like(&pattern);
        assert!(!like_tokens_match::<false>(&haystack, &tokens));

        let mut matching = haystack.clone();
        matching.push(b'b');
        assert!(like_tokens_match::<false>(&matching, &tokens));
    }

    fn verify_block_like_patterns(
        block: &FrseBlock,
        rows: &[Option<&[u8]>],
        patterns: &[&[u8]],
        masks: &[Option<&[u64]>],
    ) {
        let wire = block.to_bytes();
        let block_ref =
            FrseBlockRef::from_bytes_trusted(&wire, &DecodeOptions::default()).expect("ref");
        let mut actual = Vec::new();
        for &pat in patterns {
            for &mask in masks {
                for ci in [false, true] {
                    let mut filter = block.filter();
                    if let Some(m) = mask {
                        filter = filter.with_selection_mask(m);
                    }
                    if ci {
                        filter
                            .like_ignore_ascii_case(pat, &mut actual)
                            .expect("ilike");
                    } else {
                        filter.like(pat, &mut actual).expect("like");
                    }
                    let want = expected_bitmap(rows, mask, pat, ci);
                    assert_eq!(
                        actual,
                        want,
                        "pat={pat:?} ci={ci} mode={:?}",
                        block.anchor_mode()
                    );
                    if !ci && mask.is_none() && want.iter().any(|&w| w != 0) {
                        assert!(
                            block.might_contain_like(pat),
                            "FrseBlock false negative for {pat:?}"
                        );
                        assert!(
                            block_ref.might_contain_like(pat),
                            "FrseBlockRef false negative for {pat:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn block_like_filters_whole_dict_and_framed_with_nulls_and_masks() {
        let dict_pool: &[Option<&[u8]>] = &[
            Some(b"alpha_100%_beta"),
            Some(b"ALPHA_100%_BETA"),
            Some(b"foo"),
            Some(b"foofoo"),
            Some("café-1".as_bytes()),
            Some("CAFÉ-2".as_bytes()),
            Some(b"pre-mid-suf"),
            Some(b""),
            None,
        ];
        let dict_rows: Vec<Option<&[u8]>> =
            (0..180).map(|i| dict_pool[i % dict_pool.len()]).collect();
        let dict_block = encode_opt(&dict_rows);
        assert_eq!(dict_block.anchor_mode(), AnchorMode::WholeDictionary);

        let framed_owned: Vec<Option<Vec<u8>>> = (0..180usize)
            .map(|i| {
                (i % 13 != 0).then(|| match i % 5 {
                    0 => format!("https://Shop-{i:04}.Example.Com/special/item/requests-{i:03}")
                        .into_bytes(),
                    1 => format!("https://Shop-{i:04}.Example.Com/100%_done\\tail-{i:03}")
                        .into_bytes(),
                    2 => format!("café-{i:04}-🦀-end").into_bytes(),
                    3 => format!("foo-{i:04}").into_bytes(),
                    _ => format!("pre-{i:04}-middle-suf").into_bytes(),
                })
            })
            .collect();
        let framed_rows: Vec<Option<&[u8]>> = framed_owned.iter().map(|r| r.as_deref()).collect();
        let framed_block = encode_opt(&framed_rows);
        assert_ne!(framed_block.anchor_mode(), AnchorMode::WholeDictionary);

        let mut sparse_mask = vec![0u64; 180usize.div_ceil(64)];
        for i in (0..180).step_by(3) {
            sparse_mask[i / 64] |= 1u64 << (i % 64);
        }
        let zero_mask = vec![0u64; 180usize.div_ceil(64)];
        let masks = [
            None,
            Some(sparse_mask.as_slice()),
            Some(zero_mask.as_slice()),
        ];
        let patterns: &[&[u8]] = &[
            b"",
            b"%",
            b"%%%",
            b"_",
            b"%_%",
            b"foo",
            b"foo%",
            b"%suf",
            b"%special%",
            b"%special%requests%",
            b"pre%middle%suf",
            b"foo%foo",
            br"%100\%\_%",
            br"%done\\tail%",
            b"caf_-_",
            b"caf_-%-_-end",
            b"%NEVER_MATCHES%",
        ];

        verify_block_like_patterns(&dict_block, &dict_rows, patterns, &masks);
        verify_block_like_patterns(&framed_block, &framed_rows, patterns, &masks);
    }

    #[test]
    fn might_contain_like_prunes_block_and_block_ref() {
        // Hex-only Direct+Nibble16 block so both FrseBlock and FrseBlockRef can prune on alphabet.
        let owned: Vec<String> = (0u64..64)
            .map(|i| format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();
        let rows: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
        let block = FrseCodec::default().encode(&rows).expect("encode");
        let wire = block.to_bytes();
        let block_ref =
            FrseBlockRef::from_bytes_trusted(&wire, &DecodeOptions::default()).expect("ref");

        assert!(block.might_contain_like(b"%"));
        assert!(block_ref.might_contain_like(b"%"));
        assert!(block.might_contain_like(b"_"));
        assert!(block_ref.might_contain_like(b"_"));
        assert!(block.might_contain_like(b"0000%"));
        assert!(block_ref.might_contain_like(b"0000%"));

        // Non-hex characters must be pruned by both FrseBlock and FrseBlockRef.
        for pruned in [
            b"zzz".as_slice(),
            b"zzz%",
            b"%zzz",
            b"%zzz%",
            b"0000%zzz%",
            b"%00%zzz%ff%",
        ] {
            assert!(
                !block.might_contain_like(pruned),
                "block should prune {pruned:?}"
            );
            assert!(
                !block_ref.might_contain_like(pruned),
                "block_ref should prune {pruned:?}"
            );
        }

        // All-NULL block must prune every LIKE pattern, including `%` and `_`.
        let null_rows = [b"".as_slice(); 8];
        let all_null = FrseCodec::default()
            .encode_with(EncodeInput::slices(&null_rows).with_validity(&[0u8]))
            .expect("all null");
        let null_wire = all_null.to_bytes();
        let null_ref =
            FrseBlockRef::from_bytes_trusted(&null_wire, &DecodeOptions::default()).expect("ref");
        for pat in [b"%".as_slice(), b"_", b"", b"a%b"] {
            assert!(!all_null.might_contain_like(pat));
            assert!(!null_ref.might_contain_like(pat));
        }
    }

    #[test]
    fn like_percent_uses_byte_stride_consistently_with_ends_with() {
        let rows = ["aé".as_bytes()];
        let block = FrseCodec::default().encode(&rows).expect("encode");

        let mut complex = Vec::new();
        block
            .filter()
            .like(&[b'a', b'%', 0xA9], &mut complex)
            .expect("like complex");
        let mut ends_with = Vec::new();
        block
            .filter()
            .like(&[b'%', 0xA9], &mut ends_with)
            .expect("like ends_with");

        assert_eq!(complex, vec![1u64]);
        assert_eq!(complex, ends_with);
    }

    #[test]
    fn complex_like_linear_time_on_adversarial_repeating_segments() {
        // Row 0 misses the middle segment `a^1000 + c`; row 1 matches.
        let mut miss_row = Vec::with_capacity(4_002);
        miss_row.push(b'x');
        miss_row.resize(4_001, b'a');
        miss_row.push(b'y');

        let mut hit_row = Vec::with_capacity(4_003);
        hit_row.push(b'x');
        hit_row.resize(2_001, b'a');
        hit_row.push(b'c');
        hit_row.resize(4_002, b'a');
        hit_row.push(b'y');

        let rows = [miss_row.as_slice(), hit_row.as_slice()];
        let block = FrseCodec::default().encode(&rows).expect("encode");

        let mut pattern = Vec::with_capacity(1_006);
        pattern.extend_from_slice(b"x%");
        pattern.resize(1_002, b'a');
        pattern.extend_from_slice(b"c%y");

        let mut bitmap = Vec::new();
        block.filter().like(&pattern, &mut bitmap).expect("like");
        assert_eq!(bitmap, vec![0b10u64]);

        let mut upper_pattern = pattern.clone();
        for b in &mut upper_pattern {
            *b = b.to_ascii_uppercase();
        }
        block
            .filter()
            .like_ignore_ascii_case(&upper_pattern, &mut bitmap)
            .expect("ilike");
        assert_eq!(bitmap, vec![0b10u64]);
    }

    #[test]
    fn like_percent_backtracking_does_not_split_multibyte_utf8() {
        // "€ab" has 3 UTF-8 characters (5 bytes); "%__a_" requires >= 4 characters.
        let rows = ["€ab".as_bytes(), "€xab".as_bytes()];
        let block = FrseCodec::default().encode(&rows).expect("encode");

        let mut bitmap = Vec::new();
        block.filter().like(b"%__a_", &mut bitmap).expect("like");
        assert_eq!(bitmap, vec![0b10u64]);

        block
            .filter()
            .like_ignore_ascii_case(b"%__A_", &mut bitmap)
            .expect("ilike");
        assert_eq!(bitmap, vec![0b10u64]);
    }
}
