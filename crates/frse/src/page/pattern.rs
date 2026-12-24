//! Compressed-domain SQL `LIKE` / `ILIKE` parsing, block-level pruning, multi-segment pre-filter
//! chaining, and exact non-backtracking candidate verification.

use std::cmp::Reverse;
use std::ops::ControlFlow;

use fearless_simd::Simd;
#[cfg(test)]
use fearless_simd::{Level, dispatch};

use crate::util::bytes::{PreparedSubstring, SimdSubstringScanner, slices_eq_case};
use crate::util::{narrow, u64_to_usize};

/// Necessary literal condition extracted from a complex SQL `LIKE` pattern.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum LikePreFilter {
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
pub(super) enum LikePattern {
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
    /// `prefix%suffix` (no `_`, single `%` separating two non-empty literals; zero-decode).
    StartsAndEnds(Vec<u8>, Vec<u8>),
    /// Pure `_` / `%` wildcard length predicate (`exact = true` when no `%` is present). On
    /// all-ASCII pages every UTF-8 character is 1 byte so this evaluates purely on `ROW_LENS`.
    CharLen { min: u64, exact: bool },
    /// Multi-wildcard or `_` pattern with zero or more ordered necessary literal pre-filters.
    Complex(Vec<LikePreFilter>),
}

#[derive(Clone, Copy)]
enum LikePart<'a> {
    Lit {
        bytes: &'a [u8],
        is_leading: bool,
        is_only: bool,
    },
    Percent,
    Underscore,
}

#[inline]
fn unescape_like_segment<'a>(
    raw: &'a [u8],
    has_escape: bool,
    scratch: &'a mut Vec<u8>,
) -> &'a [u8] {
    if !has_escape {
        return raw;
    }
    scratch.clear();
    scratch.reserve(raw.len());
    let mut it = raw.iter().copied();
    while let Some(b) = it.next() {
        scratch.push(if b == b'\\' {
            it.next().unwrap_or(b'\\')
        } else {
            b
        });
    }
    scratch.as_slice()
}

/// Streaming SQL `LIKE` parser (`%`, `_`, `\`; trailing `\` is literal).
#[inline]
fn scan_like_pattern(
    pattern: &[u8],
    mut visit: impl FnMut(LikePart<'_>) -> ControlFlow<bool>,
) -> bool {
    let mut scratch = Vec::new();
    let (mut i, mut seg_start, mut seg_esc, mut saw_wc, len) =
        (0usize, 0usize, false, false, pattern.len());
    while i < len {
        match pattern[i] {
            b'%' | b'_' => {
                if seg_start < i {
                    let bytes =
                        unescape_like_segment(&pattern[seg_start..i], seg_esc, &mut scratch);
                    if let ControlFlow::Break(v) = visit(LikePart::Lit {
                        bytes,
                        is_leading: !saw_wc,
                        is_only: false,
                    }) {
                        return v;
                    }
                }
                let kind = if pattern[i] == b'%' {
                    LikePart::Percent
                } else {
                    LikePart::Underscore
                };
                if let ControlFlow::Break(v) = visit(kind) {
                    return v;
                }
                (saw_wc, i, seg_start, seg_esc) = (true, i + 1, i + 1, false);
            }
            b'\\' => (seg_esc, i) = (true, (i + 2).min(len)),
            _ => i += 1,
        }
    }
    if seg_start < len {
        let bytes = unescape_like_segment(&pattern[seg_start..], seg_esc, &mut scratch);
        if let ControlFlow::Break(v) = visit(LikePart::Lit {
            bytes,
            is_leading: !saw_wc,
            is_only: !saw_wc,
        }) {
            return v;
        }
    }
    true
}

impl LikePattern {
    /// Parse `pattern` under SQL `LIKE` semantics (`%` matches 0+ characters/bytes, `_` matches
    /// 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte; trailing `\` is literal).
    pub(super) fn parse(pattern: &[u8]) -> Self {
        let mut segments: Vec<Vec<u8>> = Vec::new();
        let (mut underscores, mut saw_pct, mut saw_wc, mut leading_wc, mut trailing_wc) =
            (0usize, false, false, false, false);
        let _ = scan_like_pattern(pattern, |part| {
            match part {
                LikePart::Lit { bytes, .. } => {
                    trailing_wc = false;
                    segments.push(bytes.to_vec());
                }
                LikePart::Percent | LikePart::Underscore => {
                    if matches!(part, LikePart::Underscore) {
                        underscores += 1
                    } else {
                        saw_pct = true
                    }
                    leading_wc |= !saw_wc && segments.is_empty();
                    (saw_wc, trailing_wc) = (true, true);
                }
            }
            ControlFlow::Continue(())
        });
        if underscores == 0 {
            return classify_percent_only(segments, saw_wc, leading_wc, trailing_wc);
        }
        if segments.is_empty() {
            return Self::CharLen {
                min: narrow(underscores),
                exact: !saw_pct,
            };
        }
        Self::Complex(build_prefilters(segments, leading_wc, trailing_wc))
    }
}

/// Byte-length lower bound derived from a wildcard SQL `LIKE` pattern (sound for both UTF-8 and
/// arbitrary bytes because every `_` consumes at least 1 byte).
#[derive(Debug, Clone, Copy)]
pub(super) struct LikeLenBounds {
    pub(super) min_bytes: u64,
    pub(super) saw_percent: bool,
}

/// Zero-allocation SQL `LIKE` pruning evaluator.
#[inline]
pub(super) fn eval_like_prune(
    pattern: &[u8],
    mut exact: impl FnMut(&[u8]) -> bool,
    mut term: impl FnMut(&[u8], bool) -> bool,
    mut len_ok: impl FnMut(LikeLenBounds) -> bool,
) -> bool {
    let (mut saw_wc, mut saw_pct, mut min_bytes) = (false, false, 0usize);
    let ok = scan_like_pattern(pattern, |part| match part {
        LikePart::Lit {
            bytes,
            is_leading,
            is_only,
        } => {
            if is_only {
                return ControlFlow::Break(exact(bytes));
            }
            min_bytes += bytes.len();
            if term(bytes, is_leading) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(false)
            }
        }
        LikePart::Percent => {
            (saw_wc, saw_pct) = (true, true);
            ControlFlow::Continue(())
        }
        LikePart::Underscore => {
            (saw_wc, min_bytes) = (true, min_bytes + 1);
            ControlFlow::Continue(())
        }
    });
    if !ok {
        return false;
    }
    if !saw_wc {
        return exact(b"");
    }
    len_ok(LikeLenBounds {
        min_bytes: min_bytes as u64,
        saw_percent: saw_pct,
    })
}

/// Classify an underscore-free SQL `LIKE` pattern into direct fast paths or `Complex`.
fn classify_percent_only(
    segments: Vec<Vec<u8>>,
    saw_wildcard: bool,
    leading_wildcard: bool,
    trailing_wildcard: bool,
) -> LikePattern {
    if !saw_wildcard {
        return LikePattern::Equals(segments.into_iter().next().unwrap_or_default());
    }
    let mut it = segments.into_iter();
    match it.len() {
        0 => LikePattern::Any,
        1 => {
            let lit = it.next().expect("len == 1");
            match (leading_wildcard, trailing_wildcard) {
                (false, true) => LikePattern::StartsWith(lit),
                (true, false) => LikePattern::EndsWith(lit),
                (true, true) => LikePattern::Contains(lit),
                (false, false) => LikePattern::Equals(lit),
            }
        }
        2 if !leading_wildcard && !trailing_wildcard => {
            LikePattern::StartsAndEnds(it.next().expect("len == 2"), it.next().expect("len == 2"))
        }
        _ => LikePattern::Complex(build_prefilters(
            it.collect(),
            leading_wildcard,
            trailing_wildcard,
        )),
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
    let (mut tokens, mut min_len) = (Vec::with_capacity(pattern.len()), 0usize);
    let _ = scan_like_pattern(pattern, |part| {
        match part {
            LikePart::Percent => {
                if tokens.last() != Some(&LikeToken::AnySeq) {
                    tokens.push(LikeToken::AnySeq);
                }
            }
            LikePart::Underscore => {
                tokens.push(LikeToken::AnyChar);
                min_len += 1;
            }
            LikePart::Lit { bytes, .. } => {
                tokens.extend(bytes.iter().copied().map(LikeToken::Byte));
                min_len += bytes.len();
            }
        }
        std::ops::ControlFlow::Continue(())
    });
    (tokens, min_len)
}

/// Cold UTF-8 multibyte character width check for `next_char_len`.
#[cold]
#[inline(never)]
fn next_multibyte_char_len(bytes: &[u8]) -> usize {
    let width = match bytes[0] {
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

/// Byte width of the next UTF-8 character in non-empty `bytes`, or `1` if invalid UTF-8.
#[inline(always)]
fn next_char_len(bytes: &[u8]) -> usize {
    if bytes[0] < 0x80 {
        return 1;
    }
    next_multibyte_char_len(bytes)
}

#[inline(always)]
fn find_next_like_byte<const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    from: usize,
    expected: u8,
) -> Option<usize> {
    haystack[from..]
        .iter()
        .position(|&b| {
            if IGNORE_ASCII_CASE {
                b.eq_ignore_ascii_case(&expected)
            } else {
                b == expected
            }
        })
        .map(|off| from + off)
}

/// Exact non-backtracking two-pointer SQL `LIKE` matcher (`O(|haystack| * |tokens|)` worst-case
/// time, `O(1)` stack space, never exponential on `%a%a%a...%b`). Used for `_`-containing patterns
/// on non-ASCII pages; underscore-free and all-ASCII patterns use linear-time [`LikeSegments`].
fn like_tokens_match<const IGNORE_ASCII_CASE: bool>(haystack: &[u8], tokens: &[LikeToken]) -> bool {
    let mut haystack_idx = 0usize;
    let mut tok_idx = 0usize;
    let mut star_tok_idx: Option<usize> = None;
    let mut star_haystack_idx = 0usize;

    while haystack_idx < haystack.len() {
        if tok_idx < tokens.len() {
            match tokens[tok_idx] {
                LikeToken::AnySeq => {
                    if tok_idx + 1 == tokens.len() {
                        return true;
                    }
                    star_tok_idx = Some(tok_idx);
                    star_haystack_idx = haystack_idx;
                    tok_idx += 1;
                    continue;
                }
                LikeToken::AnyChar => {
                    haystack_idx += next_char_len(&haystack[haystack_idx..]);
                    tok_idx += 1;
                    continue;
                }
                LikeToken::Byte(expected) => {
                    let matched = if IGNORE_ASCII_CASE {
                        haystack[haystack_idx].eq_ignore_ascii_case(&expected)
                    } else {
                        haystack[haystack_idx] == expected
                    };
                    if matched {
                        haystack_idx += 1;
                        tok_idx += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(star_pos) = star_tok_idx {
            // Advance `%` by full UTF-8 characters when `_` immediately follows so `%_` never
            // splits a multi-byte character into continuation bytes; when a literal byte follows,
            // skip directly to the next matching byte instead of re-entering the token match.
            match tokens.get(star_pos + 1) {
                Some(&LikeToken::AnyChar) => {
                    star_haystack_idx += next_char_len(&haystack[star_haystack_idx..]);
                    haystack_idx = star_haystack_idx;
                    tok_idx = star_pos + 1;
                }
                Some(&LikeToken::Byte(expected)) => {
                    let Some(next) = find_next_like_byte::<IGNORE_ASCII_CASE>(
                        haystack,
                        star_haystack_idx + 1,
                        expected,
                    ) else {
                        return false;
                    };
                    star_haystack_idx = next;
                    haystack_idx = next + 1;
                    tok_idx = star_pos + 2;
                }
                _ => {
                    star_haystack_idx += 1;
                    haystack_idx = star_haystack_idx;
                    tok_idx = star_pos + 1;
                }
            }
        } else {
            return false;
        }
    }

    while tok_idx < tokens.len() && tokens[tok_idx] == LikeToken::AnySeq {
        tok_idx += 1;
    }
    tok_idx == tokens.len()
}

/// One `%`-delimited segment with optional leading/trailing single-byte `_` wildcards (`lead`,
/// contiguous `lit`, `trail`). Valid whenever `!has_any_char` or `is_ascii == true`.
struct ContigSeg {
    lead: u32,
    lit: Vec<u8>,
    trail: u32,
}

impl ContigSeg {
    fn parse(part: &[LikeToken]) -> Option<Self> {
        let lead = part
            .iter()
            .take_while(|&&t| t == LikeToken::AnyChar)
            .count();
        let trail = part[lead..]
            .iter()
            .rev()
            .take_while(|&&t| t == LikeToken::AnyChar)
            .count();
        let mut lit = Vec::with_capacity(part.len() - lead - trail);
        for &tok in &part[lead..part.len() - trail] {
            let LikeToken::Byte(b) = tok else {
                return None;
            };
            lit.push(b);
        }
        Some(Self {
            lead: narrow(lead),
            lit,
            trail: narrow(trail),
        })
    }

    #[inline(always)]
    fn total_len(&self) -> usize {
        self.lead as usize + self.lit.len() + self.trail as usize
    }
}

enum CompiledLikeInner {
    /// `%`-separated segments with contiguous literals and optional leading/trailing `_` on ASCII
    /// pages (linear time via SIMD substring search).
    Literals {
        prefix: Option<ContigSeg>,
        suffix: Option<ContigSeg>,
        require_end: bool,
        middle: Vec<ContigSeg>,
    },
    /// General two-pointer token matcher for non-ASCII or interior-`_` patterns, with an optional
    /// SIMD jump to the leading literal after an initial `%`.
    Tokens {
        tokens: Vec<LikeToken>,
        lead_lit: Option<(Vec<u8>, bool)>,
    },
}

/// Result of simplifying a complex SQL `LIKE` pattern against a page's non-empty ASCII `const_prefix`.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ConstPrefixLikeOutcome {
    /// No row on the page can match (even if empty rows are present).
    NoMatch,
    /// Exactly the rows of byte length `exact` match.
    ExactLen(u32),
    /// Every non-empty valid row matches.
    AllNonEmpty,
    /// Equivalent to `ends_with(suffix)` intersected with `len >= prefix_len + suffix.len()`.
    EndsWith { prefix_len: u32, suffix: Vec<u8> },
    /// Cannot simplify into a single prefix/suffix/length primitive.
    Continue,
}

#[inline(always)]
fn like_token_matches_byte<const IGNORE_ASCII_CASE: bool>(tok: LikeToken, actual: u8) -> bool {
    match tok {
        LikeToken::AnyChar => true,
        LikeToken::Byte(b) => {
            if IGNORE_ASCII_CASE {
                actual.eq_ignore_ascii_case(&b)
            } else {
                actual == b
            }
        }
        LikeToken::AnySeq => false,
    }
}

/// Try to collapse a `LikePattern::Complex` pattern against a non-empty `const_prefix` on an
/// all-ASCII page (where every `_` matches exactly 1 byte).
pub(super) fn simplify_like_const_prefix<const IGNORE_ASCII_CASE: bool>(
    pattern: &[u8],
    cp: &[u8],
) -> ConstPrefixLikeOutcome {
    if cp.is_empty() {
        return ConstPrefixLikeOutcome::Continue;
    }
    let (tokens, _) = tokenize_like(pattern);
    let lead_len = tokens
        .iter()
        .take_while(|&&t| t != LikeToken::AnySeq)
        .count();
    if lead_len == 0 {
        return ConstPrefixLikeOutcome::Continue;
    }
    // Every non-empty row starts with `cp`, and `lead_len > 0` rejects empty rows.
    let cmp_len = lead_len.min(cp.len());
    if !tokens[..cmp_len]
        .iter()
        .zip(&cp[..cmp_len])
        .all(|(&tok, &b)| like_token_matches_byte::<IGNORE_ASCII_CASE>(tok, b))
    {
        return ConstPrefixLikeOutcome::NoMatch;
    }
    if lead_len == tokens.len() {
        return if lead_len == cp.len() {
            u32::try_from(cp.len()).map_or(
                ConstPrefixLikeOutcome::Continue,
                ConstPrefixLikeOutcome::ExactLen,
            )
        } else if lead_len < cp.len() {
            ConstPrefixLikeOutcome::NoMatch
        } else {
            ConstPrefixLikeOutcome::Continue
        };
    }
    if lead_len > cp.len() {
        return ConstPrefixLikeOutcome::Continue;
    }
    // `tokens[..lead_len]` matched `cp[..lead_len]` and `tokens[lead_len] == AnySeq`.
    let tail = &tokens[lead_len + 1..];
    if tail.is_empty() {
        return ConstPrefixLikeOutcome::AllNonEmpty;
    }
    let mut suffix = Vec::with_capacity(tail.len());
    for &tok in tail {
        let LikeToken::Byte(b) = tok else {
            return ConstPrefixLikeOutcome::Continue;
        };
        suffix.push(b);
    }
    ConstPrefixLikeOutcome::EndsWith {
        prefix_len: narrow(lead_len),
        suffix,
    }
}

/// Reusable compiled SQL `LIKE` / `ILIKE` matcher for exact row verification.
pub(super) struct CompiledLikeMatcher<const IGNORE_ASCII_CASE: bool> {
    inner: CompiledLikeInner,
    min_len: u64,
}

/// Pre-splatted SIMD matcher for [`CompiledLikeMatcher`], hoisted once outside a page row loop
/// so neither `Level::new()` dispatch nor needle register splatting happens per row.
pub(super) struct SimdLikeMatcher<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    inner: SimdLikeMatcherInner<'a, S, IGNORE_ASCII_CASE>,
    min_len: u64,
}

enum SimdLikeMatcherInner<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    Literals {
        prefix: Option<&'a ContigSeg>,
        suffix: Option<&'a ContigSeg>,
        require_end: bool,
        middle: Vec<(
            Option<SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE>>,
            u32,
            u32,
            u32,
        )>,
    },
    Tokens {
        tokens: &'a [LikeToken],
        lead_lit: Option<(
            &'a [u8],
            SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE>,
            bool,
        )>,
    },
}

#[inline(always)]
fn match_tokens_with_lead_lit<S: Simd, const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    tokens: &[LikeToken],
    (lit, scanner, rest_has_anyseq): (&[u8], &SimdSubstringScanner<'_, S, IGNORE_ASCII_CASE>, bool),
) -> bool {
    if rest_has_anyseq {
        return scanner
            .find(haystack)
            .is_some_and(|rel| like_tokens_match::<IGNORE_ASCII_CASE>(&haystack[rel..], tokens));
    }
    let rest = &tokens[1 + lit.len()..];
    let mut pos = 0usize;
    while pos + lit.len() <= haystack.len() {
        let Some(rel) = scanner.find(&haystack[pos..]) else {
            return false;
        };
        let after = pos + rel + lit.len();
        if like_tokens_match::<IGNORE_ASCII_CASE>(&haystack[after..], rest) {
            return true;
        }
        pos += rel + 1;
    }
    false
}

impl<S: Simd, const IGNORE_ASCII_CASE: bool> SimdLikeMatcher<'_, S, IGNORE_ASCII_CASE> {
    #[inline]
    #[must_use]
    pub(super) fn matches(&self, haystack: &[u8]) -> bool {
        if haystack.len() < u64_to_usize(self.min_len) {
            return false;
        }
        match &self.inner {
            SimdLikeMatcherInner::Literals {
                prefix,
                suffix,
                require_end,
                middle,
            } => {
                let mut start = 0usize;
                let mut end = haystack.len();
                if let Some(pre) = *prefix {
                    let total = pre.total_len();
                    let lead = pre.lead as usize;
                    if end < total
                        || !slices_eq_case::<IGNORE_ASCII_CASE>(
                            &haystack[lead..lead + pre.lit.len()],
                            &pre.lit,
                        )
                    {
                        return false;
                    }
                    start = total;
                }
                if let Some(suf) = *suffix {
                    let total = suf.total_len();
                    let lit_end = end.saturating_sub(suf.trail as usize);
                    if end - start < total
                        || !slices_eq_case::<IGNORE_ASCII_CASE>(
                            &haystack[lit_end - suf.lit.len()..lit_end],
                            &suf.lit,
                        )
                    {
                        return false;
                    }
                    end -= total;
                } else if *require_end {
                    return start == end;
                }
                for &(ref scanner, lead, lit_len, trail) in middle {
                    let (l, m, t) = (lead as usize, lit_len as usize, trail as usize);
                    if start + l + m + t > end {
                        return false;
                    }
                    if let Some(sc) = scanner {
                        let Some(rel) = sc.find(&haystack[start + l..end - t]) else {
                            return false;
                        };
                        start += l + rel + m + t;
                    } else {
                        start += l + t;
                    }
                }
                true
            }
            SimdLikeMatcherInner::Tokens {
                tokens,
                lead_lit: Some((lit, scanner, rest_has_anyseq)),
            } => match_tokens_with_lead_lit(haystack, tokens, (lit, scanner, *rest_has_anyseq)),
            SimdLikeMatcherInner::Tokens {
                tokens,
                lead_lit: None,
            } => like_tokens_match::<IGNORE_ASCII_CASE>(haystack, tokens),
        }
    }
}

impl<const IGNORE_ASCII_CASE: bool> CompiledLikeMatcher<IGNORE_ASCII_CASE> {
    /// Compile `pattern` once for repeated row matching (`is_ascii` unlocks SIMD matching for
    /// segments with leading/trailing `_` wildcards where every character is 1 byte).
    #[must_use]
    pub(super) fn compile(pattern: &[u8], is_ascii: bool) -> Self {
        let (tokens, min_len) = tokenize_like(pattern);
        let has_any = tokens.contains(&LikeToken::AnyChar);
        let contig: Option<Vec<ContigSeg>> = (!has_any || is_ascii)
            .then(|| {
                tokens
                    .split(|&t| t == LikeToken::AnySeq)
                    .filter(|p| !p.is_empty())
                    .map(ContigSeg::parse)
                    .collect()
            })
            .flatten();
        let inner = match contig {
            Some(mut parts) => {
                let anchored_start = tokens.first() != Some(&LikeToken::AnySeq);
                let anchored_end = tokens.last() != Some(&LikeToken::AnySeq);
                let prefix = (anchored_start && !parts.is_empty()).then(|| parts.remove(0));
                let suffix =
                    (anchored_end && !parts.is_empty()).then(|| parts.pop().expect("non-empty"));
                let require_end = anchored_end && suffix.is_none() && parts.is_empty();
                CompiledLikeInner::Literals {
                    prefix,
                    suffix,
                    require_end,
                    middle: parts,
                }
            }
            None => {
                let lead_lit = if tokens.first() == Some(&LikeToken::AnySeq) {
                    let mut lit = Vec::new();
                    for &tok in &tokens[1..] {
                        let LikeToken::Byte(b) = tok else { break };
                        lit.push(b);
                    }
                    (!lit.is_empty()).then(|| {
                        let rest_has_anyseq = tokens[1 + lit.len()..].contains(&LikeToken::AnySeq);
                        (lit, rest_has_anyseq)
                    })
                } else {
                    None
                };
                CompiledLikeInner::Tokens { tokens, lead_lit }
            }
        };
        Self {
            inner,
            min_len: narrow(min_len),
        }
    }

    /// Minimum decoded byte length required for any row to match this pattern.
    #[inline]
    #[must_use]
    pub(super) fn min_len(&self) -> usize {
        u64_to_usize(self.min_len)
    }

    /// Bind all middle-segment substring scanners to a hoisted SIMD token `simd`.
    #[inline(always)]
    #[must_use]
    pub(super) fn scanner<S: Simd>(&self, simd: S) -> SimdLikeMatcher<'_, S, IGNORE_ASCII_CASE> {
        let inner = match &self.inner {
            CompiledLikeInner::Literals {
                prefix,
                suffix,
                require_end,
                middle,
            } => SimdLikeMatcherInner::Literals {
                prefix: prefix.as_ref(),
                suffix: suffix.as_ref(),
                require_end: *require_end,
                middle: middle
                    .iter()
                    .map(|seg| {
                        let sc = (!seg.lit.is_empty()).then(|| {
                            PreparedSubstring::<IGNORE_ASCII_CASE>::new(&seg.lit).scanner(simd)
                        });
                        (sc, seg.lead, narrow(seg.lit.len()), seg.trail)
                    })
                    .collect(),
            },
            CompiledLikeInner::Tokens { tokens, lead_lit } => SimdLikeMatcherInner::Tokens {
                tokens,
                lead_lit: lead_lit.as_ref().map(|(lit, rest_has_anyseq)| {
                    (
                        lit.as_slice(),
                        PreparedSubstring::<IGNORE_ASCII_CASE>::new(lit).scanner(simd),
                        *rest_has_anyseq,
                    )
                }),
            },
        };
        SimdLikeMatcher {
            inner,
            min_len: self.min_len,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnchorMode, DecodeOptions, EncodeInput, FrseBuf, FrseCodec, FrsePage};

    impl<const IGNORE_ASCII_CASE: bool> CompiledLikeMatcher<IGNORE_ASCII_CASE> {
        #[inline]
        #[must_use]
        fn matches(&self, haystack: &[u8]) -> bool {
            dispatch!(Level::new(), simd => self.scanner(simd).matches(haystack))
        }
    }

    fn encode_opt(rows: &[Option<&[u8]>]) -> FrseBuf<Vec<u8>> {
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
        for (pat, expected) in [
            (b"".as_slice(), LikePattern::Equals(vec![])),
            (b"%", LikePattern::Any),
            (b"%%%", LikePattern::Any),
            (
                b"_",
                LikePattern::CharLen {
                    min: 1,
                    exact: true,
                },
            ),
            (
                b"%_%",
                LikePattern::CharLen {
                    min: 1,
                    exact: false,
                },
            ),
            (b"abc", LikePattern::Equals(b"abc".to_vec())),
            (b"abc%", LikePattern::StartsWith(b"abc".to_vec())),
            (b"%abc", LikePattern::EndsWith(b"abc".to_vec())),
            (b"%abc%", LikePattern::Contains(b"abc".to_vec())),
            (
                b"foo%foo",
                LikePattern::StartsAndEnds(b"foo".to_vec(), b"foo".to_vec()),
            ),
            (
                br"%100\%\_done\%",
                LikePattern::EndsWith(b"100%_done%".to_vec()),
            ),
            (br"trail\", LikePattern::Equals(br"trail\".to_vec())),
        ] {
            assert_eq!(LikePattern::parse(pat), expected);
        }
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

    fn verify_page_like_patterns(
        buf: &FrseBuf<Vec<u8>>,
        rows: &[Option<&[u8]>],
        patterns: &[&[u8]],
        masks: &[Option<&[u64]>],
    ) {
        let page =
            FrsePage::open(buf.as_bytes(), &DecodeOptions::default()).expect("open_untrusted");
        let mut actual = Vec::new();
        for &pat in patterns {
            for &mask in masks {
                for ci in [false, true] {
                    let mut filter = page.filter();
                    if let Some(m) = mask {
                        filter = filter.with_selection_mask(m);
                    }
                    if ci {
                        filter
                            .ignore_ascii_case()
                            .like(pat, &mut actual)
                            .expect("ilike");
                    } else {
                        filter.like(pat, &mut actual).expect("like");
                    }
                    let want = expected_bitmap(rows, mask, pat, ci);
                    assert_eq!(
                        actual,
                        want,
                        "pat={pat:?} ci={ci} mode={:?}",
                        page.anchor_mode()
                    );
                    if !ci && mask.is_none() && want.iter().any(|&w| w != 0) {
                        assert!(
                            page.prune().might_contain_like(pat),
                            "FrsePage false negative for {pat:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn page_like_filters_whole_dict_and_framed_with_nulls_and_masks() {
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
        let dict_buf = encode_opt(&dict_rows);
        assert_eq!(
            dict_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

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
        let framed_buf = encode_opt(&framed_rows);
        assert_ne!(
            framed_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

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

        verify_page_like_patterns(&dict_buf, &dict_rows, patterns, &masks);
        verify_page_like_patterns(&framed_buf, &framed_rows, patterns, &masks);
    }

    #[test]
    fn might_contain_like_prunes_page() {
        // Hex-only Direct+Nibble16 page so PagePruner can prune on alphabet.
        let owned: Vec<String> = (0u64..64)
            .map(|i| format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();
        let rows: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
        let buf = FrseCodec::default().encode(&rows).expect("encode");
        let page = buf.as_page();

        assert!(page.prune().might_contain_like(b"%"));
        assert!(page.prune().might_contain_like(b"_%"));
        assert!(page.prune().might_contain_like(b"________________"));
        assert!(!page.prune().might_contain_like(b"_"));
        assert!(page.prune().might_contain_like(b"0000%"));

        // Non-hex characters must be pruned.
        for pruned in [
            b"zzz".as_slice(),
            b"zzz%",
            b"%zzz",
            b"%zzz%",
            b"0000%zzz%",
            b"%00%zzz%ff%",
        ] {
            assert!(
                !page.prune().might_contain_like(pruned),
                "page should prune {pruned:?}"
            );
        }

        // All-NULL page must prune every LIKE pattern, including `%` and `_`.
        let null_rows = [b"".as_slice(); 8];
        let all_null = FrseCodec::default()
            .encode_with(EncodeInput::slices(&null_rows).with_validity(&[0u8]))
            .expect("all null");
        for pat in [b"%".as_slice(), b"_", b"", b"a%b"] {
            assert!(!all_null.as_page().prune().might_contain_like(pat));
        }
    }

    #[test]
    fn like_percent_uses_byte_stride_consistently_with_ends_with() {
        let rows = ["aé".as_bytes()];
        let buf = FrseCodec::default().encode(&rows).expect("encode");
        let page = buf.as_page();

        let mut complex = Vec::new();
        page.filter()
            .like(&[b'a', b'%', 0xA9], &mut complex)
            .expect("like complex");
        let mut ends_with = Vec::new();
        page.filter()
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
        let buf = FrseCodec::default().encode(&rows).expect("encode");
        let page = buf.as_page();

        let mut pattern = Vec::with_capacity(1_006);
        pattern.extend_from_slice(b"x%");
        pattern.resize(1_002, b'a');
        pattern.extend_from_slice(b"c%y");

        let mut bitmap = Vec::new();
        page.filter().like(&pattern, &mut bitmap).expect("like");
        assert_eq!(bitmap, vec![0b10u64]);

        let mut upper_pattern = pattern.clone();
        for b in &mut upper_pattern {
            *b = b.to_ascii_uppercase();
        }
        page.filter()
            .ignore_ascii_case()
            .like(&upper_pattern, &mut bitmap)
            .expect("ilike");
        assert_eq!(bitmap, vec![0b10u64]);
    }

    #[test]
    fn like_percent_backtracking_does_not_split_multibyte_utf8() {
        // "€ab" has 3 UTF-8 characters (5 bytes); "%__a_" requires >= 4 characters.
        let rows = ["€ab".as_bytes(), "€xab".as_bytes()];
        let buf = FrseCodec::default().encode(&rows).expect("encode");
        let page = buf.as_page();

        let mut bitmap = Vec::new();
        page.filter().like(b"%__a_", &mut bitmap).expect("like");
        assert_eq!(bitmap, vec![0b10u64]);

        page.filter()
            .ignore_ascii_case()
            .like(b"%__A_", &mut bitmap)
            .expect("ilike");
        assert_eq!(bitmap, vec![0b10u64]);
    }

    #[test]
    fn like_percent_continuation_byte_consistent_across_literal_and_underscore_paths() {
        // "éa" = [0xC3, 0xA9, b'a'], "aé" = [b'a', 0xC3, 0xA9], "é" = [0xC3, 0xA9].
        let rows: &[Option<&[u8]>] = &[
            Some("éa".as_bytes()),
            Some("éA".as_bytes()),
            Some("aé".as_bytes()),
            Some("Aé".as_bytes()),
            Some("é".as_bytes()),
        ];
        let buf = encode_opt(rows);
        let page = buf.as_page();

        // Continuation-byte patterns with `%` alone, literal+`%`, and `%`+`_` must agree
        // across `EndsWith`, `LiteralSegments`, `like_tokens_match`, `CompiledLikeMatcher`,
        // `PageFilter::like`, `PagePruner::might_contain_like`, and `expected_bitmap`.
        let patterns: &[&[u8]] = &[
            &[b'%', 0xA9, b'a'],
            &[b'%', 0xA9, b'_'],
            &[b'%', 0xA9, b'_', b'_'],
            &[b'%', 0xA9],
            &[b'a', b'%', 0xA9],
            &[b'_', b'%', 0xA9],
            b"%_",
            b"%__",
            b"%___",
        ];
        verify_page_like_patterns(&buf, rows, patterns, &[None]);

        // Pin exact expected matches explicitly so both oracle and page filter are checked
        // against ground truth.
        let mut bitmap = Vec::new();
        // "éa" (row 0) matches `&[b'%', 0xA9, b'a']`; "éa" (0) and "éA" (1) match `&[b'%', 0xA9, b'_']`.
        page.filter()
            .like(&[b'%', 0xA9, b'a'], &mut bitmap)
            .expect("like %0xA9a");
        assert_eq!(bitmap, vec![0b00001u64]);
        page.filter()
            .like(&[b'%', 0xA9, b'_'], &mut bitmap)
            .expect("like %0xA9_");
        assert_eq!(bitmap, vec![0b00011u64]);
        page.filter()
            .like(&[b'%', 0xA9, b'_', b'_'], &mut bitmap)
            .expect("like %0xA9__");
        assert_eq!(bitmap, vec![0u64]);

        // "aé" (row 2) matches `&[b'%', 0xA9]`, `&[b'a', b'%', 0xA9]`, and `&[b'_', b'%', 0xA9]`.
        page.filter()
            .like(&[b'%', 0xA9], &mut bitmap)
            .expect("like %0xA9");
        assert_eq!(bitmap, vec![0b11100u64]);
        page.filter()
            .like(&[b'a', b'%', 0xA9], &mut bitmap)
            .expect("like a%0xA9");
        assert_eq!(bitmap, vec![0b00100u64]);
        page.filter()
            .like(&[b'_', b'%', 0xA9], &mut bitmap)
            .expect("like _%0xA9");
        assert_eq!(bitmap, vec![0b01100u64]);

        // UTF-8 `_` non-splitting is preserved: "é" (row 4) is 1 char, "éa"/"éA"/"aé"/"Aé" are 2 chars.
        page.filter().like(b"%_", &mut bitmap).expect("like %_");
        assert_eq!(bitmap, vec![0b11111u64]);
        page.filter().like(b"%__", &mut bitmap).expect("like %__");
        assert_eq!(bitmap, vec![0b01111u64]);
        page.filter().like(b"%___", &mut bitmap).expect("like %___");
        assert_eq!(bitmap, vec![0u64]);

        // Verify `CompiledLikeMatcher` directly on both `Segments` and `Tokens` paths.
        let m = |p: &[u8], h: &str| {
            CompiledLikeMatcher::<false>::compile(p, false).matches(h.as_bytes())
        };
        let m_ci = |p: &[u8], h: &str| {
            CompiledLikeMatcher::<true>::compile(p, false).matches(h.as_bytes())
        };
        assert!(m(&[b'%', 0xA9, b'a'], "éa"));
        assert!(m(&[b'%', 0xA9, b'_'], "éa"));
        assert!(m(&[b'_', b'%', 0xA9], "aé"));
        assert!(!m(b"%__", "é"));
        assert!(!m(b"%___", "éa"));
        assert!(m_ci(&[b'%', 0xA9, b'a'], "éA"));
        assert!(m_ci(&[b'a', b'%', 0xA9], "Aé"));
    }

    #[test]
    fn leading_literal_with_inner_anyseq_stays_linear_and_exact() {
        let repeating = vec![b'a'; 65_536];
        assert!(!CompiledLikeMatcher::<false>::compile(b"%a%_b", true).matches(&repeating));
        assert!(!CompiledLikeMatcher::<true>::compile(b"%A%_B", true).matches(&repeating));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%a_a%b", true).matches(&repeating));

        // Verify backtracking correctness when the first `a` fails `_a` but a later `a` matches.
        assert!(CompiledLikeMatcher::<false>::compile(b"%a_a%b", true).matches(b"axbyaxab"));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%a_a%b", true).matches(b"axbyaxac"));
        assert!(CompiledLikeMatcher::<false>::compile(b"%tem_7%", true).matches(b"xxxtem_7yyy"));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%tem_7%", true).matches(b"xxxtem_8yyy"));
    }

    #[test]
    fn ascii_masked_segment_simd_matches_oracle_across_lengths_and_cases() {
        let patterns: &[&[u8]] = &[
            b"%a_b%",
            b"%a_b%c%",
            b"%de_d%ef%",
            b"%_a_b_%",
            b"a_b",
            b"a_b%c_d",
            b"%__%",
            b"pre_x%mid_y_z%s_f",
            b"%A_B%C%",
        ];
        // Exercise scalar (< 16), exact 16, overlapping SIMD tail (17..32), and multi-chunk (> 32).
        let mut haystacks: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"ab".to_vec(),
            b"axb".to_vec(),
            b"axbc".to_vec(),
            b"aXbC".to_vec(),
            b"pre1x-mid2y3z-s4f".to_vec(),
            b"PRE1X-MID2Y3Z-S4F".to_vec(),
        ];
        for len in [15usize, 16, 17, 19, 24, 31, 32, 33, 48, 65] {
            let mut row = vec![b'z'; len];
            if len >= 4 {
                row[len - 4..].copy_from_slice(b"dexd");
            }
            haystacks.push(row.clone());
            if len >= 6 {
                row[len - 6..].copy_from_slice(b"dexdef");
                haystacks.push(row.clone());
            }
            let mut at_end = vec![b'0'; len];
            if len >= 4 {
                at_end[len - 4..].copy_from_slice(b"a9bc");
                haystacks.push(at_end);
            }
        }
        for &pat in patterns {
            let (tokens, _) = tokenize_like(pat);
            let m_exact = CompiledLikeMatcher::<false>::compile(pat, true);
            let m_ci = CompiledLikeMatcher::<true>::compile(pat, true);
            for h in &haystacks {
                assert_eq!(
                    m_exact.matches(h),
                    like_tokens_match::<false>(h, &tokens),
                    "exact mismatch pat={pat:?} h={h:?}"
                );
                assert_eq!(
                    m_ci.matches(h),
                    like_tokens_match::<true>(h, &tokens),
                    "ci mismatch pat={pat:?} h={h:?}"
                );
            }
        }
    }

    #[test]
    fn starts_and_ends_overlap_const_prefix_and_unaligned_ranges() {
        // Variable-length ASCII page with shared `const_prefix` (`"ab"`) and overlapping affixes.
        let mut rows_owned: Vec<Option<Vec<u8>>> = Vec::new();
        for i in 0..200usize {
            rows_owned.push(match i % 10 {
                0 => None,
                1 => Some(b"abc".to_vec()),
                2 => Some(b"abbc".to_vec()),
                3 => Some(b"abxbc".to_vec()),
                4 => Some(b"abab".to_vec()),
                5 => Some(b"ab".to_vec()),
                6 => Some(b"ABBC".to_vec()),
                7 => Some(b"ab_mid_end".to_vec()),
                8 => Some(format!("ab-item-{i:04}-CONFIRMED").into_bytes()),
                _ => Some(format!("ab-other-{i:04}-bc").into_bytes()),
            });
        }
        let rows: Vec<Option<&[u8]>> = rows_owned.iter().map(|r| r.as_deref()).collect();
        let buf = encode_opt(&rows);
        let page = buf.as_page();

        let patterns: &[&[u8]] = &[
            b"ab%bc",
            b"ab%ab",
            b"a%b",
            b"ab%CONFIRMED",
            b"a_%bc",
            b"a_%",
            b"a_",
            b"ab%_%bc",
            b"z_%bc",
            b"ab_mid_end",
        ];
        verify_page_like_patterns(&buf, &rows, patterns, &[None]);

        // Unaligned row ranges + sparse selection masks.
        let range_start = 7usize;
        let range_end = 153usize;
        let slice_len = range_end - range_start;
        let mut sparse_mask = vec![0u64; slice_len.div_ceil(64)];
        for i in (0..slice_len).step_by(5) {
            sparse_mask[i / 64] |= 1u64 << (i % 64);
        }
        let mut actual = Vec::new();
        for &pat in patterns {
            for ci in [false, true] {
                let mut f = page
                    .filter()
                    .with_row_range(7u32..153u32)
                    .with_selection_mask(&sparse_mask);
                if ci {
                    f = f.ignore_ascii_case();
                }
                f.like(pat, &mut actual).expect("like range+mask");
                let want =
                    expected_bitmap(&rows[range_start..range_end], Some(&sparse_mask), pat, ci);
                assert_eq!(actual, want, "range+mask pat={pat:?} ci={ci}");
            }
        }
    }

    #[test]
    fn raw_non_ascii_and_nibble16_short_prefilters_match_oracle() {
        // High-entropy invalid-UTF-8 raw page (exercises Raw `Contains` prefilter + `Tokens` `_`).
        let mut raw_owned: Vec<Option<Vec<u8>>> = Vec::with_capacity(600);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for i in 0..600usize {
            if i % 19 == 0 {
                raw_owned.push(None);
                continue;
            }
            let mut row = Vec::with_capacity(48);
            for _ in 0..6 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                row.extend_from_slice(&state.to_le_bytes());
            }
            if i % 23 == 0 {
                row[10..15].copy_from_slice(&[b'a', 0xFF, b'b', b'x', b'c']);
            } else if i % 29 == 0 {
                // Valid 2-byte UTF-8 char between `a` and `b` counts as single `_`.
                row[10..16].copy_from_slice(&[b'a', 0xC3, 0xA9, b'b', b'y', b'c']);
            }
            raw_owned.push(Some(row));
        }
        let raw_rows: Vec<Option<&[u8]>> = raw_owned.iter().map(|r| r.as_deref()).collect();
        let raw_buf = encode_opt(&raw_rows);
        verify_page_like_patterns(
            &raw_buf,
            &raw_rows,
            &[b"%a_b%c%", b"%a__b%c%", b"a%c", b"%z%"],
            &[None],
        );

        // Nibble16 hex page (exercises 2-byte `Contains` prefilter skip + uncovered O(1) reject).
        let hex_owned: Vec<Option<Vec<u8>>> = (0..600u64)
            .map(|i| {
                Some(
                    format!(
                        "{:016x}{:016x}",
                        i.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                        i.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    )
                    .into_bytes(),
                )
            })
            .collect();
        let hex_rows: Vec<Option<&[u8]>> = hex_owned.iter().map(|r| r.as_deref()).collect();
        let hex_buf = encode_opt(&hex_rows);
        verify_page_like_patterns(
            &hex_buf,
            &hex_rows,
            &[b"%de_d%ef%", b"%zz_a%ef%", b"a%f", b"a%a"],
            &[None],
        );
    }

    #[test]
    fn simplify_like_const_prefix_covers_all_outcomes() {
        use ConstPrefixLikeOutcome as Out;
        let cases: &[(&[u8], &[u8], bool, Out)] = &[
            (b"a_%", b"", false, Out::Continue),
            (b"%ab", b"ab", false, Out::Continue),
            (b"xb%", b"ab", false, Out::NoMatch),
            (b"a", b"ab", false, Out::NoMatch),
            (b"a_", b"ab", false, Out::ExactLen(2)),
            (b"AB", b"ab", false, Out::NoMatch),
            (b"AB", b"ab", true, Out::ExactLen(2)),
            (b"a_%", b"ab", false, Out::AllNonEmpty),
            (b"A%", b"ab", true, Out::AllNonEmpty),
            (
                b"a_%bc",
                b"ab",
                false,
                Out::EndsWith {
                    prefix_len: 2,
                    suffix: b"bc".to_vec(),
                },
            ),
            (
                b"A_%BC",
                b"ab",
                true,
                Out::EndsWith {
                    prefix_len: 2,
                    suffix: b"BC".to_vec(),
                },
            ),
            (b"a_%_bc", b"ab", false, Out::Continue),
            (b"abc%", b"ab", false, Out::Continue),
        ];
        for (pat, cp, ci, want) in cases {
            let got = if *ci {
                simplify_like_const_prefix::<true>(pat, cp)
            } else {
                simplify_like_const_prefix::<false>(pat, cp)
            };
            assert_eq!(&got, want, "pat={pat:?} cp={cp:?} ci={ci}");
        }
    }

    #[test]
    fn simplify_like_const_prefix_with_empty_rows_matches_oracle() {
        let mut owned: Vec<Option<Vec<u8>>> = Vec::new();
        for i in 0..150usize {
            owned.push(match i % 6 {
                0 => Some(b"".to_vec()),
                1 => Some(b"ab".to_vec()),
                2 => Some(b"abc".to_vec()),
                3 => Some(b"abbc".to_vec()),
                4 => Some(b"abxbc".to_vec()),
                _ => None,
            });
        }
        let rows: Vec<Option<&[u8]>> = owned.iter().map(|r| r.as_deref()).collect();
        let buf = encode_opt(&rows);
        verify_page_like_patterns(
            &buf,
            &rows,
            &[b"a_%", b"a_", b"A_", b"a_%bc", b"a_%ab", b"z_%"],
            &[None],
        );
    }
}
