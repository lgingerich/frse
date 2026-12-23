//! Compressed-domain SQL `LIKE` / `ILIKE` parsing, block-level pruning, multi-segment pre-filter
//! chaining, and exact non-backtracking candidate verification.

use std::cmp::Reverse;

use fearless_simd::Simd;
#[cfg(test)]
use fearless_simd::{Level, dispatch};

use crate::util::bytes::{NeedlePlan, PreparedSubstring, SimdSubstringScanner, slices_eq_case};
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

impl LikePattern {
    /// Parse `pattern` under SQL `LIKE` semantics (`%` matches 0+ characters/bytes, `_` matches
    /// 1 UTF-8 character or 1 invalid byte, `\` escapes the next byte; trailing `\` is literal).
    pub(super) fn parse(pattern: &[u8]) -> Self {
        let mut current = Vec::new();
        let mut segments: Vec<Vec<u8>> = Vec::new();
        let mut underscore_count = 0usize;
        let mut saw_percent = false;
        let mut saw_wildcard = false;
        let mut leading_wildcard = false;
        let mut trailing_wildcard = false;

        let mut bytes = pattern.iter().copied();
        while let Some(byte) = bytes.next() {
            match byte {
                b'%' | b'_' => {
                    if byte == b'_' {
                        underscore_count += 1;
                    } else {
                        saw_percent = true;
                    }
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

        if underscore_count == 0 {
            return classify_percent_only(
                segments,
                saw_wildcard,
                leading_wildcard,
                trailing_wildcard,
            );
        }
        if segments.is_empty() {
            return Self::CharLen {
                min: narrow(underscore_count),
                exact: !saw_percent,
            };
        }

        Self::Complex(build_prefilters(
            segments,
            leading_wildcard,
            trailing_wildcard,
        ))
    }
}

/// Byte-length lower bound derived from a wildcard SQL `LIKE` pattern (sound for both UTF-8 and
/// arbitrary bytes because every `_` consumes at least 1 byte).
#[derive(Debug, Clone, Copy)]
pub(super) struct LikeLenBounds {
    pub(super) min_bytes: u64,
    pub(super) saw_percent: bool,
}

#[inline(always)]
fn unescape_bytes(raw: &[u8], mut emit: impl FnMut(u8)) {
    let mut it = raw.iter().copied();
    while let Some(b) = it.next() {
        emit(if b == b'\\' {
            it.next().unwrap_or(b'\\')
        } else {
            b
        });
    }
}

#[inline]
fn unescape_like_segment<'a>(
    raw: &'a [u8],
    has_escape: bool,
    stack: &'a mut [u8; 256],
    heap: &'a mut Vec<u8>,
) -> &'a [u8] {
    if !has_escape {
        return raw;
    }
    if raw.len() <= stack.len() {
        let mut out_len = 0usize;
        unescape_bytes(raw, |b| {
            stack[out_len] = b;
            out_len += 1;
        });
        return &stack[..out_len];
    }
    heap.clear();
    heap.reserve(raw.len());
    unescape_bytes(raw, |b| heap.push(b));
    heap.as_slice()
}

/// Zero-allocation SQL `LIKE` pruning evaluator.
///
/// Streams unescaped literal terms directly out of `pattern` (zero heap allocation for unescaped
/// patterns and escaped segments `<= 256` bytes):
/// - If `pattern` has no unescaped `%` or `_`, invokes `exact(unescaped)`.
/// - Otherwise invokes `term(seg, is_prefix)` for each non-empty literal segment (marking only a
///   leading unescaped segment `is_prefix = true`), short-circuiting on `false`, then `len_ok`.
#[inline]
pub(super) fn eval_like_prune(
    pattern: &[u8],
    mut exact: impl FnMut(&[u8]) -> bool,
    mut term: impl FnMut(&[u8], bool) -> bool,
    mut len_ok: impl FnMut(LikeLenBounds) -> bool,
) -> bool {
    let mut stack = [0u8; 256];
    let mut heap = Vec::new();
    let mut i = 0usize;
    let mut seg_start = 0usize;
    let mut seg_has_escape = false;
    let mut saw_wildcard = false;
    let mut saw_percent = false;
    let mut min_bytes = 0usize;
    let len = pattern.len();

    while i < len {
        match pattern[i] {
            b'%' | b'_' => {
                let is_prefix = !saw_wildcard;
                if seg_start < i {
                    let seg = unescape_like_segment(
                        &pattern[seg_start..i],
                        seg_has_escape,
                        &mut stack,
                        &mut heap,
                    );
                    min_bytes += seg.len();
                    if !term(seg, is_prefix) {
                        return false;
                    }
                }
                if pattern[i] == b'%' {
                    saw_percent = true;
                } else {
                    min_bytes += 1;
                }
                saw_wildcard = true;
                i += 1;
                seg_start = i;
                seg_has_escape = false;
            }
            b'\\' => {
                seg_has_escape = true;
                i = (i + 2).min(len);
            }
            _ => {
                i += 1;
            }
        }
    }

    if !saw_wildcard {
        let lit = unescape_like_segment(pattern, seg_has_escape, &mut stack, &mut heap);
        return exact(lit);
    }
    if seg_start < len {
        let seg =
            unescape_like_segment(&pattern[seg_start..], seg_has_escape, &mut stack, &mut heap);
        min_bytes += seg.len();
        if !term(seg, false) {
            return false;
        }
    }
    len_ok(LikeLenBounds {
        min_bytes: min_bytes as u64,
        saw_percent,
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
    let mut i = from;
    if IGNORE_ASCII_CASE {
        while i < haystack.len() && !haystack[i].eq_ignore_ascii_case(&expected) {
            i += 1;
        }
    } else {
        while i < haystack.len() && haystack[i] != expected {
            i += 1;
        }
    }
    (i < haystack.len()).then_some(i)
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

#[inline(always)]
const fn normalize_byte<const IGNORE_ASCII_CASE: bool>(byte: u8) -> u8 {
    if IGNORE_ASCII_CASE {
        byte.to_ascii_lowercase()
    } else {
        byte
    }
}

#[inline(always)]
const fn byte_matches<const IGNORE_ASCII_CASE: bool>(actual: u8, normalized: u8) -> bool {
    if IGNORE_ASCII_CASE {
        actual.to_ascii_lowercase() == normalized
    } else {
        actual == normalized
    }
}

/// One `%`-delimited fixed-byte-length segment on an all-ASCII page (where every `_` is 1 byte).
///
/// Stores the longest contiguous literal run (`best_lit` at `best_off`, empty for pure `_`) for
/// SIMD substring search plus any remaining literal `(offset, normalized_byte)` pairs in `extra`.
struct AsciiSeg {
    len: u32,
    best_off: u32,
    best_lit: Vec<u8>,
    best_plan: NeedlePlan,
    extra: Vec<(u32, u8)>,
}

impl AsciiSeg {
    #[inline(always)]
    const fn len(&self) -> usize {
        self.len as usize
    }

    fn from_tokens<const IGNORE_ASCII_CASE: bool>(slice: &[LikeToken]) -> Option<Self> {
        let len = u32::try_from(slice.len()).ok()?;
        let (mut best_start, mut best_len) = (0usize, 0usize);
        let mut i = 0usize;
        while i < slice.len() {
            if matches!(slice[i], LikeToken::Byte(_)) {
                let start = i;
                while i < slice.len() && matches!(slice[i], LikeToken::Byte(_)) {
                    i += 1;
                }
                if i - start > best_len {
                    best_start = start;
                    best_len = i - start;
                }
            } else {
                i += 1;
            }
        }
        let mut best_lit = Vec::with_capacity(best_len);
        let mut extra = Vec::new();
        for (pos, &tok) in slice.iter().enumerate() {
            if let LikeToken::Byte(b) = tok {
                if (best_start..best_start + best_len).contains(&pos) {
                    best_lit.push(b);
                } else {
                    extra.push((
                        u32::try_from(pos).ok()?,
                        normalize_byte::<IGNORE_ASCII_CASE>(b),
                    ));
                }
            }
        }
        let best_plan = NeedlePlan::new::<IGNORE_ASCII_CASE>(&best_lit);
        Some(Self {
            len,
            best_off: u32::try_from(best_start).ok()?,
            best_lit,
            best_plan,
            extra,
        })
    }

    #[inline]
    fn matches_anchored<const IGNORE_ASCII_CASE: bool>(&self, slice: &[u8]) -> bool {
        assert_eq!(
            slice.len(),
            self.len(),
            "anchored slice length must equal segment length"
        );
        let off = self.best_off as usize;
        (self.best_lit.is_empty()
            || slices_eq_case::<IGNORE_ASCII_CASE>(
                &slice[off..off + self.best_lit.len()],
                &self.best_lit,
            ))
            && self
                .extra
                .iter()
                .all(|&(pos, b)| byte_matches::<IGNORE_ASCII_CASE>(slice[pos as usize], b))
    }

    #[inline]
    fn as_pure_literal(&self) -> Option<&[u8]> {
        (self.best_off == 0 && self.best_lit.len() == self.len as usize)
            .then_some(self.best_lit.as_slice())
    }
}

struct AsciiSegments {
    anchored_start: bool,
    anchored_end: bool,
    segments: Vec<AsciiSeg>,
    min_len: u64,
}

impl AsciiSegments {
    fn from_tokens<const IGNORE_ASCII_CASE: bool>(tokens: &[LikeToken]) -> Option<Self> {
        let anchored_start = tokens.first() != Some(&LikeToken::AnySeq);
        let anchored_end = tokens.last() != Some(&LikeToken::AnySeq);
        let mut segments = Vec::new();
        let mut min_len = 0u64;
        for part in tokens.split(|&t| t == LikeToken::AnySeq) {
            if part.is_empty() {
                continue;
            }
            let seg = AsciiSeg::from_tokens::<IGNORE_ASCII_CASE>(part)?;
            min_len = min_len.checked_add(seg.len() as u64)?;
            segments.push(seg);
        }
        Some(Self {
            anchored_start,
            anchored_end,
            segments,
            min_len,
        })
    }
}

/// Result of simplifying a compiled matcher against a page's `const_prefix` on an ASCII page.
pub(super) enum ConstPrefixAsciiOutcome {
    /// No row on the page can match.
    NoMatch,
    /// Every non-empty row with exact byte length `len` matches.
    ExactLen(u32),
    /// Every row with byte length `>= len` matches (always `>= 2`).
    MinLen(u32),
    /// Every non-empty row matches.
    AllNonEmpty,
    /// Reduces to `ends_with(suffix)` with minimum total length `prefix_len + suffix.len()`.
    EndsWith { prefix_len: u32, suffix: Vec<u8> },
    /// Continue with remaining matcher starting at `cp_skip` bytes into each row.
    Continue { cp_skip: u32 },
}

struct SimdAsciiSeg<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    len: u32,
    best_off: u32,
    lit_len: u32,
    scanner: Option<SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE>>,
    extra: &'a [(u32, u8)],
}

impl<'a, S: Simd, const IGNORE_ASCII_CASE: bool> SimdAsciiSeg<'a, S, IGNORE_ASCII_CASE> {
    fn from_spec(simd: S, spec: &'a AsciiSeg) -> Self {
        let lit = spec.best_lit.as_slice();
        let scanner = (!lit.is_empty()).then(|| {
            PreparedSubstring::<IGNORE_ASCII_CASE>::from_plan(lit, spec.best_plan).scanner(simd)
        });
        Self {
            len: spec.len,
            best_off: spec.best_off,
            lit_len: narrow(lit.len()),
            scanner,
            extra: spec.extra.as_slice(),
        }
    }

    #[inline(always)]
    const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn find(&self, haystack: &[u8]) -> Option<usize> {
        let seg_len = self.len();
        if haystack.len() < seg_len {
            return None;
        }
        let Some(scanner) = &self.scanner else {
            return Some(0);
        };
        let lead = self.best_off as usize;
        let trail = seg_len - lead - self.lit_len as usize;
        let window_end = haystack.len() - trail;
        if self.extra.is_empty() {
            return scanner.find(&haystack[lead..window_end]);
        }
        let limit = haystack.len() - seg_len;
        let mut pos = 0usize;
        while pos <= limit {
            let rel = scanner.find(&haystack[pos + lead..window_end])?;
            let cand = pos + rel;
            if self.extra.iter().all(|&(off, b)| {
                byte_matches::<IGNORE_ASCII_CASE>(haystack[cand + off as usize], b)
            }) {
                return Some(cand);
            }
            pos = cand + 1;
        }
        None
    }
}

/// Reusable compiled SQL `LIKE` / `ILIKE` matcher for exact row verification.
pub(super) struct CompiledLikeMatcher<const IGNORE_ASCII_CASE: bool> {
    /// Fixed-byte-length `%`-separated segments (exact on all pages when `!has_underscore`, and on
    /// all-ASCII pages when `has_underscore`).
    segments: Option<AsciiSegments>,
    /// General token matcher fallback for `_`-containing patterns on non-ASCII pages.
    tokens: Vec<LikeToken>,
    has_underscore: bool,
    min_len: u64,
}

/// Pre-splatted SIMD matcher for [`CompiledLikeMatcher`], hoisted once outside a page row loop
/// so neither `Level::new()` dispatch nor needle register splatting happens per row.
pub(super) struct SimdLikeMatcher<'a, S: Simd, const IGNORE_ASCII_CASE: bool>(
    SimdLikeMatcherInner<'a, S, IGNORE_ASCII_CASE>,
);

enum SimdLikeMatcherInner<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    Segments {
        prefix: Option<&'a AsciiSeg>,
        suffix: Option<&'a AsciiSeg>,
        require_end: bool,
        middle: Vec<SimdAsciiSeg<'a, S, IGNORE_ASCII_CASE>>,
        min_len: u64,
    },
    Tokens {
        tokens: &'a [LikeToken],
        min_len: u64,
    },
}

impl<S: Simd, const IGNORE_ASCII_CASE: bool> SimdLikeMatcher<'_, S, IGNORE_ASCII_CASE> {
    #[inline]
    fn matches_segments(
        haystack: &[u8],
        (prefix, suffix): (Option<&AsciiSeg>, Option<&AsciiSeg>),
        require_end: bool,
        middle: &[SimdAsciiSeg<'_, S, IGNORE_ASCII_CASE>],
        min_len: u64,
    ) -> bool {
        if haystack.len() < u64_to_usize(min_len) {
            return false;
        }
        let mut start = 0usize;
        let mut end = haystack.len();
        if let Some(seg) = prefix {
            let slen = seg.len();
            if end < slen || !seg.matches_anchored::<IGNORE_ASCII_CASE>(&haystack[..slen]) {
                return false;
            }
            start = slen;
        }
        if let Some(seg) = suffix {
            let slen = seg.len();
            if end - start < slen
                || !seg.matches_anchored::<IGNORE_ASCII_CASE>(&haystack[end - slen..end])
            {
                return false;
            }
            end -= slen;
        } else if require_end {
            return start == end;
        }
        for seg in middle {
            let Some(rel) = seg.find(&haystack[start..end]) else {
                return false;
            };
            start += rel + seg.len();
        }
        true
    }

    #[inline]
    #[must_use]
    pub(super) fn matches(&self, haystack: &[u8]) -> bool {
        match &self.0 {
            SimdLikeMatcherInner::Segments {
                prefix,
                suffix,
                require_end,
                middle,
                min_len,
            } => {
                Self::matches_segments(haystack, (*prefix, *suffix), *require_end, middle, *min_len)
            }
            SimdLikeMatcherInner::Tokens { tokens, min_len } => {
                haystack.len() >= u64_to_usize(*min_len)
                    && like_tokens_match::<IGNORE_ASCII_CASE>(haystack, tokens)
            }
        }
    }
}

impl<const IGNORE_ASCII_CASE: bool> CompiledLikeMatcher<IGNORE_ASCII_CASE> {
    /// Compile `pattern` once for repeated row matching.
    #[must_use]
    pub(super) fn compile(pattern: &[u8]) -> Self {
        let (tokens, min_len) = tokenize_like(pattern);
        let has_underscore = tokens.contains(&LikeToken::AnyChar);
        let segments = AsciiSegments::from_tokens::<IGNORE_ASCII_CASE>(&tokens);
        let need_tokens = has_underscore || segments.is_none();
        Self {
            segments,
            tokens: if need_tokens { tokens } else { Vec::new() },
            has_underscore,
            min_len: narrow(min_len),
        }
    }

    /// Minimum decoded byte length required for any row to match this pattern.
    #[inline]
    #[must_use]
    pub(super) fn min_len(&self) -> usize {
        u64_to_usize(self.min_len)
    }

    /// Simplify an anchored leading segment (or single unanchored `%lit_{k}%` segment) against `cp`
    /// on an all-ASCII page (where every `_` is 1 byte).
    #[must_use]
    pub(super) fn simplify_with_const_prefix_ascii(
        &mut self,
        cp: &[u8],
    ) -> ConstPrefixAsciiOutcome {
        if cp.is_empty() {
            return ConstPrefixAsciiOutcome::Continue { cp_skip: 0 };
        }
        let cp_skip = if let Some(segs) = &mut self.segments
            && segs.anchored_start
            && segs.segments.first().is_some_and(|f| f.len() <= cp.len())
        {
            let first_len = segs.segments[0].len();
            if !segs.segments[0].matches_anchored::<IGNORE_ASCII_CASE>(&cp[..first_len]) {
                return ConstPrefixAsciiOutcome::NoMatch;
            }
            if segs.segments.len() == 1 {
                return if segs.anchored_end {
                    u32::try_from(first_len).map_or(
                        ConstPrefixAsciiOutcome::NoMatch,
                        ConstPrefixAsciiOutcome::ExactLen,
                    )
                } else {
                    ConstPrefixAsciiOutcome::AllNonEmpty
                };
            }
            if segs.segments.len() == 2
                && segs.anchored_end
                && let Some(suf) = segs.segments[1].as_pure_literal()
                && let Ok(prefix_len) = u32::try_from(first_len)
            {
                return ConstPrefixAsciiOutcome::EndsWith {
                    prefix_len,
                    suffix: suf.to_vec(),
                };
            }
            segs.segments.remove(0);
            segs.anchored_start = false;
            segs.min_len = segs
                .min_len
                .checked_sub(first_len as u64)
                .expect("removed anchored prefix length <= segs.min_len");
            if !self.tokens.is_empty() {
                self.tokens.drain(0..first_len);
            }
            self.min_len = self.min_len.checked_sub(first_len as u64).expect("min_len");
            first_len
        } else {
            self.strip_const_prefix_tokens(cp)
        };
        let cp_tail = &cp[cp_skip.min(cp.len())..];
        if !cp_tail.is_empty()
            && let Some(segs) = &self.segments
            && !segs.anchored_start
            && !segs.anchored_end
            && let [seg] = segs.segments.as_slice()
            && seg.best_off == 0
            && !seg.best_lit.is_empty()
            && seg.extra.is_empty()
            && let Some(pos) =
                PreparedSubstring::<IGNORE_ASCII_CASE>::new(&seg.best_lit).find(cp_tail)
        {
            return cp_skip
                .checked_add(pos)
                .and_then(|v| v.checked_add(seg.len()))
                .and_then(|v| u32::try_from(v).ok())
                .map_or(
                    ConstPrefixAsciiOutcome::NoMatch,
                    ConstPrefixAsciiOutcome::MinLen,
                );
        }
        ConstPrefixAsciiOutcome::Continue {
            cp_skip: u32::try_from(cp_skip).expect("const_prefix skip fits u32"),
        }
    }

    /// If this `Tokens` matcher starts with `%lit%rest` where `lit` is already contained inside
    /// `cp` (at byte range `pos..end1`), strip the leading `%lit` so every non-empty row can be
    /// matched starting from byte offset `end1` with the remaining tokens.
    #[must_use]
    pub(super) fn strip_const_prefix_tokens(&mut self, cp: &[u8]) -> usize {
        if cp.is_empty() || self.tokens.first() != Some(&LikeToken::AnySeq) {
            return 0;
        }
        let mut lit = Vec::new();
        let mut i = 1usize;
        while i < self.tokens.len() {
            if let LikeToken::Byte(b) = self.tokens[i] {
                lit.push(b);
                i += 1;
            } else {
                break;
            }
        }
        if lit.is_empty() || self.tokens.get(i) != Some(&LikeToken::AnySeq) {
            return 0;
        }
        let Some(pos) = PreparedSubstring::<IGNORE_ASCII_CASE>::new(&lit).find(cp) else {
            return 0;
        };
        let end1 = pos + lit.len();
        self.tokens.drain(0..i);
        self.segments = AsciiSegments::from_tokens::<IGNORE_ASCII_CASE>(&self.tokens);
        self.min_len = self
            .min_len
            .checked_sub(lit.len() as u64)
            .expect("stripped literal length <= min_len");
        end1
    }

    /// If this matcher is a pure unanchored 2-segment `%seg1%seg2%` pattern whose `seg1` is
    /// already contained inside `cp`, return `Some((seg1_end_in_cp, seg2))` so callers can reduce
    /// the query to `contains(seg2)` on non-empty rows whenever `seg2` cannot match inside or
    /// straddle `cp[..seg1_end_in_cp]`.
    #[must_use]
    pub(super) fn two_seg_after_const_prefix(&self, cp: &[u8]) -> Option<(usize, &[u8])> {
        if self.has_underscore || cp.is_empty() {
            return None;
        }
        let segs = self.segments.as_ref()?;
        if segs.anchored_start || segs.anchored_end || segs.segments.len() != 2 {
            return None;
        }
        let seg1 = segs.segments[0].as_pure_literal()?;
        let seg2 = segs.segments[1].as_pure_literal()?;
        let pos = PreparedSubstring::<IGNORE_ASCII_CASE>::new(seg1).find(cp)?;
        Some((pos + seg1.len(), seg2))
    }

    /// Returns the first non-empty literal segment when the pattern starts with `%<lit>...`,
    /// allowing `Direct + Symbol` scans to skip `const_prefix` materialization when `<lit>` cannot
    /// match inside or overlap `const_prefix`.
    #[inline]
    pub(super) fn leading_anyseq_literal(&self) -> Option<&[u8]> {
        let segs = self.segments.as_ref()?;
        if segs.anchored_start {
            return None;
        }
        let first = segs.segments.first()?;
        (first.best_off == 0 && !first.best_lit.is_empty()).then_some(first.best_lit.as_slice())
    }

    fn split_anchored_segments<T>(
        anchored_start: bool,
        anchored_end: bool,
        segments: &[T],
    ) -> (Option<&T>, Option<&T>, bool, &[T]) {
        if segments.is_empty() {
            return (None, None, anchored_start && anchored_end, &[]);
        }
        let mut first = 0usize;
        let mut last = segments.len();
        let prefix = anchored_start.then(|| {
            first = 1;
            &segments[0]
        });
        let suffix = (anchored_end && last > first).then(|| {
            last -= 1;
            &segments[last]
        });
        let require_end = anchored_end && suffix.is_none() && first == last;
        (prefix, suffix, require_end, &segments[first..last])
    }

    /// Bind all middle-segment substring scanners to a hoisted SIMD token `simd`.
    /// Uses fixed-byte-length SIMD segments for all underscore-free patterns and for `_`-containing
    /// patterns when `is_ascii` is `true`; falls back to UTF-8 token matching otherwise.
    #[inline(always)]
    #[must_use]
    pub(super) fn scanner<S: Simd>(
        &self,
        simd: S,
        is_ascii: bool,
    ) -> SimdLikeMatcher<'_, S, IGNORE_ASCII_CASE> {
        let inner = if let Some(segs) = &self.segments
            && (!self.has_underscore || is_ascii)
        {
            let (prefix, suffix, require_end, middle_slice) = Self::split_anchored_segments(
                segs.anchored_start,
                segs.anchored_end,
                &segs.segments,
            );
            SimdLikeMatcherInner::Segments {
                prefix,
                suffix,
                require_end,
                middle: middle_slice
                    .iter()
                    .map(|spec| SimdAsciiSeg::from_spec(simd, spec))
                    .collect(),
                min_len: segs.min_len,
            }
        } else {
            SimdLikeMatcherInner::Tokens {
                tokens: &self.tokens,
                min_len: self.min_len,
            }
        };
        SimdLikeMatcher(inner)
    }

    /// Test whether `haystack` matches the compiled SQL `LIKE` / `ILIKE` pattern.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(super) fn matches(&self, haystack: &[u8]) -> bool {
        dispatch!(Level::new(), simd => self.scanner(simd, haystack.is_ascii()).matches(haystack))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnchorMode, DecodeOptions, EncodeInput, FrseBuf, FrseCodec, FrsePage};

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
        assert!(
            CompiledLikeMatcher::<false>::compile(&[b'%', 0xA9, b'a']).matches("éa".as_bytes())
        );
        assert!(
            CompiledLikeMatcher::<false>::compile(&[b'%', 0xA9, b'_']).matches("éa".as_bytes())
        );
        assert!(
            CompiledLikeMatcher::<false>::compile(&[b'_', b'%', 0xA9]).matches("aé".as_bytes())
        );
        assert!(!CompiledLikeMatcher::<false>::compile(b"%__").matches("é".as_bytes()));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%___").matches("éa".as_bytes()));
        assert!(CompiledLikeMatcher::<true>::compile(&[b'%', 0xA9, b'a']).matches("éA".as_bytes()));
        assert!(CompiledLikeMatcher::<true>::compile(&[b'a', b'%', 0xA9]).matches("Aé".as_bytes()));
    }

    #[test]
    fn leading_literal_with_inner_anyseq_stays_linear_and_exact() {
        let repeating = vec![b'a'; 65_536];
        assert!(!CompiledLikeMatcher::<false>::compile(b"%a%_b").matches(&repeating));
        assert!(!CompiledLikeMatcher::<true>::compile(b"%A%_B").matches(&repeating));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%a_a%b").matches(&repeating));

        // Verify backtracking correctness when the first `a` fails `_a` but a later `a` matches.
        assert!(CompiledLikeMatcher::<false>::compile(b"%a_a%b").matches(b"axbyaxab"));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%a_a%b").matches(b"axbyaxac"));
        assert!(CompiledLikeMatcher::<false>::compile(b"%tem_7%").matches(b"xxxtem_7yyy"));
        assert!(!CompiledLikeMatcher::<false>::compile(b"%tem_7%").matches(b"xxxtem_8yyy"));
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
            let m_exact = CompiledLikeMatcher::<false>::compile(pat);
            let m_ci = CompiledLikeMatcher::<true>::compile(pat);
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
}
