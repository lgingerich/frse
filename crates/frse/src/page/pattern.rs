//! Compressed-domain SQL `LIKE` / `ILIKE` parsing, block-level pruning, multi-segment pre-filter
//! chaining, and exact non-backtracking candidate verification.

use std::cmp::Reverse;

#[cfg(test)]
use fearless_simd::{Level, dispatch};
use fearless_simd::{Simd, prelude::*, u8x16};

use crate::util::bytes::{NeedlePlan, PreparedSubstring, SimdSubstringScanner};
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
        let mut it = raw.iter().copied();
        while let Some(b) = it.next() {
            stack[out_len] = if b == b'\\' {
                it.next().unwrap_or(b'\\')
            } else {
                b
            };
            out_len += 1;
        }
        return &stack[..out_len];
    }
    heap.clear();
    heap.reserve(raw.len());
    let mut it = raw.iter().copied();
    while let Some(b) = it.next() {
        heap.push(if b == b'\\' {
            it.next().unwrap_or(b'\\')
        } else {
            b
        });
    }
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

/// Parsed `%`-only (underscore-free) SQL `LIKE` literal segments for `O(|haystack| + |pattern|)`
/// exact matching via greedy earliest-match [`PreparedSubstring`].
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
/// time, `O(1)` stack space, never exponential on `%a%a%a...%b`). Used when the pattern contains
/// `_` wildcards; underscore-free patterns use the linear-time [`LiteralSegments`] matcher.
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

/// Inline byte-slice equality avoiding libc `memcmp` call overhead on short affixes.
#[inline(always)]
fn bytes_eq_inline<const IGNORE_ASCII_CASE: bool>(left: &[u8], right: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        return left.eq_ignore_ascii_case(right);
    }
    if left.len() != right.len() {
        return false;
    }
    match left.len() {
        0 => true,
        1 => left[0] == right[0],
        2 => u16::from_ne_bytes([left[0], left[1]]) == u16::from_ne_bytes([right[0], right[1]]),
        4 => {
            u32::from_ne_bytes([left[0], left[1], left[2], left[3]])
                == u32::from_ne_bytes([right[0], right[1], right[2], right[3]])
        }
        8 => {
            let (Some(a), Some(b)) = (left.first_chunk::<8>(), right.first_chunk::<8>()) else {
                unreachable!("len == 8");
            };
            u64::from_ne_bytes(*a) == u64::from_ne_bytes(*b)
        }
        _ => left == right,
    }
}

#[inline(always)]
const fn normalize_byte<const IGNORE_ASCII_CASE: bool>(byte: u8) -> u8 {
    if IGNORE_ASCII_CASE {
        byte.to_ascii_lowercase()
    } else {
        byte
    }
}

/// Bit 5 (`0x20`) mask for ASCII-CI SIMD matching: only ASCII letters fold to `b'a'..=b'z'`
/// when OR'd with `0x20`, so non-letters use `0x00` for exact equality.
#[inline(always)]
const fn ci_case_mask<const IGNORE_ASCII_CASE: bool>(normalized: u8) -> u8 {
    if IGNORE_ASCII_CASE && normalized.is_ascii_lowercase() {
        0x20
    } else {
        0x00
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
enum AsciiSegSpec {
    /// Pure `_` wildcards (`len` bytes).
    AnyOnly { len: u32 },
    /// All literal bytes are contiguous at `lead .. lead + lit.len()` within a `len`-byte segment.
    Contiguous {
        len: u32,
        lead: u32,
        lit: Vec<u8>,
        plan: NeedlePlan,
    },
    /// At least two literal bytes separated by one or more `_` wildcards.
    /// `anchor0` and `anchor1` are the first and last literal `(offset, byte)` pairs; `rest_lits`
    /// holds any remaining literal `(offset, byte)` pairs between them.
    Masked {
        len: u32,
        anchor0: (u32, u8),
        anchor1: (u32, u8),
        rest_lits: Vec<(u32, u8)>,
    },
}

impl AsciiSegSpec {
    #[inline(always)]
    const fn len(&self) -> usize {
        match self {
            Self::AnyOnly { len } | Self::Contiguous { len, .. } | Self::Masked { len, .. } => {
                *len as usize
            }
        }
    }

    fn from_tokens<const IGNORE_ASCII_CASE: bool>(slice: &[LikeToken]) -> Option<Self> {
        let len = u32::try_from(slice.len()).ok()?;
        let mut lits: Vec<(u32, u8)> = Vec::new();
        for (i, &tok) in slice.iter().enumerate() {
            if let LikeToken::Byte(b) = tok {
                lits.push((u32::try_from(i).ok()?, b));
            }
        }
        let Some(&(first_off, _)) = lits.first() else {
            return Some(Self::AnyOnly { len });
        };
        let &(last_off, _) = lits.last().expect("non-empty lits");
        if (last_off - first_off) as usize + 1 == lits.len() {
            let lit: Vec<u8> = lits.iter().map(|&(_, b)| b).collect();
            let plan = NeedlePlan::new::<IGNORE_ASCII_CASE>(&lit);
            return Some(Self::Contiguous {
                len,
                lead: first_off,
                lit,
                plan,
            });
        }
        let anchor0 = lits[0];
        let anchor1 = lits[lits.len() - 1];
        let rest_lits = lits[1..lits.len() - 1].to_vec();
        Some(Self::Masked {
            len,
            anchor0,
            anchor1,
            rest_lits,
        })
    }

    #[inline]
    fn matches_anchored<const IGNORE_ASCII_CASE: bool>(&self, slice: &[u8]) -> bool {
        assert_eq!(
            slice.len(),
            self.len(),
            "anchored slice length must equal segment length"
        );
        match self {
            Self::AnyOnly { .. } => true,
            Self::Contiguous { lead, lit, .. } => {
                let off = *lead as usize;
                bytes_eq_inline::<IGNORE_ASCII_CASE>(&slice[off..off + lit.len()], lit)
            }
            Self::Masked {
                anchor0,
                anchor1,
                rest_lits,
                ..
            } => {
                byte_matches::<IGNORE_ASCII_CASE>(
                    slice[anchor0.0 as usize],
                    normalize_byte::<IGNORE_ASCII_CASE>(anchor0.1),
                ) && byte_matches::<IGNORE_ASCII_CASE>(
                    slice[anchor1.0 as usize],
                    normalize_byte::<IGNORE_ASCII_CASE>(anchor1.1),
                ) && rest_lits.iter().all(|&(off, b)| {
                    byte_matches::<IGNORE_ASCII_CASE>(
                        slice[off as usize],
                        normalize_byte::<IGNORE_ASCII_CASE>(b),
                    )
                })
            }
        }
    }

    #[inline]
    fn as_pure_literal(&self) -> Option<&[u8]> {
        match self {
            Self::Contiguous {
                len, lead: 0, lit, ..
            } if lit.len() == *len as usize => Some(lit.as_slice()),
            _ => None,
        }
    }
}

struct AsciiSegments {
    anchored_start: bool,
    anchored_end: bool,
    segments: Vec<AsciiSegSpec>,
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
            let seg = AsciiSegSpec::from_tokens::<IGNORE_ASCII_CASE>(part)?;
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
    /// Every non-empty row matches.
    AllNonEmpty,
    /// Reduces to `ends_with(suffix)` with minimum total length `prefix_len + suffix.len()`.
    EndsWith { prefix_len: u32, suffix: Vec<u8> },
    /// Continue with remaining matcher starting at `cp_skip` bytes into each row.
    Continue { cp_skip: u32 },
}

enum SimdAsciiSeg<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    AnyOnly {
        len: u32,
    },
    Contiguous {
        len: u32,
        lead: u32,
        lit: &'a [u8],
        scanner: SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE>,
    },
    Masked {
        len: u32,
        off0: u32,
        b0: u8,
        v0: u8x16<S>,
        m0: u8x16<S>,
        off1: u32,
        b1: u8,
        v1: u8x16<S>,
        m1: u8x16<S>,
        rest_lits: &'a [(u32, u8)],
    },
}

impl<'a, S: Simd, const IGNORE_ASCII_CASE: bool> SimdAsciiSeg<'a, S, IGNORE_ASCII_CASE> {
    fn from_spec(simd: S, spec: &'a AsciiSegSpec) -> Self {
        match spec {
            AsciiSegSpec::AnyOnly { len } => Self::AnyOnly { len: *len },
            AsciiSegSpec::Contiguous {
                len,
                lead,
                lit,
                plan,
            } => {
                let s = lit.as_slice();
                Self::Contiguous {
                    len: *len,
                    lead: *lead,
                    lit: s,
                    scanner: PreparedSubstring::<IGNORE_ASCII_CASE>::from_plan(s, *plan)
                        .scanner(simd),
                }
            }
            AsciiSegSpec::Masked {
                len,
                anchor0,
                anchor1,
                rest_lits,
            } => {
                let b0 = normalize_byte::<IGNORE_ASCII_CASE>(anchor0.1);
                let b1 = normalize_byte::<IGNORE_ASCII_CASE>(anchor1.1);
                Self::Masked {
                    len: *len,
                    off0: anchor0.0,
                    b0,
                    v0: u8x16::splat(simd, b0),
                    m0: u8x16::splat(simd, ci_case_mask::<IGNORE_ASCII_CASE>(b0)),
                    off1: anchor1.0,
                    b1,
                    v1: u8x16::splat(simd, b1),
                    m1: u8x16::splat(simd, ci_case_mask::<IGNORE_ASCII_CASE>(b1)),
                    rest_lits: rest_lits.as_slice(),
                }
            }
        }
    }

    #[inline(always)]
    const fn len(&self) -> usize {
        match self {
            Self::AnyOnly { len } | Self::Contiguous { len, .. } | Self::Masked { len, .. } => {
                *len as usize
            }
        }
    }

    #[inline]
    fn find(&self, simd: S, haystack: &[u8]) -> Option<usize> {
        let seg_len = self.len();
        if haystack.len() < seg_len {
            return None;
        }
        match self {
            Self::AnyOnly { .. } => Some(0),
            Self::Contiguous {
                lead, lit, scanner, ..
            } => {
                let lead = *lead as usize;
                let trail = seg_len - lead - lit.len();
                scanner.find(&haystack[lead..haystack.len() - trail])
            }
            Self::Masked {
                off0,
                b0,
                v0,
                m0,
                off1,
                b1,
                v1,
                m1,
                rest_lits,
                ..
            } => find_masked_simd::<S, IGNORE_ASCII_CASE>(
                simd,
                haystack,
                seg_len,
                (*off0 as usize, *b0, *v0, *m0),
                (*off1 as usize, *b1, *v1, *m1),
                rest_lits,
            ),
        }
    }
}

#[cold]
#[inline(never)]
fn verify_masked_block16<const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    base: usize,
    mut bits: u64,
    rest_lits: &[(u32, u8)],
) -> Option<usize> {
    while bits != 0 {
        let lane = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let cand = base + lane;
        if rest_lits.is_empty()
            || rest_lits.iter().all(|&(off, b)| {
                byte_matches::<IGNORE_ASCII_CASE>(
                    haystack[cand + off as usize],
                    normalize_byte::<IGNORE_ASCII_CASE>(b),
                )
            })
        {
            return Some(cand);
        }
    }
    None
}

#[inline(always)]
fn match_masked_pair16<S: Simd, const IGNORE_ASCII_CASE: bool>(
    simd: S,
    k0: &[u8],
    k1: &[u8],
    (v0, m0): (u8x16<S>, u8x16<S>),
    (v1, m1): (u8x16<S>, u8x16<S>),
) -> Option<u64> {
    let c0 = u8x16::from_slice(simd, k0);
    let c1 = u8x16::from_slice(simd, k1);
    // OR-ing `m0`/`m1` (`0x20` on ASCII letters, `0x00` otherwise) folds `'A'..='Z'` onto
    // `'a'..='z'` with zero collisions against non-letters; `& 0xFFFF` keeps the 16 lane bits.
    let eq0 = if IGNORE_ASCII_CASE {
        (c0 | m0).simd_eq(v0)
    } else {
        c0.simd_eq(v0)
    };
    let eq1 = if IGNORE_ASCII_CASE {
        (c1 | m1).simd_eq(v1)
    } else {
        c1.simd_eq(v1)
    };
    let both = eq0 & eq1;
    both.any_true().then(|| both.to_bitmask() & 0xFFFF)
}

#[inline(always)]
fn find_masked_simd<S: Simd, const IGNORE_ASCII_CASE: bool>(
    simd: S,
    haystack: &[u8],
    seg_len: usize,
    (off0, b0, v0, m0): (usize, u8, u8x16<S>, u8x16<S>),
    (off1, b1, v1, m1): (usize, u8, u8x16<S>, u8x16<S>),
    rest_lits: &[(u32, u8)],
) -> Option<usize> {
    // Hot SIMD scan: debug-only check that segment and anchor offsets stay within `haystack`.
    debug_assert!(
        haystack.len() >= seg_len && off0 < seg_len && off1 < seg_len,
        "find_masked_simd requires haystack.len() >= seg_len and anchor offsets < seg_len"
    );
    let limit = haystack.len() - seg_len + 1;
    if limit >= 16 {
        let aligned = limit & !15;
        let (chunks0, _) = haystack[off0..off0 + aligned].as_chunks::<16>();
        let (chunks1, _) = haystack[off1..off1 + aligned].as_chunks::<16>();
        let mut p = 0usize;
        for (k0, k1) in chunks0.iter().zip(chunks1.iter()) {
            if let Some(bits) =
                match_masked_pair16::<S, IGNORE_ASCII_CASE>(simd, k0, k1, (v0, m0), (v1, m1))
                && let Some(hit) =
                    verify_masked_block16::<IGNORE_ASCII_CASE>(haystack, p, bits, rest_lits)
            {
                return Some(hit);
            }
            p += 16;
        }
        if aligned < limit {
            let tail_p = limit - 16;
            if let Some(bits) = match_masked_pair16::<S, IGNORE_ASCII_CASE>(
                simd,
                &haystack[tail_p + off0..tail_p + off0 + 16],
                &haystack[tail_p + off1..tail_p + off1 + 16],
                (v0, m0),
                (v1, m1),
            ) {
                return verify_masked_block16::<IGNORE_ASCII_CASE>(
                    haystack, tail_p, bits, rest_lits,
                );
            }
        }
        return None;
    }
    (0..limit).find(|&p| {
        byte_matches::<IGNORE_ASCII_CASE>(haystack[p + off0], b0)
            && byte_matches::<IGNORE_ASCII_CASE>(haystack[p + off1], b1)
            && (rest_lits.is_empty()
                || rest_lits.iter().all(|&(off, b)| {
                    byte_matches::<IGNORE_ASCII_CASE>(
                        haystack[p + off as usize],
                        normalize_byte::<IGNORE_ASCII_CASE>(b),
                    )
                }))
    })
}

/// Reusable compiled SQL `LIKE` / `ILIKE` matcher for exact row verification.
pub(super) struct CompiledLikeMatcher<const IGNORE_ASCII_CASE: bool>(CompiledLikeMatcherInner);

/// Pre-splatted SIMD matcher for [`CompiledLikeMatcher`], hoisted once outside a page row loop
/// so neither `Level::new()` dispatch nor needle register splatting happens per row.
pub(super) struct SimdLikeMatcher<'a, S: Simd, const IGNORE_ASCII_CASE: bool>(
    SimdLikeMatcherInner<'a, S, IGNORE_ASCII_CASE>,
);

enum SimdLikeMatcherInner<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    Segments {
        prefix: Option<&'a [u8]>,
        suffix: Option<&'a [u8]>,
        /// True when the pattern is anchored at the end with no unconsumed suffix/middle segments
        /// (e.g. `""` or exact literal `abc`), requiring `start == end` after `prefix`.
        require_end: bool,
        middle: Vec<(&'a [u8], SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE>)>,
        min_len: u64,
    },
    AsciiSegments {
        simd: S,
        prefix: Option<&'a AsciiSegSpec>,
        suffix: Option<&'a AsciiSegSpec>,
        require_end: bool,
        middle: Vec<SimdAsciiSeg<'a, S, IGNORE_ASCII_CASE>>,
        min_len: u64,
    },
    Tokens {
        tokens: &'a [LikeToken],
        lead_lit: Option<(
            &'a [u8],
            SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE>,
            bool,
        )>,
        min_len: u64,
    },
}

impl<S: Simd, const IGNORE_ASCII_CASE: bool> SimdLikeMatcher<'_, S, IGNORE_ASCII_CASE> {
    #[inline]
    fn matches_segments(
        haystack: &[u8],
        prefix: Option<&[u8]>,
        suffix: Option<&[u8]>,
        require_end: bool,
        middle: &[(&[u8], SimdSubstringScanner<'_, S, IGNORE_ASCII_CASE>)],
        min_len: u64,
    ) -> bool {
        if haystack.len() < u64_to_usize(min_len) {
            return false;
        }
        let mut start = 0usize;
        let mut end = haystack.len();
        if let Some(lit) = prefix {
            if end < lit.len() || !bytes_eq_inline::<IGNORE_ASCII_CASE>(&haystack[..lit.len()], lit)
            {
                return false;
            }
            start = lit.len();
        }
        if let Some(lit) = suffix {
            if end - start < lit.len()
                || !bytes_eq_inline::<IGNORE_ASCII_CASE>(&haystack[end - lit.len()..end], lit)
            {
                return false;
            }
            end -= lit.len();
        } else if require_end {
            return start == end;
        }
        for (seg, scanner) in middle {
            let Some(rel) = scanner.find(&haystack[start..end]) else {
                return false;
            };
            start += rel + seg.len();
        }
        true
    }

    #[inline]
    fn matches_ascii_segments(
        simd: S,
        haystack: &[u8],
        (prefix, suffix): (Option<&AsciiSegSpec>, Option<&AsciiSegSpec>),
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
            let Some(rel) = seg.find(simd, &haystack[start..end]) else {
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
            } => Self::matches_segments(haystack, *prefix, *suffix, *require_end, middle, *min_len),
            SimdLikeMatcherInner::AsciiSegments {
                simd,
                prefix,
                suffix,
                require_end,
                middle,
                min_len,
            } => Self::matches_ascii_segments(
                *simd,
                haystack,
                (*prefix, *suffix),
                *require_end,
                middle,
                *min_len,
            ),
            SimdLikeMatcherInner::Tokens {
                tokens,
                lead_lit,
                min_len,
            } => {
                if haystack.len() < u64_to_usize(*min_len) {
                    return false;
                }
                if let Some((lit, scanner, rest_has_inner_anyseq)) = lead_lit {
                    return match_tokens_with_lead_lit(
                        haystack,
                        tokens,
                        lit,
                        scanner,
                        *rest_has_inner_anyseq,
                    );
                }
                like_tokens_match::<IGNORE_ASCII_CASE>(haystack, tokens)
            }
        }
    }
}

#[inline(always)]
fn match_tokens_with_lead_lit<S: Simd, const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    tokens: &[LikeToken],
    lit: &[u8],
    scanner: &SimdSubstringScanner<'_, S, IGNORE_ASCII_CASE>,
    rest_has_inner_anyseq: bool,
) -> bool {
    if rest_has_inner_anyseq {
        let Some(rel) = scanner.find(haystack) else {
            return false;
        };
        return like_tokens_match::<IGNORE_ASCII_CASE>(&haystack[rel..], tokens);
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

enum CompiledLikeMatcherInner {
    /// Underscore-free `%`-separated literal segments (`O(|haystack| + |pattern|)`).
    Segments {
        anchored_start: bool,
        anchored_end: bool,
        segments: Vec<(Vec<u8>, NeedlePlan)>,
        min_len: u64,
    },
    /// General token matcher supporting `_` UTF-8 character wildcards.
    Tokens {
        tokens: Vec<LikeToken>,
        /// Optional leading literal run immediately after an initial `%` (`AnySeq`), precompiled
        /// for SIMD skipping in `SimdLikeMatcher::matches`, plus whether any non-trailing `AnySeq`
        /// follows (which must delegate to `like_tokens_match` to preserve `O(|haystack| * |tokens|)`).
        lead_lit: Option<(Vec<u8>, NeedlePlan, bool)>,
        /// Fixed-byte-length `%`-separated masked segments for all-ASCII pages (`_` = 1 byte).
        ascii_segs: Option<AsciiSegments>,
        min_len: u64,
    },
}

impl<const IGNORE_ASCII_CASE: bool> CompiledLikeMatcher<IGNORE_ASCII_CASE> {
    /// Compile `pattern` once for repeated row matching.
    #[must_use]
    pub(super) fn compile(pattern: &[u8]) -> Self {
        if let Some(lit) = LiteralSegments::try_from_pattern(pattern) {
            let segments = lit
                .segments
                .into_iter()
                .map(|seg| {
                    let plan = NeedlePlan::new::<IGNORE_ASCII_CASE>(&seg);
                    (seg, plan)
                })
                .collect();
            Self(CompiledLikeMatcherInner::Segments {
                anchored_start: lit.anchored_start,
                anchored_end: lit.anchored_end,
                segments,
                min_len: lit.min_len,
            })
        } else {
            let (tokens, min_len) = tokenize_like(pattern);
            let lead_lit = extract_leading_anyseq_lit::<IGNORE_ASCII_CASE>(&tokens);
            let ascii_segs = AsciiSegments::from_tokens::<IGNORE_ASCII_CASE>(&tokens);
            Self(CompiledLikeMatcherInner::Tokens {
                tokens,
                lead_lit,
                ascii_segs,
                min_len: narrow(min_len),
            })
        }
    }

    /// Minimum decoded byte length required for any row to match this pattern.
    #[inline]
    #[must_use]
    pub(super) fn min_len(&self) -> usize {
        match &self.0 {
            CompiledLikeMatcherInner::Segments { min_len, .. }
            | CompiledLikeMatcherInner::Tokens { min_len, .. } => u64_to_usize(*min_len),
        }
    }

    /// Simplify an anchored leading segment against `cp` on an all-ASCII page (where every `_` is
    /// exactly 1 byte). Handles exact rejection, full-match reduction (`AllNonEmpty` / `ExactLen`),
    /// `prefix_with_underscore%literal_suffix` reduction to `EndsWith`, and prefix stripping.
    #[must_use]
    pub(super) fn simplify_with_const_prefix_ascii(
        &mut self,
        cp: &[u8],
    ) -> ConstPrefixAsciiOutcome {
        if cp.is_empty() {
            return ConstPrefixAsciiOutcome::Continue { cp_skip: 0 };
        }
        let fallback_skip = |matcher: &mut Self| {
            let cp_skip = u32::try_from(matcher.strip_const_prefix_tokens(cp))
                .expect("const_prefix skip fits u32");
            ConstPrefixAsciiOutcome::Continue { cp_skip }
        };
        let CompiledLikeMatcherInner::Tokens {
            tokens,
            lead_lit,
            ascii_segs: Some(segs),
            min_len,
        } = &mut self.0
        else {
            return fallback_skip(self);
        };
        if !segs.anchored_start || segs.segments.first().is_none_or(|f| f.len() > cp.len()) {
            return fallback_skip(self);
        }
        let first_len = segs.segments[0].len();
        if !segs.segments[0].matches_anchored::<IGNORE_ASCII_CASE>(&cp[..first_len]) {
            return ConstPrefixAsciiOutcome::NoMatch;
        }
        if segs.segments.len() == 1 {
            if segs.anchored_end {
                let Ok(exact) = u32::try_from(first_len) else {
                    return ConstPrefixAsciiOutcome::NoMatch;
                };
                return ConstPrefixAsciiOutcome::ExactLen(exact);
            }
            return ConstPrefixAsciiOutcome::AllNonEmpty;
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
        // Strip the matched anchored prefix segment and leave the leading `%` for the rest.
        segs.segments.remove(0);
        segs.anchored_start = false;
        segs.min_len = segs
            .min_len
            .checked_sub(first_len as u64)
            .expect("removed anchored prefix length <= segs.min_len");
        tokens.drain(0..first_len);
        *lead_lit = extract_leading_anyseq_lit::<IGNORE_ASCII_CASE>(tokens);
        *min_len = min_len
            .checked_sub(first_len as u64)
            .expect("removed anchored prefix length <= min_len");
        let cp_skip = u32::try_from(first_len).expect("const_prefix length fits u32");
        ConstPrefixAsciiOutcome::Continue { cp_skip }
    }

    /// If this `Tokens` matcher starts with `%lit%rest` where `lit` is already contained inside
    /// `cp` (at byte range `pos..end1`), strip the leading `%lit` so every non-empty row can be
    /// matched starting from byte offset `end1` with the remaining tokens.
    #[must_use]
    pub(super) fn strip_const_prefix_tokens(&mut self, cp: &[u8]) -> usize {
        let CompiledLikeMatcherInner::Tokens {
            tokens,
            lead_lit,
            ascii_segs,
            min_len,
        } = &mut self.0
        else {
            return 0;
        };
        if cp.is_empty() || tokens.first() != Some(&LikeToken::AnySeq) {
            return 0;
        }
        let mut lit = Vec::new();
        let mut i = 1usize;
        while i < tokens.len() {
            if let LikeToken::Byte(b) = tokens[i] {
                lit.push(b);
                i += 1;
            } else {
                break;
            }
        }
        if lit.is_empty() || tokens.get(i) != Some(&LikeToken::AnySeq) {
            return 0;
        }
        let Some(pos) = PreparedSubstring::<IGNORE_ASCII_CASE>::new(&lit).find(cp) else {
            return 0;
        };
        let end1 = pos + lit.len();
        tokens.drain(0..i);
        *lead_lit = extract_leading_anyseq_lit::<IGNORE_ASCII_CASE>(tokens);
        *ascii_segs = AsciiSegments::from_tokens::<IGNORE_ASCII_CASE>(tokens);
        *min_len = min_len
            .checked_sub(lit.len() as u64)
            .expect("stripped literal length <= min_len");
        end1
    }

    /// If this `Tokens` matcher is `%lit_{k}%` (a single literal followed by `k >= 1` `_`
    /// wildcards and `%`), return `Some((lit, k))`. On ASCII pages, every `_` is 1 byte so
    /// matching reduces to `haystack.len() >= lit.len() + k && contains(haystack[..len - k], lit)`.
    #[must_use]
    pub(super) fn trailing_underscores_contains(&self) -> Option<(Vec<u8>, usize)> {
        let CompiledLikeMatcherInner::Tokens { tokens, .. } = &self.0 else {
            return None;
        };
        if tokens.first() != Some(&LikeToken::AnySeq) || tokens.last() != Some(&LikeToken::AnySeq) {
            return None;
        }
        let mut lit = Vec::new();
        let mut i = 1usize;
        while i + 1 < tokens.len() {
            if let LikeToken::Byte(b) = tokens[i] {
                lit.push(b);
                i += 1;
            } else {
                break;
            }
        }
        if lit.is_empty() {
            return None;
        }
        let mut k = 0usize;
        while i + 1 < tokens.len() && tokens[i] == LikeToken::AnyChar {
            k += 1;
            i += 1;
        }
        (k > 0 && i + 1 == tokens.len()).then_some((lit, k))
    }

    /// If this matcher is a pure unanchored 2-segment `%seg1%seg2%` pattern whose `seg1` is
    /// already contained inside `cp`, return `Some((seg1_end_in_cp, seg2))` so callers can reduce
    /// the query to `contains(seg2)` on non-empty rows whenever `seg2` cannot match inside or
    /// straddle `cp[..seg1_end_in_cp]`.
    #[must_use]
    pub(super) fn two_seg_after_const_prefix(&self, cp: &[u8]) -> Option<(usize, &[u8])> {
        let CompiledLikeMatcherInner::Segments {
            anchored_start: false,
            anchored_end: false,
            segments,
            ..
        } = &self.0
        else {
            return None;
        };
        if segments.len() != 2 || cp.is_empty() {
            return None;
        }
        let (seg1, seg2) = (segments[0].0.as_slice(), segments[1].0.as_slice());
        let pos = PreparedSubstring::<IGNORE_ASCII_CASE>::new(seg1).find(cp)?;
        Some((pos + seg1.len(), seg2))
    }

    /// If this matcher starts with `%` (`AnySeq`) followed by a non-empty literal byte run, return
    /// that literal slice so callers can skip `const_prefix` when it cannot contain or overlap it.
    #[must_use]
    pub(super) fn leading_anyseq_literal(&self) -> Option<&[u8]> {
        match &self.0 {
            CompiledLikeMatcherInner::Segments {
                anchored_start: false,
                segments,
                ..
            } => segments.first().map(|(s, _)| s.as_slice()),
            CompiledLikeMatcherInner::Tokens { lead_lit, .. } => {
                lead_lit.as_ref().map(|(s, _, _)| s.as_slice())
            }
            CompiledLikeMatcherInner::Segments {
                anchored_start: true,
                ..
            } => None,
        }
    }

    fn build_segments_scanner<'a, S: Simd>(
        simd: S,
        anchored_start: bool,
        anchored_end: bool,
        segments: &'a [(Vec<u8>, NeedlePlan)],
        min_len: u64,
    ) -> SimdLikeMatcherInner<'a, S, IGNORE_ASCII_CASE> {
        if segments.is_empty() {
            return SimdLikeMatcherInner::Segments {
                prefix: None,
                suffix: None,
                require_end: anchored_start && anchored_end,
                middle: Vec::new(),
                min_len,
            };
        }
        let mut first = 0usize;
        let mut last = segments.len();
        let prefix = anchored_start.then(|| {
            first = 1;
            segments[0].0.as_slice()
        });
        let suffix = (anchored_end && last > first).then(|| {
            last -= 1;
            segments[last].0.as_slice()
        });
        let require_end = anchored_end && suffix.is_none() && first == last;
        let middle = segments[first..last]
            .iter()
            .map(|(seg, plan)| {
                let s = seg.as_slice();
                (
                    s,
                    PreparedSubstring::<IGNORE_ASCII_CASE>::from_plan(s, *plan).scanner(simd),
                )
            })
            .collect();
        SimdLikeMatcherInner::Segments {
            prefix,
            suffix,
            require_end,
            middle,
            min_len,
        }
    }

    fn build_ascii_segments_scanner<'a, S: Simd>(
        simd: S,
        segs: &'a AsciiSegments,
    ) -> SimdLikeMatcherInner<'a, S, IGNORE_ASCII_CASE> {
        if segs.segments.is_empty() {
            return SimdLikeMatcherInner::AsciiSegments {
                simd,
                prefix: None,
                suffix: None,
                require_end: segs.anchored_start && segs.anchored_end,
                middle: Vec::new(),
                min_len: segs.min_len,
            };
        }
        let mut first = 0usize;
        let mut last = segs.segments.len();
        let prefix = segs.anchored_start.then(|| {
            first = 1;
            &segs.segments[0]
        });
        let suffix = (segs.anchored_end && last > first).then(|| {
            last -= 1;
            &segs.segments[last]
        });
        let require_end = segs.anchored_end && suffix.is_none() && first == last;
        let middle = segs.segments[first..last]
            .iter()
            .map(|spec| SimdAsciiSeg::from_spec(simd, spec))
            .collect();
        SimdLikeMatcherInner::AsciiSegments {
            simd,
            prefix,
            suffix,
            require_end,
            middle,
            min_len: segs.min_len,
        }
    }

    /// Bind all middle-segment substring scanners to a hoisted SIMD token `simd`.
    /// When `is_ascii` is `true`, `_`-containing patterns use fixed-byte-length masked SIMD
    /// segments instead of UTF-8 token matching.
    #[inline(always)]
    #[must_use]
    pub(super) fn scanner<S: Simd>(
        &self,
        simd: S,
        is_ascii: bool,
    ) -> SimdLikeMatcher<'_, S, IGNORE_ASCII_CASE> {
        let inner = match &self.0 {
            CompiledLikeMatcherInner::Segments {
                anchored_start,
                anchored_end,
                segments,
                min_len,
            } => Self::build_segments_scanner(
                simd,
                *anchored_start,
                *anchored_end,
                segments,
                *min_len,
            ),
            CompiledLikeMatcherInner::Tokens {
                ascii_segs: Some(segs),
                ..
            } if is_ascii => Self::build_ascii_segments_scanner(simd, segs),
            CompiledLikeMatcherInner::Tokens {
                tokens,
                lead_lit,
                min_len,
                ..
            } => SimdLikeMatcherInner::Tokens {
                tokens,
                lead_lit: lead_lit.as_ref().map(|(s, plan, rest_has_inner_anyseq)| {
                    let slice = s.as_slice();
                    (
                        slice,
                        PreparedSubstring::<IGNORE_ASCII_CASE>::from_plan(slice, *plan)
                            .scanner(simd),
                        *rest_has_inner_anyseq,
                    )
                }),
                min_len: *min_len,
            },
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

fn extract_leading_anyseq_lit<const IGNORE_ASCII_CASE: bool>(
    tokens: &[LikeToken],
) -> Option<(Vec<u8>, NeedlePlan, bool)> {
    if tokens.first() != Some(&LikeToken::AnySeq) {
        return None;
    }
    let mut lit = Vec::new();
    for &tok in &tokens[1..] {
        if let LikeToken::Byte(b) = tok {
            lit.push(b);
        } else {
            break;
        }
    }
    if lit.is_empty() {
        return None;
    }
    let rest = &tokens[1 + lit.len()..];
    let rest_has_inner_anyseq = rest
        .iter()
        .take(rest.len().saturating_sub(1))
        .any(|t| *t == LikeToken::AnySeq);
    let plan = NeedlePlan::new::<IGNORE_ASCII_CASE>(&lit);
    Some((lit, plan, rest_has_inner_anyseq))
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
