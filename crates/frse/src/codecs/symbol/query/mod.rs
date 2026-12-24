//! Compressed-domain query primitives for `SymbolTable` (`U8` and continuous `U12`): first-token
//! verdicts, early-exit token equality/prefix/suffix/range/case-insensitive comparisons, and the
//! homomorphic Shift-And NFA ([`NfaFilter`]) for exact `CONTAINS(needle)`.
//!
//! Submodules:
//! - [`nfa`]: Homomorphic Shift-And [`NfaFilter`] and SIMD `U8`/`U12` NFA/Bloom scanners.
//!
//! The `& (N - 1)` code masks here follow the trust requirement in `decode.rs`: they elide bounds
//! checks and are only correct on validated streams (every code `< symbol_count`).

mod nfa;
#[cfg(test)]
mod tests;

use nfa::{
    ANCHOR_FLAG, EXIT_NONZERO_FLAG, FINISH_FLAG, START_EMIT, START_HIT, START_MASK, START_NONE,
};
pub(crate) use nfa::{NFA_PATTERN_LEN_MAX, NfaFilter};

use std::cmp::Ordering;
use std::ops::{ControlFlow, Range};

use super::decode::read_u12_token;
use super::{SymbolTable, SymbolWidth};
use crate::codecs::{BetweenVerdict, Verdict};
use crate::util::bytes::{fast_slice_eq, lcp_len, lcp_len_case};
use crate::util::narrow;

/// Lexicographic byte-slice comparison, optionally ASCII case-insensitive.
#[inline(always)]
pub(crate) fn cmp_bytes_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> Ordering {
    if !IGNORE_ASCII_CASE {
        return a.cmp(b);
    }
    cmp_lcp_from::<true>(a, b, 0).0
}

/// Result of backward suffix matching over a `Delta16` row's suffix tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SuffixMatch {
    /// Suffix tokens had `>= suffix.len()` bytes and matched `suffix` in full.
    Match,
    /// A byte inside the suffix tokens disagreed with `suffix`.
    Mismatch,
    /// All suffix tokens matched the tail of `suffix`, but `s_len < suffix.len()`, so the
    /// remaining prefix bytes must be checked via `Delta16` backward walk / `const_prefix`.
    NeedPrefix,
}

/// Compare `a[start..]` and `b[start..]` assuming `a[..start]` and `b[..start]` already match,
/// returning `(Ordering, full_lcp)` using `u64` word compares (zero libc `memcmp`).
#[inline(always)]
fn cmp_lcp_from<const IGNORE_ASCII_CASE: bool>(
    a: &[u8],
    b: &[u8],
    start: usize,
) -> (Ordering, usize) {
    let lcp = start + lcp_len_case::<IGNORE_ASCII_CASE>(&a[start..], &b[start..]);
    let ord = if lcp == a.len() || lcp == b.len() {
        a.len().cmp(&b.len())
    } else if IGNORE_ASCII_CASE {
        a[lcp]
            .to_ascii_lowercase()
            .cmp(&b[lcp].to_ascii_lowercase())
    } else {
        a[lcp].cmp(&b[lcp])
    };
    (ord, lcp)
}

/// Given `sorted_needles` sorted by [`cmp_bytes_case`], return `(max_lcp, exact_match)` against
/// `row` in `O(log K)` using LCP-tracked binary search (never re-scanning the already-matched
/// prefix across bisection steps and avoiding libc `memcmp`).
#[inline]
pub(crate) fn max_lcp_in_sorted<const IGNORE_ASCII_CASE: bool>(
    row: &[u8],
    sorted_needles: &[&[u8]],
) -> (usize, bool) {
    let mut lo = 0usize;
    let mut hi = sorted_needles.len();
    let mut lo_lcp = 0usize;
    let mut hi_lcp = 0usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let known = lo_lcp.min(hi_lcp);
        let (ord, lcp) = cmp_lcp_from::<IGNORE_ASCII_CASE>(sorted_needles[mid], row, known);
        match ord {
            Ordering::Less => {
                lo = mid + 1;
                lo_lcp = lcp;
            }
            Ordering::Greater => {
                hi = mid;
                hi_lcp = lcp;
            }
            Ordering::Equal => return (row.len(), true),
        }
    }
    (lo_lcp.max(hi_lcp), false)
}

/// Bytes in one symbol table entry, the longest a phrase can be.
const PHRASE_BYTES: usize = 16;

/// An `IN` target's first [`PHRASE_BYTES`] bytes ([`head_be`]) and its length, capped at
/// [`PHRASE_BYTES`] (enough to tell whether a phrase fits). Ordered by `head`, then `len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NeedleHead {
    head: u128,
    len: u8,
}

fn build_sorted_needle_heads(targets: &[&[u8]], pack: impl Fn(&[u8]) -> u128) -> Box<[NeedleHead]> {
    let mut entries: Vec<NeedleHead> = targets
        .iter()
        .map(|&target| NeedleHead {
            head: pack(target),
            len: narrow(target.len().min(PHRASE_BYTES)),
        })
        .collect();
    entries.sort_unstable();
    // Duplicates would lengthen the verdict scan without changing its answer.
    entries.dedup();
    entries.into_boxed_slice()
}

#[inline(always)]
fn check_needle_affix(entries: &[NeedleHead], phrase_be: u128, check_len: usize) -> Verdict {
    let mask = high_bytes_mask(check_len);
    let phrase = phrase_be & mask;
    // Entries starting with the phrase's bytes form one sorted run starting at the first entry
    // `>= phrase`; at most 15 shorter zero-padded entries can precede a matching target.
    let run_start = entries.partition_point(|needle| needle.head < phrase);
    let matched = entries[run_start..]
        .iter()
        .take_while(|needle| needle.head & mask == phrase)
        .any(|needle| usize::from(needle.len) >= check_len);
    if matched {
        Verdict::Undecided
    } else {
        Verdict::Reject
    }
}

/// Sorted and deduplicated 16-byte heads or reversed tails of an `IN` list, used by
/// [`SymbolTable::build_in_affix_verdicts`].
#[derive(Debug, Clone)]
pub(crate) struct NeedleAffixes(Box<[NeedleHead]>);

impl NeedleAffixes {
    pub(crate) fn heads<const IGNORE_ASCII_CASE: bool>(targets: &[&[u8]]) -> Self {
        Self(build_sorted_needle_heads(
            targets,
            affix_be_case::<false, IGNORE_ASCII_CASE>,
        ))
    }

    pub(crate) fn tails<const IGNORE_ASCII_CASE: bool>(targets: &[&[u8]]) -> Self {
        Self(build_sorted_needle_heads(
            targets,
            affix_be_case::<true, IGNORE_ASCII_CASE>,
        ))
    }
}

/// First (`!REV`) or reversed last (`REV`) `<= 16` bytes of `bytes`, left-aligned in a big-endian
/// `u128`, optionally ASCII-lowercased.
#[inline(always)]
fn affix_be_case<const REV: bool, const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u128 {
    let mut buf = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    let src = if REV {
        &bytes[bytes.len() - len..]
    } else {
        &bytes[..len]
    };
    for (i, dst) in buf[..len].iter_mut().enumerate() {
        let byte = src[if REV { len - 1 - i } else { i }];
        *dst = if IGNORE_ASCII_CASE {
            byte.to_ascii_lowercase()
        } else {
            byte
        };
    }
    u128::from_be_bytes(buf)
}

/// Mask of the top `byte_count` bytes of a `u128` (`0..=16`).
#[inline(always)]
fn high_bytes_mask(byte_count: usize) -> u128 {
    assert!(
        byte_count <= PHRASE_BYTES,
        "a phrase compare spans at most 16 bytes"
    );
    if byte_count == 0 {
        0
    } else {
        u128::MAX << (8 * (PHRASE_BYTES - byte_count))
    }
}

#[inline(always)]
fn slices_eq_case(a: &[u8], b: &[u8], ignore_ascii_case: bool) -> bool {
    if ignore_ascii_case {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[inline(always)]
const fn verdict_from_match(matches: bool, accepts: bool) -> Verdict {
    if !matches {
        Verdict::Reject
    } else if accepts {
        Verdict::Accept
    } else {
        Verdict::Undecided
    }
}

#[inline(always)]
const fn upper_bound_verdict(
    order: Ordering,
    phrase_len: usize,
    bound_len: usize,
    inclusive: bool,
) -> Verdict {
    match order {
        Ordering::Less => Verdict::Accept,
        Ordering::Greater => Verdict::Reject,
        Ordering::Equal if phrase_len > bound_len => Verdict::Reject,
        Ordering::Equal if phrase_len == bound_len && !inclusive => Verdict::Reject,
        // Even when `phrase_len == bound_len` under `<=`, subsequent tokens would make the row
        // strictly greater than `bound`, so check row/remaining tokens.
        Ordering::Equal => Verdict::Undecided,
    }
}

#[inline(always)]
const fn lower_bound_verdict(
    order: Ordering,
    phrase_len: usize,
    bound_len: usize,
    inclusive: bool,
) -> Verdict {
    match order {
        Ordering::Greater => Verdict::Accept,
        Ordering::Less => Verdict::Reject,
        Ordering::Equal if phrase_len > bound_len || (inclusive && phrase_len == bound_len) => {
            Verdict::Accept
        }
        Ordering::Equal => Verdict::Undecided,
    }
}

impl SymbolTable {
    /// Fill `buffer[..symbol_count]` across both body phrases and `LongPrefix`es, padding unused
    /// table slots with `default`.
    #[inline(always)]
    fn fill_per_symbol<'v, T: Copy>(
        &self,
        buffer: &'v mut Vec<T>,
        default: T,
        mut on_phrase: impl FnMut(&[u8]) -> T,
    ) -> &'v [T] {
        buffer.clear();
        buffer.resize(self.table_capacity(), default);
        for (symbol_index, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            *slot = on_phrase(self.any_phrase(symbol_index));
        }
        buffer
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_eq(target)` (exact or CI).
    #[must_use]
    pub(crate) fn build_eq_verdicts<'v>(
        &self,
        target: &[u8],
        ignore_ascii_case: bool,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_per_symbol(buffer, Verdict::Reject, |phrase| {
            let is_prefix = phrase.len() <= target.len()
                && slices_eq_case(phrase, &target[..phrase.len()], ignore_ascii_case);
            verdict_from_match(is_prefix, phrase.len() == target.len())
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts<'v>(
        &self,
        prefix: &[u8],
        ignore_ascii_case: bool,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_per_symbol(buffer, Verdict::Reject, |phrase| {
            let check_len = phrase.len().min(prefix.len());
            verdict_from_match(
                slices_eq_case(
                    &phrase[..check_len],
                    &prefix[..check_len],
                    ignore_ascii_case,
                ),
                phrase.len() >= prefix.len(),
            )
        })
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_ends_with(suffix)`.
    #[must_use]
    pub(crate) fn build_suffix_verdicts<'v>(
        &self,
        suffix: &[u8],
        ignore_ascii_case: bool,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_per_symbol(buffer, Verdict::Reject, |phrase| {
            let check_len = phrase.len().min(suffix.len());
            verdict_from_match(
                slices_eq_case(
                    &phrase[phrase.len() - check_len..],
                    &suffix[suffix.len() - check_len..],
                    ignore_ascii_case,
                ),
                phrase.len() >= suffix.len(),
            )
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for one-sided range bounds
    /// (`is_upper`: `lt`/`le`; `!is_upper`: `gt`/`ge`).
    #[must_use]
    pub(crate) fn build_bound_verdicts<'v>(
        &self,
        bound: &[u8],
        is_upper: bool,
        inclusive: bool,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let bound_len = bound.len();
        self.fill_per_symbol(buffer, Verdict::Reject, |phrase| {
            let check_len = phrase.len().min(bound_len);
            let order = phrase[..check_len].cmp(&bound[..check_len]);
            if is_upper {
                upper_bound_verdict(order, phrase.len(), bound_len, inclusive)
            } else {
                lower_bound_verdict(order, phrase.len(), bound_len, inclusive)
            }
        })
    }

    /// Build a 5-state per-symbol first-token [`BetweenVerdict`] table in one pass over the symbol
    /// table for two-sided `BETWEEN` (`lower` and `upper` both bounded).
    #[must_use]
    pub(crate) fn build_between_verdicts<'v>(
        &self,
        (lower, lower_incl): (&[u8], bool),
        (upper, upper_incl): (&[u8], bool),
        buffer: &'v mut Vec<BetweenVerdict>,
    ) -> &'v [BetweenVerdict] {
        self.fill_per_symbol(buffer, BetweenVerdict::Reject, |phrase| {
            let lo_check = phrase.len().min(lower.len());
            let lo_v = lower_bound_verdict(
                phrase[..lo_check].cmp(&lower[..lo_check]),
                phrase.len(),
                lower.len(),
                lower_incl,
            );
            if lo_v == Verdict::Reject {
                return BetweenVerdict::Reject;
            }
            let hi_check = phrase.len().min(upper.len());
            let hi_v = upper_bound_verdict(
                phrase[..hi_check].cmp(&upper[..hi_check]),
                phrase.len(),
                upper.len(),
                upper_incl,
            );
            match (lo_v, hi_v) {
                (Verdict::Reject, _) | (_, Verdict::Reject) => BetweenVerdict::Reject,
                (Verdict::Accept, Verdict::Accept) => BetweenVerdict::Accept,
                (Verdict::Undecided, Verdict::Accept) => BetweenVerdict::CheckLower,
                (Verdict::Accept, Verdict::Undecided) => BetweenVerdict::CheckUpper,
                (Verdict::Undecided, Verdict::Undecided) => BetweenVerdict::CheckBoth,
            }
        })
    }

    /// Select the rarest [`NFA_PATTERN_LEN_MAX`]-byte window of `needle` (preferring windows absent
    /// from `cp`) in a single pass over the dictionary, returning `Some((window_offset, window))`
    /// or `None` immediately when any byte of `needle` is absent from both `cp` and the dictionary.
    #[must_use]
    pub(crate) fn select_rarest_nfa_window<'n>(
        &self,
        cp: &[u8],
        needle: &'n [u8],
        ignore_ascii_case: bool,
    ) -> Option<(usize, &'n [u8])> {
        let win = NFA_PATTERN_LEN_MAX;
        if needle.len() <= win {
            return Some((0, needle));
        }
        let mut mask = *self.present_bytes();
        mask.insert_slice(cp);
        if !mask.covers(needle, ignore_ascii_case) {
            return None;
        }
        let mut freq = [0u32; 256];
        let norm = |b: u8| {
            usize::from(if ignore_ascii_case {
                b.to_ascii_lowercase()
            } else {
                b
            })
        };
        for idx in 0..usize::from(self.symbol_count()) {
            for &b in self.any_phrase(idx) {
                freq[norm(b)] += 1;
            }
        }
        let max_off = needle.len() - win;
        let offsets = [0, max_off / 4, max_off / 2, (max_off * 3) / 4, max_off];
        let mut best_off = 0usize;
        let mut best_key = (true, u32::MAX, u32::MAX);
        for off in offsets {
            let cand = &needle[off..off + win];
            let in_cp = !cp.is_empty()
                && cp
                    .windows(win)
                    .any(|w| slices_eq_case(w, cand, ignore_ascii_case));
            let mut min_f = u32::MAX;
            let mut sum_f = 0u32;
            for &b in cand {
                let f = freq[norm(b)];
                min_f = min_f.min(f);
                sum_f = sum_f.saturating_add(f);
            }
            let key = (in_cp, min_f, sum_f);
            if key < best_key {
                best_key = key;
                best_off = off;
            }
        }
        Some((best_off, &needle[best_off..best_off + win]))
    }

    /// Build per-symbol first-token (`!IS_SUFFIX`) or last-token (`IS_SUFFIX`) [`Verdict`] table
    /// for `O(1)` `filter_in(targets)` rejection.
    #[must_use]
    pub(crate) fn build_in_affix_verdicts<
        'v,
        const IS_SUFFIX: bool,
        const IGNORE_ASCII_CASE: bool,
    >(
        &self,
        affixes: &NeedleAffixes,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let entries = &*affixes.0;
        self.fill_per_symbol(buffer, Verdict::Reject, |phrase| {
            let key = affix_be_case::<IS_SUFFIX, IGNORE_ASCII_CASE>(phrase);
            check_needle_affix(entries, key, phrase.len().min(PHRASE_BYTES))
        })
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for compressed-domain
    /// `CONTAINS(needle)`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        let mut nfa = NfaFilter::new();
        self.rebuild_nfa_filter(needle, false, &mut nfa);
        nfa
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for ASCII case-insensitive
    /// `CONTAINS(needle)`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn build_nfa_filter_ignore_ascii_case(&self, needle: &[u8]) -> NfaFilter {
        let mut nfa = NfaFilter::new();
        self.rebuild_nfa_filter(needle, true, &mut nfa);
        nfa
    }

    /// Rebuild an [`NfaFilter`] in-place for `(needle, ignore_ascii_case)`, reusing its
    /// `nfa_masks` and `start_flags` buffers with zero heap allocation when capacity suffices.
    pub(crate) fn rebuild_nfa_filter(
        &self,
        needle: &[u8],
        ignore_ascii_case: bool,
        out: &mut NfaFilter,
    ) {
        let capacity = self.table_capacity();
        let symbol_count = usize::from(self.symbol_count());
        assert!(
            symbol_count <= 4096,
            "U12 symbol tables contain at most 4096 symbols"
        );
        let prev_populated = usize::from(out.populated);
        if out.nfa_masks.len() != capacity {
            out.nfa_masks.resize(capacity, 0);
            out.start_flags.resize(capacity, START_NONE);
        }
        if symbol_count < prev_populated {
            let clear_end = prev_populated.min(capacity);
            out.nfa_masks[symbol_count..clear_end].fill(0);
            out.start_flags[symbol_count..clear_end].fill(START_NONE);
        }
        out.populated = narrow(symbol_count);
        let pattern = &needle[needle.len().saturating_sub(NFA_PATTERN_LEN_MAX)..];
        let pattern_len = pattern.len();
        let char_mask = build_nfa_char_mask(pattern, ignore_ascii_case);
        if pattern_len == 0 {
            out.nfa_masks[..symbol_count].fill(0);
            out.start_flags[..symbol_count].fill(START_NONE);
            out.reset_empty(char_mask);
            return;
        }
        let accept_bit = 1u32 << (pattern_len - 1);
        let state_mask = accept_bit - 1;
        let mut any_start_symbol = false;
        let mut pos_counts = [0u16; NFA_PATTERN_LEN_MAX];
        let mut active_covers = [(0u16, 0u16); 4096];
        let mut active_count = 0usize;
        for symbol_index in 0..symbol_count {
            let (mask, start_flag) = build_symbol_nfa_entry(
                self.any_phrase(symbol_index),
                &char_mask,
                pattern_len,
                accept_bit,
                state_mask,
            );
            out.nfa_masks[symbol_index] = mask;
            out.start_flags[symbol_index] = start_flag;
            if mask != 0 {
                any_start_symbol |= (start_flag & START_MASK) != START_NONE;
                let mut cm = nfa_cover_mask(mask, pattern_len);
                active_covers[active_count] = (narrow(symbol_index), cm);
                active_count += 1;
                while cm != 0 {
                    pos_counts[cm.trailing_zeros() as usize] += 1;
                    cm &= cm - 1;
                }
            }
        }
        out.char_mask = char_mask;
        out.state_mask = state_mask;
        out.pattern_len = narrow(pattern_len);
        populate_nfa_anchors(
            out,
            &active_covers[..active_count],
            &pos_counts[..pattern_len],
            any_start_symbol,
        );
    }
}

fn build_nfa_char_mask(pattern: &[u8], ignore_ascii_case: bool) -> [u32; 256] {
    let mut char_mask = [0u32; 256];
    for (bit_offset, &byte) in pattern.iter().enumerate() {
        if ignore_ascii_case && byte.is_ascii_alphabetic() {
            char_mask[usize::from(byte.to_ascii_lowercase())] |= 1u32 << bit_offset;
            char_mask[usize::from(byte.to_ascii_uppercase())] |= 1u32 << bit_offset;
        } else {
            char_mask[usize::from(byte)] |= 1u32 << bit_offset;
        }
    }
    char_mask
}

/// Select the rarest pattern byte position across the dictionary and mark `ANCHOR_FLAG` in
/// `start_flags`, populating small-anchor codes and the 256-bit `U8` SIMD anchor bitset.
fn populate_nfa_anchors(
    out: &mut NfaFilter,
    active_covers: &[(u16, u16)],
    pos_counts: &[u16],
    any_start_symbol: bool,
) {
    let (anchor_pos, &min_count) = pos_counts
        .iter()
        .enumerate()
        .min_by_key(|&(_, &c)| c)
        .expect("pattern_len >= 1");
    let anchor_bit = 1u16 << anchor_pos;
    out.anchor_bloom_lo = [0u8; 32];
    out.anchors = [0u16; 4];
    out.anchor_count = 0;
    out.anchor_pos = narrow(anchor_pos);
    out.no_start_symbols = !any_start_symbol || min_count == 0;
    if !out.no_start_symbols {
        for &(sym_u16, cover) in active_covers {
            if (cover & anchor_bit) != 0 {
                let symbol_index = usize::from(sym_u16);
                out.start_flags[symbol_index] |= ANCHOR_FLAG;
                let count = usize::from(out.anchor_count);
                if count < out.anchors.len() {
                    out.anchors[count] = sym_u16;
                }
                out.anchor_count += 1;
                let lo = symbol_index & 0xFF;
                out.anchor_bloom_lo[lo >> 3] |= 1u8 << (lo & 7);
            }
        }
    }
}

/// Bitmask of pattern byte positions (`0..pattern_len`) that a symbol with packed transition
/// `mask` can cover inside any valid match of the tracked pattern.
#[inline(always)]
fn nfa_cover_mask(mask: u64, pattern_len: usize) -> u16 {
    let hit_inside = (mask >> 56) & 1;
    let all = (1u32 << pattern_len) - 1;
    if hit_inside != 0 {
        return narrow(all);
    }
    let emit = (mask & 0xFFFF) as u32;
    let cont_mask = ((mask >> 16) & 0xFFFF) as u32;
    let finish_mask = ((mask >> 32) & 0xFFFF) as u32;
    let shift = ((mask >> 48) & 15) as u32;
    let mut cover = 0u32;
    if emit != 0 {
        // Highest set bit `b` means phrase ends with `pattern[0..=b]`, covering `0..=b`.
        let max_b = 31 - emit.leading_zeros();
        cover |= (1u32 << (max_b + 1)) - 1;
    }
    if finish_mask != 0 {
        // Lowest set bit `b` means phrase starts with `pattern[b+1..pattern_len]`.
        let min_b = finish_mask.trailing_zeros();
        cover |= all ^ ((1u32 << (min_b + 1)) - 1);
    }
    if cont_mask != 0 {
        // Each set bit `e` means phrase matches `pattern[e + 1 - shift ..= e]`.
        let mut cm = cont_mask;
        let run = (1u32 << shift) - 1;
        while cm != 0 {
            let e = cm.trailing_zeros();
            cm &= cm - 1;
            cover |= run << (e + 1 - shift);
        }
    }
    narrow(cover)
}

/// Bit-parallel `O(phrase.len())` construction of one symbol's packed NFA transition word and
/// `start_flags` class from `char_mask` (works identically for exact and ASCII case-insensitive
/// patterns, `1 <= pattern_len <= 16`, and arbitrary phrase lengths `1..=272` including
/// `LongPrefix`es).
#[inline(always)]
fn build_symbol_nfa_entry(
    phrase: &[u8],
    char_mask: &[u32; 256],
    pattern_len: usize,
    accept_bit: u32,
    state_mask: u32,
) -> (u64, u8) {
    let mut state_zero = 0u32;
    let mut hit_inside = 0u32;
    let mut has_first_byte = 0u32;
    // Bit `k` of `alive` stays 1 while `phrase[0..=byte_index]` matches `pattern[k+1..=k+1+byte_index]`.
    let mut alive = state_mask;
    let mut finish_mask = 0u32;
    let prefix_len = phrase.len().min(pattern_len - 1);
    for (byte_index, &byte) in phrase[..prefix_len].iter().enumerate() {
        let cm = char_mask[usize::from(byte)];
        has_first_byte |= cm & 1;
        state_zero = ((state_zero << 1) | 1) & cm;
        hit_inside |= state_zero & accept_bit;
        let shift = byte_index + 1;
        alive &= cm >> shift;
        finish_mask |= alive & (accept_bit >> shift);
    }
    if phrase.len() >= pattern_len {
        alive = 0;
        for &byte in &phrase[prefix_len..] {
            let cm = char_mask[usize::from(byte)];
            has_first_byte |= cm & 1;
            state_zero = ((state_zero << 1) | 1) & cm;
            hit_inside |= state_zero & accept_bit;
        }
    }
    let emit = state_zero & state_mask;
    let (cont_mask, shift) = if alive != 0 && phrase.len() < pattern_len - 1 {
        let cont = (alive << phrase.len()) & state_mask;
        let shift = if cont != 0 { narrow(phrase.len()) } else { 0u8 };
        (cont, shift)
    } else {
        (0u32, 0u8)
    };
    let hit_bit = u64::from(hit_inside != 0);
    let mask = u64::from(emit)
        | (u64::from(cont_mask) << 16)
        | (u64::from(finish_mask) << 32)
        | (u64::from(shift) << 48)
        | (hit_bit << 56)
        | (u64::from(has_first_byte) << 57);
    let mut start_flag = if hit_inside != 0 {
        START_HIT
    } else if emit != 0 {
        START_EMIT
    } else {
        START_NONE
    };
    if (emit | cont_mask) != 0 {
        start_flag |= EXIT_NONZERO_FLAG;
    }
    if finish_mask != 0 {
        start_flag |= FINISH_FLAG;
    }
    (mask, start_flag)
}

/// Iterate over decoded phrase slices in a `Symbol` token range `tokens` (`U8` or continuous
/// `U12`) with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_symbol_phrase<T>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    mut tokens: Range<usize>,
    mut visitor: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    if symbol_table.has_long_prefixes() && !tokens.is_empty() {
        let code0 = symbol_table.token_at(payload, tokens.start);
        visitor(symbol_table.any_phrase(code0))?;
        tokens.start += 1;
    }
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in &payload[tokens] {
                visitor(symbol_table.phrase(usize::from(code)))?;
            }
        }
        SymbolWidth::U12 => {
            for token_index in tokens {
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// Iterate backward over decoded phrase slices in a `Symbol` token range `tokens` (`U8` or `U12`)
/// with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_symbol_phrase_reverse<T>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    mut visitor: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    if tokens.is_empty() {
        return ControlFlow::Continue(());
    }
    let has_lp = symbol_table.has_long_prefixes();
    let body_range = if has_lp {
        tokens.start + 1..tokens.end
    } else {
        tokens.clone()
    };
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in payload[body_range].iter().rev() {
                visitor(symbol_table.phrase(usize::from(code)))?;
            }
        }
        SymbolWidth::U12 => {
            let Range {
                start: token_start,
                end: mut token_index,
            } = body_range;
            while token_index > token_start {
                token_index -= 1;
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
            }
        }
    }
    if has_lp {
        let code0 = symbol_table.token_at(payload, tokens.start);
        visitor(symbol_table.any_phrase(code0))?;
    }
    ControlFlow::Continue(())
}

#[inline(always)]
fn short_slices_eq_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        fast_slice_eq(a, b)
    }
}

impl SymbolTable {
    /// Unified early-exit comparison + LCP over compressed `Symbol` tokens. When `STOP_AT_LEN` is
    /// true, stops as soon as `target.len()` bytes match (for `starts_with` and `lcp`).
    #[inline(always)]
    fn early_exit_cmp_lcp<const IGNORE_ASCII_CASE: bool, const STOP_AT_LEN: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &[u8],
    ) -> (Ordering, usize) {
        let mut pos = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let remaining = target.len() - pos;
            let check = phrase.len().min(remaining);
            let (p_slice, t_slice) = (&phrase[..check], &target[pos..pos + check]);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(p_slice, t_slice) {
                let lcp = lcp_len_case::<IGNORE_ASCII_CASE>(p_slice, t_slice);
                let ord = if IGNORE_ASCII_CASE {
                    p_slice[lcp]
                        .to_ascii_lowercase()
                        .cmp(&t_slice[lcp].to_ascii_lowercase())
                } else {
                    p_slice[lcp].cmp(&t_slice[lcp])
                };
                return ControlFlow::Break((ord, pos + lcp));
            }
            pos += check;
            if STOP_AT_LEN && pos == target.len() {
                return ControlFlow::Break((Ordering::Equal, pos));
            }
            if !STOP_AT_LEN && phrase.len() > remaining {
                return ControlFlow::Break((Ordering::Greater, pos));
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => (pos.cmp(&target.len()), pos),
        }
    }

    /// Early-exit equality check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_eq<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &[u8],
    ) -> bool {
        self.early_exit_cmp_lcp::<IGNORE_ASCII_CASE, false>(payload, tokens, target)
            .0
            == Ordering::Equal
    }

    /// Early-exit prefix check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_starts_with<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        prefix: &[u8],
    ) -> bool {
        self.early_exit_cmp_lcp::<IGNORE_ASCII_CASE, true>(payload, tokens, prefix)
            .1
            == prefix.len()
    }

    /// Early-exit backward suffix check distinguishing `Match`, `Mismatch`, and `NeedPrefix`
    /// (tokens matched the tail of `suffix` but had fewer than `suffix.len()` bytes).
    #[inline]
    pub(crate) fn early_exit_ends_with_status<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        suffix: &[u8],
    ) -> SuffixMatch {
        let mut remaining = suffix.len();
        if remaining == 0 {
            return SuffixMatch::Match;
        }
        match try_for_each_symbol_phrase_reverse(self, payload, tokens, |phrase| {
            let check = phrase.len().min(remaining);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                &phrase[phrase.len() - check..],
                &suffix[remaining - check..remaining],
            ) {
                return ControlFlow::Break(SuffixMatch::Mismatch);
            }
            remaining -= check;
            if remaining == 0 {
                return ControlFlow::Break(SuffixMatch::Match);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => SuffixMatch::NeedPrefix,
        }
    }

    /// Early-exit backward suffix check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_ends_with<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        suffix: &[u8],
    ) -> bool {
        self.early_exit_ends_with_status::<IGNORE_ASCII_CASE>(payload, tokens, suffix)
            == SuffixMatch::Match
    }

    /// Early-exit lexicographic comparison over a compressed `Symbol` token range `tokens`,
    /// returning both the [`Ordering`] and the exact longest common prefix length with `bound`.
    #[inline]
    pub(crate) fn early_exit_compare_lcp(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        bound: &[u8],
    ) -> (Ordering, usize) {
        self.early_exit_cmp_lcp::<false, false>(payload, tokens, bound)
    }

    /// Early-exit lexicographic comparison over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_compare(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        bound: &[u8],
    ) -> Ordering {
        self.early_exit_cmp_lcp::<false, false>(payload, tokens, bound)
            .0
    }

    /// Early-exit longest common prefix length (exact or ASCII-CI) between a compressed `Symbol`
    /// token range `tokens` and `target`.
    #[inline]
    pub(crate) fn early_exit_lcp<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &[u8],
    ) -> usize {
        self.early_exit_cmp_lcp::<IGNORE_ASCII_CASE, true>(payload, tokens, target)
            .1
    }

    /// Build a zero-allocation `O(log M)` first-token plan for exact equality (`!IS_PREFIX`) or
    /// `starts_with` (`IS_PREFIX`) on the strictly lex-sorted dictionary.
    pub(crate) fn build_lex_tok0_plan<const IS_PREFIX: bool>(&self, query: &[u8]) -> LexPlan {
        let mut plan = LexTok0Plan::empty();
        if query.is_empty() || self.body_count == 0 {
            return LexPlan::Empty;
        }
        let body_count = usize::from(self.body_count);
        let lp_count = usize::from(self.prefix_count);
        if IS_PREFIX {
            if query.len() <= usize::from(super::PHRASE_LEN_MAX)
                && let Some((lo, hi)) = lex_prefix_range(body_count, |i| self.phrase(i), query)
            {
                plan.body_accept_lo = narrow(lo);
                plan.body_accept_hi = narrow(hi);
            }
            if lp_count > 0
                && query.len() <= super::LONG_PREFIX_LEN_MAX
                && let Some((lo, hi)) = lex_prefix_range(lp_count, |i| self.long_prefix(i), query)
            {
                plan.lp_accept_lo = self.body_count + narrow::<u16, _>(lo);
                plan.lp_accept_hi = self.body_count + narrow::<u16, _>(hi);
            }
        }
        let mut overflowed = false;
        let max_prefix_len = query.len() - usize::from(IS_PREFIX);
        if max_prefix_len > 0 {
            let full_len = if IS_PREFIX { usize::MAX } else { query.len() };
            let body_cap = max_prefix_len.min(usize::from(super::PHRASE_LEN_MAX));
            overflowed |= plan.collect_prefixes(
                body_count,
                |i| self.phrase(i),
                &query[..body_cap],
                (full_len, 0),
            );
            if !overflowed && lp_count > 0 && max_prefix_len >= super::LONG_PREFIX_LEN_MIN {
                let lp_cap = max_prefix_len.min(super::LONG_PREFIX_LEN_MAX);
                overflowed |= plan.collect_prefixes(
                    lp_count,
                    |i| self.long_prefix(i),
                    &query[..lp_cap],
                    (full_len, self.body_count),
                );
            }
        }
        if overflowed {
            LexPlan::Overflowed
        } else if plan.body_accept_lo > plan.body_accept_hi
            && plan.lp_accept_lo > plan.lp_accept_hi
            && plan.undecided_len == 0
        {
            LexPlan::Empty
        } else {
            LexPlan::Ready(plan)
        }
    }
}

/// Outcome of building a zero-allocation `O(log M)` lex-sorted first-token plan.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LexPlan {
    /// No dictionary token can match or prefix the query (page can be pruned / rejected).
    Empty,
    /// More than 24 candidate prefix tokens matched; fall back to full verdict table.
    Overflowed,
    /// Ready to classify first tokens directly via `classify_tok0`.
    Ready(LexTok0Plan),
}

impl LexPlan {
    #[inline(always)]
    pub(crate) const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

/// Zero-allocation `O(log M)` first-token classification plan for `eq` and `starts_with` on
/// lex-sorted `SymbolTable`s: contiguous `[lo, hi]` accept ranges + `<= 24` undecided tokens.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LexTok0Plan {
    body_accept_lo: u16,
    body_accept_hi: u16,
    lp_accept_lo: u16,
    lp_accept_hi: u16,
    undecided_mask: u64,
    undecided_toks: [u16; 24],
    undecided_len: u8,
}

impl LexTok0Plan {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            body_accept_lo: u16::MAX,
            body_accept_hi: 0,
            lp_accept_lo: u16::MAX,
            lp_accept_hi: 0,
            undecided_mask: 0,
            undecided_toks: [u16::MAX; 24],
            undecided_len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn classify_tok0(&self, tok0: u16) -> Verdict {
        if (tok0 >= self.body_accept_lo && tok0 <= self.body_accept_hi)
            || (tok0 >= self.lp_accept_lo && tok0 <= self.lp_accept_hi)
        {
            return Verdict::Accept;
        }
        if (self.undecided_mask & (1u64 << (tok0 & 63))) != 0
            && self.undecided_toks[..usize::from(self.undecided_len)].contains(&tok0)
        {
            Verdict::Undecided
        } else {
            Verdict::Reject
        }
    }

    fn collect_prefixes<'a>(
        &mut self,
        count: usize,
        phrase: impl Fn(usize) -> &'a [u8],
        mut probe: &[u8],
        (full_needle_len, id_base): (usize, u16),
    ) -> bool {
        let mut hi = count;
        while !probe.is_empty() && hi > 0 {
            let (mut lo, mut r) = (0usize, hi);
            while lo < r {
                let mid = lo + ((r - lo) >> 1);
                if phrase(mid) <= probe {
                    lo = mid + 1;
                } else {
                    r = mid;
                }
            }
            if lo == 0 {
                break;
            }
            let idx = lo - 1;
            let ph = phrase(idx);
            if probe.starts_with(ph) {
                let tok_id = id_base + narrow::<u16, _>(idx);
                if ph.len() == full_needle_len {
                    self.body_accept_lo = tok_id;
                    self.body_accept_hi = tok_id;
                } else {
                    let slot = usize::from(self.undecided_len);
                    if slot >= self.undecided_toks.len() {
                        return true;
                    }
                    self.undecided_toks[slot] = tok_id;
                    self.undecided_mask |= 1u64 << (tok_id & 63);
                    self.undecided_len += 1;
                }
                if ph.len() <= 1 {
                    break;
                }
                probe = &probe[..ph.len() - 1];
            } else {
                let lcp = lcp_len(ph, probe);
                if lcp == 0 {
                    break;
                }
                probe = &probe[..lcp];
            }
            hi = idx;
        }
        false
    }
}

#[inline]
fn lex_prefix_range<'a>(
    count: usize,
    phrase: impl Fn(usize) -> &'a [u8],
    prefix: &[u8],
) -> Option<(usize, usize)> {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if phrase(mid) < prefix {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo >= count || !phrase(lo).starts_with(prefix) {
        return None;
    }
    let (mut l, mut r) = (lo + 1, count);
    while l < r {
        let mid = l + ((r - l) >> 1);
        if phrase(mid).starts_with(prefix) {
            l = mid + 1;
        } else {
            r = mid;
        }
    }
    Some((lo, l - 1))
}
