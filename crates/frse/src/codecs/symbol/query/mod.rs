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
    U12_BLOOM_MAX_PRODUCT,
};
pub(crate) use nfa::{NFA_PATTERN_LEN_MAX, NfaFilter};

use std::cmp::Ordering;
use std::ops::{ControlFlow, Range};

use super::decode::{read_packed_token, read_u12_token, unpack_u12_pair};
use super::{SymbolTable, SymbolWidth, U12_META_LEN_SHIFT, U12_META_OFF_MASK, u12_byte_offset};
use crate::codecs::{BetweenVerdict, Verdict};
use crate::util::bytes::{ascii_lower_word, lcp_len, lcp_len_case};
use crate::util::narrow;

/// Sentinel in `tok0_lcp` tables: token 0 starts with all of `target` (`cur_lcp == target.len()`).
pub(crate) const TOK0_LCP_MATCHED: u8 = 254;
/// Sentinel in `tok0_lcp` / `tok0_ord_lcp` / `tok0_max_lcp` tables: token 0 is undecided and
/// callers must inspect remaining tokens.
pub(crate) const TOK0_LCP_UNDECIDED: u8 = 255;
/// Base offset for `Ordering::Greater` entries in `tok0_ord_lcp` tables (`0..126` = `Less(lcp)`,
/// `126..252` = `Greater(lcp)`, `255` = `Undecided`).
pub(crate) const TOK0_ORD_GT_BASE: u8 = 126;
/// Sentinel in `tok0_ord_lcp` tables: token 0 is a prefix of `bound` (or `lcp >= 126`).
pub(crate) const TOK0_ORD_UNDECIDED: u8 = 255;

/// Lexicographic byte-slice comparison, optionally ASCII case-insensitive.
#[inline(always)]
pub(crate) fn cmp_bytes_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> Ordering {
    if !IGNORE_ASCII_CASE {
        return a.cmp(b);
    }
    let lcp = lcp_len_case::<true>(a, b);
    if lcp == a.len() || lcp == b.len() {
        a.len().cmp(&b.len())
    } else {
        a[lcp]
            .to_ascii_lowercase()
            .cmp(&b[lcp].to_ascii_lowercase())
    }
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

/// The [`NeedleHead`]s of an `IN` list, sorted and deduplicated, as
/// [`SymbolTable::build_in_verdicts`] takes them. Built once per list and reused across blocks.
#[derive(Debug, Clone)]
pub(crate) struct NeedleHeads(Box<[NeedleHead]>);

impl NeedleHeads {
    pub(crate) fn new<const IGNORE_ASCII_CASE: bool>(targets: &[&[u8]]) -> Self {
        let mut heads: Vec<NeedleHead> = targets
            .iter()
            .map(|&target| NeedleHead {
                head: head_be_case::<IGNORE_ASCII_CASE>(target),
                len: narrow(target.len().min(PHRASE_BYTES)),
            })
            .collect();
        heads.sort_unstable();
        // Duplicates would lengthen the verdict scan without changing its answer.
        heads.dedup();
        Self(heads.into_boxed_slice())
    }
}

/// Reversed last 16 bytes of each `IN` target, sorted and deduplicated, for
/// [`SymbolTable::build_in_suffix_verdicts`].
#[derive(Debug, Clone)]
pub(crate) struct NeedleTails(Box<[NeedleHead]>);

impl NeedleTails {
    pub(crate) fn new<const IGNORE_ASCII_CASE: bool>(targets: &[&[u8]]) -> Self {
        let mut tails: Vec<NeedleHead> = targets
            .iter()
            .map(|&target| NeedleHead {
                head: rev_tail_be_case::<IGNORE_ASCII_CASE>(target),
                len: narrow(target.len().min(PHRASE_BYTES)),
            })
            .collect();
        tails.sort_unstable();
        tails.dedup();
        Self(tails.into_boxed_slice())
    }
}

/// Reversed last `<= 16` bytes of `bytes`, left-aligned in a big-endian `u128` (the last byte
/// sits in bits `120..128`), optionally ASCII-lowercased.
#[inline(always)]
fn rev_tail_be_case<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u128 {
    let mut rev = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    let tail = &bytes[bytes.len() - len..];
    for i in 0..len {
        let b = tail[len - 1 - i];
        rev[i] = if IGNORE_ASCII_CASE {
            b.to_ascii_lowercase()
        } else {
            b
        };
    }
    u128::from_be_bytes(rev)
}

/// The first 16 bytes of `bytes`, zero-padded, as a big-endian `u128`: numeric order is the
/// lexicographic order of the padded bytes, and byte `i` sits in bits `120 - 8i..128 - 8i`.
#[inline(always)]
fn head_be(bytes: &[u8]) -> u128 {
    head_be_case::<false>(bytes)
}

#[inline(always)]
fn head_be_case<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u128 {
    let mut head = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    head[..len].copy_from_slice(&bytes[..len]);
    if IGNORE_ASCII_CASE {
        let lo = ascii_lower_word(u64::from_le_bytes([
            head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
        ]));
        let hi = ascii_lower_word(u64::from_le_bytes([
            head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
        ]));
        head[..8].copy_from_slice(&lo.to_le_bytes());
        head[8..].copy_from_slice(&hi.to_le_bytes());
    }
    u128::from_be_bytes(head)
}

/// The last 16 bytes of `bytes` as a big-endian `u128`, right-aligned (the last byte lowest).
#[inline(always)]
fn tail_be(bytes: &[u8]) -> u128 {
    let mut tail = [0u8; PHRASE_BYTES];
    let len = bytes.len().min(PHRASE_BYTES);
    tail[PHRASE_BYTES - len..].copy_from_slice(&bytes[bytes.len() - len..]);
    u128::from_be_bytes(tail)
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

/// Mask of the low `byte_count` bytes of a `u128` (`0..=16`).
#[inline(always)]
fn low_bytes_mask(byte_count: usize) -> u128 {
    assert!(
        byte_count <= PHRASE_BYTES,
        "a phrase compare spans at most 16 bytes"
    );
    if byte_count == 0 {
        0
    } else {
        u128::MAX >> (8 * (PHRASE_BYTES - byte_count))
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
    /// Reset `buffer` to one `Verdict::Reject` per table slot and return it for a builder to fill.
    fn reset_verdicts<'v>(&self, buffer: &'v mut Vec<Verdict>) -> &'v mut [Verdict] {
        buffer.clear();
        buffer.resize(self.table_capacity(), Verdict::Reject);
        buffer
    }

    /// Phrase `symbol_index` as a big-endian `u128`: its bytes from the top, then the table
    /// entry's padding (callers mask to the phrase length), and its length (`1..=16`).
    #[inline(always)]
    fn phrase_be(&self, symbol_index: usize) -> (u128, usize) {
        match self.width {
            SymbolWidth::U8 => (
                u128::from_be_bytes(self.table16[symbol_index]),
                usize::from(self.lens_pad[symbol_index]),
            ),
            SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 | SymbolWidth::U12 => {
                let meta = self.u12_meta[symbol_index];
                let off = (meta & U12_META_OFF_MASK) as usize;
                let len = (meta >> U12_META_LEN_SHIFT) as usize;
                let bytes: [u8; 16] = self.u12_bytes[off..off + 16]
                    .try_into()
                    .expect("u12_bytes carries 16-byte tail padding past every active phrase");
                (u128::from_be_bytes(bytes), len)
            }
        }
    }

    /// Fill `verdicts[..body_count]` via SWAR `phrase_be` and `verdicts[body_count..symbol_count]`
    /// via `long_prefix`.
    #[inline(always)]
    fn fill_verdicts_dual<'v>(
        &self,
        buffer: &'v mut Vec<Verdict>,
        mut on_body: impl FnMut(u128, usize) -> Verdict,
        mut on_prefix: impl FnMut(&[u8]) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let body_count = usize::from(self.body_count);
        for (symbol_index, slot) in verdicts.iter_mut().enumerate().take(body_count) {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            *slot = on_body(phrase, phrase_len);
        }
        for pi in 0..usize::from(self.prefix_count) {
            verdicts[body_count + pi] = on_prefix(self.long_prefix(pi));
        }
        verdicts
    }

    /// Fill `verdicts[..symbol_count]` across both body phrases and `LongPrefix`es.
    #[inline(always)]
    fn fill_verdicts_all<'v>(
        &self,
        buffer: &'v mut Vec<Verdict>,
        mut on_phrase: impl FnMut(&[u8]) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            *slot = on_phrase(self.any_phrase(symbol_index));
        }
        verdicts
    }

    /// Visit each active symbol's lexicographic `(Ordering, phrase_len)` against `bound` using
    /// big-endian `u128` SWAR compares for body phrases and slice compares for `LongPrefix`es.
    #[inline(always)]
    fn for_each_range_order(
        &self,
        bound: &[u8],
        verdicts: &mut [Verdict],
        mut on_slot: impl FnMut(&mut Verdict, Ordering, usize),
    ) {
        let bound_head = head_be(bound);
        let bound_len = bound.len();
        let body_count = usize::from(self.body_count);
        for (symbol_index, slot) in verdicts.iter_mut().enumerate().take(body_count) {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let mask = high_bytes_mask(phrase_len.min(bound_len));
            on_slot(slot, (phrase & mask).cmp(&(bound_head & mask)), phrase_len);
        }
        for pi in 0..usize::from(self.prefix_count) {
            let slot = &mut verdicts[body_count + pi];
            let phrase = self.long_prefix(pi);
            let check_len = phrase.len().min(bound_len);
            on_slot(
                slot,
                phrase[..check_len].cmp(&bound[..check_len]),
                phrase.len(),
            );
        }
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_eq(target)`.
    ///
    /// Caller must reject rows with `row_len != target.len()` before consulting `Verdict::Accept`
    /// (since every phrase is non-empty, a row of length `target.len()` whose first token equals
    /// `target` in full cannot have any remaining tokens).
    #[must_use]
    pub(crate) fn build_eq_verdicts<'v>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let target_head = head_be(target);
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let is_prefix =
                    len <= target.len() && (phrase ^ target_head) & high_bytes_mask(len) == 0;
                verdict_from_match(is_prefix, len == target.len())
            },
            |phrase| {
                let is_prefix = phrase.len() <= target.len() && phrase == &target[..phrase.len()];
                verdict_from_match(is_prefix, phrase.len() == target.len())
            },
        )
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive equality.
    #[must_use]
    pub(crate) fn build_eq_ignore_ascii_case_verdicts<'v>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_verdicts_all(buffer, |phrase| {
            let is_prefix = phrase.len() <= target.len()
                && phrase.eq_ignore_ascii_case(&target[..phrase.len()]);
            verdict_from_match(is_prefix, phrase.len() == target.len())
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts<'v>(
        &self,
        prefix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let prefix_head = head_be(prefix);
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let check_len = len.min(prefix.len());
                verdict_from_match(
                    (phrase ^ prefix_head) & high_bytes_mask(check_len) == 0,
                    len >= prefix.len(),
                )
            },
            |phrase| {
                let check_len = phrase.len().min(prefix.len());
                verdict_from_match(
                    phrase[..check_len] == prefix[..check_len],
                    phrase.len() >= prefix.len(),
                )
            },
        )
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive prefix.
    #[must_use]
    pub(crate) fn build_prefix_ignore_ascii_case_verdicts<'v>(
        &self,
        prefix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_verdicts_all(buffer, |phrase| {
            let check_len = phrase.len().min(prefix.len());
            verdict_from_match(
                phrase[..check_len].eq_ignore_ascii_case(&prefix[..check_len]),
                phrase.len() >= prefix.len(),
            )
        })
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_ends_with(suffix)`.
    #[must_use]
    pub(crate) fn build_suffix_verdicts<'v>(
        &self,
        suffix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let suffix_tail = tail_be(suffix);
        // A single-token row can have a LongPrefix as both its first and last token.
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                // Right-align the phrase: a phrase is never empty, so the shift is below 128.
                let phrase_tail = phrase >> (8 * (PHRASE_BYTES - len));
                let check_len = len.min(suffix.len());
                verdict_from_match(
                    (phrase_tail ^ suffix_tail) & low_bytes_mask(check_len) == 0,
                    len >= suffix.len(),
                )
            },
            |phrase| {
                let check_len = phrase.len().min(suffix.len());
                verdict_from_match(
                    phrase[phrase.len() - check_len..] == suffix[suffix.len() - check_len..],
                    phrase.len() >= suffix.len(),
                )
            },
        )
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) ASCII case-insensitive suffix.
    #[must_use]
    pub(crate) fn build_suffix_ignore_ascii_case_verdicts<'v>(
        &self,
        suffix: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.fill_verdicts_all(buffer, |phrase| {
            let check_len = phrase.len().min(suffix.len());
            verdict_from_match(
                phrase[phrase.len() - check_len..]
                    .eq_ignore_ascii_case(&suffix[suffix.len() - check_len..]),
                phrase.len() >= suffix.len(),
            )
        })
    }

    /// Shared `u128` big-endian SWAR range verdict builder for `lt`, `le`, `gt`, and `ge`.
    #[inline(always)]
    fn build_range_verdicts_be<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
        classify: impl Fn(Ordering, usize, usize) -> Verdict,
    ) -> &'v [Verdict] {
        let verdicts = self.reset_verdicts(buffer);
        let bound_len = bound.len();
        self.for_each_range_order(bound, verdicts, |slot, order, phrase_len| {
            *slot = classify(order, phrase_len, bound_len);
        });
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_lt(bound)`.
    #[must_use]
    pub(crate) fn build_lt_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            upper_bound_verdict(order, phrase_len, bound_len, false)
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_le(bound)`.
    #[must_use]
    pub(crate) fn build_le_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            upper_bound_verdict(order, phrase_len, bound_len, true)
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
        buffer.clear();
        buffer.resize(self.table_capacity(), BetweenVerdict::Reject);
        let lo_head = head_be(lower);
        let hi_head = head_be(upper);
        let lo_len = lower.len();
        let hi_len = upper.len();
        let combine = |lo_v: Verdict, hi_v: Verdict| match (lo_v, hi_v) {
            (Verdict::Reject, _) | (_, Verdict::Reject) => BetweenVerdict::Reject,
            (Verdict::Accept, Verdict::Accept) => BetweenVerdict::Accept,
            (Verdict::Undecided, Verdict::Accept) => BetweenVerdict::CheckLower,
            (Verdict::Accept, Verdict::Undecided) => BetweenVerdict::CheckUpper,
            (Verdict::Undecided, Verdict::Undecided) => BetweenVerdict::CheckBoth,
        };
        let body_count = usize::from(self.body_count);
        for (symbol_index, slot) in buffer.iter_mut().enumerate().take(body_count) {
            let (phrase, phrase_len) = self.phrase_be(symbol_index);
            let lo_mask = high_bytes_mask(phrase_len.min(lo_len));
            let lo_v = lower_bound_verdict(
                (phrase & lo_mask).cmp(&(lo_head & lo_mask)),
                phrase_len,
                lo_len,
                lower_incl,
            );
            if lo_v == Verdict::Reject {
                continue;
            }
            let hi_mask = high_bytes_mask(phrase_len.min(hi_len));
            let hi_v = upper_bound_verdict(
                (phrase & hi_mask).cmp(&(hi_head & hi_mask)),
                phrase_len,
                hi_len,
                upper_incl,
            );
            *slot = combine(lo_v, hi_v);
        }
        for pi in 0..usize::from(self.prefix_count) {
            let phrase = self.long_prefix(pi);
            let lo_check = phrase.len().min(lo_len);
            let lo_v = lower_bound_verdict(
                phrase[..lo_check].cmp(&lower[..lo_check]),
                phrase.len(),
                lo_len,
                lower_incl,
            );
            if lo_v == Verdict::Reject {
                continue;
            }
            let hi_check = phrase.len().min(hi_len);
            let hi_v = upper_bound_verdict(
                phrase[..hi_check].cmp(&upper[..hi_check]),
                phrase.len(),
                hi_len,
                upper_incl,
            );
            buffer[body_count + pi] = combine(lo_v, hi_v);
        }
        buffer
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
        let mut freq = [0u32; 256];
        let norm = |b: u8| {
            usize::from(if ignore_ascii_case {
                b.to_ascii_lowercase()
            } else {
                b
            })
        };
        let body_count = usize::from(self.body_count);
        for idx in 0..body_count {
            for &b in self.phrase(idx) {
                freq[norm(b)] += 1;
            }
        }
        for &b in &self.prefix_bytes {
            freq[norm(b)] += 1;
        }
        // Reject immediately if any byte of `needle` is absent from both the dictionary and `cp`.
        let mut cp_present = [false; 256];
        for &b in cp {
            cp_present[norm(b)] = true;
        }
        for &b in needle {
            let nb = norm(b);
            if freq[nb] == 0 && !cp_present[nb] {
                return None;
            }
        }
        let max_off = needle.len() - win;
        let offsets = [0, max_off / 4, max_off / 2, (max_off * 3) / 4, max_off];
        let mut best_off = 0usize;
        let mut best_key = (true, u32::MAX, u32::MAX);
        for off in offsets {
            let cand = &needle[off..off + win];
            let in_cp = !cp.is_empty() && {
                if ignore_ascii_case {
                    cp.windows(win).any(|w| w.eq_ignore_ascii_case(cand))
                } else {
                    cp.windows(win).any(|w| w == cand)
                }
            };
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

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_gt(bound)`.
    #[must_use]
    pub(crate) fn build_gt_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            lower_bound_verdict(order, phrase_len, bound_len, false)
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_ge(bound)`.
    #[must_use]
    pub(crate) fn build_ge_verdicts<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        self.build_range_verdicts_be(bound, buffer, |order, phrase_len, bound_len| {
            lower_bound_verdict(order, phrase_len, bound_len, true)
        })
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// Returns `Reject` if `phrase` is not a prefix of any target in `targets`, otherwise
    /// `Undecided` (safe fast rejection for multi-target `IN` lists). `heads` holds the targets'
    /// first 16 bytes, sorted so each symbol binary-searches them instead of comparing every
    /// target (`O(S log T)` per block instead of `O(S * T)`).
    #[must_use]
    pub(crate) fn build_in_verdicts<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        heads: &NeedleHeads,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let heads = &*heads.0;
        let check_head = |phrase_be: u128, check_len: usize| {
            let mask = high_bytes_mask(check_len);
            let phrase = phrase_be & mask;
            // Heads starting with the phrase's bytes form one sorted run starting at the first
            // head `>= phrase`; at most 15 shorter zero-padded heads can precede a matching target.
            let run_start = heads.partition_point(|needle| needle.head < phrase);
            let is_prefix = heads[run_start..]
                .iter()
                .take_while(|needle| needle.head & mask == phrase)
                .any(|needle| usize::from(needle.len) >= check_len);
            if is_prefix {
                Verdict::Undecided
            } else {
                Verdict::Reject
            }
        };
        // LongPrefix phrases are >= 17 bytes, so any matching target has `needle.len == 16` and
        // exact 16-byte head equality.
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let norm = if IGNORE_ASCII_CASE {
                    let bytes = phrase.to_be_bytes();
                    let lo = ascii_lower_word(u64::from_le_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
                        bytes[7],
                    ]));
                    let hi = ascii_lower_word(u64::from_le_bytes([
                        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                        bytes[15],
                    ]));
                    let mut lowered = [0u8; 16];
                    lowered[..8].copy_from_slice(&lo.to_le_bytes());
                    lowered[8..].copy_from_slice(&hi.to_le_bytes());
                    u128::from_be_bytes(lowered)
                } else {
                    phrase
                };
                check_head(norm, len)
            },
            |phrase| check_head(head_be_case::<IGNORE_ASCII_CASE>(phrase), PHRASE_BYTES),
        )
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// A row's final token of decoded length `L` can end a matching target only if its last
    /// `min(L, 16)` bytes match the suffix of at least one target of length `>= min(L, 16)`.
    #[must_use]
    pub(crate) fn build_in_suffix_verdicts<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        tails: &NeedleTails,
        buffer: &'v mut Vec<Verdict>,
    ) -> &'v [Verdict] {
        let tails = &*tails.0;
        let check_tail = |rev_be: u128, check_len: usize| {
            let mask = high_bytes_mask(check_len);
            let phrase = rev_be & mask;
            let run_start = tails.partition_point(|needle| needle.head < phrase);
            let is_suffix = tails[run_start..]
                .iter()
                .take_while(|needle| needle.head & mask == phrase)
                .any(|needle| usize::from(needle.len) >= check_len);
            if is_suffix {
                Verdict::Undecided
            } else {
                Verdict::Reject
            }
        };
        self.fill_verdicts_dual(
            buffer,
            |phrase, len| {
                let bytes = phrase.to_be_bytes();
                check_tail(rev_tail_be_case::<IGNORE_ASCII_CASE>(&bytes[..len]), len)
            },
            |phrase| check_tail(rev_tail_be_case::<IGNORE_ASCII_CASE>(phrase), PHRASE_BYTES),
        )
    }

    /// Build per-symbol first-token exact-LCP table for O(1) `Delta16 + Symbol` `eq` / `starts_with`.
    ///
    /// - `0..254`: exact `lcp(phrase, target)` decided by token 0 (`lcp < phrase.len() && lcp < target.len()`).
    /// - `TOK0_LCP_MATCHED (254)`: `phrase` starts with all of `target` (`lcp == target.len()`).
    /// - `TOK0_LCP_UNDECIDED (255)`: `phrase` is a strict prefix of `target` (or `lcp >= 254`).
    #[must_use]
    pub(crate) fn build_prefix_tok0_lcp<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        target: &[u8],
        buffer: &'v mut Vec<u8>,
    ) -> &'v [u8] {
        buffer.clear();
        buffer.resize(self.table_capacity(), TOK0_LCP_UNDECIDED);
        let tlen = target.len();
        for (sym, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            let phrase = self.any_phrase(sym);
            let lcp = lcp_len_case::<IGNORE_ASCII_CASE>(phrase, target);
            *slot = if lcp == tlen {
                TOK0_LCP_MATCHED
            } else if lcp < phrase.len() && lcp < usize::from(TOK0_LCP_MATCHED) {
                narrow(lcp)
            } else {
                TOK0_LCP_UNDECIDED
            };
        }
        buffer
    }

    /// Build per-symbol first-token `(Ordering, lcp)` table for O(1) `Delta16 + Symbol` range scans.
    ///
    /// - `0..126`: `Ordering::Less` with exact `lcp = val`.
    /// - `126..252`: `Ordering::Greater` with exact `lcp = val - 126`.
    /// - `TOK0_ORD_UNDECIDED (255)`: `phrase` is a prefix of `bound` (or `lcp >= 126`).
    #[must_use]
    pub(crate) fn build_range_tok0_ord_lcp<'v>(
        &self,
        bound: &[u8],
        buffer: &'v mut Vec<u8>,
    ) -> &'v [u8] {
        buffer.clear();
        buffer.resize(self.table_capacity(), TOK0_ORD_UNDECIDED);
        let blen = bound.len();
        let max_lcp = usize::from(TOK0_ORD_GT_BASE);
        for (sym, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            let phrase = self.any_phrase(sym);
            let check = phrase.len().min(blen);
            let lcp = lcp_len(&phrase[..check], &bound[..check]);
            *slot = if lcp < check {
                if lcp < max_lcp {
                    let lcp_u8: u8 = narrow(lcp);
                    if phrase[lcp] < bound[lcp] {
                        lcp_u8
                    } else {
                        TOK0_ORD_GT_BASE + lcp_u8
                    }
                } else {
                    TOK0_ORD_UNDECIDED
                }
            } else if phrase.len() > blen && blen < max_lcp {
                let blen_u8: u8 = narrow(blen);
                TOK0_ORD_GT_BASE + blen_u8
            } else {
                TOK0_ORD_UNDECIDED
            };
        }
        buffer
    }

    /// Build per-symbol first-token maximum-LCP table against sorted `sorted_needles` for O(1)
    /// `Delta16 + Symbol` `IN`-list quarter rejection.
    ///
    /// - `0..255`: exact `max_{n in sorted_needles} lcp(phrase, n)` strictly `< phrase.len()`,
    ///   meaning any row starting with this token disagrees with every needle at or before byte `val`.
    /// - `TOK0_LCP_UNDECIDED (255)`: `phrase` is a prefix of at least one needle (or `max_lcp >= 255`).
    #[must_use]
    pub(crate) fn build_in_tok0_max_lcp<'v, const IGNORE_ASCII_CASE: bool>(
        &self,
        sorted_needles: &[&[u8]],
        buffer: &'v mut Vec<u8>,
    ) -> &'v [u8] {
        buffer.clear();
        buffer.resize(self.table_capacity(), TOK0_LCP_UNDECIDED);
        if sorted_needles.is_empty() {
            return buffer;
        }
        for (sym, slot) in buffer
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count()))
        {
            let phrase = self.any_phrase(sym);
            let (max_lcp, _) = max_lcp_in_sorted::<IGNORE_ASCII_CASE>(phrase, sorted_needles);
            *slot = if max_lcp < phrase.len() && max_lcp < usize::from(TOK0_LCP_UNDECIDED) {
                narrow(max_lcp)
            } else {
                TOK0_LCP_UNDECIDED
            };
        }
        buffer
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
        prepare_scratch_tail(&mut out.nfa_masks, symbol_count, capacity, 0);
        prepare_scratch_tail(&mut out.start_flags, symbol_count, capacity, START_NONE);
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
        let body_count = usize::from(self.body_count);
        let mut any_start_symbol = false;
        let (mut pos_counts, mut pos_weights) =
            ([0u16; NFA_PATTERN_LEN_MAX], [0u32; NFA_PATTERN_LEN_MAX]);
        let mut active_covers = [(0u16, 0u16); 4096];
        let mut active_count = 0usize;
        let mut record = |symbol_index: usize, phrase: &[u8]| {
            let (mask, start_flag) =
                build_symbol_nfa_entry(phrase, &char_mask, pattern_len, accept_bit, state_mask);
            out.nfa_masks[symbol_index] = mask;
            out.start_flags[symbol_index] = start_flag;
            if mask != 0 {
                any_start_symbol |= (start_flag & START_MASK) != START_NONE;
                let cm = nfa_cover_mask(mask, pattern_len);
                active_covers[active_count] = (narrow(symbol_index), cm);
                active_count += 1;
                accumulate_cover_weights(symbol_index, cm, &mut pos_counts, &mut pos_weights);
            }
        };
        for symbol_index in 0..body_count {
            record(symbol_index, self.phrase(symbol_index));
        }
        for symbol_index in body_count..symbol_count {
            record(symbol_index, self.long_prefix(symbol_index - body_count));
        }
        let anchors_info = populate_nfa_anchors(
            &mut out.start_flags,
            &active_covers[..active_count],
            pattern_len,
            (&pos_counts, &pos_weights),
            (any_start_symbol, self.width == SymbolWidth::U8),
        );
        out.char_mask = char_mask;
        out.anchor_bloom_lo = anchors_info.bloom_lo;
        out.u12_bloom_hi = anchors_info.bloom_hi;
        out.anchors = anchors_info.anchors;
        out.anchor_count = anchors_info.anchor_count;
        out.state_mask = state_mask;
        out.pattern_len = narrow(pattern_len);
        out.anchor_pos = anchors_info.anchor_pos;
        out.no_start_symbols = !any_start_symbol || anchors_info.min_count == 0;
        out.u12_bloom_eligible = anchors_info.u12_bloom_eligible;
    }
}

/// Zipf-rank weight numerator for `0..4096` `U12` symbol indices (`ZIPF_WEIGHT_NUM / (bucket * 64 + 16)`).
const ZIPF_WEIGHT_NUM: u32 = 8192;

/// Precomputed Zipf-rank weights `ZIPF_WEIGHT_NUM / (bucket * 64 + 16)` for `symbol_index >> 6`
/// (`0..64`, covering all `0..4096` `U12` symbols), eliminating a hardware `u32` division per
/// non-zero symbol while keeping every weight `>= 1`.
const ZIPF_WEIGHT_LUT: [u32; 64] = {
    let mut lut = [0u32; 64];
    let mut i = 0u32;
    while i < 64 {
        lut[i as usize] = ZIPF_WEIGHT_NUM / (i * 64 + 16);
        i += 1;
    }
    lut
};
const _: () = assert!(ZIPF_WEIGHT_LUT[63] >= 1);

#[inline(always)]
fn accumulate_cover_weights(
    symbol_index: usize,
    mut bits: u16,
    pos_counts: &mut [u16; NFA_PATTERN_LEN_MAX],
    pos_weights: &mut [u32; NFA_PATTERN_LEN_MAX],
) {
    let w = ZIPF_WEIGHT_LUT[symbol_index >> 6];
    while bits != 0 {
        let bit = bits.trailing_zeros() as usize;
        pos_counts[bit] += 1;
        pos_weights[bit] = pos_weights[bit].saturating_add(w);
        bits &= bits - 1;
    }
}

#[inline(always)]
fn prepare_scratch_tail<T: Copy>(buf: &mut Vec<T>, active: usize, capacity: usize, zero: T) {
    if buf.len() < capacity {
        buf.resize(capacity, zero);
    } else {
        buf.truncate(capacity);
    }
    buf[active..capacity].fill(zero);
}

struct NfaAnchorsInfo {
    anchor_pos: u8,
    min_count: u16,
    bloom_lo: [u8; 32],
    bloom_hi: [u8; 32],
    anchors: [u16; 4],
    anchor_count: u16,
    u12_bloom_eligible: bool,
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
/// `start_flags`, populating small-anchor codes and 256-bit SIMD bitset/Bloom projections.
fn populate_nfa_anchors(
    start_flags: &mut [u8],
    active_covers: &[(u16, u16)],
    pattern_len: usize,
    (pos_counts, pos_weights): (&[u16; NFA_PATTERN_LEN_MAX], &[u32; NFA_PATTERN_LEN_MAX]),
    (any_start_symbol, is_u8): (bool, bool),
) -> NfaAnchorsInfo {
    let mut anchor_pos = 0usize;
    let mut min_count = u16::MAX;
    let mut best_key = (u8::MAX, u32::MAX, u16::MAX);
    for k in 0..pattern_len {
        let count = pos_counts[k];
        if count == 0 {
            min_count = 0;
            anchor_pos = k;
            break;
        }
        // Preserve SIMD tier priority (exact `<= 4`, Bloom `<= 22`, scalar `> 22`) so Zipf
        // weighting never demotes a SIMD-eligible anchor into scalar tile scanning.
        let tier = if count <= 4 {
            0u8
        } else if !is_u8 && count <= 22 {
            1u8
        } else {
            2u8
        };
        let key = (tier, pos_weights[k], count);
        if key < best_key {
            best_key = key;
            min_count = count;
            anchor_pos = k;
        }
    }
    let anchor_bit = 1u16 << anchor_pos;
    let mut bloom_lo = [0u8; 32];
    let mut bloom_hi = [0u8; 32];
    let mut anchors = [0u16; 4];
    let mut anchor_count = 0u16;
    if any_start_symbol && min_count > 0 {
        for &(sym_u16, cover) in active_covers {
            if (cover & anchor_bit) != 0 {
                let symbol_index = usize::from(sym_u16);
                start_flags[symbol_index] |= ANCHOR_FLAG;
                let count = usize::from(anchor_count);
                if count < anchors.len() {
                    anchors[count] = sym_u16;
                }
                anchor_count += 1;
                let lo = symbol_index & 0xFF;
                bloom_lo[lo >> 3] |= 1u8 << (lo & 7);
                if !is_u8 {
                    let hi = (symbol_index >> 4) & 0xFF;
                    bloom_hi[hi >> 3] |= 1u8 << (hi & 7);
                }
            }
        }
    }
    let u12_bloom_eligible = if !is_u8 && anchor_count > 4 {
        let pop_lo: u32 = bloom_lo.iter().map(|b| b.count_ones()).sum();
        let pop_hi: u32 = bloom_hi.iter().map(|b| b.count_ones()).sum();
        pop_lo * pop_hi <= U12_BLOOM_MAX_PRODUCT
    } else {
        false
    };
    NfaAnchorsInfo {
        anchor_pos: narrow(anchor_pos),
        min_count,
        bloom_lo,
        bloom_hi,
        anchors,
        anchor_count,
        u12_bloom_eligible,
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
        SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
            for token_index in tokens {
                visitor(symbol_table.phrase(read_packed_token(
                    symbol_table.width,
                    payload,
                    token_index,
                )))?;
            }
        }
        SymbolWidth::U12 => {
            let Range {
                start: mut token_index,
                end: token_end,
            } = tokens;
            if token_index < token_end && (token_index & 1) != 0 {
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
                token_index += 1;
            }
            let mut byte_offset = u12_byte_offset(token_index);
            while token_index + 2 <= token_end {
                let (code0, code1) = unpack_u12_pair([
                    payload[byte_offset],
                    payload[byte_offset + 1],
                    payload[byte_offset + 2],
                ]);
                visitor(symbol_table.phrase(code0))?;
                visitor(symbol_table.phrase(code1))?;
                byte_offset += 3;
                token_index += 2;
            }
            if token_index < token_end {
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
        SymbolWidth::U9 | SymbolWidth::U10 | SymbolWidth::U11 => {
            let Range {
                start: token_start,
                end: mut token_index,
            } = body_range;
            while token_index > token_start {
                token_index -= 1;
                visitor(symbol_table.phrase(read_packed_token(
                    symbol_table.width,
                    payload,
                    token_index,
                )))?;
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

/// Inline equality for two equal-length byte slices, avoiding libc `memcmp` call/stub overhead on
/// `1..=16`-byte symbol phrases.
#[inline(always)]
fn short_slice_eq(a: &[u8], b: &[u8]) -> bool {
    assert_eq!(a.len(), b.len(), "short_slice_eq requires equal lengths");
    let len = a.len();
    match len {
        0 => true,
        1 => a[0] == b[0],
        2 => {
            u16::from_ne_bytes(*a.first_chunk::<2>().expect("len == 2"))
                == u16::from_ne_bytes(*b.first_chunk::<2>().expect("len == 2"))
        }
        3 => {
            u16::from_ne_bytes(*a.first_chunk::<2>().expect("len == 3"))
                == u16::from_ne_bytes(*b.first_chunk::<2>().expect("len == 3"))
                && a[2] == b[2]
        }
        4..=7 => {
            let tail = len - 4;
            u32::from_ne_bytes(*a.first_chunk::<4>().expect("len >= 4"))
                == u32::from_ne_bytes(*b.first_chunk::<4>().expect("len >= 4"))
                && u32::from_ne_bytes(*a[tail..].first_chunk::<4>().expect("tail >= 4"))
                    == u32::from_ne_bytes(*b[tail..].first_chunk::<4>().expect("tail >= 4"))
        }
        8..=15 => {
            let tail = len - 8;
            u64::from_ne_bytes(*a.first_chunk::<8>().expect("len >= 8"))
                == u64::from_ne_bytes(*b.first_chunk::<8>().expect("len >= 8"))
                && u64::from_ne_bytes(*a[tail..].first_chunk::<8>().expect("tail >= 8"))
                    == u64::from_ne_bytes(*b[tail..].first_chunk::<8>().expect("tail >= 8"))
        }
        16 => {
            u128::from_ne_bytes(*a.first_chunk::<16>().expect("len == 16"))
                == u128::from_ne_bytes(*b.first_chunk::<16>().expect("len == 16"))
        }
        _ => a == b,
    }
}

/// Inline single-phrase comparison + LCP step for [`SymbolTable::early_exit_compare_lcp`],
/// avoiding out-of-line closure and `lcp_len` calls on `1..=16`-byte phrases.
#[inline(always)]
fn cmp_phrase_lcp(
    phrase: &[u8],
    bound: &[u8],
    bound_position: &mut usize,
) -> ControlFlow<(Ordering, usize)> {
    let remaining = bound.len() - *bound_position;
    let check = phrase.len().min(remaining);
    let p_slice = &phrase[..check];
    let b_slice = &bound[*bound_position..*bound_position + check];
    if !short_slice_eq(p_slice, b_slice) {
        let mut lcp = 0usize;
        if check >= 8 {
            let x = u64::from_le_bytes(*p_slice.first_chunk::<8>().expect("check >= 8"))
                ^ u64::from_le_bytes(*b_slice.first_chunk::<8>().expect("check >= 8"));
            if x != 0 {
                lcp = (x.trailing_zeros() >> 3) as usize;
                return ControlFlow::Break((
                    p_slice[lcp].cmp(&b_slice[lcp]),
                    *bound_position + lcp,
                ));
            }
            lcp = 8;
        }
        while lcp < check && p_slice[lcp] == b_slice[lcp] {
            lcp += 1;
        }
        return ControlFlow::Break((p_slice[lcp].cmp(&b_slice[lcp]), *bound_position + lcp));
    }
    *bound_position += check;
    if phrase.len() > remaining {
        return ControlFlow::Break((Ordering::Greater, *bound_position));
    }
    ControlFlow::Continue(())
}

#[inline(always)]
fn short_slices_eq_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        short_slice_eq(a, b)
    }
}

impl SymbolTable {
    /// Early-exit equality check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_eq<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        target: &[u8],
    ) -> bool {
        let mut target_position = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let len = phrase.len();
            if target_position + len > target.len()
                || !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                    phrase,
                    &target[target_position..target_position + len],
                )
            {
                return ControlFlow::Break(false);
            }
            target_position += len;
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => target_position == target.len(),
        }
    }

    /// Early-exit prefix check over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_starts_with<const IGNORE_ASCII_CASE: bool>(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        prefix: &[u8],
    ) -> bool {
        let mut prefix_position = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let check = phrase.len().min(prefix.len() - prefix_position);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                &phrase[..check],
                &prefix[prefix_position..prefix_position + check],
            ) {
                return ControlFlow::Break(false);
            }
            prefix_position += check;
            if prefix_position == prefix.len() {
                return ControlFlow::Break(true);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => prefix_position == prefix.len(),
        }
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
        let mut remaining = suffix.len();
        if remaining == 0 {
            return true;
        }
        match try_for_each_symbol_phrase_reverse(self, payload, tokens, |phrase| {
            let check = phrase.len().min(remaining);
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(
                &phrase[phrase.len() - check..],
                &suffix[remaining - check..remaining],
            ) {
                return ControlFlow::Break(false);
            }
            remaining -= check;
            if remaining == 0 {
                return ControlFlow::Break(true);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(result) => result,
            ControlFlow::Continue(()) => remaining == 0,
        }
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
        let mut bound_position = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            cmp_phrase_lcp(phrase, bound, &mut bound_position)
        }) {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => (bound_position.cmp(&bound.len()), bound_position),
        }
    }

    /// Early-exit lexicographic comparison over a compressed `Symbol` token range `tokens`.
    #[inline]
    pub(crate) fn early_exit_compare(
        &self,
        payload: &[u8],
        tokens: Range<usize>,
        bound: &[u8],
    ) -> Ordering {
        self.early_exit_compare_lcp(payload, tokens, bound).0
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
        let mut matched = 0usize;
        match try_for_each_symbol_phrase(self, payload, tokens, |phrase| {
            let check = phrase.len().min(target.len() - matched);
            let p_slice = &phrase[..check];
            let t_slice = &target[matched..matched + check];
            if !short_slices_eq_case::<IGNORE_ASCII_CASE>(p_slice, t_slice) {
                let lcp = if IGNORE_ASCII_CASE {
                    p_slice
                        .iter()
                        .zip(t_slice.iter())
                        .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
                        .count()
                } else {
                    lcp_len(p_slice, t_slice)
                };
                return ControlFlow::Break(matched + lcp);
            }
            matched += check;
            if matched == target.len() {
                return ControlFlow::Break(matched);
            }
            ControlFlow::Continue(())
        }) {
            ControlFlow::Break(res) => res,
            ControlFlow::Continue(()) => matched,
        }
    }

    /// Build a zero-allocation `O(log M)` first-token equality plan on a strictly lex-sorted
    /// dictionary (`FLAG_LEX_SORTED_SYMS`).
    ///
    /// Sound for arbitrary valid (including non-greedy/untrusted) token streams: collects every
    /// body and `LongPrefix` symbol whose phrase is a prefix of `needle`.
    pub(crate) fn build_lex_eq_plan(&self, needle: &[u8]) -> LexEqPlan {
        let mut plan = LexEqPlan::empty();
        if needle.is_empty() || self.body_count == 0 {
            return plan;
        }
        let mut col = LexPrefixCollector {
            exact_tok: &mut plan.exact_tok,
            out: &mut plan.prefix_toks,
            out_len: &mut plan.prefix_len,
            out_mask: &mut plan.prefix_mask,
            overflowed: &mut plan.overflowed,
        };
        let body_count = usize::from(self.body_count);
        let body_cap = needle.len().min(usize::from(super::PHRASE_LEN_MAX));
        collect_lex_prefixes(
            body_count,
            |i| self.phrase(i),
            &needle[..body_cap],
            (needle.len(), 0),
            &mut col,
        );
        let lp_count = usize::from(self.prefix_count);
        if lp_count > 0 && needle.len() >= super::LONG_PREFIX_LEN_MIN {
            let lp_cap = needle.len().min(super::LONG_PREFIX_LEN_MAX);
            collect_lex_prefixes(
                lp_count,
                |i| self.long_prefix(i),
                &needle[..lp_cap],
                (needle.len(), self.body_count),
                &mut col,
            );
        }
        plan
    }

    /// Build a zero-allocation `O(log M)` first-token `starts_with` plan on a strictly lex-sorted
    /// dictionary (`FLAG_LEX_SORTED_SYMS`).
    pub(crate) fn build_lex_prefix_plan(&self, prefix: &[u8]) -> LexPrefixPlan {
        let mut plan = LexPrefixPlan::empty();
        if prefix.is_empty() || self.body_count == 0 {
            return plan;
        }
        let body_count = usize::from(self.body_count);
        if prefix.len() <= usize::from(super::PHRASE_LEN_MAX)
            && let Some((lo, hi)) = lex_prefix_range(body_count, |i| self.phrase(i), prefix)
        {
            plan.body_accept_lo = narrow(lo);
            plan.body_accept_hi = narrow(hi);
        }
        let lp_count = usize::from(self.prefix_count);
        if lp_count > 0
            && prefix.len() <= super::LONG_PREFIX_LEN_MAX
            && let Some((lo, hi)) = lex_prefix_range(lp_count, |i| self.long_prefix(i), prefix)
        {
            plan.lp_accept_lo = self.body_count + narrow::<u16, _>(lo);
            plan.lp_accept_hi = self.body_count + narrow::<u16, _>(hi);
        }
        let mut ignored_exact = u16::MAX;
        if prefix.len() > 1 {
            let mut col = LexPrefixCollector {
                exact_tok: &mut ignored_exact,
                out: &mut plan.undecided_toks,
                out_len: &mut plan.undecided_len,
                out_mask: &mut plan.undecided_mask,
                overflowed: &mut plan.overflowed,
            };
            let strict_body = (prefix.len() - 1).min(usize::from(super::PHRASE_LEN_MAX));
            collect_lex_prefixes(
                body_count,
                |i| self.phrase(i),
                &prefix[..strict_body],
                (usize::MAX, 0),
                &mut col,
            );
            if lp_count > 0 && prefix.len() > super::LONG_PREFIX_LEN_MIN {
                let strict_lp = (prefix.len() - 1).min(super::LONG_PREFIX_LEN_MAX);
                collect_lex_prefixes(
                    lp_count,
                    |i| self.long_prefix(i),
                    &prefix[..strict_lp],
                    (usize::MAX, self.body_count),
                    &mut col,
                );
            }
        }
        plan
    }
}

/// Zero-allocation `O(log M)` first-token classification plan for `eq` on lex-sorted `SymbolTable`s.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LexEqPlan {
    exact_tok: u16,
    prefix_mask: u64,
    prefix_toks: [u16; 24],
    prefix_len: u8,
    overflowed: bool,
}

impl LexEqPlan {
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            exact_tok: u16::MAX,
            prefix_mask: 0,
            prefix_toks: [u16::MAX; 24],
            prefix_len: 0,
            overflowed: false,
        }
    }

    #[inline(always)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.exact_tok == u16::MAX && self.prefix_len == 0 && !self.overflowed
    }

    #[inline(always)]
    pub(crate) const fn overflowed(&self) -> bool {
        self.overflowed
    }

    #[inline(always)]
    pub(crate) fn classify_tok0(&self, tok0: u16) -> Verdict {
        if tok0 == self.exact_tok {
            return Verdict::Accept;
        }
        if (self.prefix_mask & (1u64 << (tok0 & 63))) == 0 {
            return Verdict::Reject;
        }
        let n = usize::from(self.prefix_len);
        for &cand in &self.prefix_toks[..n] {
            if tok0 == cand {
                return Verdict::Undecided;
            }
        }
        Verdict::Reject
    }
}

/// Zero-allocation `O(log M)` first-token classification plan for `starts_with` on lex-sorted
/// `SymbolTable`s: contiguous `[lo, hi]` accept ranges + `<= 24` strict-prefix undecided tokens.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LexPrefixPlan {
    body_accept_lo: u16,
    body_accept_hi: u16,
    lp_accept_lo: u16,
    lp_accept_hi: u16,
    undecided_mask: u64,
    undecided_toks: [u16; 24],
    undecided_len: u8,
    overflowed: bool,
}

impl LexPrefixPlan {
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
            overflowed: false,
        }
    }

    #[inline(always)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.body_accept_lo > self.body_accept_hi
            && self.lp_accept_lo > self.lp_accept_hi
            && self.undecided_len == 0
            && !self.overflowed
    }

    #[inline(always)]
    pub(crate) const fn overflowed(&self) -> bool {
        self.overflowed
    }

    #[inline(always)]
    pub(crate) fn classify_tok0(&self, tok0: u16) -> Verdict {
        if (tok0 >= self.body_accept_lo && tok0 <= self.body_accept_hi)
            || (tok0 >= self.lp_accept_lo && tok0 <= self.lp_accept_hi)
        {
            return Verdict::Accept;
        }
        if (self.undecided_mask & (1u64 << (tok0 & 63))) == 0 {
            return Verdict::Reject;
        }
        let n = usize::from(self.undecided_len);
        for &cand in &self.undecided_toks[..n] {
            if tok0 == cand {
                return Verdict::Undecided;
            }
        }
        Verdict::Reject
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

struct LexPrefixCollector<'a> {
    exact_tok: &'a mut u16,
    out: &'a mut [u16; 24],
    out_len: &'a mut u8,
    out_mask: &'a mut u64,
    overflowed: &'a mut bool,
}

fn collect_lex_prefixes<'a>(
    count: usize,
    phrase: impl Fn(usize) -> &'a [u8],
    mut probe: &[u8],
    (full_needle_len, id_base): (usize, u16),
    col: &mut LexPrefixCollector<'_>,
) {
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
                *col.exact_tok = tok_id;
            } else if usize::from(*col.out_len) < col.out.len() {
                col.out[usize::from(*col.out_len)] = tok_id;
                *col.out_mask |= 1u64 << (tok_id & 63);
                *col.out_len += 1;
            } else {
                *col.overflowed = true;
                break;
            }
            if ph.len() <= 1 {
                break;
            }
            probe = &probe[..ph.len() - 1];
            hi = idx;
        } else {
            let lcp = lcp_len(ph, probe);
            if lcp == 0 {
                break;
            }
            probe = &probe[..lcp];
            hi = idx;
        }
    }
}
