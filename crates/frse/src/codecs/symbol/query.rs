//! Compressed-domain query primitives for `SymbolTable` (`U8` and continuous `U12`): first-token
//! verdicts, early-exit token equality/prefix/suffix/range/case-insensitive comparisons, and the
//! homomorphic Shift-And NFA ([`NfaFilter`]) for exact `CONTAINS(needle)`.
//!
//! The `& (N - 1)` code masks here follow the trust requirement in `decode.rs`: they elide bounds
//! checks and are only correct on validated streams (every code `< symbol_count`).

use std::cmp::Ordering;
use std::ops::{ControlFlow, Range};

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{SYMBOLS_MAX, SymbolStream, SymbolTable, SymbolWidth, u12_byte_offset};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_eq_ignore_case, lcp_len, slice_contains,
};
use crate::util::narrow;
use crate::util::u64_to_usize;

/// Three-way first-token verdict for O(1) compressed-domain equality, prefix, and range filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Verdict {
    Reject = 0,
    Accept = 1,
    Undecided = 2,
}

/// Homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition
/// `(emit, cont_mask, finish_mask, shift, hit_inside)` into one `u64` (fixed-width padded,
/// zero bounds checks):
/// - For `needle.len() <= 16`: **100% exact** (`is_exact == true`, zero false positives, zero decoding).
/// - For `needle.len() > 16`: exact filter on the last 16 bytes of `needle`.
/// - 4-way/8-way chunk fast-skip: `(entry0 | ... | entry7) == 0` skips 8 whole phrases in one check.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter {
    nfa_masks: Vec<u64>,
    char_mask: [u32; 256],
    /// Bytes of the tracked pattern: the needle's last `<= 16` bytes.
    pattern_len: u8,
    state_mask: u32,
    is_exact: bool,
    /// Byte length of the whole needle: rows shorter than this cannot contain it.
    needle_len: u64,
}

impl NfaFilter {
    /// True iff `needle.len() <= 16` (meaning an NFA hit guarantees an exact match without decoding).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_exact(&self) -> bool {
        self.is_exact
    }

    /// Byte length of the needle this filter was built for.
    #[inline(always)]
    #[must_use]
    pub(crate) fn needle_len(&self) -> usize {
        u64_to_usize(self.needle_len)
    }

    /// Compute exact `end_state` for a prefix known not to already contain `pattern`
    /// (scans at most 15 tail bytes).
    #[inline(always)]
    #[must_use]
    pub(crate) fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pattern_len <= 1 || prefix.is_empty() {
            return 0;
        }
        // Only the last `pattern_len - 1` bytes can start a match that ends past `prefix`; a
        // shorter prefix is scanned whole (saturating to 0 is the intended clamp).
        let start = prefix
            .len()
            .saturating_sub(usize::from(self.pattern_len) - 1);
        let mut state = 0u32;
        for &byte in &prefix[start..] {
            state = ((state << 1) | 1) & self.char_mask[usize::from(byte)];
        }
        state & self.state_mask
    }

    #[inline(always)]
    fn step(transition: u64, state: &mut u32, hit: &mut u32) {
        *hit |= ((transition >> 56) as u32) | (*state & ((transition >> 32) as u32) & 0xFFFF);
        // The result keeps 16 state bits, so only the low 16 bits of each field matter.
        *state = (((*state << ((transition >> 48) & 15)) & (((transition >> 16) & 0xFFFF) as u32))
            | ((transition & 0xFFFF) as u32))
            & 0xFFFF;
    }

    /// 8-way super-block monotonic fast-skipping `U8` NFA scan (for 64-row group pre-filter).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8_super(&self, compressed: &[u8]) -> bool {
        if compressed.is_empty() || self.nfa_masks.is_empty() {
            return self.pattern_len == 0;
        }
        let Some(nfa_masks) = self.nfa_masks.first_chunk::<256>() else {
            unreachable!("a non-empty U8 NFA table has exactly 256 entries");
        };
        let mut state = 0u32;
        let mut hit = 0u32;
        let (chunks8, remainder8) = compressed.as_chunks::<8>();
        for chunk in chunks8 {
            let entry0 = nfa_masks[usize::from(chunk[0])];
            let entry1 = nfa_masks[usize::from(chunk[1])];
            let entry2 = nfa_masks[usize::from(chunk[2])];
            let entry3 = nfa_masks[usize::from(chunk[3])];
            let entry4 = nfa_masks[usize::from(chunk[4])];
            let entry5 = nfa_masks[usize::from(chunk[5])];
            let entry6 = nfa_masks[usize::from(chunk[6])];
            let entry7 = nfa_masks[usize::from(chunk[7])];
            if (entry0 | entry1 | entry2 | entry3 | entry4 | entry5 | entry6 | entry7) == 0 {
                state = 0;
                continue;
            }
            Self::step(entry0, &mut state, &mut hit);
            Self::step(entry1, &mut state, &mut hit);
            Self::step(entry2, &mut state, &mut hit);
            Self::step(entry3, &mut state, &mut hit);
            Self::step(entry4, &mut state, &mut hit);
            Self::step(entry5, &mut state, &mut hit);
            Self::step(entry6, &mut state, &mut hit);
            Self::step(entry7, &mut state, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &code in remainder8 {
            let entry = nfa_masks[usize::from(code)];
            if entry == 0 {
                state = 0;
                continue;
            }
            Self::step(entry, &mut state, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U8` NFA scan (zero bounds checks).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8(&self, compressed: &[u8], mut state: u32) -> bool {
        if compressed.is_empty() || self.nfa_masks.is_empty() {
            return self.pattern_len == 0;
        }
        let Some(nfa_masks) = self.nfa_masks.first_chunk::<256>() else {
            unreachable!("a non-empty U8 NFA table has exactly 256 entries");
        };
        let mut hit = 0u32;
        let (chunks, remainder) = compressed.as_chunks::<4>();
        for chunk in chunks {
            let entry0 = nfa_masks[usize::from(chunk[0])];
            let entry1 = nfa_masks[usize::from(chunk[1])];
            let entry2 = nfa_masks[usize::from(chunk[2])];
            let entry3 = nfa_masks[usize::from(chunk[3])];
            if (entry0 | entry1 | entry2 | entry3) == 0 {
                state = 0;
                continue;
            }
            Self::step(entry0, &mut state, &mut hit);
            Self::step(entry1, &mut state, &mut hit);
            Self::step(entry2, &mut state, &mut hit);
            Self::step(entry3, &mut state, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &code in remainder {
            let entry = nfa_masks[usize::from(code)];
            if entry == 0 {
                state = 0;
                continue;
            }
            Self::step(entry, &mut state, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code continuous `U12` NFA scan over token range `tokens`
    /// (zero table bounds checks and zero parity branches; supports arbitrary even/odd token
    /// offsets, power-of-two table tiers, and 64-row super-block scans).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12(&self, payload: &[u8], tokens: Range<usize>, state: u32) -> bool {
        if tokens.is_empty() || self.nfa_masks.is_empty() {
            return self.pattern_len == 0;
        }
        match self.nfa_masks.len() {
            16 => self.scan_u12_tier::<16>(payload, tokens, state),
            64 => self.scan_u12_tier::<64>(payload, tokens, state),
            256 => self.scan_u12_tier::<256>(payload, tokens, state),
            512 => self.scan_u12_tier::<512>(payload, tokens, state),
            1024 => self.scan_u12_tier::<1024>(payload, tokens, state),
            2048 => self.scan_u12_tier::<2048>(payload, tokens, state),
            SYMBOLS_MAX => self.scan_u12_tier::<SYMBOLS_MAX>(payload, tokens, state),
            other => unreachable!("U12 NFA table size {other} is not a power-of-two tier"),
        }
    }

    #[inline(always)]
    fn scan_u12_tier<const N: usize>(
        &self,
        payload: &[u8],
        Range {
            start: mut token_index,
            end: token_end,
        }: Range<usize>,
        mut state: u32,
    ) -> bool {
        let Some(nfa_masks) = self.nfa_masks.first_chunk::<N>() else {
            unreachable!("the U12 NFA table size matches its dispatched power-of-two tier");
        };
        // Trusted-stream mask: a no-op on validated codes (see the `decode.rs` module docs).
        let mask64 = (N - 1) as u64;
        let mask32: u32 = narrow(N - 1);
        let mask = N - 1;
        let mut hit = 0u32;
        let bit_shift = (token_index & 1) * 4;
        let mut byte_offset = u12_byte_offset(token_index);
        while token_index + 4 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<8>())
        {
            let word = u64::from_le_bytes(*chunk) >> bit_shift;
            let entry0 = nfa_masks[u64_to_usize(word & mask64)];
            let entry1 = nfa_masks[u64_to_usize((word >> 12) & mask64)];
            let entry2 = nfa_masks[u64_to_usize((word >> 24) & mask64)];
            let entry3 = nfa_masks[u64_to_usize((word >> 36) & mask64)];
            byte_offset += 6;
            token_index += 4;
            if (entry0 | entry1 | entry2 | entry3) == 0 {
                state = 0;
                continue;
            }
            Self::step(entry0, &mut state, &mut hit);
            Self::step(entry1, &mut state, &mut hit);
            Self::step(entry2, &mut state, &mut hit);
            Self::step(entry3, &mut state, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        while token_index + 2 <= token_end
            && let Some(chunk) = payload
                .get(byte_offset..)
                .and_then(|slice| slice.first_chunk::<4>())
        {
            let word = u32::from_le_bytes(*chunk) >> bit_shift;
            let entry0 = nfa_masks[(word & mask32) as usize];
            let entry1 = nfa_masks[((word >> 12) & mask32) as usize];
            byte_offset += 3;
            token_index += 2;
            if (entry0 | entry1) == 0 {
                state = 0;
                continue;
            }
            Self::step(entry0, &mut state, &mut hit);
            Self::step(entry1, &mut state, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        while token_index < token_end {
            let entry = nfa_masks[read_u12_token(payload, token_index) & mask];
            if entry != 0 {
                Self::step(entry, &mut state, &mut hit);
                if hit != 0 {
                    return true;
                }
            } else {
                state = 0;
            }
            token_index += 1;
        }
        hit != 0
    }
}

impl SymbolTable {
    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_eq(target)`.
    ///
    /// Caller must reject rows with `row_len != target.len()` before consulting `Verdict::Accept`
    /// (since every phrase is non-empty, a row of length `target.len()` whose first token equals
    /// `target` in full cannot have any remaining tokens).
    #[must_use]
    pub(crate) fn build_eq_verdicts(&self, target: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            *slot = if phrase.len() > target.len() || phrase != &target[..phrase.len()] {
                Verdict::Reject
            } else if phrase.len() == target.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive equality.
    #[must_use]
    pub(crate) fn build_eq_ignore_ascii_case_verdicts(&self, target: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            *slot = if phrase.len() > target.len()
                || !ascii_eq_ignore_case(phrase, &target[..phrase.len()])
            {
                Verdict::Reject
            } else if phrase.len() == target.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts(&self, prefix: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(prefix.len());
            *slot = if phrase[..check_len] != prefix[..check_len] {
                Verdict::Reject
            } else if phrase.len() >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive prefix.
    #[must_use]
    pub(crate) fn build_prefix_ignore_ascii_case_verdicts(&self, prefix: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(prefix.len());
            *slot = if !ascii_eq_ignore_case(&phrase[..check_len], &prefix[..check_len]) {
                Verdict::Reject
            } else if phrase.len() >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_ends_with(suffix)`.
    #[must_use]
    pub(crate) fn build_suffix_verdicts(&self, suffix: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(suffix.len());
            *slot = if phrase[phrase.len() - check_len..] != suffix[suffix.len() - check_len..] {
                Verdict::Reject
            } else if phrase.len() >= suffix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) ASCII case-insensitive suffix.
    #[must_use]
    pub(crate) fn build_suffix_ignore_ascii_case_verdicts(&self, suffix: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(suffix.len());
            *slot = if !ascii_eq_ignore_case(
                &phrase[phrase.len() - check_len..],
                &suffix[suffix.len() - check_len..],
            ) {
                Verdict::Reject
            } else if phrase.len() >= suffix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_lt(bound)`.
    #[must_use]
    pub(crate) fn build_lt_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(bound.len());
            *slot = match phrase[..check_len].cmp(&bound[..check_len]) {
                Ordering::Less => Verdict::Accept,
                Ordering::Greater => Verdict::Reject,
                Ordering::Equal => {
                    if phrase.len() < bound.len() {
                        Verdict::Undecided
                    } else {
                        Verdict::Reject
                    }
                }
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_le(bound)`.
    #[must_use]
    pub(crate) fn build_le_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(bound.len());
            *slot = match phrase[..check_len].cmp(&bound[..check_len]) {
                Ordering::Less => Verdict::Accept,
                Ordering::Greater => Verdict::Reject,
                Ordering::Equal => {
                    if phrase.len() > bound.len() {
                        Verdict::Reject
                    } else {
                        // Even when `phrase.len() == bound.len()`, subsequent tokens would make
                        // the row strictly greater than `bound`, so check row/remaining tokens.
                        Verdict::Undecided
                    }
                }
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_gt(bound)`.
    #[must_use]
    pub(crate) fn build_gt_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(bound.len());
            *slot = match phrase[..check_len].cmp(&bound[..check_len]) {
                Ordering::Greater => Verdict::Accept,
                Ordering::Less => Verdict::Reject,
                Ordering::Equal => {
                    if phrase.len() > bound.len() {
                        Verdict::Accept
                    } else {
                        Verdict::Undecided
                    }
                }
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_ge(bound)`.
    #[must_use]
    pub(crate) fn build_ge_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let check_len = phrase.len().min(bound.len());
            *slot = match phrase[..check_len].cmp(&bound[..check_len]) {
                Ordering::Greater => Verdict::Accept,
                Ordering::Less => Verdict::Reject,
                Ordering::Equal => {
                    if phrase.len() >= bound.len() {
                        Verdict::Accept
                    } else {
                        Verdict::Undecided
                    }
                }
            };
        }
        verdicts
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// Returns `Reject` if `phrase` is not a prefix of any target in `targets`, otherwise
    /// `Undecided` (safe fast rejection for multi-target `IN` lists).
    #[must_use]
    pub(crate) fn build_in_verdicts(&self, targets: &[&[u8]]) -> Vec<Verdict> {
        let mut verdicts = vec![Verdict::Reject; self.table_capacity()];
        for (symbol_index, slot) in verdicts
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            for &target in targets {
                if phrase.len() <= target.len() && phrase == &target[..phrase.len()] {
                    *slot = Verdict::Undecided;
                    break;
                }
            }
        }
        verdicts
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        self.build_nfa_filter_inner(needle, CaseMatch::Exact)
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for ASCII case-insensitive
    /// `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter_ignore_ascii_case(&self, needle: &[u8]) -> NfaFilter {
        self.build_nfa_filter_inner(needle, CaseMatch::AsciiInsensitive)
    }

    fn build_nfa_filter_inner(&self, needle: &[u8], case: CaseMatch) -> NfaFilter {
        let ignore_ascii_case = case == CaseMatch::AsciiInsensitive;
        let needle_len = u64::try_from(needle.len()).expect("a slice length fits u64 on 64-bit");
        let mut nfa_masks = vec![0u64; self.table_capacity()];
        // The 32-bit NFA tracks at most the needle's last 16 bytes (`is_exact` is false beyond
        // that, and hits are verified on decoded rows); a shorter needle is used whole.
        let pattern = &needle[needle.len().saturating_sub(16)..];
        let pattern_len = pattern.len();
        let is_exact = needle.len() <= 16;

        let mut char_mask = [0u32; 256];
        for (bit_offset, &byte) in pattern.iter().enumerate() {
            if ignore_ascii_case && byte.is_ascii_alphabetic() {
                char_mask[usize::from(byte.to_ascii_lowercase())] |= 1u32 << bit_offset;
                char_mask[usize::from(byte.to_ascii_uppercase())] |= 1u32 << bit_offset;
            } else {
                char_mask[usize::from(byte)] |= 1u32 << bit_offset;
            }
        }
        let state_mask = if pattern_len <= 1 {
            0
        } else {
            (1u32 << (pattern_len - 1)) - 1
        };

        if pattern_len == 0 {
            return NfaFilter {
                nfa_masks,
                char_mask,
                pattern_len: 0,
                state_mask,
                is_exact: true,
                needle_len,
            };
        }

        let eq_slice = |left: &[u8], right: &[u8]| -> bool {
            if ignore_ascii_case {
                ascii_eq_ignore_case(left, right)
            } else {
                left == right
            }
        };

        for (symbol_index, slot) in nfa_masks
            .iter_mut()
            .enumerate()
            .take(usize::from(self.symbol_count))
        {
            let phrase = self.phrase(symbol_index);
            let phrase_len = phrase.len();
            let hit_inside = u64::from(
                phrase_len >= pattern_len
                    && if ignore_ascii_case {
                        ascii_contains_ignore_case(phrase, pattern)
                    } else {
                        slice_contains(phrase, pattern)
                    },
            );

            let mut emit = 0u16;
            let mut finish_mask = 0u16;
            let mut cont_mask = 0u16;
            let mut shift = 0u8;

            if pattern_len > 1 {
                let prefix_max = (pattern_len - 1).min(phrase_len);
                for bit_index in 0..prefix_max {
                    let prefix_len = bit_index + 1;
                    if eq_slice(&phrase[phrase_len - prefix_len..], &pattern[..prefix_len]) {
                        emit |= 1u16 << bit_index;
                    }
                }
                for state_bit in 0..(pattern_len - 1) {
                    let suffix_remainder = pattern_len - (state_bit + 1);
                    if phrase_len >= suffix_remainder
                        && eq_slice(
                            &phrase[..suffix_remainder],
                            &pattern[state_bit + 1..pattern_len],
                        )
                    {
                        finish_mask |= 1u16 << state_bit;
                    }
                }
                if phrase_len < pattern_len - 1 {
                    for end_bit in phrase_len..(pattern_len - 1) {
                        if eq_slice(phrase, &pattern[end_bit + 1 - phrase_len..end_bit + 1]) {
                            cont_mask |= 1u16 << end_bit;
                        }
                    }
                    if cont_mask != 0 {
                        shift = narrow(phrase_len);
                    }
                }
            }

            *slot = u64::from(emit)
                | (u64::from(cont_mask) << 16)
                | (u64::from(finish_mask) << 32)
                | (u64::from(shift) << 48)
                | (hit_inside << 56);
        }

        NfaFilter {
            nfa_masks,
            char_mask,
            pattern_len: narrow(pattern_len),
            state_mask,
            is_exact,
            needle_len,
        }
    }
}

/// How `build_nfa_filter_inner` compares needle bytes with phrase bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaseMatch {
    /// Bytes must be equal.
    Exact,
    /// ASCII letters match either case; other bytes must be equal.
    AsciiInsensitive,
}

#[inline(always)]
fn symbol_code_at(symbol_table: &SymbolTable, payload: &[u8], token_index: usize) -> usize {
    match symbol_table.width {
        SymbolWidth::U8 => usize::from(payload[token_index]),
        SymbolWidth::U12 => read_u12_token(payload, token_index),
    }
}

/// Which token of a row a verdict table judges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeToken {
    /// The row's first token (equality, prefix, and range verdicts).
    First,
    /// The row's last token (suffix verdicts).
    Last,
}

/// A per-symbol [`Verdict`] table paired with the row token it judges.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TokenVerdicts<'a> {
    verdicts: &'a [Verdict],
    probe: ProbeToken,
}

impl<'a> TokenVerdicts<'a> {
    /// Verdicts on each row's first token.
    #[inline(always)]
    pub(crate) const fn first(verdicts: &'a [Verdict]) -> Self {
        Self {
            verdicts,
            probe: ProbeToken::First,
        }
    }

    /// Verdicts on each row's last token.
    #[inline(always)]
    pub(crate) const fn last(verdicts: &'a [Verdict]) -> Self {
        Self {
            verdicts,
            probe: ProbeToken::Last,
        }
    }
}

/// Shared first-token (or last-token, per `token_verdicts`) verdict scanner for `Direct + Symbol`
/// filters, supporting active selection-mask pushdown and NULL exclusion. `check_undecided`
/// receives the row's token range.
#[inline(always)]
pub(crate) fn scan_symbol_verdicts(
    stream: SymbolStream<'_>,
    token_verdicts: TokenVerdicts<'_>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut precheck: impl FnMut(usize) -> Option<bool>,
    mut check_undecided: impl FnMut(Range<usize>) -> bool,
) {
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;
    let TokenVerdicts { verdicts, probe } = token_verdicts;
    let row_count = active_rows.row_count();
    if !active_rows.is_masked() {
        // Zero-overhead fast path for dense non-nullable full scans.
        for row_id in 0..row_count {
            if let Some(decided) = precheck(row_id) {
                if decided {
                    set_bit(output_bitmap, row_id);
                }
                continue;
            }
            let token_start = token_offsets[row_id] as usize;
            let token_end = token_offsets[row_id + 1] as usize;
            assert!(
                token_start < token_end,
                "precheck decides empty rows, so a scanned row has a token to probe"
            );
            let probe_index = match probe {
                ProbeToken::First => token_start,
                ProbeToken::Last => token_end - 1,
            };
            match verdicts[symbol_code_at(symbol_table, payload, probe_index)] {
                Verdict::Reject => {}
                Verdict::Accept => set_bit(output_bitmap, row_id),
                Verdict::Undecided => {
                    if check_undecided(token_start..token_end) {
                        set_bit(output_bitmap, row_id);
                    }
                }
            }
        }
        return;
    }

    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    for (word_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
        let mut active = active_rows.word(word_index);
        if active == 0 {
            continue;
        }
        let base_row = word_index * BITMAP_WORD_BITS;
        let mut bits = 0u64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let row_id = base_row + bit;
            if let Some(decided) = precheck(row_id) {
                if decided {
                    bits |= 1u64 << bit;
                }
                continue;
            }
            let token_start = token_offsets[row_id] as usize;
            let token_end = token_offsets[row_id + 1] as usize;
            assert!(
                token_start < token_end,
                "precheck decides empty rows, so a scanned row has a token to probe"
            );
            let probe_index = match probe {
                ProbeToken::First => token_start,
                ProbeToken::Last => token_end - 1,
            };
            match verdicts[symbol_code_at(symbol_table, payload, probe_index)] {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << bit,
                Verdict::Undecided => {
                    if check_undecided(token_start..token_end) {
                        bits |= 1u64 << bit;
                    }
                }
            }
        }
        *out_word = bits;
    }
}

/// Exact decoded-byte equality between two compressed `Symbol` token ranges `left` and `right`.
///
/// Fast-skips identical aligned tokens without dictionary lookups (preserving word-wise speed on
/// canonically encoded rows) and resolves differing tokens by comparing decoded phrase slices
/// without allocating, ensuring exactness even on non-greedy or adversarially crafted wires.
#[inline]
pub(crate) fn symbol_streams_eq(
    symbol_table: &SymbolTable,
    payload: &[u8],
    Range {
        start: mut left_position,
        end: left_end,
    }: Range<usize>,
    Range {
        start: mut right_position,
        end: right_end,
    }: Range<usize>,
) -> bool {
    let mut left_phrase: &[u8] = &[];
    let mut right_phrase: &[u8] = &[];
    loop {
        if left_phrase.is_empty() && right_phrase.is_empty() {
            match symbol_table.width {
                SymbolWidth::U8 => {
                    let skip = lcp_len(
                        &payload[left_position..left_end],
                        &payload[right_position..right_end],
                    );
                    left_position += skip;
                    right_position += skip;
                }
                SymbolWidth::U12 => {
                    while left_position < left_end && right_position < right_end {
                        let left_code = read_u12_token(payload, left_position);
                        let right_code = read_u12_token(payload, right_position);
                        if left_code != right_code {
                            left_phrase = symbol_table.phrase(left_code);
                            right_phrase = symbol_table.phrase(right_code);
                            left_position += 1;
                            right_position += 1;
                            break;
                        }
                        left_position += 1;
                        right_position += 1;
                    }
                }
            }
            if left_phrase.is_empty() && right_phrase.is_empty() {
                if left_position == left_end || right_position == right_end {
                    return left_position == left_end && right_position == right_end;
                }
                left_phrase =
                    symbol_table.phrase(symbol_code_at(symbol_table, payload, left_position));
                right_phrase =
                    symbol_table.phrase(symbol_code_at(symbol_table, payload, right_position));
                left_position += 1;
                right_position += 1;
            }
        } else if left_phrase.is_empty() {
            if left_position == left_end {
                return false;
            }
            left_phrase = symbol_table.phrase(symbol_code_at(symbol_table, payload, left_position));
            left_position += 1;
        } else if right_phrase.is_empty() {
            if right_position == right_end {
                return false;
            }
            right_phrase =
                symbol_table.phrase(symbol_code_at(symbol_table, payload, right_position));
            right_position += 1;
        }

        let common_len = left_phrase.len().min(right_phrase.len());
        // Each iteration must consume phrase bytes, or the loop would never end.
        assert!(
            common_len > 0,
            "SymbolTable construction and wire validation reject zero-length phrases"
        );
        if left_phrase[..common_len] != right_phrase[..common_len] {
            return false;
        }
        left_phrase = &left_phrase[common_len..];
        right_phrase = &right_phrase[common_len..];
    }
}

trait NfaScanner {
    fn is_exact(&self) -> bool;
    fn needle_len(&self) -> usize;
    fn scan_super(&self, payload: &[u8], tokens: Range<usize>) -> bool;
    fn scan_row(&self, payload: &[u8], tokens: Range<usize>) -> bool;
}

struct U8NfaScanner<'a>(&'a NfaFilter);

impl NfaScanner for U8NfaScanner<'_> {
    #[inline(always)]
    fn is_exact(&self) -> bool {
        self.0.is_exact()
    }

    #[inline(always)]
    fn needle_len(&self) -> usize {
        self.0.needle_len()
    }

    #[inline(always)]
    fn scan_super(&self, payload: &[u8], tokens: Range<usize>) -> bool {
        self.0.scan_u8_super(&payload[tokens])
    }

    #[inline(always)]
    fn scan_row(&self, payload: &[u8], tokens: Range<usize>) -> bool {
        self.0.scan_u8(&payload[tokens], 0)
    }
}

struct U12NfaScanner<'a>(&'a NfaFilter);

impl NfaScanner for U12NfaScanner<'_> {
    #[inline(always)]
    fn is_exact(&self) -> bool {
        self.0.is_exact()
    }

    #[inline(always)]
    fn needle_len(&self) -> usize {
        self.0.needle_len()
    }

    #[inline(always)]
    fn scan_super(&self, payload: &[u8], tokens: Range<usize>) -> bool {
        self.0.scan_u12(payload, tokens, 0)
    }

    #[inline(always)]
    fn scan_row(&self, payload: &[u8], tokens: Range<usize>) -> bool {
        self.0.scan_u12(payload, tokens, 0)
    }
}

/// Shared 64-row super-block NFA `CONTAINS` driver parameterized by `(scanner, verify_decoded)`.
#[inline(always)]
fn filter_contains_direct_symbol_with<S: NfaScanner>(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    scanner: S,
    mut verify_decoded: impl FnMut(&[u8]) -> bool,
) {
    let SymbolStream {
        symbol_table,
        token_offsets,
        payload,
    } = stream;
    let is_exact = scanner.is_exact();
    let needle_len = scanner.needle_len();
    let row_count = active_rows.row_count();
    let mut row_buffer = Vec::new();
    let word_count = row_count.div_ceil(BITMAP_WORD_BITS);
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
        let mut active = active_rows.word(group_index);
        if active == 0 {
            continue;
        }
        let group_start = group_index * BITMAP_WORD_BITS;
        let group_end = (group_start + BITMAP_WORD_BITS).min(row_count);
        let (group_token_start, group_token_end) = (
            token_offsets[group_start] as usize,
            token_offsets[group_end] as usize,
        );
        if group_token_start == group_token_end
            || !scanner.scan_super(payload, group_token_start..group_token_end)
        {
            continue;
        }
        let mut bits = 0u64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let row_id = group_start + bit;
            let row_len = (row_out_offsets[row_id + 1] - row_out_offsets[row_id]) as usize;
            if row_len < needle_len {
                continue;
            }
            let (token_start, token_end) = (
                token_offsets[row_id] as usize,
                token_offsets[row_id + 1] as usize,
            );
            if !scanner.scan_row(payload, token_start..token_end) {
                continue;
            }
            if is_exact {
                bits |= 1u64 << bit;
            } else {
                // Cannot overflow: `row_len` is a `u32` difference (`config.rs` const assert).
                let required = row_len + DECODE_BUFFER_PADDING as usize;
                if row_buffer.len() < required {
                    row_buffer.resize(required, 0);
                }
                let decoded_len = symbol_table.decode_random_access_tokens_exact(
                    payload,
                    token_start..token_end,
                    &mut row_buffer[..row_len],
                );
                if verify_decoded(&row_buffer[..decoded_len]) {
                    bits |= 1u64 << bit;
                }
            }
        }
        *out_word = bits;
    }
}

#[inline(always)]
fn filter_contains_direct_symbol_dispatch(
    stream: SymbolStream<'_>,
    filter: &NfaFilter,
    row_out_offsets: &[u32],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    verify_decoded: impl FnMut(&[u8]) -> bool,
) {
    match stream.symbol_table.width {
        SymbolWidth::U8 => filter_contains_direct_symbol_with(
            stream,
            row_out_offsets,
            active_rows,
            output_bitmap,
            U8NfaScanner(filter),
            verify_decoded,
        ),
        SymbolWidth::U12 => filter_contains_direct_symbol_with(
            stream,
            row_out_offsets,
            active_rows,
            output_bitmap,
            U12NfaScanner(filter),
            verify_decoded,
        ),
    }
}

/// Vectorized `Direct + Symbol` `CONTAINS(needle)` filter with 64-row super-block NFA fast-skip.
pub(crate) fn filter_contains_direct_symbol(
    stream: SymbolStream<'_>,
    filter: &NfaFilter,
    row_out_offsets: &[u32],
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    assert_eq!(
        filter.needle_len(),
        needle.len(),
        "callers build `filter` from `needle`"
    );
    filter_contains_direct_symbol_dispatch(
        stream,
        filter,
        row_out_offsets,
        active_rows,
        output_bitmap,
        |row| slice_contains(row, needle),
    );
}

/// Vectorized `Direct + Symbol` ASCII case-insensitive `CONTAINS(needle)` filter.
pub(crate) fn filter_contains_direct_symbol_ignore_ascii_case(
    stream: SymbolStream<'_>,
    filter: &NfaFilter,
    row_out_offsets: &[u32],
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    assert_eq!(
        filter.needle_len(),
        needle.len(),
        "callers build `filter` from `needle`"
    );
    filter_contains_direct_symbol_dispatch(
        stream,
        filter,
        row_out_offsets,
        active_rows,
        output_bitmap,
        |row| ascii_contains_ignore_case(row, needle),
    );
}

/// Iterate over decoded phrase slices in a `Symbol` token range `tokens` (`U8` or continuous
/// `U12`) with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_symbol_phrase<T>(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    mut visitor: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in &payload[tokens] {
                visitor(symbol_table.phrase(usize::from(code)))?;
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
    match symbol_table.width {
        SymbolWidth::U8 => {
            for &code in payload[tokens].iter().rev() {
                visitor(symbol_table.phrase(usize::from(code)))?;
            }
        }
        SymbolWidth::U12 => {
            let Range {
                start: token_start,
                end: mut token_index,
            } = tokens;
            while token_index > token_start {
                token_index -= 1;
                visitor(symbol_table.phrase(read_u12_token(payload, token_index)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// Early-exit equality check over a compressed `Symbol` token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_eq(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &[u8],
) -> bool {
    let mut target_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let len = phrase.len();
        if target_position + len > target.len()
            || phrase != &target[target_position..target_position + len]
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

/// Early-exit ASCII case-insensitive equality check over a compressed `Symbol` token range
/// `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_eq_ignore_ascii_case(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    target: &[u8],
) -> bool {
    let mut target_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let len = phrase.len();
        if target_position + len > target.len()
            || !ascii_eq_ignore_case(phrase, &target[target_position..target_position + len])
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
pub(crate) fn symbol_early_exit_starts_with(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    prefix: &[u8],
) -> bool {
    let mut prefix_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(prefix.len() - prefix_position);
        if phrase[..check] != prefix[prefix_position..prefix_position + check] {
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

/// Early-exit ASCII case-insensitive prefix check over a compressed `Symbol` token range
/// `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_starts_with_ignore_ascii_case(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    prefix: &[u8],
) -> bool {
    let mut prefix_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(prefix.len() - prefix_position);
        if !ascii_eq_ignore_case(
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

/// Early-exit backward suffix check over a compressed `Symbol` token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_ends_with(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    suffix: &[u8],
) -> bool {
    let mut remaining = suffix.len();
    if remaining == 0 {
        return true;
    }
    match try_for_each_symbol_phrase_reverse(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(remaining);
        if phrase[phrase.len() - check..] != suffix[remaining - check..remaining] {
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

/// Early-exit backward ASCII case-insensitive suffix check over token range `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_ends_with_ignore_ascii_case(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    suffix: &[u8],
) -> bool {
    let mut remaining = suffix.len();
    if remaining == 0 {
        return true;
    }
    match try_for_each_symbol_phrase_reverse(symbol_table, payload, tokens, |phrase| {
        let check = phrase.len().min(remaining);
        if !ascii_eq_ignore_case(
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

/// Early-exit lexicographic comparison over a compressed `Symbol` token range
/// `tokens`.
#[inline]
pub(crate) fn symbol_early_exit_compare(
    symbol_table: &SymbolTable,
    payload: &[u8],
    tokens: Range<usize>,
    bound: &[u8],
) -> Ordering {
    let mut bound_position = 0usize;
    match try_for_each_symbol_phrase(symbol_table, payload, tokens, |phrase| {
        let remaining = bound.len() - bound_position;
        let check = phrase.len().min(remaining);
        let ordering = phrase[..check].cmp(&bound[bound_position..bound_position + check]);
        if ordering != Ordering::Equal {
            return ControlFlow::Break(ordering);
        }
        bound_position += check;
        if phrase.len() > remaining {
            return ControlFlow::Break(Ordering::Greater);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(ordering) => ordering,
        ControlFlow::Continue(()) => bound_position.cmp(&bound.len()),
    }
}
