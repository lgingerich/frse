//! Compressed-domain query primitives for `SymDict` (`U8` and continuous `U12`): first-token
//! verdicts, early-exit token equality/prefix/suffix/range/case-insensitive comparisons, and the
//! homomorphic Shift-And NFA ([`NfaFilter`]) for exact `CONTAINS(needle)`.

use std::cmp::Ordering;
use std::ops::ControlFlow;

use super::decode::{read_u12_token, unpack_u12_pair};
use super::{MAX_SYMS, SymDict, SymWidth};
use crate::util::bitmap::{active_word, set_bit};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_eq_ignore_case, lcp_len, slice_contains,
};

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
/// - 4-way/8-way chunk fast-skip: `(e0 | ... | e7) == 0` skips 8 whole phrases in one check.
#[derive(Debug, Clone)]
pub(crate) struct NfaFilter {
    table: Vec<u64>,
    char_mask: [u32; 256],
    pat_len: usize,
    state_mask: u32,
    is_exact: bool,
}

impl NfaFilter {
    /// True iff `needle.len() <= 16` (meaning an NFA hit guarantees an exact match without decoding).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_exact(&self) -> bool {
        self.is_exact
    }

    /// Compute exact `end_state` for a prefix known not to already contain `pat`
    /// (scans at most 15 tail bytes).
    #[inline(always)]
    #[must_use]
    pub(crate) fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pat_len <= 1 || prefix.is_empty() {
            return 0;
        }
        let start = prefix.len().saturating_sub(self.pat_len - 1);
        let mut st = 0u32;
        for &b in &prefix[start..] {
            st = ((st << 1) | 1) & self.char_mask[usize::from(b)];
        }
        st & self.state_mask
    }

    #[inline(always)]
    fn step(e: u64, st: &mut u32, hit: &mut u32) {
        *hit |= ((e >> 56) as u32) | (*st & ((e >> 32) as u32) & 0xFFFF);
        *st = (((*st << ((e >> 48) & 15)) & ((e >> 16) as u32)) | (e as u32)) & 0xFFFF;
    }

    /// 8-way super-block monotonic fast-skipping `U8` NFA scan (for 64-row group pre-filter).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8_super(&self, comp: &[u8]) -> bool {
        if comp.is_empty() || self.table.is_empty() {
            return self.pat_len == 0;
        }
        let Some(tbl) = self.table.first_chunk::<256>() else {
            return true;
        };
        let mut st = 0u32;
        let mut hit = 0u32;
        let (chunks8, rem8) = comp.as_chunks::<8>();
        for ch in chunks8 {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            let e4 = tbl[usize::from(ch[4])];
            let e5 = tbl[usize::from(ch[5])];
            let e6 = tbl[usize::from(ch[6])];
            let e7 = tbl[usize::from(ch[7])];
            if (e0 | e1 | e2 | e3 | e4 | e5 | e6 | e7) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            Self::step(e4, &mut st, &mut hit);
            Self::step(e5, &mut st, &mut hit);
            Self::step(e6, &mut st, &mut hit);
            Self::step(e7, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem8 {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U8` NFA scan (zero bounds checks).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u8(&self, comp: &[u8], mut st: u32) -> bool {
        if comp.is_empty() || self.table.is_empty() {
            return self.pat_len == 0;
        }
        let Some(tbl) = self.table.first_chunk::<256>() else {
            return true;
        };
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<4>();
        for ch in chunks {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code continuous `U12` NFA scan over token range `[ts..te)`
    /// (zero table bounds checks and zero parity branches; supports arbitrary even/odd token
    /// offsets, power-of-two table tiers, and 64-row super-block scans).
    #[inline(always)]
    #[must_use]
    pub(crate) fn scan_u12(&self, payload: &[u8], ts: usize, te: usize, st: u32) -> bool {
        if ts >= te || self.table.is_empty() {
            return self.pat_len == 0;
        }
        match self.table.len() {
            16 => self.scan_u12_n::<16>(payload, ts, te, st),
            64 => self.scan_u12_n::<64>(payload, ts, te, st),
            256 => self.scan_u12_n::<256>(payload, ts, te, st),
            512 => self.scan_u12_n::<512>(payload, ts, te, st),
            1024 => self.scan_u12_n::<1024>(payload, ts, te, st),
            2048 => self.scan_u12_n::<2048>(payload, ts, te, st),
            _ => self.scan_u12_n::<MAX_SYMS>(payload, ts, te, st),
        }
    }

    #[inline(always)]
    fn scan_u12_n<const N: usize>(
        &self,
        payload: &[u8],
        mut ts: usize,
        te: usize,
        mut st: u32,
    ) -> bool {
        let Some(tbl) = self.table.first_chunk::<N>() else {
            return true;
        };
        let mask64 = (N - 1) as u64;
        let mask32 = (N - 1) as u32;
        let mask = N - 1;
        let mut hit = 0u32;
        let sh = (ts & 1) * 4;
        let mut b = (ts * 3) >> 1;
        while ts + 4 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<8>())
        {
            let w = u64::from_le_bytes(*chunk) >> sh;
            let e0 = tbl[(w & mask64) as usize];
            let e1 = tbl[((w >> 12) & mask64) as usize];
            let e2 = tbl[((w >> 24) & mask64) as usize];
            let e3 = tbl[((w >> 36) & mask64) as usize];
            b += 6;
            ts += 4;
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        while ts + 2 <= te
            && let Some(chunk) = payload.get(b..).and_then(|s| s.first_chunk::<4>())
        {
            let w = u32::from_le_bytes(*chunk) >> sh;
            let e0 = tbl[(w & mask32) as usize];
            let e1 = tbl[((w >> 12) & mask32) as usize];
            b += 3;
            ts += 2;
            if (e0 | e1) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        while ts < te {
            let e = tbl[read_u12_token(payload, ts) & mask];
            if e != 0 {
                Self::step(e, &mut st, &mut hit);
                if hit != 0 {
                    return true;
                }
            } else {
                st = 0;
            }
            ts += 1;
        }
        hit != 0
    }
}

impl SymDict {
    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_eq(target)`.
    ///
    /// Caller must reject rows with `row_len != target.len()` before consulting `Verdict::Accept`
    /// (since every phrase is non-empty, a row of length `target.len()` whose first token equals
    /// `target` in full cannot have any remaining tokens).
    #[must_use]
    pub(crate) fn build_eq_verdicts(&self, target: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            *slot = if phrase.len() > target.len() || phrase != &target[..phrase.len()] {
                Verdict::Reject
            } else if phrase.len() == target.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive equality.
    #[must_use]
    pub(crate) fn build_eq_ignore_ascii_case_verdicts(&self, target: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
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
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_starts_with(prefix)`.
    #[must_use]
    pub(crate) fn build_prefix_verdicts(&self, prefix: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(prefix.len());
            *slot = if phrase[..c] != prefix[..c] {
                Verdict::Reject
            } else if phrase.len() >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) ASCII case-insensitive prefix.
    #[must_use]
    pub(crate) fn build_prefix_ignore_ascii_case_verdicts(&self, prefix: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(prefix.len());
            *slot = if !ascii_eq_ignore_case(&phrase[..c], &prefix[..c]) {
                Verdict::Reject
            } else if phrase.len() >= prefix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        st
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) `filter_ends_with(suffix)`.
    #[must_use]
    pub(crate) fn build_suffix_verdicts(&self, suffix: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(suffix.len());
            *slot = if phrase[phrase.len() - c..] != suffix[suffix.len() - c..] {
                Verdict::Reject
            } else if phrase.len() >= suffix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        st
    }

    /// Build per-symbol last-token [`Verdict`] table for O(1) ASCII case-insensitive suffix.
    #[must_use]
    pub(crate) fn build_suffix_ignore_ascii_case_verdicts(&self, suffix: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(suffix.len());
            *slot = if !ascii_eq_ignore_case(
                &phrase[phrase.len() - c..],
                &suffix[suffix.len() - c..],
            ) {
                Verdict::Reject
            } else if phrase.len() >= suffix.len() {
                Verdict::Accept
            } else {
                Verdict::Undecided
            };
        }
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_lt(bound)`.
    #[must_use]
    pub(crate) fn build_lt_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(bound.len());
            *slot = match phrase[..c].cmp(&bound[..c]) {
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
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_le(bound)`.
    #[must_use]
    pub(crate) fn build_le_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(bound.len());
            *slot = match phrase[..c].cmp(&bound[..c]) {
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
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_gt(bound)`.
    #[must_use]
    pub(crate) fn build_gt_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(bound.len());
            *slot = match phrase[..c].cmp(&bound[..c]) {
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
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_ge(bound)`.
    #[must_use]
    pub(crate) fn build_ge_verdicts(&self, bound: &[u8]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let c = phrase.len().min(bound.len());
            *slot = match phrase[..c].cmp(&bound[..c]) {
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
        st
    }

    /// Build per-symbol first-token [`Verdict`] table for O(1) `filter_in(targets)` rejection.
    ///
    /// Returns `Reject` if `phrase` is not a prefix of any target in `targets`, otherwise
    /// `Undecided` (safe fast rejection for multi-target `IN` lists).
    #[must_use]
    pub(crate) fn build_in_verdicts(&self, targets: &[&[u8]]) -> Vec<Verdict> {
        let mut st = vec![Verdict::Reject; self.table_cap()];
        for (s, slot) in st.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            for &t in targets {
                if phrase.len() <= t.len() && phrase == &t[..phrase.len()] {
                    *slot = Verdict::Undecided;
                    break;
                }
            }
        }
        st
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for compressed-domain `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        self.build_nfa_filter_inner(needle, false)
    }

    /// Build a homomorphic compressed-symbol Shift-And NFA for ASCII case-insensitive
    /// `CONTAINS(needle)`.
    #[must_use]
    pub(crate) fn build_nfa_filter_ignore_ascii_case(&self, needle: &[u8]) -> NfaFilter {
        self.build_nfa_filter_inner(needle, true)
    }

    fn build_nfa_filter_inner(&self, needle: &[u8], ignore_ascii_case: bool) -> NfaFilter {
        let mut table = vec![0u64; self.table_cap()];
        let pat = &needle[needle.len().saturating_sub(16)..];
        let m = pat.len();
        let is_exact = needle.len() <= 16;

        let mut char_mask = [0u32; 256];
        for (j, &b) in pat.iter().enumerate() {
            if ignore_ascii_case && b.is_ascii_alphabetic() {
                char_mask[usize::from(b.to_ascii_lowercase())] |= 1u32 << j;
                char_mask[usize::from(b.to_ascii_uppercase())] |= 1u32 << j;
            } else {
                char_mask[usize::from(b)] |= 1u32 << j;
            }
        }
        let state_mask = if m <= 1 { 0 } else { (1u32 << (m - 1)) - 1 };

        if m == 0 {
            return NfaFilter {
                table,
                char_mask,
                pat_len: 0,
                state_mask,
                is_exact: true,
            };
        }

        let eq_slice = |a: &[u8], b: &[u8]| -> bool {
            if ignore_ascii_case {
                ascii_eq_ignore_case(a, b)
            } else {
                a == b
            }
        };

        for (s, slot) in table.iter_mut().enumerate().take(self.n_syms) {
            let phrase = self.phrase(s);
            let l = phrase.len();
            let hit_inside = u64::from(
                l >= m
                    && if ignore_ascii_case {
                        ascii_contains_ignore_case(phrase, pat)
                    } else {
                        slice_contains(phrase, pat)
                    },
            );

            let mut emit = 0u16;
            let mut finish_mask = 0u16;
            let mut cont_mask = 0u16;
            let mut shift = 0u8;

            if m > 1 {
                let max_k = (m - 1).min(l);
                for k in 0..max_k {
                    let plen = k + 1;
                    if eq_slice(&phrase[l - plen..], &pat[..plen]) {
                        emit |= 1u16 << k;
                    }
                }
                for p in 0..(m - 1) {
                    let rem = m - (p + 1);
                    if l >= rem && eq_slice(&phrase[..rem], &pat[p + 1..m]) {
                        finish_mask |= 1u16 << p;
                    }
                }
                if l < m - 1 {
                    for k in l..(m - 1) {
                        if eq_slice(phrase, &pat[k + 1 - l..k + 1]) {
                            cont_mask |= 1u16 << k;
                        }
                    }
                    if cont_mask != 0 {
                        shift = l as u8;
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
            table,
            char_mask,
            pat_len: m,
            state_mask,
            is_exact,
        }
    }
}

#[inline(always)]
fn sym_code_at(dict: &SymDict, payload: &[u8], tok_idx: usize) -> usize {
    match dict.width {
        SymWidth::U8 => usize::from(payload[tok_idx]),
        SymWidth::U12 => read_u12_token(payload, tok_idx),
    }
}

/// Shared first-token (or last-token when `use_last_token == true`) verdict scanner for
/// `Direct + Sym` filters, supporting active selection-mask pushdown and NULL exclusion.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn scan_sym_verdicts(
    dict: &SymDict,
    verdicts: &[Verdict],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    use_last_token: bool,
    out_bitmap: &mut [u64],
    mut precheck: impl FnMut(usize) -> Option<bool>,
    mut check_undecided: impl FnMut(usize, usize) -> bool,
) {
    if in_mask.is_none() && validity.is_none() {
        // Zero-overhead fast path for dense non-nullable full scans.
        for r in 0..num_rows {
            if let Some(decided) = precheck(r) {
                if decided {
                    set_bit(out_bitmap, r);
                }
                continue;
            }
            let ts = offsets[r] as usize;
            let te = offsets[r + 1] as usize;
            let probe = if use_last_token { te - 1 } else { ts };
            match verdicts[sym_code_at(dict, payload, probe)] {
                Verdict::Reject => {}
                Verdict::Accept => set_bit(out_bitmap, r),
                Verdict::Undecided => {
                    if check_undecided(ts, te) {
                        set_bit(out_bitmap, r);
                    }
                }
            }
        }
        return;
    }

    let n_words = num_rows.div_ceil(64);
    for (w, out_w) in out_bitmap.iter_mut().enumerate().take(n_words) {
        let mut active = active_word(in_mask, validity, w, num_rows);
        if active == 0 {
            continue;
        }
        let base = w * 64;
        let mut bits = 0u64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let r = base + bit;
            if let Some(decided) = precheck(r) {
                if decided {
                    bits |= 1u64 << bit;
                }
                continue;
            }
            let ts = offsets[r] as usize;
            let te = offsets[r + 1] as usize;
            let probe = if use_last_token { te - 1 } else { ts };
            match verdicts[sym_code_at(dict, payload, probe)] {
                Verdict::Reject => {}
                Verdict::Accept => bits |= 1u64 << bit,
                Verdict::Undecided => {
                    if check_undecided(ts, te) {
                        bits |= 1u64 << bit;
                    }
                }
            }
        }
        *out_w = bits;
    }
}

/// Exact decoded-byte equality between two compressed `Sym` token ranges `[sa..ea)` and
/// `[sb..eb)`.
///
/// Fast-skips identical aligned tokens without dictionary lookups (preserving word-wise speed on
/// canonically encoded rows) and resolves differing tokens by comparing decoded phrase slices
/// without allocating, ensuring exactness even on non-greedy or adversarially crafted wires.
#[inline]
pub(crate) fn sym_streams_eq(
    dict: &SymDict,
    payload: &[u8],
    mut sa: usize,
    ea: usize,
    mut sb: usize,
    eb: usize,
) -> bool {
    let mut pa: &[u8] = &[];
    let mut pb: &[u8] = &[];
    loop {
        if pa.is_empty() && pb.is_empty() {
            match dict.width {
                SymWidth::U8 => {
                    let skip = lcp_len(&payload[sa..ea], &payload[sb..eb]);
                    sa += skip;
                    sb += skip;
                }
                SymWidth::U12 => {
                    while sa < ea && sb < eb {
                        let ca = read_u12_token(payload, sa);
                        let cb = read_u12_token(payload, sb);
                        if ca != cb {
                            pa = dict.phrase(ca);
                            pb = dict.phrase(cb);
                            sa += 1;
                            sb += 1;
                            break;
                        }
                        sa += 1;
                        sb += 1;
                    }
                }
            }
            if pa.is_empty() && pb.is_empty() {
                if sa == ea || sb == eb {
                    return sa == ea && sb == eb;
                }
                pa = dict.phrase(sym_code_at(dict, payload, sa));
                pb = dict.phrase(sym_code_at(dict, payload, sb));
                sa += 1;
                sb += 1;
            }
        } else if pa.is_empty() {
            if sa == ea {
                return false;
            }
            pa = dict.phrase(sym_code_at(dict, payload, sa));
            sa += 1;
        } else if pb.is_empty() {
            if sb == eb {
                return false;
            }
            pb = dict.phrase(sym_code_at(dict, payload, sb));
            sb += 1;
        }

        let n = pa.len().min(pb.len());
        if pa[..n] != pb[..n] {
            return false;
        }
        pa = &pa[n..];
        pb = &pb[n..];
    }
}

/// Shared 64-row super-block NFA `CONTAINS` driver parameterized by `(scan_super, scan_row,
/// verify_decoded)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_contains_direct_sym_with(
    dict: &SymDict,
    is_exact: bool,
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    needle_len: usize,
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
    mut scan_super: impl FnMut(usize, usize) -> bool,
    mut scan_row: impl FnMut(usize, usize) -> bool,
    mut verify_decoded: impl FnMut(&[u8]) -> bool,
) {
    let mut row_buf = Vec::new();
    let n_words = num_rows.div_ceil(64);
    for (g, out_w) in out_bitmap.iter_mut().enumerate().take(n_words) {
        let mut active = active_word(in_mask, validity, g, num_rows);
        if active == 0 {
            continue;
        }
        let gs = g * 64;
        let ge = (gs + 64).min(num_rows);
        let (ts_g, te_g) = (offsets[gs] as usize, offsets[ge] as usize);
        if ts_g == te_g || !scan_super(ts_g, te_g) {
            continue;
        }
        let mut bits = 0u64;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            let r = gs + bit;
            let rlen = (row_out_offsets[r + 1] - row_out_offsets[r]) as usize;
            if rlen < needle_len {
                continue;
            }
            let (ts, te) = (offsets[r] as usize, offsets[r + 1] as usize);
            if !scan_row(ts, te) {
                continue;
            }
            if is_exact {
                bits |= 1u64 << bit;
            } else {
                let need = rlen.saturating_add(64);
                if row_buf.len() < need {
                    row_buf.resize(need, 0);
                }
                let len = dict.decode_ra_tokens_exact(payload, ts, te, &mut row_buf[..rlen]);
                if verify_decoded(&row_buf[..len]) {
                    bits |= 1u64 << bit;
                }
            }
        }
        *out_w = bits;
    }
}

/// Vectorized `Direct + Sym` `CONTAINS(needle)` filter with 64-row super-block NFA fast-skip.
#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_contains_direct_sym(
    dict: &SymDict,
    f: &NfaFilter,
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    needle: &[u8],
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    match dict.width {
        SymWidth::U8 => filter_contains_direct_sym_with(
            dict,
            f.is_exact(),
            row_out_offsets,
            offsets,
            payload,
            num_rows,
            needle.len(),
            in_mask,
            validity,
            out_bitmap,
            |ts, te| f.scan_u8_super(&payload[ts..te]),
            |ts, te| f.scan_u8(&payload[ts..te], 0),
            |row| slice_contains(row, needle),
        ),
        SymWidth::U12 => filter_contains_direct_sym_with(
            dict,
            f.is_exact(),
            row_out_offsets,
            offsets,
            payload,
            num_rows,
            needle.len(),
            in_mask,
            validity,
            out_bitmap,
            |ts, te| f.scan_u12(payload, ts, te, 0),
            |ts, te| f.scan_u12(payload, ts, te, 0),
            |row| slice_contains(row, needle),
        ),
    }
}

/// Vectorized `Direct + Sym` ASCII case-insensitive `CONTAINS(needle)` filter.
#[allow(clippy::too_many_arguments)]
pub(crate) fn filter_contains_direct_sym_ignore_ascii_case(
    dict: &SymDict,
    f: &NfaFilter,
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    num_rows: usize,
    needle: &[u8],
    in_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    out_bitmap: &mut [u64],
) {
    match dict.width {
        SymWidth::U8 => filter_contains_direct_sym_with(
            dict,
            f.is_exact(),
            row_out_offsets,
            offsets,
            payload,
            num_rows,
            needle.len(),
            in_mask,
            validity,
            out_bitmap,
            |ts, te| f.scan_u8_super(&payload[ts..te]),
            |ts, te| f.scan_u8(&payload[ts..te], 0),
            |row| ascii_contains_ignore_case(row, needle),
        ),
        SymWidth::U12 => filter_contains_direct_sym_with(
            dict,
            f.is_exact(),
            row_out_offsets,
            offsets,
            payload,
            num_rows,
            needle.len(),
            in_mask,
            validity,
            out_bitmap,
            |ts, te| f.scan_u12(payload, ts, te, 0),
            |ts, te| f.scan_u12(payload, ts, te, 0),
            |row| ascii_contains_ignore_case(row, needle),
        ),
    }
}

/// Iterate over decoded phrase slices in a `Sym` token range `[ts..te)` (`U8` or continuous `U12`)
/// with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_sym_phrase<T>(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    mut f: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    match dict.width {
        SymWidth::U8 => {
            for &c in &payload[ts..te] {
                f(dict.phrase(usize::from(c)))?;
            }
        }
        SymWidth::U12 => {
            let mut t = ts;
            if t < te && (t & 1) != 0 {
                f(dict.phrase(read_u12_token(payload, t)))?;
                t += 1;
            }
            let mut b = (t * 3) >> 1;
            while t + 2 <= te {
                let (c0, c1) = unpack_u12_pair([payload[b], payload[b + 1], payload[b + 2]]);
                f(dict.phrase(c0))?;
                f(dict.phrase(c1))?;
                b += 3;
                t += 2;
            }
            if t < te {
                f(dict.phrase(read_u12_token(payload, t)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// Iterate backward over decoded phrase slices in a `Sym` token range `[ts..te)` (`U8` or `U12`)
/// with zero allocations and early exit via `ControlFlow`.
#[inline(always)]
fn try_for_each_sym_phrase_rev<T>(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    mut f: impl FnMut(&[u8]) -> ControlFlow<T>,
) -> ControlFlow<T> {
    match dict.width {
        SymWidth::U8 => {
            for &c in payload[ts..te].iter().rev() {
                f(dict.phrase(usize::from(c)))?;
            }
        }
        SymWidth::U12 => {
            let mut t = te;
            while t > ts {
                t -= 1;
                f(dict.phrase(read_u12_token(payload, t)))?;
            }
        }
    }
    ControlFlow::Continue(())
}

/// Early-exit equality check over a compressed `Sym` token range `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_eq(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    target: &[u8],
) -> bool {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let len = phrase.len();
        if tpos + len > target.len() || phrase != &target[tpos..tpos + len] {
            return ControlFlow::Break(false);
        }
        tpos += len;
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => tpos == target.len(),
    }
}

/// Early-exit ASCII case-insensitive equality check over a compressed `Sym` token range `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_eq_ignore_ascii_case(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    target: &[u8],
) -> bool {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let len = phrase.len();
        if tpos + len > target.len() || !ascii_eq_ignore_case(phrase, &target[tpos..tpos + len]) {
            return ControlFlow::Break(false);
        }
        tpos += len;
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => tpos == target.len(),
    }
}

/// Early-exit prefix check over a compressed `Sym` token range `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_starts_with(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    prefix: &[u8],
) -> bool {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let check = phrase.len().min(prefix.len() - tpos);
        if phrase[..check] != prefix[tpos..tpos + check] {
            return ControlFlow::Break(false);
        }
        tpos += check;
        if tpos == prefix.len() {
            return ControlFlow::Break(true);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => tpos == prefix.len(),
    }
}

/// Early-exit ASCII case-insensitive prefix check over a compressed `Sym` token range `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_starts_with_ignore_ascii_case(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    prefix: &[u8],
) -> bool {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let check = phrase.len().min(prefix.len() - tpos);
        if !ascii_eq_ignore_case(&phrase[..check], &prefix[tpos..tpos + check]) {
            return ControlFlow::Break(false);
        }
        tpos += check;
        if tpos == prefix.len() {
            return ControlFlow::Break(true);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => tpos == prefix.len(),
    }
}

/// Early-exit backward suffix check over a compressed `Sym` token range `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_ends_with(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    suffix: &[u8],
) -> bool {
    let mut rem = suffix.len();
    if rem == 0 {
        return true;
    }
    match try_for_each_sym_phrase_rev(dict, payload, ts, te, |phrase| {
        let check = phrase.len().min(rem);
        if phrase[phrase.len() - check..] != suffix[rem - check..rem] {
            return ControlFlow::Break(false);
        }
        rem -= check;
        if rem == 0 {
            return ControlFlow::Break(true);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => rem == 0,
    }
}

/// Early-exit backward ASCII case-insensitive suffix check over `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_ends_with_ignore_ascii_case(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    suffix: &[u8],
) -> bool {
    let mut rem = suffix.len();
    if rem == 0 {
        return true;
    }
    match try_for_each_sym_phrase_rev(dict, payload, ts, te, |phrase| {
        let check = phrase.len().min(rem);
        if !ascii_eq_ignore_case(&phrase[phrase.len() - check..], &suffix[rem - check..rem]) {
            return ControlFlow::Break(false);
        }
        rem -= check;
        if rem == 0 {
            return ControlFlow::Break(true);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(res) => res,
        ControlFlow::Continue(()) => rem == 0,
    }
}

/// Early-exit lexicographic comparison over a compressed `Sym` token range `[ts..te)`.
#[inline]
pub(crate) fn sym_early_exit_cmp(
    dict: &SymDict,
    payload: &[u8],
    ts: usize,
    te: usize,
    bound: &[u8],
) -> Ordering {
    let mut tpos = 0usize;
    match try_for_each_sym_phrase(dict, payload, ts, te, |phrase| {
        let rem = bound.len() - tpos;
        let check = phrase.len().min(rem);
        let ord = phrase[..check].cmp(&bound[tpos..tpos + check]);
        if ord != Ordering::Equal {
            return ControlFlow::Break(ord);
        }
        tpos += check;
        if phrase.len() > rem {
            return ControlFlow::Break(Ordering::Greater);
        }
        ControlFlow::Continue(())
    }) {
        ControlFlow::Break(ord) => ord,
        ControlFlow::Continue(()) => tpos.cmp(&bound.len()),
    }
}
