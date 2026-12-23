//! Compressed-domain radix query primitives: `Nibble16` SIMD substring pre-filtering,
//! 1-byte compressed first/last verdict LUTs (`RadixFirstProbe`, `RadixLastProbe`), and
//! delimiter-aligned compressed `SkeletonNibble16` substring matching (`SkeletonContainsPlan`).

use std::cmp::Ordering;
use std::ops::Bound;

use fearless_simd::{Simd, mask8x16, prelude::*, u8x16};

use super::{Alphabet16, Alphabet64, NIBBLE_DIGIT_MASK, RADIX64_DIGIT_MASK, SkeletonTemplate};
use crate::codecs::Verdict;
use crate::util::bitmap::pack_mask64_u8x16;
use crate::util::bytes::{NeedlePlan, PreparedNeedle, slices_eq_case};
use crate::util::narrow;

/// Precomputed packed-needle verifier hoisted once per query in [`NibbleNeedleSimd::prepare`],
/// avoiding per-row heap allocations and Two-Way factorizations across all needle lengths.
enum NibbleVerifier {
    Empty,
    /// `1..=3` needle digits checked via scalar nibble scan (`O(L)` since `needle.len() <= 3`).
    Short {
        digits: [u8; 3],
    },
    /// `4..=64` byte needle packed inline on the stack with precomputed Two-Way plans.
    Inline {
        first_digit: u8,
        last_digit: u8,
        even_packed: [u8; 32],
        odd_packed: [u8; 32],
        even_plan: NeedlePlan,
        odd_plan: NeedlePlan,
    },
    /// `> 64` byte needle packed once into heap buffers with precomputed Two-Way plans.
    Heap {
        first_digit: u8,
        last_digit: u8,
        even_packed: Vec<u8>,
        odd_packed: Vec<u8>,
        even_plan: NeedlePlan,
        odd_plan: NeedlePlan,
    },
}

/// Precomputed SIMD byte-pair patterns and hoisted `O(n + m)` exact verifier for compressed-domain
/// `Nibble16` substring matching.
pub(crate) struct NibbleNeedleSimd<S: Simd> {
    pattern_even0: u8x16<S>,
    pattern_odd0: u8x16<S>,
    pattern_even1: u8x16<S>,
    pattern_odd1: u8x16<S>,
    /// Mask applied to `v1` for 3–4-byte needles (`0x0F` for len 3, `0xFF` for len 4).
    even1_mask: u8x16<S>,
    /// Preloaded SIMD registers for exact 2-byte (`needle.len() == 2`) and 3–4-byte `Nibble16`
    /// matching: `d0_hi = d0 << 4`, `d1_lo = d1`, `d1_sentinel = d1 ^ 0x0F` (never matches `d1`
    /// under `& 0x0F`).
    len2_d0_hi: u8x16<S>,
    len2_d1_lo: u8x16<S>,
    len2_d1_sentinel: u8x16<S>,
    len2_hi_mask: u8x16<S>,
    len2_lo_mask: u8x16<S>,
    /// Scalar copies of the splatted bytes above so tail loops never extract lanes via
    /// `<[u8; 16]>::from(...)[0]` on every call.
    s_pattern_even0: u8,
    s_pattern_odd0: u8,
    s_pattern_even1: u8,
    s_pattern_odd1: u8,
    s_even1_mask: u8,
    s_d0_hi: u8,
    s_d1_lo: u8,
    has_odd: bool,
    has_pair2: bool,
    verifier: NibbleVerifier,
}

#[inline(always)]
fn pack_nibble_pair(alphabet: &Alphabet16, first: u8, second: u8) -> u8 {
    alphabet.inverse[usize::from(first)] | (alphabet.inverse[usize::from(second)] << 4)
}

impl<S: Simd> NibbleNeedleSimd<S> {
    #[inline(always)]
    pub(crate) fn prepare(simd: S, needle: &[u8], alphabet: &Alphabet16) -> Self {
        // Once per query, outside the row loop. An uncovered byte would pack the `NO_DIGIT`
        // sentinel into the patterns and the pre-filter would drop real matches.
        assert!(
            alphabet.covers(needle),
            "callers invoke prepare only when the alphabet covers the needle"
        );
        let has_odd = needle.len() >= 3;
        let has_pair2 = needle.len() >= 5;
        let pattern_even0 = if needle.len() >= 2 {
            pack_nibble_pair(alphabet, needle[0], needle[1])
        } else {
            0
        };
        let pattern_odd0 = if has_odd {
            pack_nibble_pair(alphabet, needle[1], needle[2])
        } else {
            0
        };
        let (pattern_even1, even1_mask) = if needle.len() >= 4 {
            (pack_nibble_pair(alphabet, needle[2], needle[3]), 0xFF)
        } else if needle.len() == 3 {
            (alphabet.inverse[usize::from(needle[2])], NIBBLE_DIGIT_MASK)
        } else {
            (0, 0)
        };
        let pattern_odd1 = if has_pair2 {
            pack_nibble_pair(alphabet, needle[3], needle[4])
        } else {
            0
        };
        let (d0_hi, d1_lo) = if needle.len() >= 2 {
            (
                alphabet.inverse[usize::from(needle[0])] << 4,
                alphabet.inverse[usize::from(needle[1])],
            )
        } else {
            (0, 0)
        };
        Self {
            pattern_even0: u8x16::splat(simd, pattern_even0),
            pattern_odd0: u8x16::splat(simd, pattern_odd0),
            pattern_even1: u8x16::splat(simd, pattern_even1),
            pattern_odd1: u8x16::splat(simd, pattern_odd1),
            even1_mask: u8x16::splat(simd, even1_mask),
            len2_d0_hi: u8x16::splat(simd, d0_hi),
            len2_d1_lo: u8x16::splat(simd, d1_lo),
            len2_d1_sentinel: u8x16::splat(simd, d1_lo ^ NIBBLE_DIGIT_MASK),
            len2_hi_mask: u8x16::splat(simd, 0xF0),
            len2_lo_mask: u8x16::splat(simd, NIBBLE_DIGIT_MASK),
            s_pattern_even0: pattern_even0,
            s_pattern_odd0: pattern_odd0,
            s_pattern_even1: pattern_even1,
            s_pattern_odd1: pattern_odd1,
            s_even1_mask: even1_mask,
            s_d0_hi: d0_hi,
            s_d1_lo: d1_lo,
            has_odd,
            has_pair2,
            verifier: build_verifier(needle, alphabet),
        }
    }

    #[inline(always)]
    fn pair34_mask(&self, v0: u8x16<S>, v1: u8x16<S>) -> mask8x16<S> {
        let even =
            v0.simd_eq(self.pattern_even0) & (v1 & self.even1_mask).simd_eq(self.pattern_even1);
        let odd = (v0 & self.len2_hi_mask).simd_eq(self.len2_d0_hi) & v1.simd_eq(self.pattern_odd0);
        even | odd
    }

    #[inline(always)]
    fn pair2_mask(&self, v0: u8x16<S>, v1: u8x16<S>) -> mask8x16<S> {
        (v0.simd_eq(self.pattern_even0) & v1.simd_eq(self.pattern_even1))
            | (v0.simd_eq(self.pattern_odd0) & v1.simd_eq(self.pattern_odd1))
    }

    #[inline(always)]
    fn find_adjacent_candidate_byte(
        simd: S,
        payload: &[u8],
        mut mask16: impl FnMut(u8x16<S>, u8x16<S>) -> mask8x16<S>,
        mut scalar_pair: impl FnMut(u8, u8) -> bool,
    ) -> Option<usize> {
        let limit = payload.len().saturating_sub(1);
        if limit == 0 {
            return None;
        }
        let mut pos = 0usize;
        if payload.len() >= 80 {
            let mut v0 = u8x16::from_slice(simd, &payload[0..16]);
            while pos + 80 <= payload.len() {
                let v1 = u8x16::from_slice(simd, &payload[pos + 16..pos + 32]);
                let m0 = mask16(v0, v0.slide::<1>(v1));
                let v2 = u8x16::from_slice(simd, &payload[pos + 32..pos + 48]);
                let m1 = mask16(v1, v1.slide::<1>(v2));
                let v3 = u8x16::from_slice(simd, &payload[pos + 48..pos + 64]);
                let m2 = mask16(v2, v2.slide::<1>(v3));
                let v4 = u8x16::from_slice(simd, &payload[pos + 64..pos + 80]);
                let m3 = mask16(v3, v3.slide::<1>(v4));
                if ((m0 | m1) | (m2 | m3)).any_true() {
                    let mask = pack_mask64_u8x16(simd, m0, m1, m2, m3);
                    return Some(pos + mask.trailing_zeros() as usize);
                }
                v0 = v4;
                pos += 64;
            }
        }
        while pos + 16 <= limit {
            let v0 = u8x16::from_slice(simd, &payload[pos..pos + 16]);
            let v1 = u8x16::from_slice(simd, &payload[pos + 1..pos + 17]);
            let m = mask16(v0, v1);
            if m.any_true() {
                let bits = m.to_bitmask() & 0xFFFF;
                return Some(pos + bits.trailing_zeros() as usize);
            }
            pos += 16;
        }
        while pos < limit {
            if scalar_pair(payload[pos], payload[pos + 1]) {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    /// Whole-buffer 64B-unrolled SIMD prefilter over a contiguous `Nibble16` packed payload.
    ///
    /// Returns the earliest byte offset in `payload` where a needle of length `>= 3` could start:
    /// - `needle.len() >= 5`: two consecutive packed bytes in both alignments (`2/65536` FP/byte).
    /// - `needle.len() == 4`: 4 nibbles even + 3 nibbles odd (`1/65536 + 1/4096` FP/byte).
    /// - `needle.len() == 3`: 3 nibbles in both alignments (`2/4096` FP/byte).
    #[inline(never)]
    #[must_use]
    pub(crate) fn find_candidate_byte(&self, simd: S, payload: &[u8]) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || {
                assert!(
                    self.has_odd,
                    "find_candidate_byte requires needle.len() >= 3"
                );
                let (pe0, pe1, po0) = (
                    self.s_pattern_even0,
                    self.s_pattern_even1,
                    self.s_pattern_odd0,
                );
                if self.has_pair2 {
                    let po1 = self.s_pattern_odd1;
                    return Self::find_adjacent_candidate_byte(
                        simd,
                        payload,
                        |v0, v1| self.pair2_mask(v0, v1),
                        |b0, b1| (b0 == pe0 && b1 == pe1) || (b0 == po0 && b1 == po1),
                    );
                }
                let (e1m, d0_hi) = (self.s_even1_mask, self.s_d0_hi);
                Self::find_adjacent_candidate_byte(
                    simd,
                    payload,
                    |v0, v1| self.pair34_mask(v0, v1),
                    |b0, b1| {
                        (b0 == pe0 && (b1 & e1m) == pe1) || ((b0 & 0xF0) == d0_hi && b1 == po0)
                    },
                )
            },
        )
    }

    /// Exact SIMD match for a 2-byte `Nibble16` needle (`needle.len() == 2`).
    #[inline(always)]
    fn contains_len2_simd(&self, simd: S, compressed: &[u8], decoded_len: usize) -> bool {
        let even_bytes = decoded_len / 2;
        let odd_pairs = (decoded_len - 1) / 2;
        if decoded_len == 32 && compressed.len() >= 16 {
            let v0 = u8x16::from_slice(simd, &compressed[0..16]);
            // Shift in `d1 ^ 0x0F` at lane 15 so the odd-aligned pair `(hi_15, lo_16)` can never
            // false-match past the 32-nibble row end.
            let v1 = v0.slide::<1>(self.len2_d1_sentinel);
            let even = v0.simd_eq(self.pattern_even0);
            let odd = (v0 & self.len2_hi_mask).simd_eq(self.len2_d0_hi)
                & (v1 & self.len2_lo_mask).simd_eq(self.len2_d1_lo);
            return (even | odd).any_true();
        }
        let mut pos = 0usize;
        while pos + 16 <= odd_pairs {
            let v0 = u8x16::from_slice(simd, &compressed[pos..pos + 16]);
            let v1 = u8x16::from_slice(simd, &compressed[pos + 1..pos + 17]);
            let even = v0.simd_eq(self.pattern_even0);
            let odd = (v0 & self.len2_hi_mask).simd_eq(self.len2_d0_hi)
                & (v1 & self.len2_lo_mask).simd_eq(self.len2_d1_lo);
            if (even | odd).any_true() {
                return true;
            }
            pos += 16;
        }
        let (pe, d0_hi, d1_lo) = (self.s_pattern_even0, self.s_d0_hi, self.s_d1_lo);
        for i in pos..odd_pairs {
            let b0 = compressed[i];
            if b0 == pe
                || ((b0 & 0xF0) == d0_hi && (compressed[i + 1] & NIBBLE_DIGIT_MASK) == d1_lo)
            {
                return true;
            }
        }
        even_bytes > odd_pairs && compressed[even_bytes - 1] == pe
    }

    /// Exact `O(n + m)` verification of a single packed `Nibble16` row after a prefilter hit.
    #[inline(always)]
    #[must_use]
    pub(crate) fn verify_row(
        &self,
        simd: S,
        compressed: &[u8],
        decoded_len: usize,
        needle: &[u8],
        alphabet: &Alphabet16,
    ) -> bool {
        nibble16_compressed_contains_covered(
            simd,
            compressed,
            decoded_len,
            needle,
            alphabet,
            &self.verifier,
        )
    }
}

fn build_verifier(needle: &[u8], alphabet: &Alphabet16) -> NibbleVerifier {
    let needle_len = needle.len();
    if needle_len == 0 {
        return NibbleVerifier::Empty;
    }
    if needle_len < 4 {
        let mut digits = [0u8; 3];
        for (slot, &byte) in digits.iter_mut().zip(needle.iter()) {
            *slot = alphabet.inverse[usize::from(byte)];
        }
        return NibbleVerifier::Short { digits };
    }
    let first_digit = alphabet.inverse[usize::from(needle[0])];
    let last_digit = alphabet.inverse[usize::from(needle[needle_len - 1])];
    let even_len = needle_len / 2;
    let odd_len = (needle_len - 1) / 2;
    if needle_len <= 64 {
        let mut even_packed = [0u8; 32];
        for (j, slot) in even_packed[..even_len].iter_mut().enumerate() {
            *slot = pack_nibble_pair(alphabet, needle[2 * j], needle[2 * j + 1]);
        }
        let mut odd_packed = [0u8; 32];
        for (j, slot) in odd_packed[..odd_len].iter_mut().enumerate() {
            *slot = pack_nibble_pair(alphabet, needle[2 * j + 1], needle[2 * j + 2]);
        }
        let even_plan = NeedlePlan::exact(&even_packed[..even_len]);
        let odd_plan = NeedlePlan::exact(&odd_packed[..odd_len]);
        return NibbleVerifier::Inline {
            first_digit,
            last_digit,
            even_packed,
            odd_packed,
            even_plan,
            odd_plan,
        };
    }
    let mut even_packed = Vec::with_capacity(even_len);
    for j in 0..even_len {
        even_packed.push(pack_nibble_pair(alphabet, needle[2 * j], needle[2 * j + 1]));
    }
    let mut odd_packed = Vec::with_capacity(odd_len);
    for j in 0..odd_len {
        odd_packed.push(pack_nibble_pair(
            alphabet,
            needle[2 * j + 1],
            needle[2 * j + 2],
        ));
    }
    let even_plan = NeedlePlan::exact(&even_packed);
    let odd_plan = NeedlePlan::exact(&odd_packed);
    NibbleVerifier::Heap {
        first_digit,
        last_digit,
        even_packed,
        odd_packed,
        even_plan,
        odd_plan,
    }
}

/// Pure `fearless_simd` pre-filter + zero-allocation `O(n + m)` exact verifier for
/// compressed-domain `Nibble16` `contains`.
///
/// Covers every compressed slice of length `>= 16` via a chunked 16B SIMD loop plus an overlapping
/// trailing 16B window when `compressed.len() % 16 != 0`.
#[inline(always)]
#[must_use]
pub(crate) fn nibble16_compressed_contains_simd<S: Simd>(
    simd: S,
    compressed: &[u8],
    decoded_len: usize,
    needle: &[u8],
    alphabet: &Alphabet16,
    pattern: &NibbleNeedleSimd<S>,
) -> bool {
    if decoded_len < needle.len() {
        return false;
    }
    if needle.len() == 2 {
        return pattern.contains_len2_simd(simd, compressed, decoded_len);
    }
    if needle.len() < 3 {
        return nibble16_compressed_contains_covered(
            simd,
            compressed,
            decoded_len,
            needle,
            alphabet,
            &pattern.verifier,
        );
    }
    if compressed.len() >= 16 && pattern.has_odd {
        let (chunks, remainder) = compressed.as_chunks::<16>();
        let scan_pair = |pattern_even: u8x16<S>, pattern_odd: u8x16<S>| -> bool {
            let match_chunk = |vec: u8x16<S>| vec.simd_eq(pattern_even) | vec.simd_eq(pattern_odd);
            let mut accum = match_chunk(u8x16::from_slice(simd, &chunks[0]));
            for chunk in &chunks[1..] {
                accum |= match_chunk(u8x16::from_slice(simd, chunk));
            }
            if !remainder.is_empty() {
                accum |= match_chunk(u8x16::from_slice(
                    simd,
                    &compressed[compressed.len() - 16..],
                ));
            }
            accum.any_true()
        };
        if !scan_pair(pattern.pattern_even0, pattern.pattern_odd0) {
            return false;
        }
        if pattern.has_pair2 && !scan_pair(pattern.pattern_even1, pattern.pattern_odd1) {
            return false;
        }
    }
    nibble16_compressed_contains_covered(
        simd,
        compressed,
        decoded_len,
        needle,
        alphabet,
        &pattern.verifier,
    )
}

/// Inner `Nibble16` verifier when the caller already proved `alphabet.covers(needle)`.
#[inline(always)]
#[must_use]
fn nibble16_compressed_contains_covered<S: Simd>(
    simd: S,
    compressed: &[u8],
    decoded_len: usize,
    needle: &[u8],
    alphabet: &Alphabet16,
    verifier: &NibbleVerifier,
) -> bool {
    let needle_len = needle.len();
    if needle_len == 0 {
        return true;
    }
    if needle_len > decoded_len {
        return false;
    }
    debug_assert!(
        alphabet.covers(needle),
        "nibble16_compressed_contains_covered requires alphabet.covers(needle)"
    );
    let position_max = decoded_len - needle_len;
    match verifier {
        NibbleVerifier::Empty => false,
        NibbleVerifier::Short { digits } => {
            nibble16_contains_short(compressed, position_max, digits[0], &digits[1..needle_len])
        }
        NibbleVerifier::Inline {
            first_digit,
            last_digit,
            even_packed,
            odd_packed,
            even_plan,
            odd_plan,
        } => {
            let even_matcher =
                PreparedNeedle::from_plan(&even_packed[..needle_len / 2], *even_plan);
            let odd_matcher =
                PreparedNeedle::from_plan(&odd_packed[..(needle_len - 1) / 2], *odd_plan);
            nibble16_contains_packed(
                simd,
                compressed,
                position_max,
                needle_len,
                (*first_digit, *last_digit),
                (even_matcher, odd_matcher),
            )
        }
        NibbleVerifier::Heap {
            first_digit,
            last_digit,
            even_packed,
            odd_packed,
            even_plan,
            odd_plan,
        } => {
            let even_matcher = PreparedNeedle::from_plan(even_packed, *even_plan);
            let odd_matcher = PreparedNeedle::from_plan(odd_packed, *odd_plan);
            nibble16_contains_packed(
                simd,
                compressed,
                position_max,
                needle_len,
                (*first_digit, *last_digit),
                (even_matcher, odd_matcher),
            )
        }
    }
}

/// Search compressed nibbles in `O(decoded_len + needle_len)` time with zero allocations by
/// matching byte-aligned even/odd packed needle interiors via precomputed [`PreparedNeedle`]
/// plans and checking only the 0–2 boundary nibbles in `O(1)` per hit.
#[inline(always)]
fn nibble16_contains_packed<S: Simd>(
    simd: S,
    compressed: &[u8],
    position_max: usize,
    needle_len: usize,
    (first_digit, last_digit): (u8, u8),
    (even_matcher, odd_matcher): (PreparedNeedle<'_>, PreparedNeedle<'_>),
) -> bool {
    let even_len = even_matcher.as_bytes().len();
    let even_end = position_max / 2 + even_len;
    let mut start = 0usize;
    while start + even_len <= even_end {
        let Some(rel) = even_matcher.find_with_simd(simd, &compressed[start..even_end]) else {
            break;
        };
        let byte_pos = start + rel;
        if (needle_len & 1) == 0
            || (compressed[byte_pos + even_len] & NIBBLE_DIGIT_MASK) == last_digit
        {
            return true;
        }
        start = byte_pos + 1;
    }

    if position_max == 0 {
        return false;
    }
    let odd_len = odd_matcher.as_bytes().len();
    let max_odd_byte = (position_max - 1) / 2;
    let odd_end = max_odd_byte + 1 + odd_len;
    let mut interior = 1usize;
    while interior + odd_len <= odd_end {
        let Some(rel) = odd_matcher.find_with_simd(simd, &compressed[interior..odd_end]) else {
            break;
        };
        let hit = interior + rel;
        if (compressed[hit - 1] >> 4) == first_digit
            && ((needle_len & 1) == 1
                || (compressed[hit + odd_len] & NIBBLE_DIGIT_MASK) == last_digit)
        {
            return true;
        }
        interior = hit + 1;
    }
    false
}

#[inline(always)]
fn nibble_at(compressed: &[u8], position: usize) -> u8 {
    let byte = compressed[position >> 1];
    if (position & 1) == 0 {
        byte & NIBBLE_DIGIT_MASK
    } else {
        byte >> 4
    }
}

#[inline]
fn nibble16_contains_short(
    compressed: &[u8],
    position_max: usize,
    first_nibble: u8,
    tail_digits: &[u8],
) -> bool {
    for position in 0..=position_max {
        if nibble_at(compressed, position) == first_nibble
            && tail_digits
                .iter()
                .enumerate()
                .all(|(offset, &digit)| nibble_at(compressed, position + 1 + offset) == digit)
        {
            return true;
        }
    }
    false
}

/// Precomputed 4-phase nibble-LUT packed-byte SIMD prefilter for `Radix64` substring search
/// (`needle.len() >= 3`).
///
/// Every 4-digit `Radix64` alignment (`pos % 4 in 0..4`) determines a 2-byte consecutive signature
/// `(b0, b1)` (exact 16-bit for all 4 phases when `needle.len() >= 4`, 14–16-bit when
/// `needle.len() == 3`) strictly inside the matching row's `[0..step)` packed bytes regardless of
/// `res_len % 4`. Two 16-byte nibble-LUT pairs (`lo_lut0/hi_lut0` and `lo_lut1/hi_lut1`) evaluate
/// all 4 phases simultaneously in 5 constant NEON registers with zero register spills.
pub(crate) struct Radix64NeedleSimd<S: Simd> {
    lo_lut0: u8x16<S>,
    hi_lut0: u8x16<S>,
    lo_lut1: u8x16<S>,
    hi_lut1: u8x16<S>,
    mask_0f: u8x16<S>,
    s_lo0: [u8; 16],
    s_hi0: [u8; 16],
    s_lo1: [u8; 16],
    s_hi1: [u8; 16],
}

fn fill_nibble_phase_luts(phases: [(u8, u8); 4], lo_lut: &mut [u8; 16], hi_lut: &mut [u8; 16]) {
    for (phase, &(val, mask)) in phases.iter().enumerate() {
        let bit = 1u8 << phase;
        let lo_val = val & 0x0F;
        let lo_mask = mask & 0x0F;
        let hi_val = val >> 4;
        let hi_mask = mask >> 4;
        for nib in 0u8..16 {
            if (nib & lo_mask) == lo_val {
                lo_lut[usize::from(nib)] |= bit;
            }
            if (nib & hi_mask) == hi_val {
                hi_lut[usize::from(nib)] |= bit;
            }
        }
    }
}

impl<S: Simd> Radix64NeedleSimd<S> {
    #[inline(always)]
    #[must_use]
    pub(crate) fn prepare(simd: S, needle: &[u8], alphabet: &Alphabet64) -> Self {
        assert!(
            needle.len() >= 3 && alphabet.covers(needle),
            "Radix64NeedleSimd::prepare requires needle.len() >= 3 covered by alphabet"
        );
        let inv = alphabet.inverse();
        let d0 = inv[usize::from(needle[0])];
        let d1 = inv[usize::from(needle[1])];
        let d2 = inv[usize::from(needle[2])];
        // 4-phase 6-bit-in-3-bytes LSB-first layout:
        // byte0 = d0 | (d1[1:0] << 6), byte1 = d1[5:2] | (d2[3:0] << 4), byte2 = d2[5:4] | (d3 << 2).
        let (phases0, phases1) = if needle.len() >= 4 {
            let d3 = inv[usize::from(needle[3])];
            (
                [
                    (d0 | ((d1 & 0x03) << 6), 0xFF),
                    ((d0 >> 2) | ((d1 & 0x0F) << 4), 0xFF),
                    ((d0 >> 4) | (d1 << 2), 0xFF),
                    (d1 | ((d2 & 0x03) << 6), 0xFF),
                ],
                [
                    ((d1 >> 2) | ((d2 & 0x0F) << 4), 0xFF),
                    ((d1 >> 4) | (d2 << 2), 0xFF),
                    (d2 | ((d3 & 0x03) << 6), 0xFF),
                    ((d2 >> 2) | ((d3 & 0x0F) << 4), 0xFF),
                ],
            )
        } else {
            (
                [
                    (d0 | ((d1 & 0x03) << 6), 0xFF),
                    ((d0 >> 2) | ((d1 & 0x0F) << 4), 0xFF),
                    ((d0 >> 4) | (d1 << 2), 0xFF),
                    (d0 << 2, 0xFC),
                ],
                [
                    ((d1 >> 2) | ((d2 & 0x0F) << 4), 0xFF),
                    ((d1 >> 4) | (d2 << 2), 0xFF),
                    (d2, 0x3F),
                    (d1 | ((d2 & 0x03) << 6), 0xFF),
                ],
            )
        };
        let (mut s_lo0, mut s_hi0, mut s_lo1, mut s_hi1) =
            ([0u8; 16], [0u8; 16], [0u8; 16], [0u8; 16]);
        fill_nibble_phase_luts(phases0, &mut s_lo0, &mut s_hi0);
        fill_nibble_phase_luts(phases1, &mut s_lo1, &mut s_hi1);
        Self {
            lo_lut0: u8x16::from_slice(simd, &s_lo0),
            hi_lut0: u8x16::from_slice(simd, &s_hi0),
            lo_lut1: u8x16::from_slice(simd, &s_lo1),
            hi_lut1: u8x16::from_slice(simd, &s_hi1),
            mask_0f: u8x16::splat(simd, NIBBLE_DIGIT_MASK),
            s_lo0,
            s_hi0,
            s_lo1,
            s_hi1,
        }
    }

    /// Whole-buffer 64B-unrolled SIMD prefilter over a contiguous `Radix64` packed payload.
    #[inline(never)]
    #[must_use]
    pub(crate) fn find_candidate_byte(&self, simd: S, payload: &[u8]) -> Option<usize> {
        simd.vectorize(
            #[inline(always)]
            || {
                let limit = payload.len().saturating_sub(1);
                if limit == 0 {
                    return None;
                }
                // Copy LUT vectors into locals before the hot loop so they stay pinned in SIMD
                // registers instead of reloading through `&self` under register pressure.
                let lo_lut0 = self.lo_lut0;
                let hi_lut0 = self.hi_lut0;
                let lo_lut1 = self.lo_lut1;
                let hi_lut1 = self.hi_lut1;
                let mask_0f = self.mask_0f;
                let eval_chunk = |chunk: &[u8]| -> (u8x16<S>, u8x16<S>) {
                    let v = u8x16::from_slice(simd, chunk);
                    let lo = v & mask_0f;
                    let hi = v >> 4;
                    let m0 = lo_lut0.swizzle_dyn(lo) & hi_lut0.swizzle_dyn(hi);
                    let m1 = lo_lut1.swizzle_dyn(lo) & hi_lut1.swizzle_dyn(hi);
                    (m0, m1)
                };

                let mut pos = 0usize;
                if payload.len() >= 80 {
                    let (mut m0_0, mut m1_0) = eval_chunk(&payload[0..16]);
                    while pos + 80 <= payload.len() {
                        let (m0_1, m1_1) = eval_chunk(&payload[pos + 16..pos + 32]);
                        let h0 = m0_0 & m1_0.slide::<1>(m1_1);
                        let (m0_2, m1_2) = eval_chunk(&payload[pos + 32..pos + 48]);
                        let h01 = h0 | (m0_1 & m1_1.slide::<1>(m1_2));
                        let (m0_3, m1_3) = eval_chunk(&payload[pos + 48..pos + 64]);
                        let h2 = m0_2 & m1_2.slide::<1>(m1_3);
                        let (m0_4, m1_4) = eval_chunk(&payload[pos + 64..pos + 80]);
                        let h23 = h2 | (m0_3 & m1_3.slide::<1>(m1_4));
                        if (h01 | h23).reduce_max() != 0 {
                            // Cold hit branch: keep `h0..h3` dead in the hot 64B loop and let
                            // the 16B loop below locate the exact first matching byte in `pos..pos+64`.
                            break;
                        }
                        m0_0 = m0_4;
                        m1_0 = m1_4;
                        pos += 64;
                    }
                }
                while pos + 16 <= limit {
                    let v0 = u8x16::from_slice(simd, &payload[pos..pos + 16]);
                    let v1 = u8x16::from_slice(simd, &payload[pos + 1..pos + 17]);
                    let m0 = lo_lut0.swizzle_dyn(v0 & mask_0f) & hi_lut0.swizzle_dyn(v0 >> 4);
                    let m1 = lo_lut1.swizzle_dyn(v1 & mask_0f) & hi_lut1.swizzle_dyn(v1 >> 4);
                    let h = m0 & m1;
                    if h.reduce_max() != 0 {
                        let zero = u8x16::splat(simd, 0);
                        let bits = (!h.simd_eq(zero)).to_bitmask() & 0xFFFF;
                        return Some(pos + bits.trailing_zeros() as usize);
                    }
                    pos += 16;
                }
                while pos < limit {
                    let (x0, x1) = (payload[pos], payload[pos + 1]);
                    let m0 = self.s_lo0[usize::from(x0 & 0x0F)] & self.s_hi0[usize::from(x0 >> 4)];
                    let m1 = self.s_lo1[usize::from(x1 & 0x0F)] & self.s_hi1[usize::from(x1 >> 4)];
                    if (m0 & m1) != 0 {
                        return Some(pos);
                    }
                    pos += 1;
                }
                None
            },
        )
    }
}

// ================================================================================================
// Compressed-domain 1-byte first/last verdict LUTs for `Direct + Radix`
// ================================================================================================

/// Evaluate a row prefix `pref` against lexicographic `(lower, upper)` bounds.
///
/// - `exact_len`: `true` iff `pref` IS the entire row (`|row| == |pref|`).
/// - `strictly_longer`: `true` iff the row is guaranteed to have strictly more bytes after `pref`
///   (`|row| > |pref|`). Ignored when `exact_len` is `true`.
#[inline]
#[must_use]
pub(crate) fn eval_prefix_between(
    pref: &[u8],
    exact_len: bool,
    strictly_longer: bool,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> Verdict {
    let lo_v = match lower {
        Bound::Unbounded => Verdict::Accept,
        Bound::Included(lo) | Bound::Excluded(lo) => {
            let incl = matches!(lower, Bound::Included(_));
            let m = pref.len().min(lo.len());
            match pref[..m].cmp(&lo[..m]) {
                Ordering::Greater => Verdict::Accept,
                Ordering::Less => Verdict::Reject,
                Ordering::Equal if pref.len() > lo.len() => Verdict::Accept,
                Ordering::Equal if pref.len() == lo.len() => {
                    if incl || (!exact_len && strictly_longer) {
                        Verdict::Accept
                    } else if exact_len {
                        Verdict::Reject
                    } else {
                        Verdict::Undecided
                    }
                }
                Ordering::Equal => {
                    if exact_len {
                        Verdict::Reject
                    } else {
                        Verdict::Undecided
                    }
                }
            }
        }
    };
    if lo_v == Verdict::Reject {
        return Verdict::Reject;
    }
    let hi_v = match upper {
        Bound::Unbounded => Verdict::Accept,
        Bound::Included(hi) | Bound::Excluded(hi) => {
            let incl = matches!(upper, Bound::Included(_));
            let m = pref.len().min(hi.len());
            match pref[..m].cmp(&hi[..m]) {
                Ordering::Less => Verdict::Accept,
                Ordering::Greater => Verdict::Reject,
                Ordering::Equal if pref.len() > hi.len() => Verdict::Reject,
                Ordering::Equal if pref.len() == hi.len() => {
                    if !incl || (!exact_len && strictly_longer) {
                        Verdict::Reject
                    } else if exact_len {
                        Verdict::Accept
                    } else {
                        Verdict::Undecided
                    }
                }
                Ordering::Equal => {
                    if exact_len {
                        Verdict::Accept
                    } else {
                        Verdict::Undecided
                    }
                }
            }
        }
    };
    if hi_v == Verdict::Reject {
        Verdict::Reject
    } else if lo_v == Verdict::Accept && hi_v == Verdict::Accept {
        Verdict::Accept
    } else {
        Verdict::Undecided
    }
}

/// Evaluate a row prefix `pref` against `starts_with(prefix)` (exact or ASCII-CI).
#[inline]
#[must_use]
pub(crate) fn eval_prefix_starts_with<const IGNORE_ASCII_CASE: bool>(
    pref: &[u8],
    exact_len: bool,
    prefix: &[u8],
) -> Verdict {
    let m = pref.len().min(prefix.len());
    if !slices_eq_case::<IGNORE_ASCII_CASE>(&pref[..m], &prefix[..m]) {
        Verdict::Reject
    } else if pref.len() >= prefix.len() {
        Verdict::Accept
    } else if exact_len {
        Verdict::Reject
    } else {
        Verdict::Undecided
    }
}

/// Evaluate a row prefix `pref` against exact-length ASCII-CI equality (`rlen == target_rlen` is
/// already checked by the caller).
#[inline]
#[must_use]
pub(crate) fn eval_prefix_eq_ci(pref: &[u8], body_needle: &[u8]) -> Verdict {
    if pref.len() > body_needle.len() || !pref.eq_ignore_ascii_case(&body_needle[..pref.len()]) {
        Verdict::Reject
    } else if pref.len() == body_needle.len() {
        Verdict::Accept
    } else {
        Verdict::Undecided
    }
}

/// Evaluate a row suffix `tail` against `ends_with(suffix)` (exact or ASCII-CI).
#[inline]
#[must_use]
pub(crate) fn eval_suffix_ends_with<const IGNORE_ASCII_CASE: bool>(
    tail: &[u8],
    is_full_row: bool,
    suffix: &[u8],
) -> Verdict {
    let m = tail.len().min(suffix.len());
    if !slices_eq_case::<IGNORE_ASCII_CASE>(&tail[tail.len() - m..], &suffix[suffix.len() - m..]) {
        Verdict::Reject
    } else if tail.len() >= suffix.len() {
        Verdict::Accept
    } else if is_full_row {
        Verdict::Reject
    } else {
        Verdict::Undecided
    }
}

/// 1-byte compressed-domain first-chunk verdict LUT for `Direct + Radix` filters (`eq`,
/// `starts_with`, `between`).
///
/// Inspects only `packed[0]` (and `res_len` for 1-byte `Nibble16` rows) to resolve 98–99.6% of
/// clean rows in a single L1 table lookup without decoding.
pub(crate) enum RadixFirstProbe {
    /// Every canonical clean row has the same verdict.
    All(Verdict),
    /// `Nibble16`: `pair[packed[0]]` for `res_len >= 2`, `single[packed[0] & 0x0F]` for `res_len == 1`.
    Nibble16 {
        pair: [Verdict; 256],
        single: [Verdict; 16],
    },
    /// `SkeletonNibble16`: `lut[packed[0]]` checks `0..prefix_end` (all leading constants, first
    /// 1–2 variable bytes, and intervening/following constants before the 3rd variable position).
    Skeleton { lut: [Verdict; 256] },
    /// `Radix64`: `lut[packed[0] & 0x3F]` checks the first 6-bit digit.
    Radix64 { lut: [Verdict; 64] },
}

impl RadixFirstProbe {
    #[must_use]
    pub(crate) fn for_nibble16(
        alphabet: &Alphabet16,
        eval: impl Fn(&[u8], bool, bool) -> Verdict,
    ) -> Self {
        let digits = alphabet.digits();
        let db = alphabet.digit_bytes();
        let mut pair = [Verdict::Reject; 256];
        let mut single = [Verdict::Reject; 16];
        let mut any_possible = false;
        let mut all_accept = true;
        for d0 in 0..digits {
            let v1 = eval(&[db[d0]], true, false);
            single[d0] = v1;
            any_possible |= v1 != Verdict::Reject;
            all_accept &= v1 == Verdict::Accept;
            for d1 in 0..digits {
                let v2 = eval(&[db[d0], db[d1]], false, false);
                pair[d0 | (d1 << 4)] = v2;
                any_possible |= v2 != Verdict::Reject;
                all_accept &= v2 == Verdict::Accept;
            }
        }
        if !any_possible {
            Self::All(Verdict::Reject)
        } else if all_accept {
            Self::All(Verdict::Accept)
        } else {
            Self::Nibble16 { pair, single }
        }
    }

    #[must_use]
    pub(crate) fn for_skeleton(
        alphabet: &Alphabet16,
        skeleton: &SkeletonTemplate,
        eval: impl Fn(&[u8], bool, bool) -> Verdict,
    ) -> Self {
        let digits = alphabet.digits();
        let db = alphabet.digit_bytes();
        let total_len = usize::from(skeleton.total_len());
        let var_len = usize::from(skeleton.variable_len());
        let p0 = skeleton.var_pos(0);
        let prefix_end = if var_len <= 2 {
            total_len
        } else {
            skeleton.var_pos(2)
        };
        let exact_len = var_len <= 2;
        let strictly_longer = var_len > 2;
        let mut buf = [0u8; 64];
        buf[..prefix_end].copy_from_slice(&skeleton.template_bytes()[..prefix_end]);
        let mut lut = [Verdict::Reject; 256];
        let mut any_possible = false;
        let mut all_accept = true;
        if var_len == 1 {
            for d0 in 0..digits {
                buf[p0] = db[d0];
                let v = eval(&buf[..prefix_end], exact_len, strictly_longer);
                lut[d0] = v;
                any_possible |= v != Verdict::Reject;
                all_accept &= v == Verdict::Accept;
            }
        } else {
            let p1 = skeleton.var_pos(1);
            for d0 in 0..digits {
                buf[p0] = db[d0];
                for d1 in 0..digits {
                    buf[p1] = db[d1];
                    let v = eval(&buf[..prefix_end], exact_len, strictly_longer);
                    lut[d0 | (d1 << 4)] = v;
                    any_possible |= v != Verdict::Reject;
                    all_accept &= v == Verdict::Accept;
                }
            }
        }
        if !any_possible {
            Self::All(Verdict::Reject)
        } else if all_accept {
            Self::All(Verdict::Accept)
        } else {
            Self::Skeleton { lut }
        }
    }

    #[must_use]
    pub(crate) fn for_radix64(
        alphabet: &Alphabet64,
        eval: impl Fn(&[u8], bool, bool) -> Verdict,
    ) -> Self {
        let digits = alphabet.digits();
        let db = alphabet.digit_bytes();
        let mut lut = [Verdict::Reject; 64];
        let mut any_possible = false;
        let mut all_accept = true;
        for d0 in 0..digits {
            let v = eval(&[db[d0]], false, false);
            lut[d0] = v;
            any_possible |= v != Verdict::Reject;
            all_accept &= v == Verdict::Accept;
        }
        if !any_possible {
            Self::All(Verdict::Reject)
        } else if all_accept {
            Self::All(Verdict::Accept)
        } else {
            Self::Radix64 { lut }
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_all_reject(&self) -> bool {
        matches!(self, Self::All(Verdict::Reject))
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_all_accept(&self) -> bool {
        matches!(self, Self::All(Verdict::Accept))
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn probe(&self, packed: &[u8], res_len: usize) -> Verdict {
        match self {
            Self::All(v) => *v,
            Self::Nibble16 { pair, single } => {
                let b0 = packed[0];
                if res_len >= 2 {
                    pair[usize::from(b0)]
                } else {
                    single[usize::from(b0 & NIBBLE_DIGIT_MASK)]
                }
            }
            Self::Skeleton { lut } => lut[usize::from(packed[0])],
            Self::Radix64 { lut } => lut[usize::from(packed[0] & RADIX64_DIGIT_MASK)],
        }
    }
}

/// 1-byte compressed-domain last-chunk verdict LUT for `Direct + Radix` `ends_with` (exact & CI).
pub(crate) enum RadixLastProbe {
    All(Verdict),
    Nibble16 {
        even: [Verdict; 256],
        odd: [Verdict; 16],
    },
    Skeleton {
        lut: [Verdict; 256],
    },
    Radix64 {
        lut: [Verdict; 64],
    },
}

impl RadixLastProbe {
    #[must_use]
    pub(crate) fn for_nibble16(
        alphabet: &Alphabet16,
        eval: impl Fn(&[u8], bool) -> Verdict,
    ) -> Self {
        let digits = alphabet.digits();
        let db = alphabet.digit_bytes();
        let mut even = [Verdict::Reject; 256];
        let mut odd = [Verdict::Reject; 16];
        let mut any_possible = false;
        let mut all_accept = true;
        for d0 in 0..digits {
            let v1 = eval(&[db[d0]], false);
            odd[d0] = v1;
            any_possible |= v1 != Verdict::Reject;
            all_accept &= v1 == Verdict::Accept;
            for d1 in 0..digits {
                let v2 = eval(&[db[d0], db[d1]], false);
                even[d0 | (d1 << 4)] = v2;
                any_possible |= v2 != Verdict::Reject;
                all_accept &= v2 == Verdict::Accept;
            }
        }
        if !any_possible {
            Self::All(Verdict::Reject)
        } else if all_accept {
            Self::All(Verdict::Accept)
        } else {
            Self::Nibble16 { even, odd }
        }
    }

    #[must_use]
    pub(crate) fn for_skeleton(
        alphabet: &Alphabet16,
        skeleton: &SkeletonTemplate,
        eval: impl Fn(&[u8], bool) -> Verdict,
    ) -> Self {
        let digits = alphabet.digits();
        let db = alphabet.digit_bytes();
        let total_len = usize::from(skeleton.total_len());
        let var_len = usize::from(skeleton.variable_len());
        let mut buf = [0u8; 64];
        let mut lut = [Verdict::Reject; 256];
        let mut any_possible = false;
        let mut all_accept = true;
        if (var_len & 1) == 1 {
            let suf_start = if var_len == 1 {
                0
            } else {
                skeleton.var_pos(var_len - 2) + 1
            };
            let is_full = suf_start == 0;
            let p_last = skeleton.var_pos(var_len - 1) - suf_start;
            let tail_len = total_len - suf_start;
            buf[..tail_len].copy_from_slice(&skeleton.template_bytes()[suf_start..total_len]);
            for d0 in 0..digits {
                buf[p_last] = db[d0];
                let v = eval(&buf[..tail_len], is_full);
                lut[d0] = v;
                any_possible |= v != Verdict::Reject;
                all_accept &= v == Verdict::Accept;
            }
        } else {
            let suf_start = if var_len == 2 {
                0
            } else {
                skeleton.var_pos(var_len - 3) + 1
            };
            let is_full = suf_start == 0;
            let p_prev = skeleton.var_pos(var_len - 2) - suf_start;
            let p_last = skeleton.var_pos(var_len - 1) - suf_start;
            let tail_len = total_len - suf_start;
            buf[..tail_len].copy_from_slice(&skeleton.template_bytes()[suf_start..total_len]);
            for d0 in 0..digits {
                buf[p_prev] = db[d0];
                for d1 in 0..digits {
                    buf[p_last] = db[d1];
                    let v = eval(&buf[..tail_len], is_full);
                    lut[d0 | (d1 << 4)] = v;
                    any_possible |= v != Verdict::Reject;
                    all_accept &= v == Verdict::Accept;
                }
            }
        }
        if !any_possible {
            Self::All(Verdict::Reject)
        } else if all_accept {
            Self::All(Verdict::Accept)
        } else {
            Self::Skeleton { lut }
        }
    }

    #[must_use]
    pub(crate) fn for_radix64(
        alphabet: &Alphabet64,
        eval: impl Fn(&[u8], bool) -> Verdict,
    ) -> Self {
        let digits = alphabet.digits();
        let db = alphabet.digit_bytes();
        let mut lut = [Verdict::Reject; 64];
        let mut any_possible = false;
        let mut all_accept = true;
        for d0 in 0..digits {
            let v = eval(&[db[d0]], false);
            lut[d0] = v;
            any_possible |= v != Verdict::Reject;
            all_accept &= v == Verdict::Accept;
        }
        if !any_possible {
            Self::All(Verdict::Reject)
        } else if all_accept {
            Self::All(Verdict::Accept)
        } else {
            Self::Radix64 { lut }
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_all_reject(&self) -> bool {
        matches!(self, Self::All(Verdict::Reject))
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn probe(&self, packed: &[u8], res_len: usize) -> Verdict {
        match self {
            Self::All(v) => *v,
            Self::Nibble16 { even, odd } => {
                let last = packed[packed.len() - 1];
                if (res_len & 1) == 0 {
                    even[usize::from(last)]
                } else {
                    odd[usize::from(last & NIBBLE_DIGIT_MASK)]
                }
            }
            Self::Skeleton { lut } => lut[usize::from(packed[packed.len() - 1])],
            Self::Radix64 { lut } => {
                // Hot per-row probe: debug-only check that `packed` holds the final 6-bit digit.
                debug_assert!(
                    !packed.is_empty() && ((res_len & 3) != 2 || packed.len() >= 2),
                    "Radix64 last probe requires non-empty packed slice (and >= 2 B when res_len % 4 == 2)"
                );
                let last = packed.len() - 1;
                // 4x6-bit-in-3-byte tail alignment: res_len % 4 == 0 -> bits 7..2 of byte2,
                // 1 -> bits 5..0 of byte0, 2 -> bits 7..6 of byte0 + 3..0 of byte1,
                // 3 -> bits 7..4 of byte1 + 1..0 of byte2.
                let digit = match res_len & 3 {
                    0 => packed[last] >> 2,
                    1 => packed[last] & RADIX64_DIGIT_MASK,
                    2 => (packed[last - 1] >> 6) | ((packed[last] & 0x0F) << 2),
                    _ => (packed[last - 1] >> 4) | ((packed[last] & 0x03) << 4),
                };
                lut[usize::from(digit)]
            }
        }
    }
}

// ================================================================================================
// Compressed-domain delimiter-aligned `SkeletonNibble16` `contains` (exact & ASCII-CI)
// ================================================================================================

/// Precomputed compressed-domain substring matcher for `SkeletonNibble16` (exact or ASCII-CI).
///
/// Precomputes every start offset `p in 0..=(total_len - needle.len())` compatible with the
/// skeleton's constant delimiters and 4-bit alphabet so clean rows are matched directly against
/// packed nibbles with zero row decoding.
pub(crate) enum SkeletonContainsPlan {
    /// No alignment can match any clean row.
    NoneClean,
    /// At least one alignment falls wholly on constant template bytes, so every clean row matches.
    AllClean,
    /// Every variable position across all valid alignments maps to a single 4-bit digit and
    /// `variable_len <= 32` (`<= 16` packed bytes, e.g. all UUIDs), bit-packed into `(mask, exp)`
    /// `u128` pairs so each alignment is 2 instructions (`(word & mask) == expected`).
    ExactU128(Vec<(u128, u128)>),
    /// Every variable position across all valid alignments maps to a single 4-bit digit (always
    /// true for exact match and single-case alphabets like hex/Base32).
    ExactNibbles {
        aligns: Vec<(u16, u8)>,
        checks: Vec<(u8, u8)>,
    },
    /// Mixed-case ASCII-CI where at least one variable byte maps to two digits in `Alphabet16`.
    MaskNibbles {
        aligns: Vec<(u16, u8)>,
        checks: Vec<(u8, u16)>,
    },
}

impl SkeletonContainsPlan {
    #[must_use]
    pub(crate) fn build<const IGNORE_ASCII_CASE: bool>(
        skeleton: &SkeletonTemplate,
        alphabet: &Alphabet16,
        needle: &[u8],
    ) -> Self {
        let total_len = usize::from(skeleton.total_len());
        if needle.len() > total_len {
            return Self::NoneClean;
        }
        let tmpl = skeleton.template_bytes();
        let mut aligns: Vec<(u16, u8)> = Vec::new();
        let mut mask_checks: Vec<(u8, u16)> = Vec::new();
        let mut all_single_digit = true;

        for start in 0..=(total_len - needle.len()) {
            let first = mask_checks.len();
            let mut ok = true;
            for (j, &nb) in needle.iter().enumerate() {
                let pos = start + j;
                if let Some(var_idx) = skeleton.var_index_at(pos) {
                    let dmask = alphabet.digit_mask_for_byte::<IGNORE_ASCII_CASE>(nb);
                    if dmask == 0 {
                        ok = false;
                        break;
                    }
                    all_single_digit &= dmask.count_ones() == 1;
                    mask_checks.push((narrow(var_idx), dmask));
                } else if !slices_eq_case::<IGNORE_ASCII_CASE>(&[tmpl[pos]], &[nb]) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                mask_checks.truncate(first);
                continue;
            }
            let count = mask_checks.len() - first;
            if count == 0 {
                return Self::AllClean;
            }
            aligns.push((narrow(first), narrow(count)));
        }

        if aligns.is_empty() {
            return Self::NoneClean;
        }
        if all_single_digit {
            if usize::from(skeleton.variable_len()) <= 32 {
                let mut pairs = Vec::with_capacity(aligns.len());
                for &(first, count) in &aligns {
                    let (mut mask, mut expected) = (0u128, 0u128);
                    for &(v, m) in
                        &mask_checks[usize::from(first)..usize::from(first) + usize::from(count)]
                    {
                        let shift = usize::from(v) * 4;
                        let digit = u128::from(m.trailing_zeros());
                        mask |= 0xFu128 << shift;
                        expected |= digit << shift;
                    }
                    pairs.push((mask, expected));
                }
                return Self::ExactU128(pairs);
            }
            let checks = mask_checks
                .into_iter()
                .map(|(v, m)| (v, narrow(m.trailing_zeros() as usize)))
                .collect();
            Self::ExactNibbles { aligns, checks }
        } else {
            Self::MaskNibbles {
                aligns,
                checks: mask_checks,
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn alignment_count(&self) -> usize {
        match self {
            Self::NoneClean | Self::AllClean => 0,
            Self::ExactU128(pairs) => pairs.len(),
            Self::ExactNibbles { aligns, .. } | Self::MaskNibbles { aligns, .. } => aligns.len(),
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn exact_u128_pairs(&self) -> Option<&[(u128, u128)]> {
        match self {
            Self::ExactU128(pairs) => Some(pairs),
            _ => None,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn matches_packed(&self, packed: &[u8]) -> bool {
        match self {
            Self::NoneClean => false,
            Self::AllClean => true,
            Self::ExactU128(pairs) => {
                let word = if let Some(chunk) = packed.first_chunk::<16>() {
                    u128::from_le_bytes(*chunk)
                } else {
                    let mut buf = [0u8; 16];
                    let n = packed.len().min(16);
                    buf[..n].copy_from_slice(&packed[..n]);
                    u128::from_le_bytes(buf)
                };
                pairs
                    .iter()
                    .any(|&(mask, expected)| (word & mask) == expected)
            }
            Self::ExactNibbles { aligns, checks } => aligns.iter().any(|&(first, count)| {
                let slice = &checks[usize::from(first)..usize::from(first) + usize::from(count)];
                slice
                    .iter()
                    .all(|&(v, expected)| nibble_at(packed, usize::from(v)) == expected)
            }),
            Self::MaskNibbles { aligns, checks } => aligns.iter().any(|&(first, count)| {
                let slice = &checks[usize::from(first)..usize::from(first) + usize::from(count)];
                slice
                    .iter()
                    .all(|&(v, mask)| ((mask >> nibble_at(packed, usize::from(v))) & 1) != 0)
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use fearless_simd::{Level, dispatch};

    use super::*;

    fn pack_nibble16(raw: &[u8], alphabet: &Alphabet16) -> Vec<u8> {
        let mut packed = Vec::with_capacity(raw.len().div_ceil(2));
        for pair in raw.chunks(2) {
            let lo = alphabet.inverse[usize::from(pair[0])];
            let hi = pair
                .get(1)
                .map_or(0, |&b| alphabet.inverse[usize::from(b)] << 4);
            packed.push(lo | hi);
        }
        packed
    }

    #[test]
    fn nibble16_prefilter_3_and_4_byte_needles_cover_all_alignments_and_boundaries() {
        let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
        for needle in [&b"def"[..], &b"dead"[..], &b"cafe"[..], &b"f0e"[..]] {
            // Place the needle at every nibble position across 64B chunk, 16B remainder, and tail.
            for total_nibbles in [6usize, 7, 32, 33, 160, 165] {
                for start_nib in 0..=total_nibbles.saturating_sub(needle.len()) {
                    let mut raw = vec![b'0'; total_nibbles];
                    raw[start_nib..start_nib + needle.len()].copy_from_slice(needle);
                    let packed = pack_nibble16(&raw, &alphabet);
                    dispatch!(Level::new(), simd => {
                        let pat = NibbleNeedleSimd::prepare(simd, needle, &alphabet);
                        let hit = pat.find_candidate_byte(simd, &packed);
                        assert_eq!(
                            hit,
                            Some(start_nib / 2),
                            "needle={:?} total={total_nibbles} start={start_nib}",
                            std::str::from_utf8(needle)
                        );
                        assert!(pat.verify_row(simd, &packed, raw.len(), needle, &alphabet));
                    });
                }
            }
            // Negative case: no false drops and zero spurious matches on uniform non-matching data.
            let raw = vec![b'1'; 200];
            let packed = pack_nibble16(&raw, &alphabet);
            dispatch!(Level::new(), simd => {
                let pat = NibbleNeedleSimd::prepare(simd, needle, &alphabet);
                assert_eq!(pat.find_candidate_byte(simd, &packed), None);
                assert!(!pat.verify_row(simd, &packed, raw.len(), needle, &alphabet));
            });
        }
    }
}
