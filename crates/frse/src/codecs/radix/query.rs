//! Compressed-domain `Nibble16` SIMD substring pre-filtering and `O(n + m)` exact verification.

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{Alphabet16, NIBBLE_DIGIT_MASK};
use crate::util::bytes::{NeedlePlan, PreparedNeedle};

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
    pub(crate) pattern_even0: u8x16<S>,
    pub(crate) pattern_odd0: u8x16<S>,
    pub(crate) pattern_even1: u8x16<S>,
    pub(crate) pattern_odd1: u8x16<S>,
    pub(crate) has_odd: bool,
    pub(crate) has_pair2: bool,
    verifier: NibbleVerifier,
}

#[inline(always)]
fn pack_nibble_pair(alphabet: &Alphabet16, first: u8, second: u8) -> u8 {
    alphabet.inverse[usize::from(first)] | (alphabet.inverse[usize::from(second)] << 4)
}

impl<S: Simd> NibbleNeedleSimd<S> {
    #[inline]
    pub(crate) fn prepare(simd: S, needle: &[u8], alphabet: &Alphabet16, possible: bool) -> Self {
        if possible {
            // Once per query, outside the row loop. An uncovered byte would pack the `NO_DIGIT`
            // sentinel into the patterns and the pre-filter would drop real matches.
            assert!(
                alphabet.covers(needle),
                "callers pass possible only when the alphabet covers the needle"
            );
        }
        let has_odd = possible && needle.len() >= 3;
        let has_pair2 = possible && needle.len() >= 5;
        let pattern_even0 = if possible && needle.len() >= 2 {
            pack_nibble_pair(alphabet, needle[0], needle[1])
        } else {
            0
        };
        let pattern_odd0 = if has_odd {
            pack_nibble_pair(alphabet, needle[1], needle[2])
        } else {
            0
        };
        let pattern_even1 = if has_pair2 {
            pack_nibble_pair(alphabet, needle[2], needle[3])
        } else {
            0
        };
        let pattern_odd1 = if has_pair2 {
            pack_nibble_pair(alphabet, needle[3], needle[4])
        } else {
            0
        };
        Self {
            pattern_even0: u8x16::splat(simd, pattern_even0),
            pattern_odd0: u8x16::splat(simd, pattern_odd0),
            pattern_even1: u8x16::splat(simd, pattern_even1),
            pattern_odd1: u8x16::splat(simd, pattern_odd1),
            has_odd,
            has_pair2,
            verifier: build_verifier(needle, alphabet, possible),
        }
    }
}

fn build_verifier(needle: &[u8], alphabet: &Alphabet16, possible: bool) -> NibbleVerifier {
    let needle_len = needle.len();
    if !possible || needle_len == 0 {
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
    if needle.len() < 3 || decoded_len < needle.len() {
        return nibble16_compressed_contains_covered(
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
            accum.to_bitmask() != 0
        };
        if !scan_pair(pattern.pattern_even0, pattern.pattern_odd0) {
            return false;
        }
        if pattern.has_pair2 && !scan_pair(pattern.pattern_even1, pattern.pattern_odd1) {
            return false;
        }
    }
    nibble16_compressed_contains_covered(
        compressed,
        decoded_len,
        needle,
        alphabet,
        &pattern.verifier,
    )
}

/// Inner `Nibble16` verifier when the caller already proved `alphabet.covers(needle)`.
#[inline]
#[must_use]
fn nibble16_compressed_contains_covered(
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
fn nibble16_contains_packed(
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
        let Some(rel) = even_matcher.find(&compressed[start..even_end]) else {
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
        let Some(rel) = odd_matcher.find(&compressed[interior..odd_end]) else {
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
