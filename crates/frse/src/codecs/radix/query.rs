//! Compressed-domain `Nibble16` SIMD substring pre-filtering and exact verification.

use fearless_simd::{Simd, prelude::*, u8x16};

use super::{Alphabet16, NIBBLE_DIGIT_MASK};

/// Precomputed SIMD byte-pair patterns and nibble digits for compressed-domain `Nibble16`
/// substring pre-filtering and exact verification.
#[derive(Clone, Copy)]
pub(crate) struct NibbleNeedleSimd<S: Simd> {
    pub(crate) pattern_even0: u8x16<S>,
    pub(crate) pattern_odd0: u8x16<S>,
    pub(crate) pattern_even1: u8x16<S>,
    pub(crate) pattern_odd1: u8x16<S>,
    pub(crate) has_odd: bool,
    pub(crate) has_pair2: bool,
    /// Pre-mapped nibble digits for `needle` when `possible && needle.len() <= 64`, hoisted once
    /// per query outside the row loop.
    pub(crate) digits: [u8; 64],
}

impl<S: Simd> NibbleNeedleSimd<S> {
    #[inline(always)]
    pub(crate) fn prepare(simd: S, needle: &[u8], alphabet: &Alphabet16, possible: bool) -> Self {
        if possible {
            // Once per query, outside the row loop. An uncovered byte would pack the `NO_DIGIT`
            // sentinel into the patterns and the pre-filter would drop real matches.
            assert!(
                alphabet.covers(needle),
                "callers pass possible only when the alphabet covers the needle"
            );
        }
        let pack_pair = |first: u8, second: u8| {
            alphabet.inverse[usize::from(first)] | (alphabet.inverse[usize::from(second)] << 4)
        };
        let pattern_even0 = if possible && needle.len() >= 2 {
            pack_pair(needle[0], needle[1])
        } else {
            0
        };
        let has_odd = possible && needle.len() >= 3;
        let pattern_odd0 = if has_odd {
            pack_pair(needle[1], needle[2])
        } else {
            0
        };
        let has_pair2 = possible && needle.len() >= 5;
        let pattern_even1 = if has_pair2 {
            pack_pair(needle[2], needle[3])
        } else {
            0
        };
        let pattern_odd1 = if has_pair2 {
            pack_pair(needle[3], needle[4])
        } else {
            0
        };
        let mut digits = [0u8; 64];
        if possible && needle.len() <= digits.len() {
            for (slot, &byte) in digits.iter_mut().zip(needle.iter()) {
                *slot = alphabet.inverse[usize::from(byte)];
            }
        }
        Self {
            pattern_even0: u8x16::splat(simd, pattern_even0),
            pattern_odd0: u8x16::splat(simd, pattern_odd0),
            pattern_even1: u8x16::splat(simd, pattern_even1),
            pattern_odd1: u8x16::splat(simd, pattern_odd1),
            has_odd,
            has_pair2,
            digits,
        }
    }
}

/// Pure `fearless_simd` pre-filter + exact verifier for compressed-domain `Nibble16` `contains`.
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
    pattern: NibbleNeedleSimd<S>,
) -> bool {
    if needle.len() < 3 || decoded_len < needle.len() {
        return nibble16_compressed_contains_covered(
            compressed,
            decoded_len,
            needle,
            alphabet,
            &pattern.digits,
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
    nibble16_compressed_contains_covered(compressed, decoded_len, needle, alphabet, &pattern.digits)
}

/// Inner `Nibble16` verifier when the caller already proved `alphabet.covers(needle)`.
#[inline]
#[must_use]
fn nibble16_compressed_contains_covered(
    compressed: &[u8],
    decoded_len: usize,
    needle: &[u8],
    alphabet: &Alphabet16,
    precomputed_digits: &[u8; 64],
) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > decoded_len {
        return false;
    }
    debug_assert!(
        alphabet.covers(needle),
        "nibble16_compressed_contains_covered requires alphabet.covers(needle)"
    );
    let position_max = decoded_len - needle.len();
    if needle.len() <= precomputed_digits.len() {
        return nibble16_contains_digits(
            compressed,
            position_max,
            precomputed_digits[0],
            &precomputed_digits[1..needle.len()],
        );
    }
    let first_nibble = alphabet.inverse[usize::from(needle[0])];
    for position in 0..=position_max {
        if nibble_at(compressed, position) == first_nibble
            && needle.iter().enumerate().skip(1).all(|(offset, &b)| {
                nibble_at(compressed, position + offset) == alphabet.inverse[usize::from(b)]
            })
        {
            return true;
        }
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
fn nibble16_contains_digits(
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
