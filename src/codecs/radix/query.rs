//! Compressed-domain `Nibble16` SIMD substring pre-filtering and exact verification.

use fearless_simd::{Simd, prelude::*, u8x16};

use super::Alpha16;

/// Precomputed SIMD byte-pair patterns for compressed-domain `Nibble16` substring pre-filtering.
#[derive(Clone, Copy)]
pub(crate) struct NibbleNeedleSimd<S: Simd> {
    pub(crate) pat_even0: u8x16<S>,
    pub(crate) pat_odd0: u8x16<S>,
    pub(crate) pat_even1: u8x16<S>,
    pub(crate) pat_odd1: u8x16<S>,
    pub(crate) has_odd: bool,
    pub(crate) has_pair2: bool,
}

impl<S: Simd> NibbleNeedleSimd<S> {
    #[inline(always)]
    pub(crate) fn prepare(simd: S, needle: &[u8], alpha: &Alpha16, possible: bool) -> Self {
        let pack_pair = |a: u8, b: u8| alpha.inv[usize::from(a)] | (alpha.inv[usize::from(b)] << 4);
        let pat_even0 = if possible && needle.len() >= 2 {
            pack_pair(needle[0], needle[1])
        } else {
            0
        };
        let has_odd = possible && needle.len() >= 3;
        let pat_odd0 = if has_odd {
            pack_pair(needle[1], needle[2])
        } else {
            0
        };
        let has_pair2 = possible && needle.len() >= 5;
        let pat_even1 = if has_pair2 {
            pack_pair(needle[2], needle[3])
        } else {
            0
        };
        let pat_odd1 = if has_pair2 {
            pack_pair(needle[3], needle[4])
        } else {
            0
        };
        Self {
            pat_even0: u8x16::splat(simd, pat_even0),
            pat_odd0: u8x16::splat(simd, pat_odd0),
            pat_even1: u8x16::splat(simd, pat_even1),
            pat_odd1: u8x16::splat(simd, pat_odd1),
            has_odd,
            has_pair2,
        }
    }
}

/// Pure `fearless_simd` pre-filter + exact verifier for compressed-domain `Nibble16` `contains`.
///
/// Covers every compressed slice of length `>= 16` via a chunked 16B SIMD loop plus an overlapping
/// trailing 16B window when `comp.len() % 16 != 0`.
#[inline(always)]
#[must_use]
pub(crate) fn nibble16_compressed_contains_simd<S: Simd>(
    simd: S,
    comp: &[u8],
    decoded_len: usize,
    needle: &[u8],
    alpha: &Alpha16,
    pat: NibbleNeedleSimd<S>,
) -> bool {
    if needle.len() < 3 || decoded_len < needle.len() {
        return nibble16_compressed_contains(comp, decoded_len, needle, alpha);
    }
    if comp.len() >= 16 && pat.has_odd {
        let (chunks, rem) = comp.as_chunks::<16>();
        let scan_pair = |p_even: u8x16<S>, p_odd: u8x16<S>| -> bool {
            let match_chunk = |v: u8x16<S>| v.simd_eq(p_even) | v.simd_eq(p_odd);
            let mut acc = match_chunk(u8x16::from_slice(simd, &chunks[0]));
            for ch in &chunks[1..] {
                acc |= match_chunk(u8x16::from_slice(simd, ch));
            }
            if !rem.is_empty() {
                acc |= match_chunk(u8x16::from_slice(simd, &comp[comp.len() - 16..]));
            }
            acc.to_bitmask() != 0
        };
        if !scan_pair(pat.pat_even0, pat.pat_odd0) {
            return false;
        }
        if pat.has_pair2 && !scan_pair(pat.pat_even1, pat.pat_odd1) {
            return false;
        }
    }
    nibble16_compressed_contains(comp, decoded_len, needle, alpha)
}

/// Exact compressed-domain `Nibble16` substring scan across even and odd nibble alignments.
#[inline]
#[must_use]
pub(crate) fn nibble16_compressed_contains(
    comp: &[u8],
    rlen: usize,
    needle: &[u8],
    alpha: &Alpha16,
) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > rlen || !alpha.covers(needle) {
        return false;
    }
    let max_pos = rlen - needle.len();
    let first_nib = alpha.inv[usize::from(needle[0])];
    for pos in 0..=max_pos {
        let byte = comp[pos >> 1];
        let nib = if (pos & 1) == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        };
        if nib == first_nib {
            let mut ok = true;
            for (k, &nb_target) in needle.iter().enumerate().skip(1) {
                let p = pos + k;
                let nb = comp[p >> 1];
                let nn = if (p & 1) == 0 { nb & 0x0F } else { nb >> 4 };
                if nn != alpha.inv[usize::from(nb_target)] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
    }
    false
}
