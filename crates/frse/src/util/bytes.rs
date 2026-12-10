//! Shared byte-slice utilities (`lcp_len`, `coprime_stride`, FNV-1a and SipHash-2-4-128 hashing,
//! byte-mask popcount, linear-time Two-Way substring search, and ASCII case-insensitive helpers).

use std::hash::{BuildHasherDefault, Hasher};

use fearless_simd::{Level, Simd, dispatch, mask8x16, prelude::*, u8x16};

use crate::config::BLOCK_ROWS_MAX;
#[cfg(test)]
use crate::util::wire::WireSink;
use crate::util::{narrow, u64_to_usize};

/// Multiplier for 32-bit Fibonacci (multiplicative) hashing: Knuth's `2_654_435_761`, a prime
/// near `2^32 / φ`. Multiplying by it spreads every key bit into the high bits of the product,
/// so hash tables take their slot index from the top bits.
pub(crate) const FIBONACCI_HASH_MULTIPLIER: u32 = 0x9E37_79B1;

/// Longest needle [`PreparedNeedle`] scans with a first/last-byte prefilter instead of Two-Way
/// search, whose setup (two maximal-suffix scans of the needle) costs more than it saves on
/// needles this short.
const SUBSTRING_PREFILTER_LEN_MAX: usize = 4;

/// [`SUBSTRING_PREFILTER_LEN_MAX`] for [`PreparedAsciiCiNeedle`]: case-folding every needle byte
/// makes its Two-Way setup costlier, so the prefilter scan covers longer needles.
const ASCII_CI_SUBSTRING_PREFILTER_LEN_MAX: usize = 8;

/// Minimum haystack length for [`PreparedNeedle::find`] and [`PreparedAsciiCiNeedle::find`] to
/// dispatch into [`SimdSubstringScanner`]; shorter slices stay on SWAR/Two-Way to avoid SIMD
/// dispatch overhead.
const SIMD_SUBSTRING_HAYSTACK_LEN_MIN: usize = 64;

/// Fast 8-byte word-wise longest common prefix length.
#[inline]
#[must_use]
pub(crate) fn lcp_len(left: &[u8], right: &[u8]) -> usize {
    let len_min = left.len().min(right.len());
    let mut offset = 0usize;
    while offset + 8 <= len_min {
        let left_word = u64::from_le_bytes([
            left[offset],
            left[offset + 1],
            left[offset + 2],
            left[offset + 3],
            left[offset + 4],
            left[offset + 5],
            left[offset + 6],
            left[offset + 7],
        ]);
        let right_word = u64::from_le_bytes([
            right[offset],
            right[offset + 1],
            right[offset + 2],
            right[offset + 3],
            right[offset + 4],
            right[offset + 5],
            right[offset + 6],
            right[offset + 7],
        ]);
        let diff = left_word ^ right_word;
        if diff != 0 {
            // Floor: the first differing bit's byte is the first differing byte.
            return offset + (diff.trailing_zeros() / u8::BITS) as usize;
        }
        offset += 8;
    }
    while offset < len_min && left[offset] == right[offset] {
        offset += 1;
    }
    offset
}

/// Choose a sampling stride coprime to `2, 3, 5` so periodic multi-format columns never alias.
#[inline]
#[must_use]
pub(crate) fn coprime_stride(raw_stride: usize) -> usize {
    if raw_stride <= 1 {
        return 1;
    }
    assert!(
        raw_stride <= BLOCK_ROWS_MAX as usize,
        "sampling strides are row counts, bounded by BLOCK_ROWS_MAX"
    );
    let mut stride = raw_stride | 1;
    // Odd numbers coprime to 15 are at most 6 apart (e.g. 1 and 7), so checking three
    // consecutive odd candidates always finds one.
    for _ in 0..3 {
        if !stride.is_multiple_of(3) && !stride.is_multiple_of(5) {
            return stride;
        }
        stride += 2;
    }
    unreachable!("one of three consecutive odd numbers is coprime to 3 and 5")
}

/// Non-zero 64-bit FNV-1a hash across concatenated byte-slice parts (LSB forced to `1` for
/// open-addressed hash tables using `0` as the empty-slot sentinel).
#[inline(always)]
#[must_use]
pub(crate) fn fnv64_parts(parts: &[&[u8]]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for part in parts {
        for &byte in *part {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    hash | 1
}

/// Non-cryptographic 64-bit word-wise multiplicative hasher for bounded internal sampling maps.
#[derive(Default)]
pub(crate) struct FastHasher {
    state: u64,
}

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (quads, rest) = bytes.as_chunks::<32>();
        if !quads.is_empty() {
            let mut s0 = self.state;
            let mut s1 = Self::K;
            let mut s2 = Self::K.wrapping_mul(3);
            let mut s3 = Self::K.wrapping_mul(5);
            for quad in quads {
                let (words, _) = quad.as_chunks::<8>();
                s0 = (s0.rotate_left(5) ^ u64::from_le_bytes(words[0])).wrapping_mul(Self::K);
                s1 = (s1.rotate_left(5) ^ u64::from_le_bytes(words[1])).wrapping_mul(Self::K);
                s2 = (s2.rotate_left(5) ^ u64::from_le_bytes(words[2])).wrapping_mul(Self::K);
                s3 = (s3.rotate_left(5) ^ u64::from_le_bytes(words[3])).wrapping_mul(Self::K);
            }
            self.state = s0;
            self.mix(s1);
            self.mix(s2);
            self.mix(s3);
        }
        let (chunks, rem) = rest.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail));
        }
        self.mix(bytes.len() as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
}

/// [`BuildHasherDefault`] alias for [`FastHasher`].
pub(crate) type FastBuildHasher = BuildHasherDefault<FastHasher>;

#[cfg(test)]
#[inline(always)]
fn sipround(state0: &mut u64, state1: &mut u64, state2: &mut u64, state3: &mut u64) {
    *state0 = state0.wrapping_add(*state1);
    *state1 = state1.rotate_left(13);
    *state1 ^= *state0;
    *state0 = state0.rotate_left(32);
    *state2 = state2.wrapping_add(*state3);
    *state3 = state3.rotate_left(16);
    *state3 ^= *state2;
    *state0 = state0.wrapping_add(*state3);
    *state3 = state3.rotate_left(21);
    *state3 ^= *state0;
    *state2 = state2.wrapping_add(*state1);
    *state1 = state1.rotate_left(17);
    *state1 ^= *state2;
    *state2 = state2.rotate_left(32);
}

/// Streaming keyed SipHash-2-4-128 (Aumasson & Bernstein 128-bit variant, little-endian `u128`)
/// over bytes fed in any number of pieces, so a wire image can be hashed as it is written.
#[cfg(test)]
pub(crate) struct SipHasher24 {
    state: [u64; 4],
    /// Bytes of the current incomplete 8-byte word, little-endian from the low byte.
    pending: u64,
    /// Number of bytes in `pending` (`0..8`).
    pending_len: u8,
    total_len: u64,
}

#[cfg(test)]
impl SipHasher24 {
    pub(crate) fn new(key0: u64, key1: u64) -> Self {
        Self {
            state: [
                0x736f_6d65_7073_6575u64 ^ key0,
                0x646f_7261_6e64_6f6du64 ^ key1 ^ 0xee,
                0x6c79_6765_6e65_7261u64 ^ key0,
                0x7465_6462_7974_6573u64 ^ key1,
            ],
            pending: 0,
            pending_len: 0,
            total_len: 0,
        }
    }

    /// A hasher keyed with the fixed FRSE domain keys used for seed-dictionary fingerprints.
    pub(crate) fn with_frse_keys() -> Self {
        const FRSE_SIP_KEY0: u64 = 0x4652_5345_5359_4d31; // "FRSESYM1"
        const FRSE_SIP_KEY1: u64 = 0x5345_4544_4449_4354; // "SEEDDICT"
        Self::new(FRSE_SIP_KEY0, FRSE_SIP_KEY1)
    }

    #[inline(always)]
    fn rounds(&mut self, count: usize) {
        let [state0, state1, state2, state3] = &mut self.state;
        for _ in 0..count {
            sipround(state0, state1, state2, state3);
        }
    }

    #[inline(always)]
    fn compress(&mut self, word: u64) {
        self.state[3] ^= word;
        self.rounds(2);
        self.state[0] ^= word;
    }

    /// Feed `bytes` to the hash.
    pub(crate) fn write(&mut self, bytes: &[u8]) {
        // SipHash folds in the length mod 256, so wrapping is the specified behavior.
        self.total_len = self.total_len.wrapping_add(narrow(bytes.len()));
        let mut rest = bytes;
        if self.pending_len > 0 {
            let fill = (8 - usize::from(self.pending_len)).min(rest.len());
            let (head, tail) = rest.split_at(fill);
            self.push_pending(head);
            rest = tail;
            if self.pending_len < 8 {
                return;
            }
            self.compress(self.pending);
            self.pending = 0;
            self.pending_len = 0;
        }
        let (chunks, tail) = rest.as_chunks::<8>();
        for chunk in chunks {
            self.compress(u64::from_le_bytes(*chunk));
        }
        self.push_pending(tail);
    }

    /// Append up to `8 - pending_len` bytes to the incomplete word.
    fn push_pending(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            assert!(
                self.pending_len < 8,
                "the pending word holds at most 7 bytes"
            );
            self.pending |= u64::from(byte) << (u32::from(self.pending_len) * 8);
            self.pending_len += 1;
        }
    }

    /// The 128-bit hash of every byte written so far.
    #[must_use]
    pub(crate) fn finish(mut self) -> u128 {
        let last_word = ((self.total_len & 0xff) << 56) | self.pending;
        self.compress(last_word);

        self.state[2] ^= 0xee;
        self.rounds(4);
        let hash_low = self.state.iter().fold(0, |hash, &word| hash ^ word);

        self.state[1] ^= 0xdd;
        self.rounds(4);
        let hash_high = self.state.iter().fold(0, |hash, &word| hash ^ word);

        u128::from(hash_low) | (u128::from(hash_high) << 64)
    }
}

#[cfg(test)]
impl WireSink for SipHasher24 {
    #[inline]
    fn push_byte(&mut self, byte: u8) {
        self.write(&[byte]);
    }

    #[inline]
    fn extend_bytes(&mut self, slice: &[u8]) {
        self.write(slice);
    }

    #[inline]
    fn written_bytes(&self) -> u64 {
        self.total_len
    }
}

/// Population count of a 256-bit byte-presence bitmask.
#[inline]
#[must_use]
pub(crate) fn mask_popcount(mask: [u64; 4]) -> u32 {
    mask.iter().map(|word| word.count_ones()).sum()
}

/// Precomputed search strategy for [`PreparedNeedle`] and [`PreparedAsciiCiNeedle`].
#[derive(Clone, Copy)]
enum TwoWayStrategy {
    Empty,
    Single { byte: u8 },
    Short { first: u8, last: u8 },
    TwoWayPeriodic { split: u64, period: u64 },
    TwoWayAperiodic { split: u64, shift: u64 },
}

impl TwoWayStrategy {
    #[inline]
    fn new<N: ByteNormalizer>(needle: &[u8], prefilter_len_max: usize) -> Self {
        let needle_len = needle.len();
        if needle_len == 0 {
            return Self::Empty;
        }
        let first = N::normalize(needle[0]);
        if needle_len == 1 {
            return Self::Single { byte: first };
        }
        if needle_len <= prefilter_len_max {
            return Self::Short {
                first,
                last: N::normalize(needle[needle_len - 1]),
            };
        }
        let (split_forward, period_forward) = two_way_suffix_max::<N>(needle, false);
        let (split_reverse, period_reverse) = two_way_suffix_max::<N>(needle, true);
        let (split, period) = if split_forward > split_reverse {
            (split_forward, period_forward)
        } else {
            (split_reverse, period_reverse)
        };
        let prefix_periodic = (0..split)
            .all(|index| N::normalize(needle[index]) == N::normalize(needle[period + index]));
        if prefix_periodic {
            Self::TwoWayPeriodic {
                split: narrow(split),
                period: narrow(period),
            }
        } else {
            let shift = split.max(needle_len - split) + 1;
            Self::TwoWayAperiodic {
                split: narrow(split),
                shift: narrow(shift),
            }
        }
    }
}

/// SWAR 8-byte-at-a-time exact byte search with zero SIMD dispatch overhead.
#[inline]
fn find_byte_swar(haystack: &[u8], needle: u8) -> Option<usize> {
    if haystack.len() < 16 {
        return haystack.iter().position(|&b| b == needle);
    }
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let broadcast = u64::from(needle) * LO;
    let (chunks, remainder) = haystack.as_chunks::<8>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let xor = u64::from_le_bytes(*chunk) ^ broadcast;
        let has_zero = xor.wrapping_sub(LO) & !xor & HI;
        if has_zero != 0 {
            return Some(chunk_idx * 8 + (has_zero.trailing_zeros() as usize >> 3));
        }
    }
    let tail_offset = chunks.len() * 8;
    remainder
        .iter()
        .position(|&b| b == needle)
        .map(|rel| tail_offset + rel)
}

/// Compute the second prefilter byte offset for [`SimdSubstringScanner`] once per prepared needle.
#[inline]
fn simd_second_offset<const IGNORE_ASCII_CASE: bool>(needle: &[u8]) -> u64 {
    if needle.len() <= 1 {
        return 0;
    }
    let first = if IGNORE_ASCII_CASE {
        needle[0].to_ascii_lowercase()
    } else {
        needle[0]
    };
    let offset = needle
        .iter()
        .rposition(|&b| {
            let norm = if IGNORE_ASCII_CASE {
                b.to_ascii_lowercase()
            } else {
                b
            };
            norm != first
        })
        .unwrap_or(needle.len() - 1);
    narrow(offset)
}

/// Precomputed `O(1)`-copy search plan (`second_offset` + Crochemore-Perrin Two-Way factorization)
/// that can be stored alongside an owned needle buffer without self-referential lifetimes.
#[derive(Clone, Copy)]
pub(crate) struct NeedlePlan {
    second_offset: u64,
    strategy: TwoWayStrategy,
}

impl NeedlePlan {
    /// Precompute the exact-match Two-Way + SIMD prefilter plan for `needle`.
    #[inline]
    #[must_use]
    pub(crate) fn exact(needle: &[u8]) -> Self {
        Self::new::<false>(needle)
    }

    #[inline]
    fn new<const IGNORE_ASCII_CASE: bool>(needle: &[u8]) -> Self {
        let strategy = if IGNORE_ASCII_CASE {
            TwoWayStrategy::new::<AsciiLowerByte>(needle, ASCII_CI_SUBSTRING_PREFILTER_LEN_MAX)
        } else {
            TwoWayStrategy::new::<ExactByte>(needle, SUBSTRING_PREFILTER_LEN_MAX)
        };
        Self {
            second_offset: simd_second_offset::<IGNORE_ASCII_CASE>(needle),
            strategy,
        }
    }
}

/// Stack-allocated substring matcher with precomputed Crochemore-Perrin Two-Way factorization
/// (`O(n + m)` worst-case time, `O(1)` space, zero heap allocation). Parameterized by
/// `IGNORE_ASCII_CASE` so exact and ASCII case-insensitive matchers share one canonical path.
#[derive(Clone, Copy)]
pub(crate) struct PreparedSubstring<'a, const IGNORE_ASCII_CASE: bool> {
    needle: &'a [u8],
    plan: NeedlePlan,
}

/// Exact-byte [`PreparedSubstring`] matcher.
pub(crate) type PreparedNeedle<'a> = PreparedSubstring<'a, false>;

/// ASCII case-insensitive [`PreparedSubstring`] matcher.
pub(crate) type PreparedAsciiCiNeedle<'a> = PreparedSubstring<'a, true>;

impl<'a, const IGNORE_ASCII_CASE: bool> PreparedSubstring<'a, IGNORE_ASCII_CASE> {
    /// Prepare `needle` once for repeated substring searches.
    #[inline]
    #[must_use]
    pub(crate) fn new(needle: &'a [u8]) -> Self {
        Self {
            needle,
            plan: NeedlePlan::new::<IGNORE_ASCII_CASE>(needle),
        }
    }

    /// Rebind a previously computed [`NeedlePlan`] to its `needle` bytes in `O(1)`.
    #[inline]
    #[must_use]
    pub(crate) const fn from_plan(needle: &'a [u8], plan: NeedlePlan) -> Self {
        Self { needle, plan }
    }

    /// First byte offset of the prepared needle inside `haystack`, or `None`.
    #[inline]
    #[must_use]
    pub(crate) fn find(&self, haystack: &[u8]) -> Option<usize> {
        let needle_len = self.needle.len();
        if needle_len > haystack.len() {
            return None;
        }
        if haystack.len() >= SIMD_SUBSTRING_HAYSTACK_LEN_MIN && needle_len != 0 {
            return dispatch!(Level::new(), simd => {
                SimdSubstringScanner::<_, IGNORE_ASCII_CASE>::from_plan(
                    simd,
                    self.needle,
                    self.plan,
                )
                .find(haystack)
            });
        }
        find_with_strategy::<IGNORE_ASCII_CASE>(haystack, self.needle, self.plan.strategy)
    }

    /// Returns `true` iff the prepared needle occurs anywhere inside `haystack`.
    #[inline]
    #[must_use]
    pub(crate) fn contains(&self, haystack: &[u8]) -> bool {
        self.find(haystack).is_some()
    }

    /// Borrow the underlying needle slice with its original lifetime.
    #[inline]
    #[must_use]
    pub(crate) const fn as_bytes(self) -> &'a [u8] {
        self.needle
    }
}

impl<const IGNORE_ASCII_CASE: bool> AsRef<[u8]> for PreparedSubstring<'_, IGNORE_ASCII_CASE> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.needle
    }
}

#[inline]
fn find_short_with_strategy<const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    needle: &[u8],
    first: u8,
    last: u8,
) -> Option<usize> {
    let needle_len = needle.len();
    let position_max = haystack.len() - needle_len;
    if IGNORE_ASCII_CASE {
        for position in 0..=position_max {
            // Deliberate short-circuit prefilter: the first and last bytes reject most
            // positions before the full compare.
            if haystack[position].to_ascii_lowercase() == first
                && haystack[position + needle_len - 1].to_ascii_lowercase() == last
                && haystack[position..position + needle_len].eq_ignore_ascii_case(needle)
            {
                return Some(position);
            }
        }
    } else {
        let mut position = 0usize;
        while position <= position_max {
            let rel = find_byte_swar(&haystack[position..=position_max], first)?;
            position += rel;
            if haystack[position + needle_len - 1] == last
                && haystack[position..position + needle_len] == *needle
            {
                return Some(position);
            }
            position += 1;
        }
    }
    None
}

#[inline]
fn find_with_strategy<const IGNORE_ASCII_CASE: bool>(
    haystack: &[u8],
    needle: &[u8],
    strategy: TwoWayStrategy,
) -> Option<usize> {
    match strategy {
        TwoWayStrategy::Empty => Some(0),
        TwoWayStrategy::Single { byte } => {
            if IGNORE_ASCII_CASE {
                haystack
                    .iter()
                    .position(|&candidate| candidate.to_ascii_lowercase() == byte)
            } else {
                find_byte_swar(haystack, byte)
            }
        }
        TwoWayStrategy::Short { first, last } => {
            find_short_with_strategy::<IGNORE_ASCII_CASE>(haystack, needle, first, last)
        }
        TwoWayStrategy::TwoWayPeriodic { split, period } => {
            if IGNORE_ASCII_CASE {
                find_substring_two_way_periodic::<AsciiLowerByte>(
                    haystack,
                    needle,
                    u64_to_usize(split),
                    u64_to_usize(period),
                )
            } else {
                find_substring_two_way_periodic::<ExactByte>(
                    haystack,
                    needle,
                    u64_to_usize(split),
                    u64_to_usize(period),
                )
            }
        }
        TwoWayStrategy::TwoWayAperiodic { split, shift } => {
            if IGNORE_ASCII_CASE {
                find_substring_two_way_aperiodic::<AsciiLowerByte>(
                    haystack,
                    needle,
                    u64_to_usize(split),
                    u64_to_usize(shift),
                )
            } else {
                find_substring_two_way_aperiodic::<ExactByte>(
                    haystack,
                    needle,
                    u64_to_usize(split),
                    u64_to_usize(shift),
                )
            }
        }
    }
}

/// Outcome of verifying candidate lanes in [`SimdSubstringScanner::verify_mask`].
enum VerifyStep {
    Found(usize),
    Continue,
    /// False-positive verification work exceeded the linear budget; fall back to `TwoWayStrategy`
    /// starting at this haystack byte offset.
    BudgetExhausted(usize),
}

/// Preloaded `fearless_simd` two-byte (or single-byte) substring scanner for large contiguous
/// haystacks, parameterized by `IGNORE_ASCII_CASE` so exact and ASCII case-insensitive scans share
/// one branchless 64B-unrolled kernel. Falls back to Crochemore-Perrin Two-Way if adversarial
/// false-positive verifications exceed a linear budget, guaranteeing `O(n + m)` worst-case time.
#[derive(Clone, Copy)]
pub(crate) struct SimdSubstringScanner<'a, S: Simd, const IGNORE_ASCII_CASE: bool> {
    simd: S,
    needle: &'a [u8],
    first: u8,
    second: u8,
    second_offset: u64,
    strategy: TwoWayStrategy,
    v_first: u8x16<S>,
    v_first_mask: u8x16<S>,
    v_second: u8x16<S>,
    v_second_mask: u8x16<S>,
}

impl<'a, S: Simd, const IGNORE_ASCII_CASE: bool> SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE> {
    #[inline(always)]
    const fn normalize(byte: u8) -> u8 {
        if IGNORE_ASCII_CASE {
            byte.to_ascii_lowercase()
        } else {
            byte
        }
    }

    #[inline(always)]
    const fn case_mask(normalized: u8) -> u8 {
        if IGNORE_ASCII_CASE && normalized.is_ascii_lowercase() {
            0x20
        } else {
            0x00
        }
    }

    /// Preload SIMD search registers for a non-empty `needle`.
    #[inline]
    pub(crate) fn prepare(simd: S, needle: &'a [u8]) -> Self {
        Self::from_plan(simd, needle, NeedlePlan::new::<IGNORE_ASCII_CASE>(needle))
    }

    /// Preload SIMD search registers reusing a precomputed [`NeedlePlan`].
    #[inline]
    fn from_plan(simd: S, needle: &'a [u8], plan: NeedlePlan) -> Self {
        assert!(
            !needle.is_empty(),
            "SimdSubstringScanner requires a non-empty needle"
        );
        let first = Self::normalize(needle[0]);
        let second = Self::normalize(needle[u64_to_usize(plan.second_offset)]);
        Self {
            simd,
            needle,
            first,
            second,
            second_offset: plan.second_offset,
            strategy: plan.strategy,
            v_first: u8x16::splat(simd, first),
            v_first_mask: u8x16::splat(simd, Self::case_mask(first)),
            v_second: u8x16::splat(simd, second),
            v_second_mask: u8x16::splat(simd, Self::case_mask(second)),
        }
    }

    #[inline]
    fn find_two_way(&self, haystack: &[u8]) -> Option<usize> {
        if self.needle.len() > haystack.len() {
            return None;
        }
        find_with_strategy::<IGNORE_ASCII_CASE>(haystack, self.needle, self.strategy)
    }

    /// First byte offset of the prepared needle inside `haystack`, or `None`.
    #[inline]
    #[must_use]
    pub(crate) fn find(&self, haystack: &[u8]) -> Option<usize> {
        if self.needle.len() > haystack.len() {
            return None;
        }
        if self.needle.len() == 1 {
            self.find_single(haystack)
        } else {
            self.find_multi(haystack)
        }
    }

    #[inline(always)]
    fn eq_vec(&self, chunk: u8x16<S>, target: u8x16<S>, mask: u8x16<S>) -> mask8x16<S> {
        if IGNORE_ASCII_CASE {
            (chunk | mask).simd_eq(target)
        } else {
            chunk.simd_eq(target)
        }
    }

    #[inline(always)]
    fn chunk_first_eq(&self, haystack: &[u8], pos: usize) -> mask8x16<S> {
        self.eq_vec(
            u8x16::from_slice(self.simd, &haystack[pos..pos + 16]),
            self.v_first,
            self.v_first_mask,
        )
    }

    #[inline(always)]
    fn chunk_pair_eq(&self, haystack: &[u8], pos: usize) -> mask8x16<S> {
        let first_eq = self.chunk_first_eq(haystack, pos);
        let second_pos = pos + u64_to_usize(self.second_offset);
        let second_eq = self.eq_vec(
            u8x16::from_slice(self.simd, &haystack[second_pos..second_pos + 16]),
            self.v_second,
            self.v_second_mask,
        );
        first_eq & second_eq
    }

    #[inline(always)]
    fn matches_full(&self, candidate: &[u8]) -> bool {
        if IGNORE_ASCII_CASE {
            candidate.eq_ignore_ascii_case(self.needle)
        } else {
            candidate == self.needle
        }
    }

    #[inline(always)]
    fn verify_mask(
        &self,
        haystack: &[u8],
        base: usize,
        mut mask: u64,
        verify_budget: &mut usize,
    ) -> VerifyStep {
        let needle_len = self.needle.len();
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            let cand = base + lane;
            if self.matches_full(&haystack[cand..cand + needle_len]) {
                return VerifyStep::Found(cand);
            }
            *verify_budget = verify_budget.saturating_sub(needle_len);
            if *verify_budget == 0 {
                return VerifyStep::BudgetExhausted(cand + 1);
            }
            mask &= mask - 1;
        }
        VerifyStep::Continue
    }

    fn find_single(&self, haystack: &[u8]) -> Option<usize> {
        let len = haystack.len();
        let mut pos = 0usize;
        while pos + 64 <= len {
            let eq0 = self.chunk_first_eq(haystack, pos);
            let eq1 = self.chunk_first_eq(haystack, pos + 16);
            let eq2 = self.chunk_first_eq(haystack, pos + 32);
            let eq3 = self.chunk_first_eq(haystack, pos + 48);
            if (eq0 | eq1 | eq2 | eq3).to_bitmask() != 0 {
                for (offset, eq) in [(0, eq0), (16, eq1), (32, eq2), (48, eq3)] {
                    let mask = eq.to_bitmask() & 0xFFFF;
                    if mask != 0 {
                        return Some(pos + offset + mask.trailing_zeros() as usize);
                    }
                }
            }
            pos += 64;
        }
        while pos + 16 <= len {
            let mask = self.chunk_first_eq(haystack, pos).to_bitmask() & 0xFFFF;
            if mask != 0 {
                return Some(pos + mask.trailing_zeros() as usize);
            }
            pos += 16;
        }
        while pos < len {
            if Self::normalize(haystack[pos]) == self.first {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }

    fn find_multi(&self, haystack: &[u8]) -> Option<usize> {
        let needle_len = self.needle.len();
        let num_positions = haystack.len() - needle_len + 1;
        let second_offset = u64_to_usize(self.second_offset);
        // Bound cumulative false-positive verification comparisons to `O(haystack.len())`; once
        // exhausted, fall back to linear-time Two-Way on the remaining suffix.
        let mut verify_budget = haystack.len().saturating_mul(2).max(512);
        let mut pos = 0usize;
        while pos + 64 <= num_positions {
            let eq0 = self.chunk_pair_eq(haystack, pos);
            let eq1 = self.chunk_pair_eq(haystack, pos + 16);
            let eq2 = self.chunk_pair_eq(haystack, pos + 32);
            let eq3 = self.chunk_pair_eq(haystack, pos + 48);
            if (eq0 | eq1 | eq2 | eq3).to_bitmask() != 0 {
                for (offset, eq) in [(0, eq0), (16, eq1), (32, eq2), (48, eq3)] {
                    let mask = eq.to_bitmask() & 0xFFFF;
                    if mask != 0 {
                        match self.verify_mask(haystack, pos + offset, mask, &mut verify_budget) {
                            VerifyStep::Found(hit) => return Some(hit),
                            VerifyStep::Continue => {}
                            VerifyStep::BudgetExhausted(resume) => {
                                return self.find_two_way(&haystack[resume..]).map(|r| resume + r);
                            }
                        }
                    }
                }
            }
            pos += 64;
        }
        while pos + 16 <= num_positions {
            let mask = self.chunk_pair_eq(haystack, pos).to_bitmask() & 0xFFFF;
            if mask != 0 {
                match self.verify_mask(haystack, pos, mask, &mut verify_budget) {
                    VerifyStep::Found(hit) => return Some(hit),
                    VerifyStep::Continue => {}
                    VerifyStep::BudgetExhausted(resume) => {
                        return self.find_two_way(&haystack[resume..]).map(|r| resume + r);
                    }
                }
            }
            pos += 16;
        }
        while pos < num_positions {
            if Self::normalize(haystack[pos]) == self.first
                && Self::normalize(haystack[pos + second_offset]) == self.second
                && self.matches_full(&haystack[pos..pos + needle_len])
            {
                return Some(pos);
            }
            pos += 1;
        }
        None
    }
}

/// First byte offset of `needle` inside `haystack`, or `None`.
#[inline]
#[must_use]
pub(crate) fn find_substring_position(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    PreparedNeedle::new(needle).find(haystack)
}

/// Returns `true` iff `needle` occurs anywhere inside `haystack`.
#[inline]
#[must_use]
pub(crate) fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_substring_position(haystack, needle).is_some()
}

/// ASCII case-insensitive equality (`left.eq_ignore_ascii_case(right)`).
#[inline]
#[must_use]
pub(crate) fn ascii_eq_ignore_case(left: &[u8], right: &[u8]) -> bool {
    left.eq_ignore_ascii_case(right)
}

/// ASCII case-insensitive prefix check.
#[inline]
#[must_use]
pub(crate) fn ascii_starts_with_ignore_case(haystack: &[u8], prefix: &[u8]) -> bool {
    haystack.len() >= prefix.len() && haystack[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// ASCII case-insensitive suffix check.
#[inline]
#[must_use]
pub(crate) fn ascii_ends_with_ignore_case(haystack: &[u8], suffix: &[u8]) -> bool {
    haystack.len() >= suffix.len()
        && haystack[haystack.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

/// Compute the lexicographically smallest byte string strictly greater than every string starting
/// with `prefix`, written into the reused `buffer`, or `None` if `prefix` consists solely of `0xFF`
/// bytes (or is empty).
pub(crate) fn next_prefix_upper_bound<'b>(
    prefix: &[u8],
    buffer: &'b mut Vec<u8>,
) -> Option<&'b [u8]> {
    let position = prefix.iter().rposition(|&byte| byte != 0xFF)?;
    buffer.clear();
    buffer.extend_from_slice(&prefix[..=position]);
    buffer[position] += 1;
    assert!(
        buffer.as_slice() > prefix,
        "the bound sorts after the prefix itself"
    );
    assert!(
        !buffer.starts_with(prefix),
        "no string starting with the prefix reaches the bound"
    );
    Some(buffer)
}

/// Zero-sized byte normalizer for allocation-free exact and ASCII case-insensitive Two-Way search.
trait ByteNormalizer {
    fn normalize(byte: u8) -> u8;
}

struct ExactByte;
impl ByteNormalizer for ExactByte {
    #[inline(always)]
    fn normalize(byte: u8) -> u8 {
        byte
    }
}

struct AsciiLowerByte;
impl ByteNormalizer for AsciiLowerByte {
    #[inline(always)]
    fn normalize(byte: u8) -> u8 {
        byte.to_ascii_lowercase()
    }
}

/// Maximal suffix helper for Crochemore-Perrin Two-Way substring search.
#[inline]
fn two_way_suffix_max<N: ByteNormalizer>(needle: &[u8], reverse: bool) -> (usize, usize) {
    let needle_len = needle.len();
    // The maximal suffix starts at `suffix_max + 1`, so -1 (stored as `usize::MAX`) means the
    // whole needle; the `wrapping_add` and `wrapping_sub` calls below read it as -1.
    let mut suffix_max = usize::MAX;
    let mut candidate = 0usize;
    let mut offset = 1usize;
    let mut period = 1usize;
    // `suffix_max + candidate + offset` (with `suffix_max` read as -1 initially) grows by at
    // least 1 per iteration and stays below `2 * needle_len`, which bounds the loop.
    let mut iterations = 0usize;
    while candidate + offset < needle_len {
        iterations += 1;
        assert!(
            iterations <= 2 * needle_len,
            "the maximal-suffix scan runs at most 2 * needle_len steps"
        );
        let candidate_byte = N::normalize(needle[candidate + offset]);
        let suffix_byte = N::normalize(needle[suffix_max.wrapping_add(offset)]);
        let is_smaller = if reverse {
            candidate_byte > suffix_byte
        } else {
            candidate_byte < suffix_byte
        };
        // The three cases of the maximal-suffix scan (Crochemore-Perrin): the candidate falls
        // behind the current suffix (extend the period past it), ties it (advance within the
        // period), or beats it (the candidate becomes the new maximal suffix).
        if is_smaller {
            candidate += offset;
            offset = 1;
            period = candidate.wrapping_sub(suffix_max);
        } else if candidate_byte == suffix_byte {
            if offset != period {
                offset += 1;
            } else {
                candidate += period;
                offset = 1;
            }
        } else {
            suffix_max = candidate;
            candidate = suffix_max + 1;
            offset = 1;
            period = 1;
        }
    }
    let split = suffix_max.wrapping_add(1);
    assert!(
        split < needle_len,
        "the maximal suffix starts inside the needle"
    );
    assert!(period >= 1, "a period is at least one byte");
    assert!(period <= needle_len, "a period never exceeds the needle");
    (split, period)
}

/// Two-Way search for a needle whose left half repeats with `period`: after a full match
/// attempt, `memory` remembers the needle prefix already known to match at the next position.
#[inline(always)]
fn find_substring_two_way_periodic<N: ByteNormalizer>(
    haystack: &[u8],
    needle: &[u8],
    split: usize,
    period: usize,
) -> Option<usize> {
    let needle_len = needle.len();
    let position_max = haystack.len() - needle_len;
    let mut position = 0usize;
    let mut memory = 0usize;
    while position <= position_max {
        let mut right_index = split.max(memory);
        while right_index < needle_len
            && N::normalize(needle[right_index]) == N::normalize(haystack[position + right_index])
        {
            right_index += 1;
        }
        if right_index < needle_len {
            position += right_index - split + 1;
            memory = 0;
        } else {
            let mut left_index = split;
            while left_index > memory
                && N::normalize(needle[left_index - 1])
                    == N::normalize(haystack[position + left_index - 1])
            {
                left_index -= 1;
            }
            if left_index <= memory {
                return Some(position);
            }
            position += period;
            memory = needle_len - period;
        }
    }
    None
}

/// Two-Way search for a needle without a periodic left half: a failed left scan shifts past
/// the longer half.
#[inline(always)]
fn find_substring_two_way_aperiodic<N: ByteNormalizer>(
    haystack: &[u8],
    needle: &[u8],
    split: usize,
    shift: usize,
) -> Option<usize> {
    let needle_len = needle.len();
    let position_max = haystack.len() - needle_len;
    let mut position = 0usize;
    while position <= position_max {
        let mut right_index = split;
        while right_index < needle_len
            && N::normalize(needle[right_index]) == N::normalize(haystack[position + right_index])
        {
            right_index += 1;
        }
        if right_index < needle_len {
            position += right_index - split + 1;
        } else {
            let mut left_index = split;
            while left_index > 0
                && N::normalize(needle[left_index - 1])
                    == N::normalize(haystack[position + left_index - 1])
            {
                left_index -= 1;
            }
            if left_index == 0 {
                return Some(position);
            }
            position += shift;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coprime_stride_is_coprime_to_30_and_at_most_5_above_input() {
        let edges = [BLOCK_ROWS_MAX as usize - 1, BLOCK_ROWS_MAX as usize];
        for raw in (0..10_000).chain(edges) {
            let stride = coprime_stride(raw);
            assert!(stride >= raw.max(1), "raw {raw} -> {stride}");
            assert!(stride <= raw.max(1) + 5, "raw {raw} -> {stride}");
            for prime in [2, 3, 5] {
                assert_ne!(stride % prime, 0, "raw {raw} -> {stride}");
            }
        }
    }

    /// SipHash-2-4-128 of `pieces` written in order, with the reference key `k = 00..0f`.
    fn sip_hash(pieces: &[&[u8]]) -> [u8; 16] {
        let mut hasher = SipHasher24::new(0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908);
        for piece in pieces {
            hasher.write(piece);
        }
        hasher.finish().to_le_bytes()
    }

    #[test]
    fn siphash24_128_reference_vectors() {
        // Official SipHash-2-4-128 test vectors (Aumasson & Bernstein, k = 00..0f, msg =
        // 00..len-1).
        let expected: [[u8; 16]; 4] = [
            [
                0xa3, 0x81, 0x7f, 0x04, 0xba, 0x25, 0xa8, 0xe6, 0x6d, 0xf6, 0x72, 0x14, 0xc7, 0x55,
                0x02, 0x93,
            ],
            [
                0xda, 0x87, 0xc1, 0xd8, 0x6b, 0x99, 0xaf, 0x44, 0x34, 0x76, 0x59, 0x11, 0x9b, 0x22,
                0xfc, 0x45,
            ],
            [
                0x81, 0x77, 0x22, 0x8d, 0xa4, 0xa4, 0x5d, 0xc7, 0xfc, 0xa3, 0x8b, 0xde, 0xf6, 0x0a,
                0xff, 0xe4,
            ],
            [
                0x9c, 0x70, 0xb6, 0x0c, 0x52, 0x67, 0xa9, 0x4e, 0x5f, 0x33, 0xb6, 0xb0, 0x29, 0x85,
                0xed, 0x51,
            ],
        ];
        let input_buffer: Vec<u8> = (0u8..64).collect();
        for (len, expected_bytes) in expected.iter().enumerate() {
            let input = &input_buffer[..len];
            assert_eq!(
                &sip_hash(&[input]),
                expected_bytes,
                "siphash24-128 mismatch at len={len}"
            );
        }
    }

    #[test]
    fn siphash24_128_full_word_and_multi_word_lengths() {
        // Full-word, word-plus-tail, and multi-word lengths, from the same reference algorithm.
        let input_buffer: Vec<u8> = (0u8..64).collect();
        let longer: [(usize, [u8; 16]); 3] = [
            (
                8,
                [
                    0x3b, 0x62, 0xa9, 0xba, 0x62, 0x58, 0xf5, 0x61, 0x0f, 0x83, 0xe2, 0x64, 0xf3,
                    0x14, 0x97, 0xb4,
                ],
            ),
            (
                15,
                [
                    0x54, 0x93, 0xe9, 0x99, 0x33, 0xb0, 0xa8, 0x11, 0x7e, 0x08, 0xec, 0x0f, 0x97,
                    0xcf, 0xc3, 0xd9,
                ],
            ),
            (
                63,
                [
                    0x51, 0x50, 0xd1, 0x77, 0x2f, 0x50, 0x83, 0x4a, 0x50, 0x3e, 0x06, 0x9a, 0x97,
                    0x3f, 0xbd, 0x7c,
                ],
            ),
        ];
        for (len, expected_bytes) in &longer {
            assert_eq!(
                &sip_hash(&[&input_buffer[..*len]]),
                expected_bytes,
                "siphash24-128 mismatch at len={len}"
            );
        }
    }

    #[test]
    fn siphash24_128_streaming_split_anywhere_matches_one_piece() {
        let input_buffer: Vec<u8> = (0u8..64).collect();
        for len in 0..=input_buffer.len() {
            let input = &input_buffer[..len];
            let whole = sip_hash(&[input]);
            for split in 0..=len {
                let (head, tail) = input.split_at(split);
                assert_eq!(sip_hash(&[head, tail]), whole, "len={len} split={split}");
            }
            let bytes: Vec<&[u8]> = input.chunks(1).collect();
            assert_eq!(sip_hash(&bytes), whole, "len={len} byte by byte");
        }
    }

    #[test]
    fn two_way_matches_naive_across_binary_patterns() {
        fn naive_find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
            if needle.is_empty() {
                return Some(0);
            }
            haystack
                .windows(needle.len())
                .position(|window| window == needle)
        }

        let haystacks: &[&[u8]] = &[
            b"",
            b"a",
            b"aaaaa",
            b"aaaaab",
            b"baaaaa",
            b"bbababa",
            b"cbababa",
            b"babababa",
            b"ababababababac",
            b"cabababababab",
            b"aabaaabaaaabaaaaab",
            b"babbabbababa",
            b"0100101001010010010100101",
        ];
        assert_eq!(find_substring_position(b"cbababa", b"ababa"), Some(2));
        assert_eq!(find_substring_position(b"bbababa", b"ababa"), Some(2));
        assert_eq!(
            find_substring_position(b"x/api/v1/api/v1/api/v1", b"/api/v1/api/v1"),
            Some(1)
        );
        for bits in 0u8..128 {
            let mut needle_buffer = [0u8; 7];
            for (bit_index, slot) in needle_buffer.iter_mut().enumerate() {
                *slot = if (bits >> bit_index) & 1 == 1 {
                    b'b'
                } else {
                    b'a'
                };
            }
            for len in [5usize, 6, 7] {
                let needle = &needle_buffer[..len];
                for &haystack in haystacks {
                    assert_eq!(
                        find_substring_position(haystack, needle),
                        naive_find(haystack, needle),
                        "haystack={haystack:?}, needle={needle:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn two_way_adversarial_periodic_is_linear() {
        let mut haystack = vec![b'a'; 20_000];
        let mut needle = vec![b'a'; 10_000];
        needle.push(b'b');
        assert_eq!(find_substring_position(&haystack, &needle), None);
        haystack[15_000] = b'b';
        assert_eq!(find_substring_position(&haystack, &needle), Some(5_000));
    }

    #[test]
    fn ascii_case_insensitive_and_next_prefix_helpers() {
        let ascii_contains_ignore_case =
            |haystack: &[u8], needle: &[u8]| PreparedAsciiCiNeedle::new(needle).contains(haystack);

        assert!(ascii_contains_ignore_case(b"Hello World", b"WORLD"));
        assert!(ascii_contains_ignore_case(
            b"prefix/Api/V2/Users/Profile",
            b"API/v2/users"
        ));
        assert!(!ascii_contains_ignore_case(b"Hello", b"World"));
        // Long periodic needle exercises zero-allocation Two-Way ASCII-CI path.
        let mut haystack = b"aBaBaBaBaBaBaBaBaBaBaB".to_vec();
        assert!(!ascii_contains_ignore_case(&haystack, b"ABABABABABAC"));
        haystack.extend_from_slice(b"aC");
        assert!(ascii_contains_ignore_case(&haystack, b"ABABABABABAC"));
        // Adversarial periodic linear-time ASCII-CI check.
        let mut big_haystack = vec![b'a'; 20_000];
        for (index, byte) in big_haystack.iter_mut().enumerate() {
            if index & 1 == 1 {
                *byte = b'A';
            }
        }
        let mut big_needle = vec![b'A'; 10_000];
        big_needle.push(b'z');
        assert!(!ascii_contains_ignore_case(&big_haystack, &big_needle));
        big_haystack[15_000] = b'Z';
        assert!(ascii_contains_ignore_case(&big_haystack, &big_needle));

        let mut buffer = b"stale".to_vec();
        assert_eq!(
            next_prefix_upper_bound(b"abc", &mut buffer),
            Some(&b"abd"[..])
        );
        assert_eq!(
            next_prefix_upper_bound(&[b'a', 0xFF], &mut buffer),
            Some(&b"b"[..])
        );
        assert_eq!(next_prefix_upper_bound(&[0xFF, 0xFF], &mut buffer), None);
        assert_eq!(next_prefix_upper_bound(b"", &mut buffer), None);
    }

    #[test]
    fn prepared_needles_match_naive_across_lengths_periodicity_and_utf8() {
        let needles: &[&[u8]] = &[
            b"",
            b"a",
            b"Z",
            b"AbC",
            b"aBaB",
            b"ababa",
            b"aBaBaBaC",
            b"abcabcabc",
            b"TheQuickBrownFoxJumpsOver",
            b"aAaAaAaAaAaAaAaAaAb",
            "café".as_bytes(),
            "CAFÉ".as_bytes(),
            "naïve-API-v2-résumé".as_bytes(),
        ];
        let haystacks: &[&[u8]] = &[
            b"",
            b"a",
            b"A",
            b"AbC",
            b"xababay",
            b"abcabcabcabc",
            b"aBaBaBaBaBaBaBaBaBaC",
            b"prefix-thequickbrownfoxjumpsover-suffix",
            b"aAaAaAaAaAaAaAaAaAaAaAaAb",
            "un café au lait".as_bytes(),
            "UN CAFé AU LAIT".as_bytes(),
            "prefix/NAÏVE-api-V2-RÉSumé/end".as_bytes(),
        ];
        for &n in needles {
            let (pe, pc) = (PreparedNeedle::new(n), PreparedAsciiCiNeedle::new(n));
            assert_eq!((pe.as_ref(), pc.as_ref()), (n, n));
            for &h in haystacks {
                let we = if n.is_empty() {
                    Some(0)
                } else {
                    h.windows(n.len()).position(|w| w == n)
                };
                let wc = if n.is_empty() {
                    Some(0)
                } else {
                    h.windows(n.len()).position(|w| w.eq_ignore_ascii_case(n))
                };
                assert_eq!(
                    (pe.find(h), pe.contains(h), slice_contains(h, n)),
                    (we, we.is_some(), we.is_some())
                );
                assert_eq!((pc.find(h), pc.contains(h)), (wc, wc.is_some()));
            }
        }
    }

    #[test]
    fn simd_substring_scanner_matches_naive_across_alignments_and_cases() {
        let needles: &[&[u8]] = &[
            b"a",
            b"Z",
            b"/",
            b"aa",
            b"aaaa",
            b"google",
            b"GoOgLe",
            b"aabaa",
            b"aBaBaBaC",
            "café".as_bytes(),
        ];
        // Build haystacks spanning tail (<16B), single-chunk (16..63B), and multi-64B paths.
        let mut long_hay = vec![b'x'; 200];
        long_hay[13..19].copy_from_slice(b"gOoGle");
        long_hay[77..83].copy_from_slice(b"google");
        long_hay[155..159].copy_from_slice(b"aaaa");
        long_hay[190..195].copy_from_slice(b"aabaa");
        let mut long_utf8 = vec![b'.'; 140];
        long_utf8[95..100].copy_from_slice("café".as_bytes());
        let haystacks: &[&[u8]] = &[
            b"",
            b"a",
            b"A",
            b"google",
            b"0123456789abcdefgoogle",
            b"prefix/aBaBaBaC/suffix",
            &long_hay,
            &long_utf8,
        ];
        dispatch!(Level::new(), simd => {
            for &needle in needles {
                let exact = SimdSubstringScanner::<_, false>::prepare(simd, needle);
                let ci = SimdSubstringScanner::<_, true>::prepare(simd, needle);
                for &haystack in haystacks {
                    let expected_exact = haystack.windows(needle.len()).position(|w| w == needle);
                    let expected_ci = haystack
                        .windows(needle.len())
                        .position(|w| w.eq_ignore_ascii_case(needle));
                    assert_eq!(exact.find(haystack), expected_exact, "exact needle={needle:?}");
                    assert_eq!(ci.find(haystack), expected_ci, "ci needle={needle:?}");
                }
            }
        });
    }

    #[test]
    fn prepared_needles_simd_large_haystacks_across_alignments_lengths_and_cases() {
        let needles: &[&[u8]] = &[
            b"q",
            b"Q",
            b"ab",
            b"Ab",
            b"xYz!",
            b"GoOgLe",
            b"0123456789AbCdEf",
            b"TheQuickBrownFoxJumpsOverLazyDog",
        ];
        for &needle in needles {
            let (exact, ci) = (
                PreparedNeedle::new(needle),
                PreparedAsciiCiNeedle::new(needle),
            );
            let flipped: Vec<u8> = needle
                .iter()
                .map(|&b| if b.is_ascii_alphabetic() { b ^ 0x20 } else { b })
                .collect();
            for hay_len in [64usize, 65, 79, 80, 128, 193] {
                let absent = vec![b'.'; hay_len];
                assert_eq!((exact.find(&absent), ci.find(&absent)), (None, None));
                let max_pos = hay_len - needle.len();
                for pos in [
                    0,
                    1,
                    15,
                    16,
                    31,
                    32,
                    47,
                    48,
                    63,
                    64,
                    max_pos.saturating_sub(1),
                    max_pos,
                ] {
                    if pos > max_pos {
                        continue;
                    }
                    let mut hay = vec![b'.'; hay_len];
                    hay[pos..pos + needle.len()].copy_from_slice(needle);
                    assert_eq!((exact.find(&hay), ci.find(&hay)), (Some(pos), Some(pos)));

                    let mut hay_ci = vec![b'.'; hay_len];
                    hay_ci[pos..pos + needle.len()].copy_from_slice(&flipped);
                    let want_exact = (flipped == needle).then_some(pos);
                    assert_eq!(
                        (exact.find(&hay_ci), ci.find(&hay_ci)),
                        (want_exact, Some(pos))
                    );
                }
            }
        }
    }

    #[test]
    fn simd_substring_scanner_falls_back_to_two_way_on_adversarial_false_positives() {
        // Adversarial pair-prefilter collision: every even offset matches both `first` ('a')
        // and `second` ('b' at the final byte), forcing `O(N * M)` without a Two-Way fallback.
        let half = 4_000usize;
        let mut haystack = Vec::with_capacity(half * 2 + 8_000);
        for _ in 0..half {
            haystack.push(b'a');
            haystack.push(b'b');
        }
        let mut needle = Vec::with_capacity(2_000);
        for _ in 0..999 {
            needle.push(b'a');
            needle.push(b'b');
        }
        needle.push(b'c');
        needle.push(b'b');

        let exact = PreparedNeedle::new(&needle);
        let ci = PreparedAsciiCiNeedle::new(&needle);
        assert_eq!(exact.find(&haystack), None);
        assert_eq!(ci.find(&haystack), None);

        // Append an actual match at the end to verify the fallback returns the exact offset.
        let match_pos = haystack.len();
        haystack.extend_from_slice(&needle);
        assert_eq!(exact.find(&haystack), Some(match_pos));
        assert_eq!(ci.find(&haystack), Some(match_pos));

        let mut upper_needle = needle.clone();
        for b in &mut upper_needle {
            *b = b.to_ascii_uppercase();
        }
        let ci_upper = PreparedAsciiCiNeedle::new(&upper_needle);
        assert_eq!(ci_upper.find(&haystack), Some(match_pos));
    }
}
