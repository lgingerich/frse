//! Shared byte-slice utilities (`lcp_len`, `coprime_stride`, FNV-1a hashing, [`ByteMask`],
//! [`PrefixHashMatcher`], linear-time Two-Way substring search, and prefix upper-bound helpers).

use std::cmp::Reverse;

use fearless_simd::{Level, Simd, dispatch, mask8x16, prelude::*, u8x16};

use crate::config::BLOCK_ROWS_MAX;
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

/// Population count of a 256-bit byte-presence bitmask.
#[inline]
#[must_use]
pub(crate) fn mask_popcount(mask: [u64; 4]) -> u32 {
    mask.iter().map(|word| word.count_ones()).sum()
}

/// 256-bit byte-presence bitmask (`[u64; 4]`) supporting exact and ASCII case-insensitive
/// membership checks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ByteMask([u64; 4]);

impl ByteMask {
    pub(crate) const EMPTY: Self = Self([0; 4]);

    #[inline]
    #[must_use]
    pub(crate) fn from_slice(bytes: &[u8]) -> Self {
        let mut mask = Self::EMPTY;
        mask.insert_slice(bytes);
        mask
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, byte: u8) {
        self.0[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }

    #[inline]
    pub(crate) fn insert_slice(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.insert(byte);
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn contains(&self, byte: u8) -> bool {
        (self.0[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0
    }

    /// Return the smallest and largest byte present in this mask in `O(1)` (4 word checks).
    #[inline]
    #[must_use]
    pub(crate) fn min_max_byte(&self) -> Option<(u8, u8)> {
        let mut min_b = None;
        for (wi, &w) in self.0.iter().enumerate() {
            if w != 0 {
                min_b = Some(narrow::<u8, _>(wi * 64 + w.trailing_zeros() as usize));
                break;
            }
        }
        let min_b = min_b?;
        for (wi, &w) in self.0.iter().enumerate().rev() {
            if w != 0 {
                let max_b = narrow::<u8, _>(wi * 64 + (63 - w.leading_zeros() as usize));
                return Some((min_b, max_b));
            }
        }
        unreachable!("min_b was found so at least one word is non-zero")
    }

    /// True iff every byte in `needle` is present (with optional ASCII case folding for `A..=Z`
    /// and `a..=z`).
    #[inline]
    #[must_use]
    pub(crate) fn covers(&self, needle: &[u8], ignore_ascii_case: bool) -> bool {
        if !ignore_ascii_case {
            return needle.iter().all(|&b| self.contains(b));
        }
        needle.iter().all(|&b| {
            if b.is_ascii_alphabetic() {
                // Both `A..=Z` (`0x41..=0x5A`) and `a..=z` (`0x61..=0x7A`) live in word 1.
                let lower = b | 0x20;
                let upper = b & !0x20;
                (self.0[1] & ((1u64 << (lower & 63)) | (1u64 << (upper & 63)))) != 0
            } else {
                self.contains(b)
            }
        })
    }
}

#[inline(always)]
const fn mix_head4(head4: u32) -> u32 {
    head4.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> 16
}

/// Zero-allocation longest-prefix hash index using Knuth multiplicative hashing over a
/// distinguishing 4-byte window at `disc_off` (the global LCP of all `>= 4 B` prefixes when it
/// fits inside the shortest `>= 4 B` prefix, separating shared-scheme hosts like `"https://"` into
/// distinct buckets while keeping nested prefixes in the same bucket ordered longest-first).
///
/// Stores only prefix indices (`u16`, up to `65_535` entries) and 4-byte fingerprints so both
/// borrowed slice callers and owned table callers (`SymbolEncoder`) share one matcher without
/// self-referential lifetimes. Rare `1..=3 B` prefixes are matched in `short_ids` (longest-first).
#[derive(Debug, Clone, Default)]
pub(crate) struct PrefixHashMatcher {
    buckets: Vec<u16>,
    next: Vec<u16>,
    head4: Vec<u32>,
    short_ids: Vec<u16>,
    mask: u32,
    disc_off: u32,
    min_long_len: u32,
}

impl PrefixHashMatcher {
    /// Build a longest-prefix index over `0..count` where `get(i)` yields prefix `i`.
    #[must_use]
    pub(crate) fn build<'a>(count: usize, get: impl Fn(usize) -> &'a [u8]) -> Self {
        if count == 0 {
            return Self::default();
        }
        assert!(
            count < usize::from(u16::MAX),
            "PrefixHashMatcher stores u16 indices with u16::MAX as empty sentinel"
        );
        let mut long_ids: Vec<usize> = Vec::new();
        let mut short_ids: Vec<u16> = Vec::new();
        for i in 0..count {
            if get(i).len() >= 4 {
                long_ids.push(i);
            } else {
                short_ids.push(narrow(i));
            }
        }
        short_ids.sort_unstable_by_key(|&id| Reverse(get(usize::from(id)).len()));
        if long_ids.is_empty() {
            return Self {
                short_ids,
                ..Self::default()
            };
        }
        let first = get(long_ids[0]);
        let mut min_long_len = first.len();
        let mut common = first.len();
        for &pi in &long_ids[1..] {
            let p = get(pi);
            min_long_len = min_long_len.min(p.len());
            if common > 0 {
                common = common.min(lcp_len(first, p));
            }
        }
        let disc_off = if common + 4 <= min_long_len {
            common
        } else {
            0
        };
        let num_buckets = (long_ids.len() * 4).next_power_of_two().max(64);
        let mask: u32 = narrow(num_buckets - 1);
        let mut buckets = vec![u16::MAX; num_buckets];
        let mut next = vec![u16::MAX; count];
        let mut head4 = vec![0u32; count];
        for &pi in &long_ids {
            let chunk = *get(pi)[disc_off..]
                .first_chunk::<4>()
                .expect("disc_off + 4 <= min_long_len");
            head4[pi] = u32::from_le_bytes(chunk);
        }
        // Insert shortest first so prepending puts longest prefixes at bucket heads.
        long_ids.sort_unstable_by_key(|&pi| get(pi).len());
        for pi in long_ids {
            let slot = (mix_head4(head4[pi]) & mask) as usize;
            next[pi] = buckets[slot];
            buckets[slot] = narrow(pi);
        }
        Self {
            buckets,
            next,
            head4,
            short_ids,
            mask,
            disc_off: narrow(disc_off),
            min_long_len: narrow(min_long_len),
        }
    }

    /// Build from a slice of prefix slices.
    #[inline]
    #[must_use]
    pub(crate) fn from_slices(prefixes: &[&[u8]]) -> Self {
        Self::build(prefixes.len(), |i| prefixes[i])
    }

    /// Build from a contiguous `(offsets, bytes)` prefix table (`offsets.len() == count + 1`).
    #[inline]
    #[must_use]
    pub(crate) fn from_table(offsets: &[u32], bytes: &[u8]) -> Self {
        let count = offsets.len().saturating_sub(1);
        Self::build(count, |i| {
            &bytes[offsets[i] as usize..offsets[i + 1] as usize]
        })
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.buckets.is_empty() && self.short_ids.is_empty()
    }

    /// Return `Some((prefix_len, prefix_idx))` for the longest prefix matching the start of `row`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn match_row<'a>(
        &self,
        row: &[u8],
        get: impl Fn(usize) -> &'a [u8],
    ) -> Option<(usize, usize)> {
        if !self.buckets.is_empty() && row.len() >= self.min_long_len as usize {
            let off = self.disc_off as usize;
            if let Some(chunk) = row.get(off..).and_then(|s| s.first_chunk::<4>()) {
                let h4 = u32::from_le_bytes(*chunk);
                let slot = (mix_head4(h4) & self.mask) as usize;
                let mut idx = self.buckets[slot];
                while idx != u16::MAX {
                    let pi = usize::from(idx);
                    if self.head4[pi] == h4 {
                        let p = get(pi);
                        if row.len() >= p.len() && row[..p.len()] == *p {
                            return Some((p.len(), pi));
                        }
                    }
                    idx = self.next[pi];
                }
            }
        }
        if !self.short_ids.is_empty() {
            for &id in &self.short_ids {
                let pi = usize::from(id);
                let p = get(pi);
                if row.len() >= p.len() && row[..p.len()] == *p {
                    return Some((p.len(), pi));
                }
            }
        }
        None
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn match_slices(&self, row: &[u8], prefixes: &[&[u8]]) -> Option<(usize, usize)> {
        self.match_row(row, |i| prefixes[i])
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn match_table(
        &self,
        row: &[u8],
        offsets: &[u32],
        bytes: &[u8],
    ) -> Option<(usize, usize)> {
        self.match_row(row, |i| {
            &bytes[offsets[i] as usize..offsets[i + 1] as usize]
        })
    }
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

    /// Precompute the Two-Way + SIMD prefilter plan for `needle` (exact or ASCII case-insensitive).
    #[inline]
    #[must_use]
    pub(crate) fn new<const IGNORE_ASCII_CASE: bool>(needle: &[u8]) -> Self {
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
#[cfg(test)]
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

    /// Preload a hoisted SIMD scanner reusing this prepared needle plan outside a hot row loop.
    #[inline]
    #[must_use]
    pub(crate) fn scanner<S: Simd>(
        self,
        simd: S,
    ) -> SimdSubstringScanner<'a, S, IGNORE_ASCII_CASE> {
        SimdSubstringScanner::from_plan(simd, self.needle, self.plan)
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
    #[cfg(test)]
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

    #[inline]
    #[must_use]
    pub(crate) fn contains(&self, haystack: &[u8]) -> bool {
        self.find(haystack).is_some()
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

#[cfg(test)]
#[inline]
#[must_use]
fn find_substring_position(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > haystack.len() {
        return None;
    }
    PreparedNeedle::new(needle).find(haystack)
}

/// Returns `true` iff `needle` occurs anywhere inside `haystack`.
#[cfg(test)]
#[inline]
#[must_use]
pub(crate) fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_substring_position(haystack, needle).is_some()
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

/// Branchless 8-byte SWAR ASCII lowercase conversion across all `0..=255` byte values: converts
/// `b'A'..=b'Z'` to `b'a'..=b'z'` while leaving all other ASCII and non-ASCII (`>= 0x80`) bytes
/// unchanged with zero inter-lane carry.
#[inline(always)]
#[must_use]
pub(crate) const fn ascii_lower_word(word: u64) -> u64 {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    // For each lane `b7 = b & 0x7F <= 0x7F`:
    //   `b7 + 0x3F <= 0xBE < 0x100` (sets bit 7 iff `b7 >= b'A'`, never carries into next lane)
    //   `b7 + 0x25 <= 0xA4 < 0x100` (sets bit 7 iff `b7 > b'Z'`, never carries into next lane)
    // Masking with `!word & HI` restricts to ASCII bytes (`b < 0x80`); shifting bit 7 right by 2
    // produces `0x20` on uppercase ASCII lanes only.
    let low7 = word & LOW7;
    let is_ascii = !word & HI;
    let ge_a = low7 + (0x80 - b'A' as u64) * LO;
    let gt_z = low7 + (0x80 - (b'Z' as u64 + 1)) * LO;
    let upper_bit = (ge_a & !gt_z) & is_ascii;
    word | (upper_bit >> 2)
}

/// Fast 8-byte word-wise 64-bit hash with Murmur3 `fmix64` avalanche for `IN`-list hash sets
/// (`~0.4 cycles/byte` vs `~3 cycles/byte` for byte-wise FNV-1a).
#[inline]
#[must_use]
pub(crate) fn fast_hash_bytes<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u64 {
    const HASH_K: u64 = 0x517C_C1B7_2722_0A95;
    let mut h = (bytes.len() as u64).wrapping_mul(HASH_K);
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let mut w = u64::from_le_bytes(*chunk);
        if IGNORE_ASCII_CASE {
            w = ascii_lower_word(w);
        }
        h = (h.rotate_left(5) ^ w).wrapping_mul(HASH_K);
    }
    if !tail.is_empty() {
        let mut buf = [0u8; 8];
        buf[..tail.len()].copy_from_slice(tail);
        let mut w = u64::from_le_bytes(buf);
        if IGNORE_ASCII_CASE {
            w = ascii_lower_word(w);
        }
        h = (h.rotate_left(5) ^ w).wrapping_mul(HASH_K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h
}

/// Break-even needle count above which [`NeedleSet`] switches from linear scan to open-addressed
/// hashing. At `<= 4` needles, expected `<= 2` length-guarded comparisons beat table build + hash;
/// at `>= 5` needles (especially fixed-length codes/UUIDs), `O(1)` probing wins decisively.
pub(crate) const NEEDLE_HASH_SET_MIN: usize = 5;

const EMPTY_SLOT_INDEX: u32 = u32::MAX;

/// Fast 64-bit integer mixer (Murmur3 `fmix64` finalizer) for 1-word Bloom prefiltering.
#[inline(always)]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

#[inline(always)]
fn read_window_word<const IGNORE_ASCII_CASE: bool>(
    bytes: &[u8],
    width: u8,
    from_end: bool,
    offset: usize,
) -> u64 {
    let w = if width == 8 {
        let off = if from_end {
            bytes.len() - 8 - offset
        } else {
            offset
        };
        u64::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ])
    } else {
        let off = if from_end {
            bytes.len() - 4 - offset
        } else {
            offset
        };
        u64::from(u32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]))
    };
    if IGNORE_ASCII_CASE {
        ascii_lower_word(w)
    } else {
        w
    }
}

/// L1-resident register-blocked Bloom filter (2 bits inside one `u64` word, capped at 4 KiB) over
/// the highest-diversity 4- or 8-byte window among head, tail, pre-tail, and middle anchors.
///
/// Rejects >99% of non-matching rows with a single unaligned word load + L1 bit test before
/// hashing the full row slice, even when rows share both a common prefix and a common suffix
/// (e.g., URLs ending in `.json` or paths ending in `.log.gz`).
struct WordBloom {
    words: Vec<u64>,
    mask: u64,
    /// `0` = disabled (`min_len < 4`), `4` = 4-byte window, `8` = 8-byte window.
    width: u8,
    from_end: bool,
    /// Byte offset from the chosen anchor (`0..=min_len - width`).
    offset: u32,
}

impl WordBloom {
    const DISABLED: Self = Self {
        words: Vec::new(),
        mask: 0,
        width: 0,
        from_end: false,
        offset: 0,
    };

    #[inline(always)]
    fn insert_word(words: &mut [u64], mask: u64, word: u64) {
        let h = mix64(word);
        let idx = u64_to_usize(h & mask);
        let bits = (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
        words[idx] |= bits;
    }

    fn build<'a, const IGNORE_ASCII_CASE: bool>(
        count: usize,
        min_len: usize,
        mut get: impl FnMut(usize) -> &'a [u8],
    ) -> Self {
        if count < 2 || min_len < 4 {
            return Self::DISABLED;
        }
        let width: u8 = if min_len >= 8 { 8 } else { 4 };
        let w_usize = usize::from(width);
        let mut cands = [(false, 0usize); 4];
        let mut n_cands = 2usize;
        cands[0] = (false, 0);
        cands[1] = (true, 0);
        if min_len >= w_usize * 2 {
            cands[n_cands] = (true, w_usize);
            n_cands += 1;
        }
        if min_len > w_usize * 2 {
            let mid = (min_len - w_usize) / 2;
            if let Ok(mid_u32) = u32::try_from(mid) {
                cands[n_cands] = (false, mid_u32 as usize);
                n_cands += 1;
            }
        }
        let mut sketches = [[0u64; 4]; 4];
        for i in 0..count {
            let s = get(i);
            for c in 0..n_cands {
                let (fe, off) = cands[c];
                let h = mix64(read_window_word::<IGNORE_ASCII_CASE>(s, width, fe, off));
                sketches[c][(h & 3) as usize] |= 1u64 << ((h >> 2) & 63);
            }
        }
        let mut best_idx = 0usize;
        let mut best_pop = mask_popcount(sketches[0]);
        for (c, &sk) in sketches.iter().enumerate().take(n_cands).skip(1) {
            let pop = mask_popcount(sk);
            if pop > best_pop {
                best_pop = pop;
                best_idx = c;
            }
        }
        let (from_end, offset) = cands[best_idx];
        // Capped at 512 u64s (4 KiB) to stay L1d-resident; at K=200 gives ~0.015% FP rate.
        let num_words = (count.saturating_mul(2)).next_power_of_two().clamp(16, 512);
        let mask = (num_words - 1) as u64;
        let mut words = vec![0u64; num_words];
        for i in 0..count {
            let w = read_window_word::<IGNORE_ASCII_CASE>(get(i), width, from_end, offset);
            Self::insert_word(&mut words, mask, w);
        }
        Self {
            words,
            mask,
            width,
            from_end,
            offset: u32::try_from(offset).expect("WordBloom anchor offset fits in u32"),
        }
    }

    #[inline(always)]
    fn may_contain<const IGNORE_ASCII_CASE: bool>(&self, bytes: &[u8]) -> bool {
        if self.width == 0 {
            return true;
        }
        let off = self.offset as usize;
        if bytes.len() < usize::from(self.width) + off {
            return false;
        }
        let w = read_window_word::<IGNORE_ASCII_CASE>(bytes, self.width, self.from_end, off);
        let h = mix64(w);
        let idx = u64_to_usize(h & self.mask);
        let bits = (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
        (self.words[idx] & bits) == bits
    }
}

#[derive(Clone, Copy)]
struct NeedleSlot {
    hash: u64,
    index: u32,
    len: u32,
}

impl NeedleSlot {
    const EMPTY: Self = Self {
        hash: 0,
        index: EMPTY_SLOT_INDEX,
        len: 0,
    };
}

/// Fast `O(1)` membership set over borrowed byte slices for `IN (v1, ..., vK)` pushdown,
/// supporting both exact and ASCII case-insensitive matching with a 64-bit length prefilter mask.
pub(crate) struct NeedleSet<'a, const IGNORE_ASCII_CASE: bool> {
    needles: &'a [&'a [u8]],
    slots: Vec<NeedleSlot>,
    bloom: WordBloom,
    mask: u64,
    len_mask: u64,
    min_len: u64,
    max_len: u64,
}

#[inline(always)]
fn slices_eq_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

impl<'a, const IGNORE_ASCII_CASE: bool> NeedleSet<'a, IGNORE_ASCII_CASE> {
    /// Build a membership set over `needles`. Uses zero-allocation linear scan for
    /// `< NEEDLE_HASH_SET_MIN` needles and a `<= 50%` load-factor open-addressed hash table above.
    #[must_use]
    pub(crate) fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.is_empty() {
            return Self {
                needles,
                slots: Vec::new(),
                bloom: WordBloom::DISABLED,
                mask: 0,
                len_mask: 0,
                min_len: u64::MAX,
                max_len: 0,
            };
        }
        let mut len_mask = 0u64;
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        for &n in needles {
            let l = n.len();
            len_mask |= 1u64 << l.min(63);
            min_len = min_len.min(l);
            max_len = max_len.max(l);
        }
        if needles.len() < NEEDLE_HASH_SET_MIN || needles.len() >= EMPTY_SLOT_INDEX as usize {
            return Self {
                needles,
                slots: Vec::new(),
                bloom: WordBloom::DISABLED,
                mask: 0,
                len_mask,
                min_len: min_len as u64,
                max_len: max_len as u64,
            };
        }
        let bloom = WordBloom::build::<IGNORE_ASCII_CASE>(needles.len(), min_len, |i| needles[i]);
        let cap = (needles.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = (cap - 1) as u64;
        let mut slots = vec![NeedleSlot::EMPTY; cap];
        for (idx, &needle) in needles.iter().enumerate() {
            let hash = fast_hash_bytes::<IGNORE_ASCII_CASE>(needle);
            let nlen = u32::try_from(needle.len()).unwrap_or(u32::MAX);
            let mut pos = u64_to_usize(hash & mask);
            loop {
                let slot = slots[pos];
                if slot.index == EMPTY_SLOT_INDEX {
                    slots[pos] = NeedleSlot {
                        hash,
                        index: narrow(idx),
                        len: nlen,
                    };
                    break;
                }
                if slot.hash == hash
                    && slot.len == nlen
                    && slices_eq_case::<IGNORE_ASCII_CASE>(needles[slot.index as usize], needle)
                {
                    break;
                }
                pos = (pos + 1) & u64_to_usize(mask);
            }
        }
        Self {
            needles,
            slots,
            bloom,
            mask,
            len_mask,
            min_len: min_len as u64,
            max_len: max_len as u64,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn min_len(&self) -> usize {
        u64_to_usize(self.min_len)
    }

    #[inline(always)]
    #[must_use]
    pub(crate) fn max_len(&self) -> usize {
        u64_to_usize(self.max_len)
    }

    /// O(1) length-bitmask prefilter (`false` proves no needle in this set has length `len`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn may_match_len(&self, len: usize) -> bool {
        let len_u64 = len as u64;
        let bit = if len < 63 { len } else { 63 };
        len_u64 >= self.min_len && len_u64 <= self.max_len && ((self.len_mask >> bit) & 1) != 0
    }

    /// True iff `candidate` equals at least one needle in this set (under `IGNORE_ASCII_CASE`).
    #[inline]
    #[must_use]
    pub(crate) fn contains(&self, candidate: &[u8]) -> bool {
        if !self.may_match_len(candidate.len()) {
            return false;
        }
        if self.slots.is_empty() {
            return self.needles.iter().any(|&n| {
                n.len() == candidate.len() && slices_eq_case::<IGNORE_ASCII_CASE>(candidate, n)
            });
        }
        if !self.bloom.may_contain::<IGNORE_ASCII_CASE>(candidate) {
            return false;
        }
        let hash = fast_hash_bytes::<IGNORE_ASCII_CASE>(candidate);
        let clen = u32::try_from(candidate.len()).unwrap_or(u32::MAX);
        let mask = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(hash) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.hash == hash
                && slot.len == clen
                && slices_eq_case::<IGNORE_ASCII_CASE>(self.needles[slot.index as usize], candidate)
            {
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[derive(Clone, Copy)]
struct PrefixSlot {
    head: (u64, u64),
    index: u32,
    len: u32,
}

impl PrefixSlot {
    const EMPTY: Self = Self {
        head: (0, 0),
        index: EMPTY_SLOT_INDEX,
        len: 0,
    };
}

/// Pack up to the first 16 bytes of `bytes` into a zero-padded `(u64, u64)`, optionally
/// ASCII-lowercased.
#[inline(always)]
#[must_use]
pub(crate) fn pack_head16<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> (u64, u64) {
    let mut buf = [0u8; 16];
    let n = bytes.len().min(16);
    buf[..n].copy_from_slice(&bytes[..n]);
    let mut lo = u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    let mut hi = u64::from_le_bytes([
        buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
    ]);
    if IGNORE_ASCII_CASE {
        lo = ascii_lower_word(lo);
        hi = ascii_lower_word(hi);
    }
    (lo, hi)
}

#[inline(always)]
fn hash_head16_len((lo, hi): (u64, u64), len: u32) -> u64 {
    const HASH_K: u64 = 0x517C_C1B7_2722_0A95;
    let mut h = (u64::from(len).wrapping_mul(HASH_K) ^ lo).wrapping_mul(HASH_K);
    h = (h.rotate_left(5) ^ hi).wrapping_mul(HASH_K);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^ (h >> 33)
}

/// 16-byte prefix-bucketed `O(1)` index over `IN` needles for `Direct + Symbol` pushdown.
///
/// Decodes at most 16 bytes (1–3 tokens) per `Undecided` row: misses reject immediately without
/// decoding the remaining row bytes; `len <= 16` hits accept immediately; `len > 16` hits invoke
/// `verify(needle)` only for needles sharing the exact same 16-byte prefix and total byte length.
pub(crate) struct PrefixNeedleIndex<'a, const IGNORE_ASCII_CASE: bool> {
    needles: &'a [&'a [u8]],
    slots: Vec<PrefixSlot>,
    mask: u64,
    len_mask: u64,
    min_len: u64,
    max_len: u64,
    colliding_heads: bool,
}

impl<'a, const IGNORE_ASCII_CASE: bool> PrefixNeedleIndex<'a, IGNORE_ASCII_CASE> {
    fn build_slots(needles: &[&[u8]]) -> Option<(Vec<PrefixSlot>, u64)> {
        let cap = (needles.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = (cap - 1) as u64;
        let mut slots = vec![PrefixSlot::EMPTY; cap];
        for (idx, &needle) in needles.iter().enumerate() {
            let Ok(nlen) = u32::try_from(needle.len()) else {
                continue;
            };
            let head = pack_head16::<IGNORE_ASCII_CASE>(needle);
            let mut pos = u64_to_usize(hash_head16_len(head, nlen) & mask);
            let mut same_head_count = 0u32;
            loop {
                let slot = slots[pos];
                if slot.index == EMPTY_SLOT_INDEX {
                    // Each colliding needle after a 16B prefix match re-decodes the head tokens in
                    // `symbol_early_exit_eq`; once > 2 distinct needles share `(head16, len)` (e.g.
                    // shared URL hosts or JSON prefixes), one full-row decode + O(1) `NeedleSet`
                    // probe beats linear tail probing.
                    if same_head_count >= 2 {
                        return None;
                    }
                    slots[pos] = PrefixSlot {
                        head,
                        index: narrow(idx),
                        len: nlen,
                    };
                    break;
                }
                if slot.head == head && slot.len == nlen {
                    if slices_eq_case::<IGNORE_ASCII_CASE>(needles[slot.index as usize], needle) {
                        break;
                    }
                    same_head_count += 1;
                }
                pos = (pos + 1) & u64_to_usize(mask);
            }
        }
        Some((slots, mask))
    }

    #[must_use]
    pub(crate) fn new(needles: &'a [&'a [u8]]) -> Self {
        let (mut len_mask, mut min_len, mut max_len) = (0u64, usize::MAX, 0usize);
        for &n in needles {
            let l = n.len();
            len_mask |= 1u64 << l.min(63);
            min_len = min_len.min(l);
            max_len = max_len.max(l);
        }
        let unhashed = |colliding_heads| Self {
            needles,
            slots: Vec::new(),
            mask: 0,
            len_mask,
            min_len: if needles.is_empty() {
                u64::MAX
            } else {
                min_len as u64
            },
            max_len: max_len as u64,
            colliding_heads,
        };
        if needles.len() < NEEDLE_HASH_SET_MIN || needles.len() >= EMPTY_SLOT_INDEX as usize {
            return unhashed(false);
        }
        let Some((slots, mask)) = Self::build_slots(needles) else {
            return unhashed(true);
        };
        Self {
            needles,
            slots,
            mask,
            len_mask,
            min_len: min_len as u64,
            max_len: max_len as u64,
            colliding_heads: false,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_hashed(&self) -> bool {
        !self.slots.is_empty()
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn has_colliding_heads(&self) -> bool {
        self.colliding_heads
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn may_match_len(&self, len: usize) -> bool {
        let len_u64 = len as u64;
        let bit = if len < 63 { len } else { 63 };
        len_u64 >= self.min_len && len_u64 <= self.max_len && ((self.len_mask >> bit) & 1) != 0
    }

    /// Probe by `(head16, full_len)` (where `head16` was packed from `row[..full_len.min(16)]`).
    /// For `full_len > 16`, invokes `verify(needle)` only on bucket hits sharing both `head16`
    /// and `full_len`.
    #[inline]
    pub(crate) fn probe_head16(
        &self,
        head16: (u64, u64),
        full_len: u32,
        mut verify_tail: impl FnMut(&[u8]) -> bool,
    ) -> bool {
        let mask = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(hash_head16_len(head16, full_len)) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.head == head16
                && slot.len == full_len
                && (full_len <= 16 || verify_tail(self.needles[slot.index as usize]))
            {
                return true;
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Owned `O(1)` membership set for compressed `Direct + Radix` `IN` needles, keying by
/// `(decoded_row_len, packed_bytes)` so odd/even `Nibble16` lengths with zero-padded trailing
/// nibbles never collide.
pub(crate) struct PackedNeedleSet {
    buf: Vec<u8>,
    /// `(start, end, decoded_rlen)` per entry.
    entries: Vec<(u32, u32, u32)>,
    slots: Vec<NeedleSlot>,
    bloom: WordBloom,
    mask: u64,
    len_mask: u64,
    min_rlen: u32,
    max_rlen: u32,
}

impl PackedNeedleSet {
    fn build_slots(buf: &[u8], entries: &[(u32, u32, u32)]) -> (Vec<NeedleSlot>, u64) {
        let cap = (entries.len().saturating_mul(2))
            .next_power_of_two()
            .max(16);
        let mask = (cap - 1) as u64;
        let mut slots = vec![NeedleSlot::EMPTY; cap];
        for (idx, &(s, e, rlen)) in entries.iter().enumerate() {
            let slice = &buf[s as usize..e as usize];
            let hash = fast_hash_bytes::<false>(slice)
                ^ u64::from(rlen).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut pos = u64_to_usize(hash & mask);
            loop {
                let slot = slots[pos];
                if slot.index == EMPTY_SLOT_INDEX {
                    slots[pos] = NeedleSlot {
                        hash,
                        index: narrow(idx),
                        len: rlen,
                    };
                    break;
                }
                if slot.hash == hash && slot.len == rlen {
                    let (es, ee, _) = entries[slot.index as usize];
                    if &buf[es as usize..ee as usize] == slice {
                        break;
                    }
                }
                pos = (pos + 1) & u64_to_usize(mask);
            }
        }
        (slots, mask)
    }

    /// Build a membership set from `(packed_buf, entries)` where each entry is
    /// `(start, end, decoded_rlen)`.
    #[must_use]
    pub(crate) fn new(buf: Vec<u8>, entries: Vec<(u32, u32, u32)>) -> Self {
        if entries.is_empty() {
            return Self {
                buf,
                entries,
                slots: Vec::new(),
                bloom: WordBloom::DISABLED,
                mask: 0,
                len_mask: 0,
                min_rlen: u32::MAX,
                max_rlen: 0,
            };
        }
        let mut len_mask = 0u64;
        let mut min_rlen = u32::MAX;
        let mut max_rlen = 0u32;
        let mut min_packed_len = usize::MAX;
        for &(s, e, rlen) in &entries {
            len_mask |= 1u64 << (rlen as usize).min(63);
            min_rlen = min_rlen.min(rlen);
            max_rlen = max_rlen.max(rlen);
            min_packed_len = min_packed_len.min((e - s) as usize);
        }
        let bloom = WordBloom::build::<false>(entries.len(), min_packed_len, |i| {
            let (s, e, _) = entries[i];
            &buf[s as usize..e as usize]
        });
        if entries.len() < NEEDLE_HASH_SET_MIN || entries.len() >= EMPTY_SLOT_INDEX as usize {
            return Self {
                buf,
                entries,
                slots: Vec::new(),
                bloom,
                mask: 0,
                len_mask,
                min_rlen,
                max_rlen,
            };
        }
        let (slots, mask) = Self::build_slots(&buf, &entries);
        Self {
            buf,
            entries,
            slots,
            bloom,
            mask,
            len_mask,
            min_rlen,
            max_rlen,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    #[must_use]
    pub(crate) const fn may_match_rlen(&self, rlen: u32) -> bool {
        let bit = if rlen < 63 { rlen } else { 63 };
        rlen >= self.min_rlen && rlen <= self.max_rlen && ((self.len_mask >> bit) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) fn contains(&self, rlen: u32, packed: &[u8]) -> bool {
        if !self.may_match_rlen(rlen) {
            return false;
        }
        if !self.bloom.may_contain::<false>(packed) {
            return false;
        }
        if self.slots.is_empty() {
            return self.entries.iter().any(|&(s, e, erlen)| {
                erlen == rlen && &self.buf[s as usize..e as usize] == packed
            });
        }
        let hash =
            fast_hash_bytes::<false>(packed) ^ u64::from(rlen).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mask = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(hash) & mask;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.hash == hash && slot.len == rlen {
                let (s, e, _) = self.entries[slot.index as usize];
                if &self.buf[s as usize..e as usize] == packed {
                    return true;
                }
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_lower_word_matches_std_for_all_256_bytes_and_carry_edges() {
        for base in (0u16..256).step_by(8) {
            let mut bytes = [0u8; 8];
            let mut expected = [0u8; 8];
            for i in 0u16..8 {
                let b = u8::try_from(base + i).expect("base + i < 256");
                bytes[usize::from(i)] = b;
                expected[usize::from(i)] = b.to_ascii_lowercase();
            }
            let actual = ascii_lower_word(u64::from_le_bytes(bytes)).to_le_bytes();
            assert_eq!(actual, expected, "base={base}");
        }
        // Adjacent high/low carry stress (`0xFF`, `0x80`, `0x7F`, `0x41`, `0x5A`, `0x40`, `0x5B`, `0x00`).
        let tricky = [0xFF, 0x80, 0x7F, b'A', b'Z', b'@', b'[', 0x00];
        let exp: [u8; 8] = tricky.map(|b| b.to_ascii_lowercase());
        assert_eq!(
            ascii_lower_word(u64::from_le_bytes(tricky)).to_le_bytes(),
            exp
        );
    }

    #[test]
    fn needle_set_exact_and_ci_match_linear_across_sizes() {
        let pool: Vec<Vec<u8>> = (0..260usize)
            .map(|i| {
                if i == 0 {
                    Vec::new()
                } else if i % 7 == 0 {
                    format!("CAF\u{00C9}_{i:04}_AbC").into_bytes()
                } else {
                    format!("Key-{i:04}-Value-{}", i % 13).into_bytes()
                }
            })
            .collect();
        for count in [0, 1, 4, 5, 16, 200] {
            let mut refs: Vec<&[u8]> = pool[..count].iter().map(Vec::as_slice).collect();
            if count >= 2 {
                refs.push(refs[0]);
            }
            let exact = NeedleSet::<false>::new(&refs);
            let ci = NeedleSet::<true>::new(&refs);
            for item in &pool {
                let want_exact = refs.contains(&item.as_slice());
                assert_eq!(exact.contains(item), want_exact);
                let upper = item.to_ascii_uppercase();
                let want_ci = refs.iter().any(|&r| r.eq_ignore_ascii_case(&upper));
                assert_eq!(ci.contains(&upper), want_ci);
            }
        }
    }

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

    #[test]
    fn prefix_hash_matcher_disc_off_nested_and_short_prefixes() {
        // Shared `"https://"` prefix exercises `disc_off = 8` alongside nested and short prefixes.
        let prefixes: [&[u8]; 6] = [
            b"https://alpha.example.com/",
            b"https://alpha.example.com/api/v2/",
            b"https://bravo.example.com/",
            b"https://charlie.example.com/",
            b"NA",
            b"X",
        ];
        let matcher = PrefixHashMatcher::from_slices(&prefixes);
        assert_eq!(matcher.disc_off, 8);
        assert_eq!(
            matcher.match_slices(b"https://alpha.example.com/api/v2/items", &prefixes),
            Some((prefixes[1].len(), 1))
        );
        assert_eq!(
            matcher.match_slices(b"https://alpha.example.com/other", &prefixes),
            Some((prefixes[0].len(), 0))
        );
        assert_eq!(
            matcher.match_slices(b"https://bravo.example.com/index", &prefixes),
            Some((prefixes[2].len(), 2))
        );
        assert_eq!(matcher.match_slices(b"NA_value", &prefixes), Some((2, 4)));
        assert_eq!(matcher.match_slices(b"XYZ", &prefixes), Some((1, 5)));
        assert_eq!(matcher.match_slices(b"unmatched", &prefixes), None);
    }

    #[test]
    fn byte_mask_exact_and_ascii_ci() {
        let mut mask = ByteMask::from_slice(b"abc@[");
        mask.insert(0xC1);
        assert!(mask.contains(b'a'));
        assert!(!mask.contains(b'A'));
        assert!(mask.covers(b"cab@[", false));
        assert!(!mask.covers(b"ABC", false));
        assert!(mask.covers(b"ABC@[", true));
        assert!(!mask.covers(b"`", true));
        assert!(!mask.covers(b"{", true));
        assert!(mask.covers(&[0xC1], true));
        assert!(!mask.covers(&[0xE1], true));
    }
}
