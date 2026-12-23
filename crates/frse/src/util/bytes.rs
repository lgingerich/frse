//! Shared byte-slice utilities (`lcp_len`, `coprime_stride`, FNV-1a hashing, [`ByteMask`],
//! [`PrefixHashMatcher`], [`mine_branch_intervals`], linear-time Two-Way substring search, and
//! prefix upper-bound helpers).

use std::cmp::Reverse;
use std::hash::{BuildHasher, Hasher};

use fearless_simd::{Level, Simd, dispatch, mask8x16, prelude::*, u8x16};

use crate::config::BLOCK_ROWS_MAX;
use crate::util::bitmap::pack_mask64_u8x16;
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

/// Odd 64-bit mixing constants (golden ratio + WyHash/SplitMix primes) for [`fast_hash_bytes`].
const FAST_HASH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const FAST_HASH_K1: u64 = 0xA076_1D64_78BD_642F;
const FAST_HASH_K2: u64 = 0xE703_7ED1_A0B4_28DB;
const FAST_HASH_K3: u64 = 0x8EBC_6AF0_9C88_C6E3;

/// 64x64 -> 128-bit folded multiply (`lo ^ hi`), giving full 64-bit avalanche (including the
/// top 7 bits `hashbrown` uses as its H2 SIMD tag) in two instructions (`mul` + `umulh`).
#[inline(always)]
const fn folded_mul(a: u64, b: u64) -> u64 {
    let full = (a as u128).wrapping_mul(b as u128);
    let lo = (full & 0xFFFF_FFFF_FFFF_FFFF) as u64;
    let hi = (full >> 64) as u64;
    lo ^ hi
}

#[inline(always)]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

#[inline(always)]
fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Fast, deterministic, non-cryptographic 64-bit byte-slice hash with full 64-bit avalanche.
#[inline]
#[must_use]
pub(crate) fn fast_hash_bytes(bytes: &[u8]) -> u64 {
    fast_hash_bytes_with_seed(FAST_HASH_SEED, bytes)
}

#[inline]
fn fast_hash_bytes_with_seed(seed: u64, bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let len_u64: u64 = narrow(len);
    let mut state = seed ^ len_u64;
    let (lo, hi) = if len <= 16 {
        if len >= 8 {
            (read_u64_le(&bytes[..8]), read_u64_le(&bytes[len - 8..]))
        } else if len >= 4 {
            (
                u64::from(read_u32_le(&bytes[..4])),
                u64::from(read_u32_le(&bytes[len - 4..])),
            )
        } else if len > 0 {
            let packed = (u64::from(bytes[0]) << 16)
                | (u64::from(bytes[len >> 1]) << 8)
                | u64::from(bytes[len - 1]);
            (packed, 0)
        } else {
            (0, 0)
        }
    } else {
        let (chunks, rem) = bytes.as_chunks::<16>();
        for chunk in chunks {
            let a = read_u64_le(&chunk[..8]);
            let b = read_u64_le(&chunk[8..]);
            state = folded_mul(a ^ state, b ^ FAST_HASH_K1);
        }
        if rem.is_empty() {
            return folded_mul(state ^ FAST_HASH_K2, len_u64 ^ FAST_HASH_K3);
        }
        (
            read_u64_le(&bytes[len - 16..len - 8]),
            read_u64_le(&bytes[len - 8..]),
        )
    };
    folded_mul(lo ^ state ^ FAST_HASH_K1, hi ^ FAST_HASH_K2)
}

/// Fast, deterministic, non-cryptographic 64-bit [`Hasher`] for internal deduplication and
/// sample-tallying hash maps.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastBytesHasher {
    state: u64,
}

impl Default for FastBytesHasher {
    #[inline(always)]
    fn default() -> Self {
        Self {
            state: FAST_HASH_SEED,
        }
    }
}

impl Hasher for FastBytesHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.state = fast_hash_bytes_with_seed(self.state, bytes);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.state = folded_mul(self.state ^ narrow::<u64, _>(i), FAST_HASH_K1);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.state = folded_mul(self.state ^ i, FAST_HASH_K1);
    }
}

/// Deterministic [`BuildHasher`] producing [`FastBytesHasher`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FastBytesBuildHasher;

impl BuildHasher for FastBytesBuildHasher {
    type Hasher = FastBytesHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        FastBytesHasher::default()
    }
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

    #[inline(always)]
    #[must_use]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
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

/// 8-byte SWAR ASCII case-insensitive byte search (`lower_needle` must already be ASCII-lowercased).
///
/// For `lower_needle` in `b'a'..=b'z'`, `(b | 0x20) == lower_needle` holds iff `b` is either the
/// uppercase or lowercase ASCII letter (no other byte in `0..=255` matches). Non-letter targets
/// fall straight through to exact `find_byte_swar`.
#[inline]
fn find_byte_swar_ci(haystack: &[u8], lower_needle: u8) -> Option<usize> {
    if !lower_needle.is_ascii_lowercase() {
        return find_byte_swar(haystack, lower_needle);
    }
    if haystack.len() < 16 {
        return haystack.iter().position(|&b| (b | 0x20) == lower_needle);
    }
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CASE_BIT: u64 = 0x2020_2020_2020_2020;
    let broadcast = u64::from(lower_needle) * LO;
    let (chunks, remainder) = haystack.as_chunks::<8>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let xor = (u64::from_le_bytes(*chunk) | CASE_BIT) ^ broadcast;
        let has_zero = xor.wrapping_sub(LO) & !xor & HI;
        if has_zero != 0 {
            return Some(chunk_idx * 8 + (has_zero.trailing_zeros() as usize >> 3));
        }
    }
    let tail_offset = chunks.len() * 8;
    remainder
        .iter()
        .position(|&b| (b | 0x20) == lower_needle)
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
type PreparedAsciiCiNeedle<'a> = PreparedSubstring<'a, true>;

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

    /// First byte offset of the prepared needle inside `haystack`, or `None`, reusing an
    /// already-dispatched SIMD token `simd` to avoid nested runtime dispatch.
    #[inline(always)]
    #[must_use]
    pub(crate) fn find_with_simd<S: Simd>(&self, simd: S, haystack: &[u8]) -> Option<usize> {
        let needle_len = self.needle.len();
        if needle_len > haystack.len() {
            return None;
        }
        if haystack.len() >= SIMD_SUBSTRING_HAYSTACK_LEN_MIN && needle_len != 0 {
            return SimdSubstringScanner::<_, IGNORE_ASCII_CASE>::from_plan(
                simd,
                self.needle,
                self.plan,
            )
            .find(haystack);
        }
        find_with_strategy::<IGNORE_ASCII_CASE>(haystack, self.needle, self.plan.strategy)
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
    #[inline(always)]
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
        let mut position = 0usize;
        while position <= position_max {
            let rel = find_byte_swar_ci(&haystack[position..=position_max], first)?;
            position += rel;
            if haystack[position + needle_len - 1].to_ascii_lowercase() == last
                && haystack[position..position + needle_len].eq_ignore_ascii_case(needle)
            {
                return Some(position);
            }
            position += 1;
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
                find_byte_swar_ci(haystack, byte)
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
    #[inline(always)]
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
    #[inline(always)]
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
    fn eq_first_16(&self, chunk: &[u8]) -> mask8x16<S> {
        self.eq_vec(
            u8x16::from_slice(self.simd, chunk),
            self.v_first,
            self.v_first_mask,
        )
    }

    #[inline(always)]
    fn eq_pair_16(&self, first_chunk: &[u8], second_chunk: &[u8]) -> mask8x16<S> {
        let first_eq = self.eq_first_16(first_chunk);
        let second_eq = self.eq_vec(
            u8x16::from_slice(self.simd, second_chunk),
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

    #[cold]
    #[inline(never)]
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

    /// Scan `haystack` in 64-byte SIMD chunks for a single-byte needle (`self.needle.len() == 1`),
    /// invoking `on_hit_block(chunk_offset, mask64)` for each block with at least one match.
    #[inline(always)]
    pub(crate) fn scan_single_blocks64(
        &self,
        haystack: &[u8],
        mut on_hit_block: impl FnMut(usize, u64),
    ) {
        assert_eq!(
            self.needle.len(),
            1,
            "scan_single_blocks64 requires a 1-byte needle"
        );
        let (chunks64, rem64) = haystack.as_chunks::<64>();
        for (ci, chunk) in chunks64.iter().enumerate() {
            let eq0 = self.eq_first_16(&chunk[0..16]);
            let eq1 = self.eq_first_16(&chunk[16..32]);
            let eq2 = self.eq_first_16(&chunk[32..48]);
            let eq3 = self.eq_first_16(&chunk[48..64]);
            if ((eq0 | eq1) | (eq2 | eq3)).any_true() {
                on_hit_block(ci * 64, pack_mask64_u8x16(self.simd, eq0, eq1, eq2, eq3));
            }
        }
        let mut pos = chunks64.len() * 64;
        let (chunks16, tail) = rem64.as_chunks::<16>();
        for chunk in chunks16 {
            let eq = self.eq_first_16(chunk);
            if eq.any_true() {
                on_hit_block(pos, eq.to_bitmask() & 0xFFFF);
            }
            pos += 16;
        }
        if !tail.is_empty() {
            let mut mask = 0u64;
            for (i, &b) in tail.iter().enumerate() {
                if Self::normalize(b) == self.first {
                    mask |= 1u64 << i;
                }
            }
            if mask != 0 {
                on_hit_block(pos, mask);
            }
        }
    }

    #[inline(always)]
    fn find_single(&self, haystack: &[u8]) -> Option<usize> {
        let (chunks64, rem64) = haystack.as_chunks::<64>();
        for (ci, chunk) in chunks64.iter().enumerate() {
            let eq0 = self.eq_first_16(&chunk[0..16]);
            let eq1 = self.eq_first_16(&chunk[16..32]);
            let eq2 = self.eq_first_16(&chunk[32..48]);
            let eq3 = self.eq_first_16(&chunk[48..64]);
            if ((eq0 | eq1) | (eq2 | eq3)).any_true() {
                let mask = pack_mask64_u8x16(self.simd, eq0, eq1, eq2, eq3);
                return Some(ci * 64 + mask.trailing_zeros() as usize);
            }
        }
        let mut pos = chunks64.len() * 64;
        let (chunks16, tail) = rem64.as_chunks::<16>();
        for chunk in chunks16 {
            let eq = self.eq_first_16(chunk);
            if eq.any_true() {
                let mask = eq.to_bitmask() & 0xFFFF;
                return Some(pos + mask.trailing_zeros() as usize);
            }
            pos += 16;
        }
        for (i, &b) in tail.iter().enumerate() {
            if Self::normalize(b) == self.first {
                return Some(pos + i);
            }
        }
        None
    }

    #[inline(always)]
    fn find_multi(&self, haystack: &[u8]) -> Option<usize> {
        let needle_len = self.needle.len();
        let num_positions = haystack.len() - needle_len + 1;
        let second_offset = u64_to_usize(self.second_offset);
        // Bound cumulative false-positive verification comparisons to `O(haystack.len())`; once
        // exhausted, fall back to linear-time Two-Way on the remaining suffix.
        let mut verify_budget = haystack.len().saturating_mul(2).max(512);
        let (chunks0, rem0) = haystack[..num_positions].as_chunks::<64>();
        let (chunks1, rem1) =
            haystack[second_offset..second_offset + num_positions].as_chunks::<64>();
        for (ci, (c0, c1)) in chunks0.iter().zip(chunks1.iter()).enumerate() {
            let eq0 = self.eq_pair_16(&c0[0..16], &c1[0..16]);
            let eq1 = self.eq_pair_16(&c0[16..32], &c1[16..32]);
            let eq2 = self.eq_pair_16(&c0[32..48], &c1[32..48]);
            let eq3 = self.eq_pair_16(&c0[48..64], &c1[48..64]);
            if ((eq0 | eq1) | (eq2 | eq3)).any_true() {
                let mask = pack_mask64_u8x16(self.simd, eq0, eq1, eq2, eq3);
                match self.verify_mask(haystack, ci * 64, mask, &mut verify_budget) {
                    VerifyStep::Found(hit) => return Some(hit),
                    VerifyStep::Continue => {}
                    VerifyStep::BudgetExhausted(resume) => {
                        return self.find_two_way(&haystack[resume..]).map(|r| resume + r);
                    }
                }
            }
        }
        let mut pos = chunks0.len() * 64;
        let (rem0_16, _) = rem0.as_chunks::<16>();
        let (rem1_16, _) = rem1.as_chunks::<16>();
        for (c0, c1) in rem0_16.iter().zip(rem1_16.iter()) {
            let eq = self.eq_pair_16(c0, c1);
            if eq.any_true() {
                let mask = eq.to_bitmask() & 0xFFFF;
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

use std::cmp::Ordering;
use std::ops::Bound;

/// Pair of lower/upper byte-slice range bounds.
pub(crate) type ByteBounds<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

/// Returns `true` iff the byte range `(lower, upper)` is provably empty.
#[inline]
#[must_use]
pub(crate) fn is_empty_range(lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> bool {
    match (lower, upper) {
        (Bound::Included(lo), Bound::Included(hi)) => lo > hi,
        (Bound::Included(lo), Bound::Excluded(hi))
        | (Bound::Excluded(lo), Bound::Included(hi))
        | (Bound::Excluded(lo), Bound::Excluded(hi)) => lo >= hi,
        _ => false,
    }
}

/// Strip a mandatory constant `prefix` from byte-range bounds `(lower, upper)`, returning the
/// equivalent bounds on the post-prefix body or `None` if no string starting with `prefix` can
/// satisfy `(lower, upper)`.
pub(crate) fn strip_prefix_from_bounds<'a>(
    prefix: &[u8],
    lower: Bound<&'a [u8]>,
    upper: Bound<&'a [u8]>,
) -> Option<ByteBounds<'a>> {
    let body_lower = match lower {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(lo) => {
            let m = prefix.len().min(lo.len());
            match prefix[..m].cmp(&lo[..m]) {
                Ordering::Less => return None,
                Ordering::Greater => Bound::Unbounded,
                Ordering::Equal if lo.len() <= prefix.len() => Bound::Unbounded,
                Ordering::Equal => Bound::Included(&lo[prefix.len()..]),
            }
        }
        Bound::Excluded(lo) => {
            let m = prefix.len().min(lo.len());
            match prefix[..m].cmp(&lo[..m]) {
                Ordering::Less => return None,
                Ordering::Greater => Bound::Unbounded,
                Ordering::Equal if lo.len() < prefix.len() => Bound::Unbounded,
                Ordering::Equal if lo.len() == prefix.len() => Bound::Excluded(b"".as_slice()),
                Ordering::Equal => Bound::Excluded(&lo[prefix.len()..]),
            }
        }
    };
    let body_upper = match upper {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(hi) => {
            let m = prefix.len().min(hi.len());
            match prefix[..m].cmp(&hi[..m]) {
                Ordering::Greater => return None,
                Ordering::Less => Bound::Unbounded,
                Ordering::Equal if hi.len() < prefix.len() => return None,
                Ordering::Equal if hi.len() == prefix.len() => Bound::Included(b"".as_slice()),
                Ordering::Equal => Bound::Included(&hi[prefix.len()..]),
            }
        }
        Bound::Excluded(hi) => {
            let m = prefix.len().min(hi.len());
            match prefix[..m].cmp(&hi[..m]) {
                Ordering::Greater => return None,
                Ordering::Less => Bound::Unbounded,
                Ordering::Equal if hi.len() <= prefix.len() => return None,
                Ordering::Equal => Bound::Excluded(&hi[prefix.len()..]),
            }
        }
    };
    Some((body_lower, body_upper))
}

#[inline(always)]
pub(crate) fn slices_eq_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> bool {
    if IGNORE_ASCII_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

#[inline(always)]
pub(crate) fn lcp_len_case<const IGNORE_ASCII_CASE: bool>(a: &[u8], b: &[u8]) -> usize {
    if IGNORE_ASCII_CASE {
        let len_min = a.len().min(b.len());
        let mut offset = 0usize;
        while offset + 8 <= len_min {
            let aw = ascii_lower_word(u64::from_le_bytes(
                *a[offset..]
                    .first_chunk::<8>()
                    .expect("offset + 8 <= len_min"),
            ));
            let bw = ascii_lower_word(u64::from_le_bytes(
                *b[offset..]
                    .first_chunk::<8>()
                    .expect("offset + 8 <= len_min"),
            ));
            let diff = aw ^ bw;
            if diff != 0 {
                return offset + (diff.trailing_zeros() / u8::BITS) as usize;
            }
            offset += 8;
        }
        while offset < len_min && a[offset].eq_ignore_ascii_case(&b[offset]) {
            offset += 1;
        }
        offset
    } else {
        lcp_len(a, b)
    }
}

/// Maximal right-branching LCP interval `[start..end)` of shared length `height` inside
/// [`MinedBranchIntervals::slices`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct BranchInterval {
    start: u32,
    end: u32,
    height: u16,
    /// True source row-index span (`max_row_idx - min_row_idx`) across all rows in this interval;
    /// separates single-chunk localized `Delta16` runs from block-wide prefixes during chunked
    /// tournament probing.
    span: u32,
}

impl BranchInterval {
    #[inline(always)]
    pub(crate) const fn start(self) -> usize {
        self.start as usize
    }

    #[inline(always)]
    pub(crate) const fn end(self) -> usize {
        self.end as usize
    }

    #[inline(always)]
    pub(crate) const fn height(self) -> usize {
        self.height as usize
    }

    #[inline(always)]
    pub(crate) const fn span(self) -> usize {
        self.span as usize
    }
}

/// Lex-sorted surviving row heads and maximal right-branching intervals produced by
/// [`mine_branch_intervals`] (used by `SymbolTable` `LongPrefix`).
pub(crate) struct MinedBranchIntervals<'a> {
    slices: Vec<&'a [u8]>,
    intervals: Vec<BranchInterval>,
}

impl<'a> MinedBranchIntervals<'a> {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    #[inline]
    pub(crate) fn slices(&self) -> &[&'a [u8]] {
        &self.slices
    }

    #[inline]
    pub(crate) fn intervals(&self) -> &[BranchInterval] {
        &self.intervals
    }
}

fn filter_frequent_head4<'a>(
    train_heads: &[(&'a [u8], u32)],
    min_len: usize,
    max_len: usize,
    min_hits: usize,
) -> Vec<(&'a [u8], u32)> {
    let mut heads4: Vec<(u32, u32)> = Vec::new();
    for (pos, &(row, _)) in train_heads.iter().enumerate() {
        if row.len() >= min_len
            && let Some(chunk) = row.first_chunk::<4>()
        {
            heads4.push((u32::from_le_bytes(*chunk), narrow(pos)));
        }
    }
    if heads4.len() < min_hits {
        return Vec::new();
    }
    heads4.sort_unstable_by_key(|&(h4, _)| h4);

    let mut tagged: Vec<(&'a [u8], u32)> = Vec::new();
    let mut run_start = 0usize;
    while run_start < heads4.len() {
        let key = heads4[run_start].0;
        let mut run_end = run_start + 1;
        while run_end < heads4.len() && heads4[run_end].0 == key {
            run_end += 1;
        }
        if run_end - run_start >= min_hits {
            for &(_, pos) in &heads4[run_start..run_end] {
                let (row, row_idx) = train_heads[pos as usize];
                tagged.push((&row[..row.len().min(max_len)], row_idx));
            }
        }
        run_start = run_end;
    }
    tagged
}

/// Run the 4-byte head frequency prefilter, lexicographic sort, and monotone-stack maximal LCP
/// extraction over `train_heads` (`<= 4,096` true row heads tagged with `source_row_idx`).
///
/// Parameterized by `(min_len, max_len, min_hits)` for `SymbolTable` `LongPrefix` (`min_len =
/// 17`, `max_len = 272`).
pub(crate) fn mine_branch_intervals<'a>(
    train_heads: &[(&'a [u8], u32)],
    min_len: usize,
    max_len: usize,
    min_hits: usize,
) -> MinedBranchIntervals<'a> {
    assert!(
        min_len >= 4,
        "4-byte head prefilter requires min_len >= 4 bytes"
    );
    assert!(max_len >= min_len, "max_len must be at least min_len");
    assert!(
        min_hits >= 2,
        "a repeated prefix interval requires at least 2 hits"
    );
    let mut tagged = filter_frequent_head4(train_heads, min_len, max_len, min_hits);
    if tagged.len() < min_hits {
        return MinedBranchIntervals {
            slices: Vec::new(),
            intervals: Vec::new(),
        };
    }

    tagged.sort_unstable();
    let n = tagged.len();
    let mut stack: Vec<(u32, u16)> = Vec::with_capacity(64);
    let mut intervals = Vec::new();
    for i in 0..n {
        let cur_lcp: u16 = if i + 1 < n {
            narrow(lcp_len(tagged[i].0, tagged[i + 1].0))
        } else {
            0
        };
        let mut left: u32 = narrow(i);
        while let Some(&(s_left, s_h)) = stack.last() {
            if s_h <= cur_lcp {
                break;
            }
            stack.pop();
            let end: u32 = narrow(i + 1);
            if usize::from(s_h) >= min_len && (end - s_left) as usize >= min_hits {
                let mut min_idx = u32::MAX;
                let mut max_idx = 0u32;
                for &(_, row_idx) in &tagged[s_left as usize..end as usize] {
                    min_idx = min_idx.min(row_idx);
                    max_idx = max_idx.max(row_idx);
                }
                intervals.push(BranchInterval {
                    start: s_left,
                    end,
                    height: s_h,
                    span: max_idx - min_idx,
                });
            }
            left = s_left;
        }
        if usize::from(cur_lcp) >= min_len && stack.last().is_none_or(|&(_, s_h)| s_h < cur_lcp) {
            stack.push((left, cur_lcp));
        }
    }
    let slices: Vec<&'a [u8]> = tagged.into_iter().map(|(s, _)| s).collect();
    MinedBranchIntervals { slices, intervals }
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

    #[test]
    fn fast_hash_bytes_distinguishes_lengths_and_spreads_high_bits() {
        assert_ne!(fast_hash_bytes(b""), fast_hash_bytes(&[0]));
        assert_ne!(fast_hash_bytes(&[0]), fast_hash_bytes(&[0, 0]));
        assert_ne!(fast_hash_bytes(&[0; 16]), fast_hash_bytes(&[0; 32]));
        // Single-bit flips across all length regimes (1..=64) must change the hash.
        for len in 1..=64 {
            let base = vec![0x5Au8; len];
            let h_base = fast_hash_bytes(&base);
            for pos in [0, len / 2, len - 1] {
                let mut flipped = base.clone();
                flipped[pos] ^= 0x01;
                assert_ne!(fast_hash_bytes(&flipped), h_base, "len={len}, pos={pos}");
            }
        }
        // Top 7 bits (used as hashbrown H2 control tags) must span many distinct values.
        let mut h2_seen = [false; 128];
        for i in 0..512u32 {
            let h = fast_hash_bytes(&i.to_le_bytes());
            h2_seen[(h >> 57) as usize] = true;
        }
        let distinct_h2 = h2_seen.iter().filter(|&&b| b).count();
        assert!(
            distinct_h2 >= 100,
            "expected well-spread top-7-bit tags, got {distinct_h2}/128"
        );
    }

    #[test]
    fn swar_ascii_ci_find_and_lcp_match_scalar_across_all_bytes() {
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        for target in 0u8..=255 {
            let lower = target.to_ascii_lowercase();
            let expected = all_bytes
                .iter()
                .position(|&b| b.to_ascii_lowercase() == lower);
            assert_eq!(
                find_byte_swar_ci(&all_bytes, lower),
                expected,
                "target={target}"
            );
            for len in [0usize, 1, 7, 8, 15, 16, 17, 24, 31, 32] {
                let mut hay = vec![b'-'; len];
                assert_eq!(find_byte_swar_ci(&hay, b'a'), None);
                if len > 0 {
                    for pos in [0, len / 2, len - 1] {
                        hay[pos] = b'A';
                        assert_eq!(find_byte_swar_ci(&hay, b'a'), Some(pos));
                        hay[pos] = b'-';
                    }
                }
            }
        }
        // Check `lcp_len_case::<true>` across all lengths, case mixes, and non-ASCII edge bytes.
        let left: Vec<u8> = b"AbCdEfGhIjKlMnOpQrStUvWxYz0123456789@[`{\xC1\xE1\xFF".to_vec();
        let right: Vec<u8> = b"aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789@[`{\xC1\xE1\xFF".to_vec();
        assert_eq!(lcp_len_case::<true>(&left, &right), left.len());
        for diff_pos in 0..left.len() {
            let mut mutated = right.clone();
            mutated[diff_pos] = if mutated[diff_pos].eq_ignore_ascii_case(&b'x') {
                b'y'
            } else {
                b'x'
            };
            // Also test non-ASCII byte differing by 0x20 (`0xC1` vs `0xE1`), which must NOT match.
            if diff_pos == left.len() - 3 {
                mutated[diff_pos] = 0xE1;
            }
            assert_eq!(
                lcp_len_case::<true>(&left, &mutated),
                diff_pos,
                "diff_pos={diff_pos}"
            );
        }
    }
}
