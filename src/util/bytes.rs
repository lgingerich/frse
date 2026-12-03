//! Shared byte-slice utilities (`lcp_len`, `coprime_stride`, FNV-1a and SipHash-2-4-128 hashing,
//! byte-mask popcount, linear-time Two-Way substring search, and ASCII case-insensitive helpers).

/// Fast 8-byte word-wise longest common prefix length.
#[inline]
#[must_use]
pub(crate) fn lcp_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        let wa = u64::from_le_bytes([
            a[i],
            a[i + 1],
            a[i + 2],
            a[i + 3],
            a[i + 4],
            a[i + 5],
            a[i + 6],
            a[i + 7],
        ]);
        let wb = u64::from_le_bytes([
            b[i],
            b[i + 1],
            b[i + 2],
            b[i + 3],
            b[i + 4],
            b[i + 5],
            b[i + 6],
            b[i + 7],
        ]);
        let x = wa ^ wb;
        if x != 0 {
            return i + (x.trailing_zeros() >> 3) as usize;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Choose a sampling stride coprime to `2, 3, 5` so periodic multi-format columns never alias.
#[inline]
#[must_use]
pub(crate) fn coprime_stride(raw_stride: usize) -> usize {
    if raw_stride <= 1 {
        return 1;
    }
    let mut s = raw_stride | 1;
    while s.is_multiple_of(3) || s.is_multiple_of(5) {
        s += 2;
    }
    s
}

/// 64-bit FNV-1a hash of a byte slice.
#[inline]
#[must_use]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Non-zero 64-bit FNV-1a hash across concatenated byte-slice parts (LSB forced to `1` for
/// open-addressed hash tables using `0` as the empty-slot sentinel).
#[inline(always)]
#[must_use]
pub(crate) fn fnv64_parts(parts: &[&[u8]]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for part in parts {
        for &b in *part {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h | 1
}

#[inline(always)]
fn sipround(v0: &mut u64, v1: &mut u64, v2: &mut u64, v3: &mut u64) {
    *v0 = v0.wrapping_add(*v1);
    *v1 = v1.rotate_left(13);
    *v1 ^= *v0;
    *v0 = v0.rotate_left(32);
    *v2 = v2.wrapping_add(*v3);
    *v3 = v3.rotate_left(16);
    *v3 ^= *v2;
    *v0 = v0.wrapping_add(*v3);
    *v3 = v3.rotate_left(21);
    *v3 ^= *v0;
    *v2 = v2.wrapping_add(*v1);
    *v1 = v1.rotate_left(17);
    *v1 ^= *v2;
    *v2 = v2.rotate_left(32);
}

/// Deterministic keyed SipHash-2-4-128 (Aumasson & Bernstein 128-bit variant, little-endian `u128`).
#[inline]
#[must_use]
pub(crate) fn siphash24_128_keyed(bytes: &[u8], k0: u64, k1: u64) -> u128 {
    let mut v0 = 0x736f_6d65_7073_6575u64 ^ k0;
    let mut v1 = 0x646f_7261_6e64_6f6du64 ^ k1 ^ 0xee;
    let mut v2 = 0x6c79_6765_6e65_7261u64 ^ k0;
    let mut v3 = 0x7465_6462_7974_6573u64 ^ k1;

    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let m = u64::from_le_bytes(*chunk);
        v3 ^= m;
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        sipround(&mut v0, &mut v1, &mut v2, &mut v3);
        v0 ^= m;
    }

    let mut last = ((bytes.len() as u64) & 0xff) << 56;
    for (i, &b) in tail.iter().enumerate() {
        last |= u64::from(b) << (i * 8);
    }
    v3 ^= last;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^= last;

    v2 ^= 0xee;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    let h0 = v0 ^ v1 ^ v2 ^ v3;

    v1 ^= 0xdd;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    let h1 = v0 ^ v1 ^ v2 ^ v3;

    u128::from(h0) | (u128::from(h1) << 64)
}

/// Deterministic 128-bit SipHash-2-4-128 fingerprint with fixed FRSE domain keys.
#[inline]
#[must_use]
pub(crate) fn siphash24_128(bytes: &[u8]) -> u128 {
    const FRSE_SIP_K0: u64 = 0x4652_5345_5359_4d31; // "FRSESYM1"
    const FRSE_SIP_K1: u64 = 0x5345_4544_4449_4354; // "SEEDDICT"
    siphash24_128_keyed(bytes, FRSE_SIP_K0, FRSE_SIP_K1)
}

/// Population count of a 256-bit byte-presence bitmask.
#[inline]
#[must_use]
pub(crate) fn mask_popcount(mask: [u64; 4]) -> u32 {
    mask.iter().map(|m| m.count_ones()).sum()
}

/// Zero-sized byte normalizer for allocation-free exact and ASCII case-insensitive Two-Way search.
trait ByteNorm {
    fn norm(b: u8) -> u8;
}

struct ExactByte;
impl ByteNorm for ExactByte {
    #[inline(always)]
    fn norm(b: u8) -> u8 {
        b
    }
}

struct AsciiLowerByte;
impl ByteNorm for AsciiLowerByte {
    #[inline(always)]
    fn norm(b: u8) -> u8 {
        b.to_ascii_lowercase()
    }
}

/// Maximal suffix helper for Crochemore-Perrin Two-Way substring search.
#[inline]
fn two_way_max_suffix<N: ByteNorm>(needle: &[u8], reverse: bool) -> (usize, usize) {
    let m = needle.len();
    let mut ms = usize::MAX; // represents -1
    let mut j = 0usize;
    let mut k = 1usize;
    let mut p = 1usize;
    while j + k < m {
        let a = N::norm(needle[j + k]);
        let b = N::norm(needle[ms.wrapping_add(k)]);
        let less = if reverse { a > b } else { a < b };
        if less {
            j += k;
            k = 1;
            p = j.wrapping_sub(ms);
        } else if a == b {
            if k != p {
                k += 1;
            } else {
                j += p;
                k = 1;
            }
        } else {
            ms = j;
            j = ms + 1;
            k = 1;
            p = 1;
        }
    }
    (ms.wrapping_add(1), p)
}

/// Crochemore-Perrin Two-Way substring search: `O(n + m)` worst-case time, `O(1)` space,
/// zero heap allocation for both exact and ASCII case-insensitive matching.
fn find_substring_two_way<N: ByteNorm>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    let max_pos = haystack.len() - m;
    let (ell1, p1) = two_way_max_suffix::<N>(needle, false);
    let (ell2, p2) = two_way_max_suffix::<N>(needle, true);
    let (ell, p) = if ell1 > ell2 { (ell1, p1) } else { (ell2, p2) };

    let prefix_periodic = (0..ell).all(|k| N::norm(needle[k]) == N::norm(needle[p + k]));
    if prefix_periodic {
        let mut pos = 0usize;
        let mut memory = 0usize;
        while pos <= max_pos {
            let mut i = ell.max(memory);
            while i < m && N::norm(needle[i]) == N::norm(haystack[pos + i]) {
                i += 1;
            }
            if i < m {
                pos += i - ell + 1;
                memory = 0;
            } else {
                let mut j = ell;
                while j > memory && N::norm(needle[j - 1]) == N::norm(haystack[pos + j - 1]) {
                    j -= 1;
                }
                if j <= memory {
                    return Some(pos);
                }
                pos += p;
                memory = m - p;
            }
        }
    } else {
        let shift = ell.max(m - ell) + 1;
        let mut pos = 0usize;
        while pos <= max_pos {
            let mut i = ell;
            while i < m && N::norm(needle[i]) == N::norm(haystack[pos + i]) {
                i += 1;
            }
            if i < m {
                pos += i - ell + 1;
            } else {
                let mut j = ell;
                while j > 0 && N::norm(needle[j - 1]) == N::norm(haystack[pos + j - 1]) {
                    j -= 1;
                }
                if j == 0 {
                    return Some(pos);
                }
                pos += shift;
            }
        }
    }
    None
}

/// First byte offset of `needle` inside `haystack`, or `None`.
#[inline]
#[must_use]
pub(crate) fn find_substring_pos(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    if m == 0 {
        return Some(0);
    }
    if m > haystack.len() {
        return None;
    }
    let first = needle[0];
    if m == 1 {
        return haystack.iter().position(|&b| b == first);
    }
    if m <= 4 {
        let last_b = needle[m - 1];
        let max_i = haystack.len() - m;
        for i in 0..=max_i {
            if haystack[i] == first
                && haystack[i + m - 1] == last_b
                && haystack[i..i + m] == *needle
            {
                return Some(i);
            }
        }
        return None;
    }
    find_substring_two_way::<ExactByte>(haystack, needle)
}

/// Returns `true` iff `needle` occurs anywhere inside `haystack`.
#[inline]
#[must_use]
pub(crate) fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_substring_pos(haystack, needle).is_some()
}

/// ASCII case-insensitive equality (`a.eq_ignore_ascii_case(b)`).
#[inline]
#[must_use]
pub(crate) fn ascii_eq_ignore_case(a: &[u8], b: &[u8]) -> bool {
    a.eq_ignore_ascii_case(b)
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

/// ASCII case-insensitive substring check (`O(n + m)` worst-case time, `O(1)` space, zero heap
/// allocations for all needle lengths).
#[inline]
#[must_use]
pub(crate) fn ascii_contains_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    let m = needle.len();
    if m == 0 {
        return true;
    }
    if m > haystack.len() {
        return false;
    }
    let first_lo = needle[0].to_ascii_lowercase();
    if m == 1 {
        return haystack.iter().any(|&b| b.to_ascii_lowercase() == first_lo);
    }
    if m <= 8 {
        let last_lo = needle[m - 1].to_ascii_lowercase();
        let max_i = haystack.len() - m;
        for i in 0..=max_i {
            if haystack[i].to_ascii_lowercase() == first_lo
                && haystack[i + m - 1].to_ascii_lowercase() == last_lo
                && haystack[i..i + m].eq_ignore_ascii_case(needle)
            {
                return true;
            }
        }
        return false;
    }
    find_substring_two_way::<AsciiLowerByte>(haystack, needle).is_some()
}

/// Compute the lexicographically smallest byte string strictly greater than every string starting
/// with `prefix`, or `None` if `prefix` consists solely of `0xFF` bytes (or is empty).
#[must_use]
pub(crate) fn next_prefix_upper_bound(prefix: &[u8]) -> Option<Vec<u8>> {
    let pos = prefix.iter().rposition(|&b| b != 0xFF)?;
    let mut upper = prefix[..=pos].to_vec();
    upper[pos] += 1;
    Some(upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siphash24_128_reference_vectors() {
        // Official SipHash-2-4-128 test vectors (Aumasson & Bernstein, k = 00..0f, msg = 00..len-1).
        let k0 = 0x0706_0504_0302_0100u64;
        let k1 = 0x0f0e_0d0c_0b0a_0908u64;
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
        let buf: Vec<u8> = (0u8..64).collect();
        for (len, exp) in expected.iter().enumerate() {
            let got = siphash24_128_keyed(&buf[..len], k0, k1).to_le_bytes();
            assert_eq!(&got, exp, "siphash24-128 mismatch at len={len}");
        }
    }

    #[test]
    fn two_way_matches_naive_across_binary_patterns() {
        fn naive(h: &[u8], n: &[u8]) -> Option<usize> {
            if n.is_empty() {
                return Some(0);
            }
            h.windows(n.len()).position(|w| w == n)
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
        assert_eq!(find_substring_pos(b"cbababa", b"ababa"), Some(2));
        assert_eq!(find_substring_pos(b"bbababa", b"ababa"), Some(2));
        assert_eq!(
            find_substring_pos(b"x/api/v1/api/v1/api/v1", b"/api/v1/api/v1"),
            Some(1)
        );
        for bits in 0u8..128 {
            let mut needle = [0u8; 7];
            for (i, slot) in needle.iter_mut().enumerate() {
                *slot = if (bits >> i) & 1 == 1 { b'b' } else { b'a' };
            }
            for len in [5usize, 6, 7] {
                let n = &needle[..len];
                for &h in haystacks {
                    assert_eq!(find_substring_pos(h, n), naive(h, n), "h={h:?}, n={n:?}");
                }
            }
        }
    }

    #[test]
    fn two_way_adversarial_periodic_is_linear() {
        let mut haystack = vec![b'a'; 20_000];
        let mut needle = vec![b'a'; 10_000];
        needle.push(b'b');
        assert_eq!(find_substring_pos(&haystack, &needle), None);
        haystack[15_000] = b'b';
        assert_eq!(find_substring_pos(&haystack, &needle), Some(5_000));
    }

    #[test]
    fn ascii_ci_and_next_prefix_helpers() {
        assert!(ascii_contains_ignore_case(b"Hello World", b"WORLD"));
        assert!(ascii_contains_ignore_case(
            b"prefix/Api/V2/Users/Profile",
            b"API/v2/users"
        ));
        assert!(!ascii_contains_ignore_case(b"Hello", b"World"));
        // Long periodic needle exercises zero-allocation Two-Way ASCII-CI path.
        let mut hay = b"aBaBaBaBaBaBaBaBaBaBaB".to_vec();
        assert!(!ascii_contains_ignore_case(&hay, b"ABABABABABAC"));
        hay.extend_from_slice(b"aC");
        assert!(ascii_contains_ignore_case(&hay, b"ABABABABABAC"));
        // Adversarial periodic linear-time ASCII-CI check.
        let mut big_hay = vec![b'a'; 20_000];
        for (i, b) in big_hay.iter_mut().enumerate() {
            if i & 1 == 1 {
                *b = b'A';
            }
        }
        let mut big_needle = vec![b'A'; 10_000];
        big_needle.push(b'z');
        assert!(!ascii_contains_ignore_case(&big_hay, &big_needle));
        big_hay[15_000] = b'Z';
        assert!(ascii_contains_ignore_case(&big_hay, &big_needle));

        assert_eq!(next_prefix_upper_bound(b"abc"), Some(b"abd".to_vec()));
        assert_eq!(next_prefix_upper_bound(&[b'a', 0xFF]), Some(vec![b'b']));
        assert_eq!(next_prefix_upper_bound(&[0xFF, 0xFF]), None);
        assert_eq!(next_prefix_upper_bound(b""), None);
    }
}
