//! Shared byte-slice utilities (`lcp_len`, `coprime_stride`, FNV-1a and SipHash-2-4 hashing,
//! byte-mask popcount, and linear-time Two-Way substring search).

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

/// Deterministic keyed SipHash-2-4 (64-bit output).
#[inline]
#[must_use]
pub(crate) fn siphash24_keyed(bytes: &[u8], k0: u64, k1: u64) -> u64 {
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

    let mut v0 = 0x736f_6d65_7073_6575u64 ^ k0;
    let mut v1 = 0x646f_7261_6e64_6f6du64 ^ k1;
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

    v2 ^= 0xff;
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    sipround(&mut v0, &mut v1, &mut v2, &mut v3);
    v0 ^ v1 ^ v2 ^ v3
}

/// Deterministic 64-bit SipHash-2-4 fingerprint with fixed FRSE domain keys.
#[inline]
#[must_use]
pub(crate) fn siphash24_64(bytes: &[u8]) -> u64 {
    const FRSE_SIP_K0: u64 = 0x4652_5345_5359_4d31; // "FRSESYM1"
    const FRSE_SIP_K1: u64 = 0x5345_4544_4449_4354; // "SEEDDICT"
    siphash24_keyed(bytes, FRSE_SIP_K0, FRSE_SIP_K1)
}

/// Population count of a 256-bit byte-presence bitmask.
#[inline]
#[must_use]
pub(crate) fn mask_popcount(mask: [u64; 4]) -> u32 {
    mask.iter().map(|m| m.count_ones()).sum()
}

/// Maximal suffix helper for Crochemore-Perrin Two-Way substring search.
///
/// Returns `(split_pos, period)` where `split_pos` is the 0-based start of the maximal suffix
/// under standard byte ordering (`reverse == false`) or reversed byte ordering (`reverse == true`).
#[inline]
fn two_way_max_suffix(needle: &[u8], reverse: bool) -> (usize, usize) {
    let m = needle.len();
    let mut ms = usize::MAX; // represents -1
    let mut j = 0usize;
    let mut k = 1usize;
    let mut p = 1usize;
    while j + k < m {
        let a = needle[j + k];
        let b = needle[ms.wrapping_add(k)];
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

/// Crochemore-Perrin Two-Way substring search: `O(n + m)` worst-case time, `O(1)` space.
fn find_substring_two_way(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    let max_pos = haystack.len() - m;
    let (ell1, p1) = two_way_max_suffix(needle, false);
    let (ell2, p2) = two_way_max_suffix(needle, true);
    let (ell, p) = if ell1 > ell2 { (ell1, p1) } else { (ell2, p2) };

    if needle[..ell] == needle[p..p + ell] {
        // Periodic critical factorization.
        let mut pos = 0usize;
        let mut memory = 0usize;
        while pos <= max_pos {
            let mut i = ell.max(memory);
            while i < m && needle[i] == haystack[pos + i] {
                i += 1;
            }
            if i < m {
                pos += i - ell + 1;
                memory = 0;
            } else {
                let mut j = ell;
                while j > memory && needle[j - 1] == haystack[pos + j - 1] {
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
        // Non-periodic critical factorization.
        let shift = ell.max(m - ell) + 1;
        let mut pos = 0usize;
        while pos <= max_pos {
            let mut i = ell;
            while i < m && needle[i] == haystack[pos + i] {
                i += 1;
            }
            if i < m {
                pos += i - ell + 1;
            } else {
                let mut j = ell;
                while j > 0 && needle[j - 1] == haystack[pos + j - 1] {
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
///
/// Uses a fast first+last-byte guarded scan for short needles (`<= 4` bytes) and
/// Crochemore-Perrin Two-Way (`O(n + m)` worst-case time, `O(1)` space) for longer needles.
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
    find_substring_two_way(haystack, needle)
}

/// Returns `true` iff `needle` occurs anywhere inside `haystack`.
#[inline]
#[must_use]
pub(crate) fn slice_contains(haystack: &[u8], needle: &[u8]) -> bool {
    find_substring_pos(haystack, needle).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siphash24_reference_vectors() {
        // Official SipHash-2-4 test vectors (Aumasson & Bernstein, k = 00..0f, msg = 00..len-1).
        let k0 = 0x0706_0504_0302_0100u64;
        let k1 = 0x0f0e_0d0c_0b0a_0908u64;
        let expected: [u64; 16] = [
            0x726f_db47_dd0e_0e31,
            0x74f8_39c5_93dc_67fd,
            0x0d6c_8009_d9a9_4f5a,
            0x8567_6696_d7fb_7e2d,
            0xcf27_94e0_2771_87b7,
            0x1876_5564_cd99_a68d,
            0xcbc9_466e_58fe_e3ce,
            0xab02_00f5_8b01_d137,
            0x93f5_f579_9a93_2462,
            0x9e00_82df_0ba9_e4b0,
            0x7a5d_bbc5_94dd_b9f3,
            0xf4b3_2f46_226b_ada7,
            0x751e_8fbc_860e_e5fb,
            0x14ea_5627_c084_3d90,
            0xf723_ca90_8e7a_f2ee,
            0xa129_ca61_49be_45e5,
        ];
        let buf: Vec<u8> = (0u8..64).collect();
        for (len, &exp) in expected.iter().enumerate() {
            assert_eq!(siphash24_keyed(&buf[..len], k0, k1), exp, "len={len}");
        }
        // Cross-check against std's SipHasher (SipHash-2-4) across all lengths 0..=64.
        #[allow(deprecated)]
        for len in 0..=64 {
            use std::hash::Hasher as _;
            let mut std_h = std::hash::SipHasher::new_with_keys(k0, k1);
            std_h.write(&buf[..len]);
            assert_eq!(
                siphash24_keyed(&buf[..len], k0, k1),
                std_h.finish(),
                "std mismatch at len={len}"
            );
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

        // Test all 5- and 6-bit binary needles against periodic and mixed haystacks.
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
}
