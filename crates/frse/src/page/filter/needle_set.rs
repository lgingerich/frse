//! Fast `O(1)` `IN`-list membership sets and register-blocked Bloom prefilters for
//! compressed-domain filter pushdown (`Direct + Symbol`, `Direct + Radix`, `Direct + RowLz`,
//! and decoded fallback).

use crate::util::bytes::{ascii_lower_word, slices_eq_case};
use crate::util::{narrow, u64_to_usize};

/// Break-even needle count above which [`NeedleSet`] switches from linear scan to open-addressed
/// hashing.
pub(super) const NEEDLE_HASH_SET_MIN: usize = 5;

const EMPTY_SLOT_INDEX: u32 = u32::MAX;
const HEAD_EMPTY: u64 = 0;
const HEAD_MULTI: u64 = u64::MAX;
const CORE_MAX_NEEDLES: usize = (u32::MAX - 1) as usize;
const HEAD16_MAX_NEEDLES: usize = 512;
const HEAD16_CAP_MAX: usize = 1024;
const _: () = assert!(HEAD16_MAX_NEEDLES < HEAD16_CAP_MAX);
const HASH_K: u64 = 0x517C_C1B7_2722_0A95;

#[inline(always)]
const fn head_slot_index(entry: u64) -> u32 {
    let b = entry.to_le_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) - 1
}

#[inline]
#[must_use]
fn fast_hash_bytes<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u64 {
    let mut h = (bytes.len() as u64).wrapping_mul(HASH_K);
    let step = |acc: u64, raw: [u8; 8]| {
        let w = u64::from_le_bytes(raw);
        let w = if IGNORE_ASCII_CASE {
            ascii_lower_word(w)
        } else {
            w
        };
        (acc.rotate_left(5) ^ w).wrapping_mul(HASH_K)
    };
    let (chunks, tail) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        h = step(h, chunk);
    }
    if !tail.is_empty() {
        let mut buf = [0u8; 8];
        buf[..tail.len()].copy_from_slice(tail);
        h = step(h, buf);
    }
    mix64(h)
}

#[inline(always)]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^ (x >> 33)
}

#[inline(always)]
fn hash_head16_len<const IGNORE_ASCII_CASE: bool>(bytes: &[u8], full_len: u32) -> u64 {
    let raw = if let Some(&chunk) = bytes.first_chunk::<16>() {
        chunk
    } else {
        let mut buf = [0u8; 16];
        buf[..bytes.len()].copy_from_slice(bytes);
        buf
    };
    let [lo_b, hi_b] = *raw.as_chunks::<8>().0.first_chunk::<2>().expect("16 = 2x8");
    let (mut lo, mut hi) = (u64::from_le_bytes(lo_b), u64::from_le_bytes(hi_b));
    if IGNORE_ASCII_CASE {
        lo = ascii_lower_word(lo);
        hi = ascii_lower_word(hi);
    }
    mix64(lo ^ hi.rotate_left(17) ^ u64::from(full_len).wrapping_mul(HASH_K))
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

#[derive(Clone, Copy)]
struct LenFilter {
    mask: u64,
    min: u64,
    max: u64,
}

impl LenFilter {
    const EMPTY: Self = Self {
        mask: 0,
        min: u64::MAX,
        max: 0,
    };

    #[inline(always)]
    fn record(&mut self, len: usize) {
        self.mask |= 1u64 << len.min(63);
        let len_u64 = len as u64;
        self.min = self.min.min(len_u64);
        self.max = self.max.max(len_u64);
    }

    #[inline(always)]
    const fn may_match(self, len: usize) -> bool {
        let len_u64 = len as u64;
        let bit = if len < 63 { len } else { 63 };
        len_u64 >= self.min && len_u64 <= self.max && ((self.mask >> bit) & 1) != 0
    }
}

struct NeedleHashCore {
    slots: Vec<NeedleSlot>,
    mask: u64,
    lens: LenFilter,
}

impl NeedleHashCore {
    fn build<'a>(
        count: usize,
        mut key_len: impl FnMut(usize) -> usize,
        mut bytes_at: impl FnMut(usize) -> &'a [u8],
        mut hash_and_len: impl FnMut(usize, &[u8]) -> (u64, u32),
        mut is_dup: impl FnMut(usize, &[u8]) -> bool,
    ) -> Self {
        let mut lens = LenFilter::EMPTY;
        for i in 0..count {
            lens.record(key_len(i));
        }
        let (slots, mask) = if (NEEDLE_HASH_SET_MIN..CORE_MAX_NEEDLES).contains(&count) {
            let cap = (count.saturating_mul(2)).next_power_of_two().max(16);
            let mask = (cap - 1) as u64;
            let mask_usize = cap - 1;
            let mut slots = vec![NeedleSlot::EMPTY; cap];
            for idx in 0..count {
                let s = bytes_at(idx);
                let (hash, len) = hash_and_len(idx, s);
                let mut pos = u64_to_usize(hash) & mask_usize;
                loop {
                    let slot = slots[pos];
                    if slot.index == EMPTY_SLOT_INDEX {
                        slots[pos] = NeedleSlot {
                            hash,
                            index: narrow(idx),
                            len,
                        };
                        break;
                    }
                    if slot.hash == hash && slot.len == len && is_dup(slot.index as usize, s) {
                        break;
                    }
                    pos = (pos + 1) & mask_usize;
                }
            }
            (slots, mask)
        } else {
            (Vec::new(), 0)
        };
        Self { slots, mask, lens }
    }

    #[inline(always)]
    fn contains(
        &self,
        count: usize,
        hash: impl FnOnce() -> u64,
        len: u32,
        mut matches_entry: impl FnMut(usize) -> bool,
    ) -> bool {
        if self.slots.is_empty() {
            return (0..count).any(matches_entry);
        }
        let h = hash();
        let mask_usize = u64_to_usize(self.mask);
        let mut pos = u64_to_usize(h) & mask_usize;
        loop {
            let slot = self.slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.hash == h && slot.len == len && matches_entry(slot.index as usize) {
                return true;
            }
            pos = (pos + 1) & mask_usize;
        }
    }
}

#[inline(always)]
pub(super) fn read_word8<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u64 {
    let w = u64::from_le_bytes(*bytes.first_chunk::<8>().expect("len >= 8"));
    if IGNORE_ASCII_CASE {
        ascii_lower_word(w)
    } else {
        w
    }
}

/// 8-byte head prefilter shared by [`NeedleSet`] (`Direct + Raw`) and [`PackedNeedleSet`]
/// (`Direct + Radix`): 4-way register compare for `<= 4` needles, 2-bit register-blocked Bloom for
/// `> 4` needles.
pub(super) enum Fast8Prefilter {
    Disabled,
    Small([u64; 4]),
    Bloom { words: Vec<u64>, mask: u64 },
}

impl Fast8Prefilter {
    fn build<'a, const IGNORE_ASCII_CASE: bool>(
        count: usize,
        mut get: impl FnMut(usize) -> &'a [u8],
    ) -> Self {
        if count == 0 {
            return Self::Disabled;
        }
        for i in 0..count {
            if get(i).len() < 8 {
                return Self::Disabled;
            }
        }
        if count <= 4 {
            let first = read_word8::<IGNORE_ASCII_CASE>(get(0));
            let mut anchors = [first; 4];
            for (i, slot) in anchors.iter_mut().enumerate().take(count).skip(1) {
                *slot = read_word8::<IGNORE_ASCII_CASE>(get(i));
            }
            return Self::Small(anchors);
        }
        let bloom_words = (count.saturating_mul(2)).next_power_of_two().clamp(16, 512);
        let mask = (bloom_words - 1) as u64;
        let mut words = vec![0u64; bloom_words];
        for i in 0..count {
            let h = mix64(read_word8::<IGNORE_ASCII_CASE>(get(i)));
            words[u64_to_usize(h & mask)] |=
                (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
        }
        Self::Bloom { words, mask }
    }

    #[inline(always)]
    pub(super) fn may_match_small(anchors: [u64; 4], word: u64) -> bool {
        (word == anchors[0]) | (word == anchors[1]) | (word == anchors[2]) | (word == anchors[3])
    }

    #[inline(always)]
    pub(super) fn may_match_bloom(words: &[u64], mask: u64, word: u64) -> bool {
        let h = mix64(word);
        let bits = (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
        (words[u64_to_usize(h & mask)] & bits) == bits
    }

    #[inline(always)]
    pub(super) fn may_match<const IGNORE_ASCII_CASE: bool>(&self, bytes: &[u8]) -> bool {
        match self {
            Self::Disabled => true,
            Self::Small(anchors) => {
                bytes.len() >= 8
                    && Self::may_match_small(*anchors, read_word8::<IGNORE_ASCII_CASE>(bytes))
            }
            Self::Bloom { words, mask } => {
                bytes.len() >= 8
                    && Self::may_match_bloom(words, *mask, read_word8::<IGNORE_ASCII_CASE>(bytes))
            }
        }
    }
}

/// Fast `O(1)` membership set over borrowed byte slices for `IN (v1, ..., vK)` pushdown,
/// with a 64-bit length bitmask, open-addressed tagged 16-byte prefix table, and lazy full-body
/// hash table fallback.
pub(super) struct NeedleSet<'a, const IGNORE_ASCII_CASE: bool> {
    needles: &'a [&'a [u8]],
    core: NeedleHashCore,
    /// Open-addressed tagged head slots (`0` = empty, `u64::MAX` = collision, otherwise
    /// `(hash & !0xFFFF_FFFF) | (idx + 1)`).
    head_slots: Vec<u64>,
    head_mask: u64,
}

fn build_head16_slots<const IGNORE_ASCII_CASE: bool>(needles: &[&[u8]]) -> (Vec<u64>, u64, bool) {
    let count = needles.len();
    if !(1..=HEAD16_MAX_NEEDLES).contains(&count) {
        return (Vec::new(), 0, true);
    }
    let head_cap = (count.saturating_mul(4))
        .next_power_of_two()
        .clamp(16, HEAD16_CAP_MAX);
    let head_mask = (head_cap - 1) as u64;
    let mask_usize = head_cap - 1;
    let mut head_slots = vec![HEAD_EMPTY; head_cap];
    let mut need_full_hash = false;
    for (i, &s) in needles.iter().enumerate() {
        let Ok(len_u32) = u32::try_from(s.len()) else {
            return (Vec::new(), 0, true);
        };
        let h = hash_head16_len::<IGNORE_ASCII_CASE>(s, len_u32);
        let tag = h & !0xFFFF_FFFF;
        let mut pos = u64_to_usize(h) & mask_usize;
        loop {
            let entry = head_slots[pos];
            if entry == HEAD_EMPTY {
                head_slots[pos] = tag | u64::from(narrow::<u32, _>(i) + 1);
                break;
            }
            if entry == HEAD_MULTI {
                // Any lookup for this needle probes this slot first and falls back to `core`
                // (guaranteed built because `HEAD_MULTI` sets `need_full_hash = true`), so
                // stopping here prevents `O(K^2)` cascade pollution across adjacent buckets.
                break;
            }
            if ((entry ^ h) >> 32) == 0 {
                let prev = needles[head_slot_index(entry) as usize];
                if prev.len() == s.len()
                    && slices_eq_case::<IGNORE_ASCII_CASE>(
                        &prev[..s.len().min(16)],
                        &s[..s.len().min(16)],
                    )
                {
                    if !slices_eq_case::<IGNORE_ASCII_CASE>(prev, s) {
                        head_slots[pos] = HEAD_MULTI;
                        need_full_hash = true;
                    }
                    break;
                }
            }
            pos = (pos + 1) & mask_usize;
        }
    }
    (head_slots, head_mask, need_full_hash)
}

impl<'a, const IGNORE_ASCII_CASE: bool> NeedleSet<'a, IGNORE_ASCII_CASE> {
    #[must_use]
    pub(super) fn new(needles: &'a [&'a [u8]]) -> Self {
        let mut lens = LenFilter::EMPTY;
        for &s in needles {
            lens.record(s.len());
        }
        let (head_slots, head_mask, need_full_hash) =
            build_head16_slots::<IGNORE_ASCII_CASE>(needles);
        let core = if need_full_hash {
            NeedleHashCore::build(
                needles.len(),
                |i| needles[i].len(),
                |i| needles[i],
                |_, s| {
                    (
                        fast_hash_bytes::<IGNORE_ASCII_CASE>(s),
                        u32::try_from(s.len()).unwrap_or(u32::MAX),
                    )
                },
                |i, s| {
                    needles[i].len() == s.len()
                        && slices_eq_case::<IGNORE_ASCII_CASE>(needles[i], s)
                },
            )
        } else {
            NeedleHashCore {
                slots: Vec::new(),
                mask: 0,
                lens,
            }
        };
        Self {
            needles,
            core,
            head_slots,
            head_mask,
        }
    }

    #[must_use]
    pub(super) fn build_fast8_prefilter(&self) -> Fast8Prefilter {
        Fast8Prefilter::build::<IGNORE_ASCII_CASE>(self.needles.len(), |i| self.needles[i])
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn min_len(&self) -> usize {
        u64_to_usize(self.core.lens.min)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn max_len(&self) -> usize {
        u64_to_usize(self.core.lens.max)
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn may_match_len(&self, len: usize) -> bool {
        self.core.lens.may_match(len)
    }

    /// Probe the 16-byte head table on `head` (`head.len() == full_len.min(16)`): rejects misses
    /// in `O(1)`, and when `full_len > 16` calls `verify_long(Some(unique_needle))` on a unique
    /// slot hit or `verify_long(None)` on a multi-needle collision.
    #[inline(always)]
    pub(super) fn verify_head16(
        &self,
        head: &[u8],
        full_len: u32,
        verify_long: impl FnOnce(Option<&'a [u8]>) -> bool,
    ) -> bool {
        let flen = full_len as usize;
        if !self.head_slots.is_empty() {
            let h = hash_head16_len::<IGNORE_ASCII_CASE>(head, full_len);
            let mask_usize = u64_to_usize(self.head_mask);
            let mut pos = u64_to_usize(h) & mask_usize;
            loop {
                let entry = self.head_slots[pos];
                if entry == HEAD_EMPTY {
                    return false;
                }
                if entry == HEAD_MULTI {
                    break;
                }
                if ((entry ^ h) >> 32) == 0 {
                    let bn = self.needles[head_slot_index(entry) as usize];
                    if bn.len() == flen
                        && slices_eq_case::<IGNORE_ASCII_CASE>(head, &bn[..head.len()])
                    {
                        return flen <= 16 || verify_long(Some(bn));
                    }
                }
                pos = (pos + 1) & mask_usize;
            }
        }
        if flen <= 16 {
            self.contains_after_prefilter(head)
        } else {
            verify_long(None)
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn contains(&self, candidate: &[u8]) -> bool {
        if !self.may_match_len(candidate.len()) {
            return false;
        }
        if let Ok(clen) = u32::try_from(candidate.len()) {
            return self.verify_head16(
                &candidate[..candidate.len().min(16)],
                clen,
                |uniq| match uniq {
                    Some(bn) => slices_eq_case::<IGNORE_ASCII_CASE>(candidate, bn),
                    None => self.contains_after_prefilter(candidate),
                },
            );
        }
        self.contains_after_prefilter(candidate)
    }

    #[cold]
    #[inline(never)]
    #[must_use]
    pub(super) fn contains_cold(&self, candidate: &[u8]) -> bool {
        self.contains(candidate)
    }

    #[inline(never)]
    pub(super) fn contains_after_prefilter(&self, candidate: &[u8]) -> bool {
        let clen = u32::try_from(candidate.len()).unwrap_or(u32::MAX);
        self.core.contains(
            self.needles.len(),
            || fast_hash_bytes::<IGNORE_ASCII_CASE>(candidate),
            clen,
            |i| {
                let n = self.needles[i];
                n.len() == candidate.len() && slices_eq_case::<IGNORE_ASCII_CASE>(n, candidate)
            },
        )
    }
}

/// Owned `O(1)` membership set for compressed `Direct + Radix` `IN` needles, keying by
/// `(decoded_row_len, packed_bytes)` with an 8-byte head prefilter.
pub(super) struct PackedNeedleSet {
    buf: Vec<u8>,
    /// `(start, end, decoded_rlen)` per entry.
    entries: Vec<(u32, u32, u32)>,
    core: NeedleHashCore,
    prefilter: Fast8Prefilter,
}

impl PackedNeedleSet {
    #[inline(always)]
    fn packed_hash(slice: &[u8], rlen: u32) -> u64 {
        fast_hash_bytes::<false>(slice) ^ u64::from(rlen).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[must_use]
    pub(super) fn new(buf: Vec<u8>, entries: Vec<(u32, u32, u32)>) -> Self {
        let count = entries.len();
        let core = NeedleHashCore::build(
            count,
            |i| entries[i].2 as usize,
            |i| {
                let (s, e, _) = entries[i];
                &buf[s as usize..e as usize]
            },
            |i, s| (Self::packed_hash(s, entries[i].2), entries[i].2),
            |i, s| {
                let (es, ee, _) = entries[i];
                &buf[es as usize..ee as usize] == s
            },
        );
        let prefilter = Fast8Prefilter::build::<false>(count, |i| {
            let (s, e, _) = entries[i];
            &buf[s as usize..e as usize]
        });
        Self {
            buf,
            entries,
            core,
            prefilter,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn prefilter(&self) -> &Fast8Prefilter {
        &self.prefilter
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn min_rlen(&self) -> usize {
        u64_to_usize(self.core.lens.min)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn max_rlen(&self) -> usize {
        u64_to_usize(self.core.lens.max)
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn may_match_rlen(&self, rlen: u32) -> bool {
        self.core.lens.may_match(rlen as usize)
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn contains_known_len(&self, rlen: u32, packed: &[u8]) -> bool {
        self.prefilter.may_match::<false>(packed) && self.contains_after_prefilter(rlen, packed)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn contains_after_prefilter(&self, rlen: u32, packed: &[u8]) -> bool {
        self.core.contains(
            self.entries.len(),
            || Self::packed_hash(packed, rlen),
            rlen,
            |i| {
                let (s, e, erlen) = self.entries[i];
                erlen == rlen && &self.buf[s as usize..e as usize] == packed
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn needle_set_head_multi_no_cascade_and_over_cap_and_fast8_modes() {
        // 16 distinct needles sharing an identical 16-byte prefix and total length must poison
        // only ONE `HEAD_MULTI` slot instead of cascading into adjacent buckets.
        let shared: Vec<Vec<u8>> = (0..16usize)
            .map(|i| format!("https://example.com/item-{i:04}").into_bytes())
            .collect();
        let refs: Vec<&[u8]> = shared.iter().map(Vec::as_slice).collect();
        let set = NeedleSet::<false>::new(&refs);
        let multi_slots = set.head_slots.iter().filter(|&&s| s == HEAD_MULTI).count();
        assert_eq!(multi_slots, 1, "shared-prefix cluster must mark 1 slot");
        for s in &shared {
            assert!(set.contains(s));
        }
        assert!(!set.contains(b"https://example.com/item-9999"));

        // Over `HEAD16_MAX_NEEDLES` (512) falls back cleanly to `NeedleHashCore`.
        let many: Vec<Vec<u8>> = (0..520usize)
            .map(|i| format!("row-{i:05}-payload-value").into_bytes())
            .collect();
        let many_refs: Vec<&[u8]> = many.iter().map(Vec::as_slice).collect();
        let big = NeedleSet::<true>::new(&many_refs);
        assert!(big.head_slots.is_empty());
        assert!(big.contains(b"ROW-00519-PAYLOAD-VALUE"));
        assert!(!big.contains(b"ROW-00999-PAYLOAD-VALUE"));

        // `Fast8Prefilter` covers `Disabled` (< 8 B), `Small` (<= 4), and `Bloom` (> 4).
        let short = NeedleSet::<false>::new(&[b"short", b"longer-than-eight"]);
        assert!(matches!(
            short.build_fast8_prefilter(),
            Fast8Prefilter::Disabled
        ));
        let small = NeedleSet::<true>::new(&[b"AlphaBeta1", b"GammaDelta2"]);
        let pf_small = small.build_fast8_prefilter();
        assert!(matches!(pf_small, Fast8Prefilter::Small(_)));
        assert!(pf_small.may_match::<true>(b"ALPHABETA1"));
        assert!(!pf_small.may_match::<true>(b"zzzzzzzz"));
        let pf_bloom = big.build_fast8_prefilter();
        assert!(matches!(pf_bloom, Fast8Prefilter::Bloom { .. }));
        assert!(pf_bloom.may_match::<true>(b"ROW-00007-PAYLOAD-VALUE"));
    }

    fn verify_needle_set_invariants<const CI: bool>(
        needles: &[Vec<u8>],
        probes: &[Vec<u8>],
    ) -> Result<(), proptest::test_runner::TestCaseError> {
        use proptest::prop_assert;
        use proptest::prop_assert_eq;
        use std::collections::HashMap;

        let refs: Vec<&[u8]> = needles.iter().map(Vec::as_slice).collect();
        let set = NeedleSet::<CI>::new(&refs);
        let prefilter = set.build_fast8_prefilter();

        // 1. Structural invariants on `head_slots` when active (1..=HEAD16_MAX_NEEDLES).
        if (1..=HEAD16_MAX_NEEDLES).contains(&refs.len()) && !set.head_slots.is_empty() {
            let mut by_head: HashMap<(usize, Vec<u8>), Vec<Vec<u8>>> = HashMap::new();
            for n in needles {
                let mut head = n[..n.len().min(16)].to_vec();
                let mut full = n.clone();
                if CI {
                    head.make_ascii_lowercase();
                    full.make_ascii_lowercase();
                }
                let entry = by_head.entry((n.len(), head)).or_default();
                if !entry.contains(&full) {
                    entry.push(full);
                }
            }
            let colliding_groups = by_head.values().filter(|v| v.len() >= 2).count();
            let occupied = set.head_slots.iter().filter(|&&s| s != HEAD_EMPTY).count();
            let multi_slots = set.head_slots.iter().filter(|&&s| s == HEAD_MULTI).count();
            prop_assert!(
                occupied < set.head_slots.len(),
                "head_slots must retain >= 1 empty slot for probe termination"
            );
            prop_assert!(
                occupied <= by_head.len(),
                "occupied={occupied} must not exceed distinct (len,head16) groups={}",
                by_head.len()
            );
            prop_assert!(
                multi_slots <= colliding_groups,
                "HEAD_MULTI slots={multi_slots} exceeded colliding groups={colliding_groups} (cascade bug)"
            );
        }

        // 2. Functional equivalence against naive linear reference on all needles + probes.
        for cand in needles.iter().chain(probes.iter()) {
            let want = refs
                .iter()
                .any(|&n| n.len() == cand.len() && slices_eq_case::<CI>(n, cand));
            prop_assert_eq!(set.contains(cand), want, "contains mismatch CI={}", CI);
            if want {
                prop_assert!(
                    prefilter.may_match::<CI>(cand),
                    "Fast8Prefilter false negative CI={}",
                    CI
                );
            }
            if let Ok(clen) = u32::try_from(cand.len()) {
                let got_h16 =
                    set.verify_head16(&cand[..cand.len().min(16)], clen, |uniq| match uniq {
                        Some(bn) => slices_eq_case::<CI>(cand, bn),
                        None => set.contains_after_prefilter(cand),
                    });
                prop_assert_eq!(got_h16, want, "verify_head16 mismatch CI={}", CI);
            }
        }
        Ok(())
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        #[test]
        fn proptest_needle_set_adversarial_collisions_and_boundaries(
            base_prefix in proptest::collection::vec(b'a'..=b'z', 32..=32),
            extra_needles in proptest::collection::vec(
                proptest::collection::vec(
                    proptest::prop_oneof![
                        proptest::strategy::Just(b'a'),
                        proptest::strategy::Just(b'A'),
                        proptest::strategy::Just(b'b'),
                        proptest::strategy::Just(b'B'),
                        proptest::strategy::Just(b'0'),
                        proptest::strategy::Just(0xFFu8),
                    ],
                    0..=70,
                ),
                0..=24,
            ),
            cluster_size in 0usize..=8,
            include_empty in proptest::prelude::any::<bool>(),
            toggle_case in proptest::prelude::any::<bool>(),
        ) {
            let mut needles = extra_needles;
            if include_empty {
                needles.push(Vec::new());
            }
            // Boundary lengths + 3+ colliding 16B & 32B shared-prefix needles.
            for &blen in &[0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                let mut row = Vec::with_capacity(blen);
                for i in 0..blen {
                    row.push(base_prefix[i % 32]);
                }
                if toggle_case && !row.is_empty() {
                    row[0] = row[0].to_ascii_uppercase();
                }
                needles.push(row);
            }
            for k in 0..cluster_size {
                let mut s16 = base_prefix[..16].to_vec();
                s16.extend_from_slice(&[b'x', b'0' + u8::try_from(k).expect("k < 9")]);
                if k % 2 == 1 {
                    s16[3] = s16[3].to_ascii_uppercase();
                }
                needles.push(s16);

                let mut s32 = base_prefix.clone();
                s32.extend_from_slice(&[b'y', b'0' + u8::try_from(k).expect("k < 9")]);
                needles.push(s32);
            }
            let mut probes = vec![
                Vec::new(),
                base_prefix[..16].to_vec(),
                base_prefix.clone(),
                [base_prefix.as_slice(), b"y9"].concat(),
                [base_prefix[..16].as_ref(), b"x9"].concat(),
            ];
            for n in needles.iter().take(12) {
                probes.push(n.to_ascii_uppercase());
                let mut flipped = n.clone();
                if let Some(last) = flipped.last_mut() {
                    *last ^= 0x01;
                }
                probes.push(flipped);
            }
            verify_needle_set_invariants::<false>(&needles, &probes)?;
            verify_needle_set_invariants::<true>(&needles, &probes)?;
        }
    }
}
