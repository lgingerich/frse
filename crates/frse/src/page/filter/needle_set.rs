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
const HEAD_MAX_NEEDLES: usize = (u32::MAX - 1) as usize;
const HASH_K: u64 = 0x517C_C1B7_2722_0A95;

#[inline(always)]
const fn head_slot_index(entry: u64) -> u32 {
    let b = entry.to_le_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) - 1
}

/// Result of probing a row's leading bytes in the compact L1d head table.
pub(super) enum HeadProbe<'a> {
    /// No needle matches this head hash (exact reject).
    Miss,
    /// Exactly one needle hashed to this slot; caller verifies only that needle.
    Unique(&'a [u8]),
    /// Multiple needles share this head slot (or head table disabled); fall back to full set lookup.
    Multi,
}

#[inline]
#[must_use]
fn fast_hash_bytes<const IGNORE_ASCII_CASE: bool>(bytes: &[u8]) -> u64 {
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
    let (mut lo, mut hi) = if let Some(chunk) = bytes.first_chunk::<16>() {
        let (lo_b, hi_b) = chunk.split_at(8);
        (
            u64::from_le_bytes(*lo_b.first_chunk::<8>().expect("8-byte half")),
            u64::from_le_bytes(*hi_b.first_chunk::<8>().expect("8-byte half")),
        )
    } else {
        let mut buf = [0u8; 16];
        buf[..bytes.len()].copy_from_slice(bytes);
        (
            u64::from_le_bytes(*buf[..8].first_chunk::<8>().expect("8-byte half")),
            u64::from_le_bytes(*buf[8..].first_chunk::<8>().expect("8-byte half")),
        )
    };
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

    #[inline(always)]
    fn insert(
        slots: &mut [Self],
        mask: u64,
        (hash, index, len): (u64, u32, u32),
        mut is_dup: impl FnMut(usize) -> bool,
    ) {
        let mask_usize = u64_to_usize(mask);
        let mut pos = u64_to_usize(hash) & mask_usize;
        loop {
            let slot = slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                slots[pos] = Self { hash, index, len };
                return;
            }
            if slot.hash == hash && slot.len == len && is_dup(slot.index as usize) {
                return;
            }
            pos = (pos + 1) & mask_usize;
        }
    }

    #[inline(always)]
    fn probe(
        slots: &[Self],
        mask: u64,
        hash: u64,
        len: u32,
        mut matches_entry: impl FnMut(usize) -> bool,
    ) -> bool {
        let mask_usize = u64_to_usize(mask);
        let mut pos = u64_to_usize(hash) & mask_usize;
        loop {
            let slot = slots[pos];
            if slot.index == EMPTY_SLOT_INDEX {
                return false;
            }
            if slot.hash == hash && slot.len == len && matches_entry(slot.index as usize) {
                return true;
            }
            pos = (pos + 1) & mask_usize;
        }
    }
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
        let (slots, mask) = if (NEEDLE_HASH_SET_MIN..HEAD_MAX_NEEDLES).contains(&count) {
            let cap = (count.saturating_mul(2)).next_power_of_two().max(16);
            let mask = (cap - 1) as u64;
            let mut slots = vec![NeedleSlot::EMPTY; cap];
            for idx in 0..count {
                let s = bytes_at(idx);
                let (hash, len_u32) = hash_and_len(idx, s);
                NeedleSlot::insert(&mut slots, mask, (hash, narrow(idx), len_u32), |i| {
                    is_dup(i, s)
                });
            }
            (slots, mask)
        } else {
            (Vec::new(), 0)
        };
        Self { slots, mask, lens }
    }
}

/// Fast `O(1)` membership set over borrowed byte slices for `IN (v1, ..., vK)` pushdown,
/// with a 64-bit length bitmask and direct-mapped tagged 16-byte prefix table.
pub(super) struct NeedleSet<'a, const IGNORE_ASCII_CASE: bool> {
    needles: &'a [&'a [u8]],
    core: NeedleHashCore,
    /// Direct-mapped tagged head slots (`0` = empty, `u64::MAX` = collision, otherwise
    /// `(hash & !0xFFFF_FFFF) | (idx + 1)`).
    head_slots: Vec<u64>,
    head_mask: u64,
}

impl<'a, const IGNORE_ASCII_CASE: bool> NeedleSet<'a, IGNORE_ASCII_CASE> {
    #[must_use]
    pub(super) fn new(needles: &'a [&'a [u8]]) -> Self {
        let count = needles.len();
        let is_dup = |i: usize, s: &[u8]| {
            needles[i].len() == s.len() && slices_eq_case::<IGNORE_ASCII_CASE>(needles[i], s)
        };
        let core = NeedleHashCore::build(
            count,
            |i| needles[i].len(),
            |i| needles[i],
            |_, s| {
                (
                    fast_hash_bytes::<IGNORE_ASCII_CASE>(s),
                    u32::try_from(s.len()).unwrap_or(u32::MAX),
                )
            },
            is_dup,
        );
        let head_cap = (count.saturating_mul(4))
            .next_power_of_two()
            .clamp(16, 1024);
        let head_mask = (head_cap - 1) as u64;
        let mut head_slots = if count > 0 && count < HEAD_MAX_NEEDLES {
            vec![HEAD_EMPTY; head_cap]
        } else {
            Vec::new()
        };
        if !head_slots.is_empty() {
            for (i, &s) in needles.iter().enumerate() {
                let Ok(len_u32) = u32::try_from(s.len()) else {
                    head_slots.clear();
                    break;
                };
                let h = hash_head16_len::<IGNORE_ASCII_CASE>(s, len_u32);
                let slot = &mut head_slots[u64_to_usize(h & head_mask)];
                if *slot == HEAD_EMPTY {
                    *slot = (h & !0xFFFF_FFFF) | u64::from(narrow::<u32, _>(i) + 1);
                } else if *slot != HEAD_MULTI && !is_dup(head_slot_index(*slot) as usize, s) {
                    *slot = HEAD_MULTI;
                }
            }
        }
        Self {
            needles,
            core,
            head_slots,
            head_mask,
        }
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

    /// 16-byte prefix probe returning `Miss`, the `Unique` needle sharing this head slot,
    /// or `Multi` when multiple needles collide in this slot.
    #[inline(always)]
    #[must_use]
    pub(super) fn probe_head16(&self, prefix16: &[u8], full_len: u32) -> HeadProbe<'a> {
        if self.head_slots.is_empty() {
            return HeadProbe::Multi;
        }
        let h = hash_head16_len::<IGNORE_ASCII_CASE>(prefix16, full_len);
        let entry = self.head_slots[u64_to_usize(h & self.head_mask)];
        if ((entry ^ h) >> 32) == 0 && entry != HEAD_EMPTY {
            HeadProbe::Unique(self.needles[head_slot_index(entry) as usize])
        } else if entry == HEAD_MULTI {
            HeadProbe::Multi
        } else {
            HeadProbe::Miss
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) fn contains(&self, candidate: &[u8]) -> bool {
        if !self.may_match_len(candidate.len()) {
            return false;
        }
        if let Ok(clen) = u32::try_from(candidate.len()) {
            match self.probe_head16(candidate, clen) {
                HeadProbe::Miss => return false,
                HeadProbe::Unique(bn) => {
                    return bn.len() == candidate.len()
                        && slices_eq_case::<IGNORE_ASCII_CASE>(candidate, bn);
                }
                HeadProbe::Multi => {}
            }
        }
        self.contains_after_prefilter(candidate)
    }

    #[inline(never)]
    pub(super) fn contains_after_prefilter(&self, candidate: &[u8]) -> bool {
        if self.core.slots.is_empty() {
            return self.needles.iter().any(|&n| {
                n.len() == candidate.len() && slices_eq_case::<IGNORE_ASCII_CASE>(candidate, n)
            });
        }
        let hash = fast_hash_bytes::<IGNORE_ASCII_CASE>(candidate);
        let clen = u32::try_from(candidate.len()).unwrap_or(u32::MAX);
        NeedleSlot::probe(&self.core.slots, self.core.mask, hash, clen, |i| {
            slices_eq_case::<IGNORE_ASCII_CASE>(self.needles[i], candidate)
        })
    }
}

#[inline(always)]
fn bloom_may_hit(words: &[u64], mask: u64, key: u64) -> bool {
    let h = mix64(key);
    let bits = (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
    (words[u64_to_usize(h & mask)] & bits) == bits
}

/// Owned `O(1)` membership set for compressed `Direct + Radix` `IN` needles, keying by
/// `(decoded_row_len, packed_bytes)` with a register-blocked 8-byte head Bloom prefilter.
pub(super) struct PackedNeedleSet {
    buf: Vec<u8>,
    /// `(start, end, decoded_rlen)` per entry.
    entries: Vec<(u32, u32, u32)>,
    core: NeedleHashCore,
    bloom: Vec<u64>,
    bloom_mask: u64,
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
        let bloom_words = (count.saturating_mul(2)).next_power_of_two().clamp(16, 512);
        let bloom_mask = (bloom_words - 1) as u64;
        let mut bloom = if count > 0 {
            vec![0u64; bloom_words]
        } else {
            Vec::new()
        };
        if !bloom.is_empty() {
            for &(s, e, _) in &entries {
                let Some(head) = buf[s as usize..e as usize].first_chunk::<8>() else {
                    bloom.clear();
                    break;
                };
                let h = mix64(u64::from_le_bytes(*head));
                bloom[u64_to_usize(h & bloom_mask)] |=
                    (1u64 << ((h >> 24) & 63)) | (1u64 << ((h >> 32) & 63));
            }
        }
        Self {
            buf,
            entries,
            core,
            bloom,
            bloom_mask,
        }
    }

    #[inline(always)]
    #[must_use]
    pub(super) const fn is_empty(&self) -> bool {
        self.entries.is_empty()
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
        if !self.bloom.is_empty() {
            let Some(head) = packed.first_chunk::<8>() else {
                return false;
            };
            if !bloom_may_hit(&self.bloom, self.bloom_mask, u64::from_le_bytes(*head)) {
                return false;
            }
        }
        self.contains_after_prefilter(rlen, packed)
    }

    #[inline]
    #[must_use]
    pub(super) fn scan_const_stride_64(
        &self,
        const_len: u32,
        group_bytes: &[u8],
        step: usize,
    ) -> u64 {
        let mut bits = 0u64;
        if !self.bloom.is_empty() && step >= 8 {
            let (words, mask) = (self.bloom.as_slice(), self.bloom_mask);
            for (lane, chunk) in group_bytes.chunks_exact(step).enumerate() {
                let w = u64::from_le_bytes(*chunk.first_chunk::<8>().expect("step >= 8"));
                if bloom_may_hit(words, mask, w) && self.contains_after_prefilter(const_len, chunk)
                {
                    bits |= 1u64 << lane;
                }
            }
        } else {
            for (lane, chunk) in group_bytes.chunks_exact(step).enumerate() {
                if self.contains_known_len(const_len, chunk) {
                    bits |= 1u64 << lane;
                }
            }
        }
        bits
    }

    #[inline(never)]
    fn contains_after_prefilter(&self, rlen: u32, packed: &[u8]) -> bool {
        if self.core.slots.is_empty() {
            return self.entries.iter().any(|&(s, e, erlen)| {
                erlen == rlen && &self.buf[s as usize..e as usize] == packed
            });
        }
        NeedleSlot::probe(
            &self.core.slots,
            self.core.mask,
            Self::packed_hash(packed, rlen),
            rlen,
            |i| {
                let (s, e, _) = self.entries[i];
                &self.buf[s as usize..e as usize] == packed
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
}
