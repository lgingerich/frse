//! Shared O(1) lossless 4-way cache-line `Hash3` (+ overflow) + `Short2` phrase matcher.
//!
//! Used by both the multi-round trainer ([`super::train`]) and the production greedy encoder
//! ([`super::encode`]) so phrase lookup logic exists in exactly one place.

use std::cmp::Reverse;

use super::{LEN_MASK, MAX_SYMS, SymDict};

/// One 16-byte hash slot inside a 64-byte 4-way cache-line bucket (`[HashSlot; 4]`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HashSlot {
    /// Leading `min(len, 8)` bytes of the symbol (little-endian, high bytes zero).
    pub(super) word: u64,
    /// Offset in `dict_bytes` (only read by trainer when `len > 8`; unused by `SymDict::table16`).
    pub(super) off: u32,
    pub(super) code: u16,
    /// Exact phrase length (`0` = empty slot; `3..=16` = occupied).
    pub(super) len: u8,
    /// On `slots[3]`: `1` iff this bucket has lossless overflow entries in `ovf_span[bkt]`.
    pub(super) has_ovf: u8,
}

/// Zero-cost abstraction for comparing phrase tail bytes (`8..len`) against either a flat
/// training buffer (`[u8]`) or a finalized dictionary's padded table (`[[u8; 16]]`).
pub(super) trait PhraseTail {
    fn tail_eq(&self, slot: &HashSlot, src_tail: &[u8]) -> bool;
}

impl PhraseTail for [u8] {
    #[inline(always)]
    fn tail_eq(&self, slot: &HashSlot, src_tail: &[u8]) -> bool {
        let off = slot.off as usize;
        self[off + 8..off + usize::from(slot.len)] == *src_tail
    }
}

impl PhraseTail for [[u8; 16]] {
    #[inline(always)]
    fn tail_eq(&self, slot: &HashSlot, src_tail: &[u8]) -> bool {
        self[usize::from(slot.code)][8..usize::from(slot.len)] == *src_tail
    }
}

#[inline(always)]
pub(super) fn hash3_bucket(w3: u32, shift: u32, mask: usize) -> usize {
    ((w3.wrapping_mul(0x9E37_79B1) >> shift) as usize) & mask
}

#[inline(always)]
pub(super) fn read_le_prefix8(slice: &[u8]) -> u64 {
    if slice.len() >= 8 {
        u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])
    } else {
        let mut buf = [0u8; 8];
        buf[..slice.len()].copy_from_slice(slice);
        u64::from_le_bytes(buf)
    }
}

/// Compact L1d-resident open-addressed 2-byte LUT (`(key16 << 16) | code16`, `u32::MAX` = empty).
#[derive(Debug, Clone)]
pub(super) struct Short2Map {
    table: Vec<u32>,
    mask: usize,
    shift: u32,
}

impl Short2Map {
    pub(super) fn empty() -> Self {
        Self {
            table: vec![u32::MAX],
            mask: 0,
            shift: 0,
        }
    }

    pub(super) fn build(entries: &[(u16, u16)]) -> Self {
        if entries.is_empty() {
            return Self::empty();
        }
        let cap = (entries.len() * 4).next_power_of_two().clamp(64, 8192);
        let mask = cap - 1;
        let shift = 32 - cap.trailing_zeros();
        let mut table = vec![u32::MAX; cap];
        for &(key16, code) in entries {
            let k = u32::from(key16);
            let mut h = ((k.wrapping_mul(0x9E37_79B1) >> shift) as usize) & mask;
            loop {
                let cur = table[h];
                if cur == u32::MAX || (cur >> 16) == k {
                    table[h] = (k << 16) | u32::from(code);
                    break;
                }
                h = (h + 1) & mask;
            }
        }
        Self { table, mask, shift }
    }

    #[inline(always)]
    pub(super) fn get(&self, key16: u32) -> u16 {
        let mut h = ((key16.wrapping_mul(0x9E37_79B1) >> self.shift) as usize) & self.mask;
        loop {
            let e = self.table[h];
            if e == u32::MAX {
                return u16::MAX;
            }
            if (e >> 16) == key16 {
                return (e & 0xFFFF) as u16;
            }
            h = (h + 1) & self.mask;
        }
    }
}

/// Reusable scratch buffers for sparse-clearing [`PhraseIndex`] across training rounds
/// and sharing the 64K direct 2-byte LUT with batch row encoding.
pub(super) struct IndexScratch {
    pub(super) short2: Vec<u16>,
    used2: Vec<u16>,
    used3: Vec<u16>,
    long_syms: Vec<(u8, u16, u32)>,
    ovf_pending: Vec<(u16, HashSlot)>,
}

impl IndexScratch {
    pub(super) fn new() -> Self {
        Self {
            short2: vec![u16::MAX; 65_536],
            used2: Vec::with_capacity(1024),
            used3: Vec::with_capacity(2048),
            long_syms: Vec::with_capacity(MAX_SYMS),
            ovf_pending: Vec::with_capacity(512),
        }
    }

    /// Sparse-reset `short2` back to all `u16::MAX` so batch encoding can safely reuse it.
    #[inline]
    pub(super) fn clear_short2(&mut self) {
        for &k in &self.used2 {
            self.short2[usize::from(k)] = u16::MAX;
        }
        self.used2.clear();
    }
}

/// Lossless 4-way cache-line `Hash3` (+ overflow) index for phrases of length `3..=16`.
#[derive(Debug, Clone)]
pub(super) struct PhraseIndex {
    /// L1d occupancy bitmap (`1 bit/bucket`, 64B-512B) to skip empty buckets in 1 cycle.
    bkt_nonempty: Vec<u64>,
    /// 4-way cache-line direct hash table keyed by first 3 bytes (sorted longest-first).
    hash3: Vec<[HashSlot; 4]>,
    /// Lossless overflow spans `(start, count)` per bucket (touched only if `slots[3].has_ovf != 0`).
    ovf_span: Vec<(u16, u16)>,
    /// Flat overflow slots sorted longest-first within each bucket span.
    overflow: Vec<HashSlot>,
    hash_mask: usize,
    hash_shift: u32,
}

impl PhraseIndex {
    pub(super) fn empty() -> Self {
        Self {
            bkt_nonempty: vec![0u64; 1],
            hash3: vec![[HashSlot::default(); 4]; 1],
            ovf_span: vec![(0, 0); 1],
            overflow: Vec::new(),
            hash_mask: 0,
            hash_shift: 24,
        }
    }

    pub(super) fn with_buckets(n_buckets: usize) -> Self {
        debug_assert!(n_buckets.is_power_of_two() && n_buckets >= 64);
        Self {
            bkt_nonempty: vec![0u64; n_buckets >> 6],
            hash3: vec![[HashSlot::default(); 4]; n_buckets],
            ovf_span: vec![(0, 0); n_buckets],
            overflow: Vec::with_capacity(512),
            hash_mask: n_buckets - 1,
            hash_shift: 32 - n_buckets.trailing_zeros(),
        }
    }

    /// Build a fresh `PhraseIndex` directly from a finalized [`SymDict`]'s `table16` entries.
    pub(super) fn build_from_dict(dict: &SymDict, long_syms: &mut [(u8, u16)]) -> Self {
        let n_buckets: usize = if dict.n_syms <= 256 {
            512
        } else if dict.n_syms <= 1024 {
            2048
        } else {
            MAX_SYMS
        };
        let mut idx = Self::with_buckets(n_buckets);
        let mut ovf_pending = Vec::new();
        long_syms.sort_unstable_by_key(|a| Reverse(a.0));
        for &(len_u8, code) in long_syms.iter() {
            let phrase = dict.phrase(usize::from(code));
            let word = read_le_prefix8(phrase);
            idx.insert_slot(
                HashSlot {
                    word,
                    off: 0,
                    code,
                    len: len_u8,
                    has_ovf: 0,
                },
                &mut ovf_pending,
                None,
            );
        }
        idx.finalize_overflow(&mut ovf_pending);
        idx
    }

    /// Sparse-clear and rebuild both `self` and `scratch.short2` from `(dict_bytes, sym_slices)`.
    pub(super) fn rebuild_sparse(
        &mut self,
        scratch: &mut IndexScratch,
        dict_bytes: &[u8],
        sym_slices: &[(usize, usize)],
    ) {
        scratch.clear_short2();
        for &b in &scratch.used3 {
            let bi = usize::from(b);
            self.hash3[bi] = [HashSlot::default(); 4];
            self.ovf_span[bi] = (0, 0);
            self.bkt_nonempty[bi >> 6] &= !(1u64 << (bi & 63));
        }
        scratch.used3.clear();
        self.overflow.clear();
        scratch.long_syms.clear();
        scratch.ovf_pending.clear();

        for (id, &(off, len)) in sym_slices.iter().enumerate() {
            if len == 2 {
                let key = usize::from(dict_bytes[off]) | (usize::from(dict_bytes[off + 1]) << 8);
                if scratch.short2[key] == u16::MAX {
                    scratch.used2.push(key as u16);
                }
                scratch.short2[key] = id as u16;
            } else if len >= 3 {
                scratch.long_syms.push((len as u8, id as u16, off as u32));
            }
        }
        scratch.long_syms.sort_unstable_by_key(|a| Reverse(a.0));
        for &(len_u8, code, off_u32) in &scratch.long_syms {
            let off = off_u32 as usize;
            let len = usize::from(len_u8);
            let word = read_le_prefix8(&dict_bytes[off..off + len]);
            self.insert_slot(
                HashSlot {
                    word,
                    off: off_u32,
                    code,
                    len: len_u8,
                    has_ovf: 0,
                },
                &mut scratch.ovf_pending,
                Some(&mut scratch.used3),
            );
        }
        self.finalize_overflow(&mut scratch.ovf_pending);
    }

    #[inline]
    fn insert_slot(
        &mut self,
        entry: HashSlot,
        ovf_pending: &mut Vec<(u16, HashSlot)>,
        used3: Option<&mut Vec<u16>>,
    ) {
        let bkt = hash3_bucket(
            (entry.word & 0x00FF_FFFF) as u32,
            self.hash_shift,
            self.hash_mask,
        );
        let slots = &mut self.hash3[bkt];
        if slots[0].len == 0 {
            if let Some(u) = used3 {
                u.push(bkt as u16);
            }
            self.bkt_nonempty[bkt >> 6] |= 1u64 << (bkt & 63);
        }
        for slot in slots.iter_mut() {
            if slot.len == 0 {
                *slot = entry;
                return;
            }
        }
        ovf_pending.push((bkt as u16, entry));
    }

    fn finalize_overflow(&mut self, ovf_pending: &mut [(u16, HashSlot)]) {
        if ovf_pending.is_empty() {
            return;
        }
        ovf_pending.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len.cmp(&a.1.len)));
        let mut i = 0usize;
        while i < ovf_pending.len() {
            let bkt = ovf_pending[i].0 as usize;
            let start = self.overflow.len();
            while i < ovf_pending.len() && ovf_pending[i].0 as usize == bkt {
                self.overflow.push(ovf_pending[i].1);
                i += 1;
            }
            let count = self.overflow.len() - start;
            self.ovf_span[bkt] = (start as u16, count as u16);
            self.hash3[bkt][3].has_ovf = 1;
        }
    }

    #[inline(never)]
    fn match_overflow_fast8<T: PhraseTail + ?Sized>(
        &self,
        bkt: usize,
        w: u64,
        src: &[u8],
        pos: usize,
        rem: usize,
        tails: &T,
    ) -> Option<(usize, u16)> {
        let (os, oc) = self.ovf_span[bkt];
        for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
            let l = usize::from(slot.len);
            if l <= 8 {
                if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            } else if l <= rem && w == slot.word && tails.tail_eq(slot, &src[pos + 8..pos + l]) {
                return Some((l, slot.code));
            }
        }
        None
    }

    #[inline(never)]
    fn match_overflow_tail(&self, bkt: usize, w: u64, rem: usize) -> Option<(usize, u16)> {
        let (os, oc) = self.ovf_span[bkt];
        for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
            let l = usize::from(slot.len);
            if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                return Some((l, slot.code));
            }
        }
        None
    }

    /// Match a `len >= 3` phrase at `src[pos..]` where `src.len() - pos >= 8` and `w` holds `src[pos..pos+8]`.
    #[inline(always)]
    pub(super) fn match_fast8<T: PhraseTail + ?Sized>(
        &self,
        w: u64,
        src: &[u8],
        pos: usize,
        tails: &T,
    ) -> Option<(usize, u16)> {
        let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) == 0 {
            return None;
        }
        let rem = src.len() - pos;
        let slots = &self.hash3[bkt];
        for slot in slots {
            let l = usize::from(slot.len);
            if l == 0 {
                break;
            }
            if l <= 8 {
                if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            } else if l <= rem && w == slot.word && tails.tail_eq(slot, &src[pos + 8..pos + l]) {
                return Some((l, slot.code));
            }
        }
        if slots[3].has_ovf != 0 {
            return self.match_overflow_fast8(bkt, w, src, pos, rem, tails);
        }
        None
    }

    /// Match a `len >= 3` phrase in the `< 8`-byte tail where `rem >= 3` and `w = read_le_prefix8(&src[pos..])`.
    #[inline(always)]
    pub(super) fn match_tail(&self, w: u64, rem: usize) -> Option<(usize, u16)> {
        let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) == 0 {
            return None;
        }
        let slots = &self.hash3[bkt];
        for slot in slots {
            let l = usize::from(slot.len);
            if l == 0 {
                break;
            }
            if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                return Some((l, slot.code));
            }
        }
        if slots[3].has_ovf != 0 {
            return self.match_overflow_tail(bkt, w, rem);
        }
        None
    }

    /// Longest-match greedy lookup using a 64K direct 2-byte LUT (`src.len() - pos >= 8`).
    #[inline(always)]
    pub(super) fn match_fast8_lut(
        &self,
        src: &[u8],
        pos: usize,
        dict_bytes: &[u8],
        single: &[u16; 256],
        short2_lut: &[u16],
    ) -> (usize, u16) {
        let w = u64::from_le_bytes([
            src[pos],
            src[pos + 1],
            src[pos + 2],
            src[pos + 3],
            src[pos + 4],
            src[pos + 5],
            src[pos + 6],
            src[pos + 7],
        ]);
        if let Some(hit) = self.match_fast8(w, src, pos, dict_bytes) {
            return hit;
        }
        let c2 = short2_lut[(w & 0xFFFF) as usize];
        if c2 != u16::MAX {
            return (2, c2);
        }
        (1, single[(w & 0xFF) as usize])
    }

    /// Longest-match greedy lookup in the `< 8`-byte tail using a 64K direct 2-byte LUT.
    #[inline(always)]
    pub(super) fn match_tail_lut(
        &self,
        src: &[u8],
        pos: usize,
        single: &[u16; 256],
        short2_lut: &[u16],
    ) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 3 {
            let w = read_le_prefix8(&src[pos..]);
            if let Some(hit) = self.match_tail(w, rem) {
                return hit;
            }
            let c2 = short2_lut[(w & 0xFFFF) as usize];
            if c2 != u16::MAX {
                return (2, c2);
            }
        } else if rem == 2 {
            let key = usize::from(src[pos]) | (usize::from(src[pos + 1]) << 8);
            let c2 = short2_lut[key];
            if c2 != u16::MAX {
                return (2, c2);
            }
        }
        (1, single[usize::from(src[pos])])
    }
}
