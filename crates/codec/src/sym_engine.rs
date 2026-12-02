//! Zero-Escape Triple-Width Phrase Engine (`Sym8` 1B/code, `Sym12` 1.5B/code, `Sym16Wide` 2B/code)
//! with:
//! - Power-of-2 Padded Fixed-Stride L1d Decode Tables (`&[[u8; 16]]` / `&[[u8; 32]]`,
//!   ZERO offset indirection & ZERO per-symbol bounds checks in 100% safe Rust!),
//! - **OptFSST-Inspired Generation Trainer** (thread-local zero-alloc `TrainScratch`, flat phrase
//!   dedup, triple frequency counting `count3`, conflict-aware pruning with lazy max-heap
//!   revalidation, and out-of-sample dictionary-cost gating),
//! - **O(1) Lossless 4-Way Cache-Line Direct Hash3 (+ compact overflow) + L1d Short2 Encoder**
//!   (zero dropped phrases, zero linear CSR scans, single `u64` masked XOR match for 3..=8B phrases),
//! - 4-Quarter Disjoint-Slice 4-Way ILP `fearless_simd` Decoders (`U8`, `U12`, `U16`),
//! - **Homomorphic Compressed-Symbol Shift-And NFA** (`NfaFilter`: 100% exact `CONTAINS` directly
//!   on compressed codes for `U8`, `U12`, `U16` with 64-row super-block monotonic skipping!).

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use fearless_simd::{Simd, prelude::*, u8x16, u8x32};

use crate::config::CodecConfig;

/// Masks for matching `0..=8` leading bytes of a little-endian `u64` in 1 cycle.
const LEN_MASK: [u64; 9] = [
    0x0000_0000_0000_0000,
    0x0000_0000_0000_00FF,
    0x0000_0000_0000_FFFF,
    0x0000_0000_00FF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_00FF_FFFF_FFFF,
    0x0000_FFFF_FFFF_FFFF,
    0x00FF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

/// Code width of the zero-escape symbol dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymWidth {
    /// 1-byte codes (`0..=255`), zero escapes!
    U8,
    /// 2-byte `u16` codes (`0..n_syms`, up to 4096), zero escapes!
    U16,
    /// Bit-packed `k`-bit codes (`k = 12` fast 3B->2-code path, or general `k`), zero escapes, O(1) row lookup!
    BitPacked { bit_width: u8 },
}

/// **Homomorphic Compressed-Symbol Shift-And NFA** for exact compressed-domain `CONTAINS(needle)`.
///
/// Packs each symbol's complete Shift-And transition `(emit, cont_mask, finish_mask, shift, hit_inside)`
/// into ONE `u64` (power-of-2 padded, zero bounds checks!).
/// - For `needle.len() <= 16`: **100% EXACT** (`is_exact == true`, zero false positives, zero decoding!).
/// - For `needle.len() > 16`: exact filter on `needle[..16]` (rejects 99.999%+ without decoding).
/// - 4-way/8-way chunk fast-skip: `(e0 | ... | e7) == 0` skips 8 whole phrases in 1 op!
#[derive(Debug, Clone)]
pub struct NfaFilter {
    /// Power-of-2 padded transition table (`u64` per symbol).
    pub table: Vec<u64>,
    pub cap_mask: usize,
    /// Byte-level Shift-And masks for computing exact prefix tail states (`0..pat_len`).
    pub char_mask: [u32; 256],
    pub pat_len: usize,
    pub state_mask: u32,
    pub match_bit: u32,
    /// True iff `needle.len() <= 16` (meaning NFA hit == guaranteed exact match, no verify decode!).
    pub is_exact: bool,
}

impl NfaFilter {
    /// Compute exact `(matched_inside, end_state)` over a raw byte slice `s`.
    #[inline]
    #[must_use]
    pub fn eval_raw_slice(&self, s: &[u8]) -> (bool, u32) {
        let mut st = 0u32;
        let mut hit = false;
        for &b in s {
            st = ((st << 1) | 1) & self.char_mask[usize::from(b)];
            if (st & self.match_bit) != 0 {
                hit = true;
            }
        }
        (hit, st & self.state_mask)
    }

    /// Compute exact `end_state` for a prefix known NOT to already contain `pat` (scans at most 15 tail bytes!).
    #[inline(always)]
    #[must_use]
    pub fn eval_tail_state(&self, prefix: &[u8]) -> u32 {
        if self.pat_len <= 1 || prefix.is_empty() {
            return 0;
        }
        let start = prefix.len().saturating_sub(self.pat_len - 1);
        let mut st = 0u32;
        for &b in &prefix[start..] {
            st = ((st << 1) | 1) & self.char_mask[usize::from(b)];
        }
        st & self.state_mask
    }

    #[inline(always)]
    fn step(e: u64, st: &mut u32, hit: &mut u32) {
        *hit |= ((e >> 56) as u32) | (*st & ((e >> 32) as u32) & 0xFFFF);
        *st = (((*st << ((e >> 48) & 15)) & ((e >> 16) as u32)) | (e as u32)) & 0xFFFF;
    }

    /// 8-way super-block monotonic fast-skipping `U8` NFA scan (for 64-row group pre-filter!).
    #[inline(always)]
    #[must_use]
    pub fn scan_u8_super(&self, comp: &[u8]) -> bool {
        let tbl: &[u64; 256] = match self.table.get(..256).and_then(|s| s.try_into().ok()) {
            Some(a) => a,
            None => return true,
        };
        let mut st = 0u32;
        let mut hit = 0u32;
        let (chunks8, rem8) = comp.as_chunks::<8>();
        for ch in chunks8 {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            let e4 = tbl[usize::from(ch[4])];
            let e5 = tbl[usize::from(ch[5])];
            let e6 = tbl[usize::from(ch[6])];
            let e7 = tbl[usize::from(ch[7])];
            if (e0 | e1 | e2 | e3 | e4 | e5 | e6 | e7) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            Self::step(e4, &mut st, &mut hit);
            Self::step(e5, &mut st, &mut hit);
            Self::step(e6, &mut st, &mut hit);
            Self::step(e7, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem8 {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U8` NFA scan (zero bounds checks!).
    #[inline(always)]
    #[must_use]
    pub fn scan_u8(&self, comp: &[u8], mut st: u32) -> bool {
        let tbl: &[u64; 256] = match self.table.get(..256).and_then(|s| s.try_into().ok()) {
            Some(a) => a,
            None => return true,
        };
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<4>();
        for ch in chunks {
            let e0 = tbl[usize::from(ch[0])];
            let e1 = tbl[usize::from(ch[1])];
            let e2 = tbl[usize::from(ch[2])];
            let e3 = tbl[usize::from(ch[3])];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for &c in rem {
            let e = tbl[usize::from(c)];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U16` NFA scan (zero bounds checks!).
    #[inline(always)]
    #[must_use]
    pub fn scan_u16(&self, comp: &[u8], mut st: u32) -> bool {
        let mask = self.cap_mask;
        let tbl = &self.table;
        let mut hit = 0u32;
        let (chunks, rem) = comp.as_chunks::<8>();
        for ch in chunks {
            let e0 = tbl[(u16::from_le_bytes([ch[0], ch[1]]) as usize) & mask];
            let e1 = tbl[(u16::from_le_bytes([ch[2], ch[3]]) as usize) & mask];
            let e2 = tbl[(u16::from_le_bytes([ch[4], ch[5]]) as usize) & mask];
            let e3 = tbl[(u16::from_le_bytes([ch[6], ch[7]]) as usize) & mask];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        for pair in rem.as_chunks::<2>().0 {
            let e = tbl[(u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask];
            if e == 0 {
                st = 0;
                continue;
            }
            Self::step(e, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        hit != 0
    }

    /// 4-way fast-skipping compressed-code `U12` (`BitPacked { bit_width: 12 }`) NFA scan!
    #[inline(always)]
    #[must_use]
    pub fn scan_u12(&self, comp: &[u8], mut st: u32) -> bool {
        let mask = self.cap_mask;
        let tbl = &self.table;
        let mut hit = 0u32;
        let (chunks6, rem6) = comp.as_chunks::<6>();
        for ch in chunks6 {
            let b0 = usize::from(ch[0]);
            let b1 = usize::from(ch[1]);
            let b2 = usize::from(ch[2]);
            let b3 = usize::from(ch[3]);
            let b4 = usize::from(ch[4]);
            let b5 = usize::from(ch[5]);
            let e0 = tbl[(b0 | ((b1 & 0x0F) << 8)) & mask];
            let e1 = tbl[((b1 >> 4) | (b2 << 4)) & mask];
            let e2 = tbl[(b3 | ((b4 & 0x0F) << 8)) & mask];
            let e3 = tbl[((b4 >> 4) | (b5 << 4)) & mask];
            if (e0 | e1 | e2 | e3) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            Self::step(e2, &mut st, &mut hit);
            Self::step(e3, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        let (triples, tail) = rem6.as_chunks::<3>();
        for ch in triples {
            let b0 = usize::from(ch[0]);
            let b1 = usize::from(ch[1]);
            let b2 = usize::from(ch[2]);
            let e0 = tbl[(b0 | ((b1 & 0x0F) << 8)) & mask];
            let e1 = tbl[((b1 >> 4) | (b2 << 4)) & mask];
            if (e0 | e1) == 0 {
                st = 0;
                continue;
            }
            Self::step(e0, &mut st, &mut hit);
            Self::step(e1, &mut st, &mut hit);
            if hit != 0 {
                return true;
            }
        }
        if tail.len() >= 2 {
            let b0 = usize::from(tail[0]);
            let b1 = usize::from(tail[1]);
            let e0 = tbl[(b0 | ((b1 & 0x0F) << 8)) & mask];
            if e0 != 0 {
                Self::step(e0, &mut st, &mut hit);
            }
        }
        hit != 0
    }
}

/// Zero-escape phrase dictionary with **Power-of-2 Padded Fixed-Stride L1d Decode Table**
/// (`table16` / `table32`) eliminating BOTH offset indirection AND per-symbol bounds checks!
#[derive(Debug, Clone)]
pub struct SymDict {
    pub width: SymWidth,
    /// Flat contiguous phrase bytes (for compact wire serialization & exact comparisons).
    pub bytes: Vec<u8>,
    /// Start offset in `bytes` for each code `0..n_syms`.
    pub offsets: Vec<u32>,
    /// Exact phrase lengths (`0..n_syms`).
    pub lens: Vec<u8>,
    /// Power-of-2 padded lengths (`cap = 256 | 512 | 1024 | 2048 | 4096`) for zero-bounds-check indexing!
    pub lens_pad: Vec<u8>,
    /// Power-of-2 padded compact `(len << 24) | off` metadata.
    pub meta: Vec<u32>,
    /// Power-of-2 padded 16B fixed-stride entries (populated when `max_len <= 16`).
    pub table16: Vec<[u8; 16]>,
    /// Power-of-2 padded 32B fixed-stride entries (populated when `max_len > 16`).
    pub table32: Vec<[u8; 32]>,
    /// Power-of-2 capacity mask (`255`, `511`, `1023`, `2047`, or `4095`).
    pub cap_mask: usize,
    /// Number of active symbols (`<= 256` for `U8`, `<= 4096` for `U12`/`U16`/`BitPacked`).
    pub n_syms: usize,
    /// Maximum phrase length present in this dictionary (`1..=32`).
    pub max_len: u8,
}

/// Pretrained column-level seed dictionary produced by `WarehouseProfiler`.
#[derive(Debug, Clone)]
pub struct SeedDictionary {
    pub dict: SymDict,
    pub encoder: SymEncoder,
}

/// One 16-byte hash slot inside a 64-byte 4-way cache-line bucket (`[HashSlot; 4]`).
#[derive(Debug, Clone, Copy, Default)]
struct HashSlot {
    /// Leading `min(len, 8)` bytes of the symbol (little-endian, high bytes zero).
    word: u64,
    /// Offset in `bytes` (only read when `len > 8`).
    off: u32,
    code: u16,
    /// Exact phrase length (`0` = empty slot; `3..=32` = occupied).
    len: u8,
    /// On `slots[3]`: `1` iff this bucket has lossless overflow entries in `ovf_span[bkt]`.
    has_ovf: u8,
}

/// Compact L1d-resident open-addressed 2-byte LUT (`(key16 << 16) | code16`, `u32::MAX` = empty).
/// Allocates only 256 B – 16 KB per block instead of 128 KB!
#[derive(Debug, Clone)]
struct Short2Map {
    table: Vec<u32>,
    mask: usize,
    shift: u32,
}

impl Short2Map {
    fn empty() -> Self {
        Self {
            table: vec![u32::MAX],
            mask: 0,
            shift: 0,
        }
    }

    fn build(entries: &[(u16, u16)]) -> Self {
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
    fn get(&self, key16: u32) -> u16 {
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

/// O(1) Lossless 4-Way Cache-Line Direct Hash3 (+ overflow) + L1d Short2 Zero-Escape Encoder.
#[derive(Debug, Clone)]
pub struct SymEncoder {
    pub width: SymWidth,
    pub bytes: Vec<u8>,
    pub offsets: Vec<u32>,
    /// Single-byte direct map (`byte -> code`). Guaranteed valid for every byte in block!
    pub single: [u16; 256],
    /// Compact L1d-resident 2-byte LUT (`key16 -> code`, `u16::MAX` if absent).
    short2: Short2Map,
    /// Raw 2-byte symbol list `(key16, code)` for 0.5 us setup of thread-local direct `[u16; 65536]` LUT!
    short2_entries: Vec<(u16, u16)>,
    /// L1d occupancy bitmap (`1 bit/bucket`, 64B–512B) to skip empty `hash3` buckets in 1 cycle!
    bkt_nonempty: Vec<u64>,
    /// O(1) 4-way cache-line direct hash table keyed by first 3 bytes (`len >= 3`, longest-first).
    hash3: Vec<[HashSlot; 4]>,
    /// Lossless overflow spans `(start, count)` per bucket (only touched when `slots[3].has_ovf != 0`).
    ovf_span: Vec<(u16, u16)>,
    /// Flat overflow slots sorted longest-first within each bucket span.
    overflow: Vec<HashSlot>,
    hash_mask: usize,
    hash_shift: u32,
}

/// Choose a sampling stride coprime to `2, 3, 5` so periodic multi-format columns NEVER alias!
#[inline]
#[must_use]
pub fn coprime_stride(raw_stride: usize) -> usize {
    if raw_stride <= 1 {
        return 1;
    }
    let mut s = raw_stride | 1;
    while s.is_multiple_of(3) || s.is_multiple_of(5) {
        s += 2;
    }
    s
}

#[inline(always)]
fn hash3_bucket(w3: u32, shift: u32, mask: usize) -> usize {
    ((w3.wrapping_mul(0x9E37_79B1) >> shift) as usize) & mask
}

#[inline(always)]
fn read_le_prefix8(slice: &[u8]) -> u64 {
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

#[inline(always)]
fn fnv64_slice(s: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in s {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h | 1
}

#[inline(always)]
fn fnv64_concat2(a: &[u8], b: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &x in a {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    for &x in b {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h | 1
}

#[inline(always)]
fn fnv64_concat3(a: &[u8], b: &[u8], c: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &x in a {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    for &x in b {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    for &x in c {
        h ^= u64::from(x);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h | 1
}

/// Zero-allocation open-addressed set of byte slices stored inside `(dict_bytes, sym_slices)`.
struct FlatPhraseSet {
    hashes: Vec<u64>,
    ids: Vec<u16>,
    mask: usize,
    touched: Vec<usize>,
}

impl FlatPhraseSet {
    fn new(cap_pow2: usize) -> Self {
        Self {
            hashes: vec![0u64; cap_pow2],
            ids: vec![0u16; cap_pow2],
            mask: cap_pow2 - 1,
            touched: Vec::with_capacity(4096),
        }
    }

    fn clear(&mut self) {
        for &slot in &self.touched {
            self.hashes[slot] = 0;
        }
        self.touched.clear();
    }

    #[inline]
    fn insert_if_new(
        &mut self,
        hash: u64,
        parts: &[&[u8]],
        total_len: usize,
        dict_bytes: &mut Vec<u8>,
        sym_slices: &mut Vec<(usize, usize)>,
    ) -> bool {
        let mut h = (hash as usize) & self.mask;
        loop {
            let cur = self.hashes[h];
            if cur == 0 {
                let id = sym_slices.len() as u16;
                let off = dict_bytes.len();
                for p in parts {
                    dict_bytes.extend_from_slice(p);
                }
                sym_slices.push((off, total_len));
                self.hashes[h] = hash;
                self.ids[h] = id;
                self.touched.push(h);
                return true;
            }
            if cur == hash {
                let (off, len) = sym_slices[usize::from(self.ids[h])];
                if len == total_len {
                    let existing = &dict_bytes[off..off + len];
                    let mut eq = true;
                    let mut p = 0usize;
                    for part in parts {
                        if &existing[p..p + part.len()] != *part {
                            eq = false;
                            break;
                        }
                        p += part.len();
                    }
                    if eq {
                        return false;
                    }
                }
            }
            h = (h + 1) & self.mask;
        }
    }
}

/// Reusable sparse-cleared **100% LOSSLESS** O(1) Hash3 (+ overflow) + Short2 training index!
struct TrainIndex {
    short2: Vec<u16>,
    used2: Vec<u16>,
    bkt_nonempty: Vec<u64>,
    hash3: Vec<[HashSlot; 4]>,
    ovf_span: Vec<(u16, u16)>,
    overflow: Vec<HashSlot>,
    used3: Vec<u16>,
    long_syms: Vec<(u8, u16)>,
    ovf_pending: Vec<(u16, HashSlot)>,
    hash_mask: usize,
    hash_shift: u32,
}

impl TrainIndex {
    fn new(n_buckets: usize) -> Self {
        let shift = 32 - n_buckets.trailing_zeros();
        Self {
            short2: vec![u16::MAX; 65_536],
            used2: Vec::with_capacity(1024),
            bkt_nonempty: vec![0u64; n_buckets >> 6],
            hash3: vec![[HashSlot::default(); 4]; n_buckets],
            ovf_span: vec![(0, 0); n_buckets],
            overflow: Vec::with_capacity(512),
            used3: Vec::with_capacity(2048),
            long_syms: Vec::with_capacity(4096),
            ovf_pending: Vec::with_capacity(512),
            hash_mask: n_buckets - 1,
            hash_shift: shift,
        }
    }

    fn rebuild(&mut self, dict_bytes: &[u8], sym_slices: &[(usize, usize)]) {
        for &k in &self.used2 {
            self.short2[usize::from(k)] = u16::MAX;
        }
        self.used2.clear();
        for &b in &self.used3 {
            let bi = usize::from(b);
            self.hash3[bi] = [HashSlot::default(); 4];
            self.ovf_span[bi] = (0, 0);
            self.bkt_nonempty[bi >> 6] &= !(1u64 << (bi & 63));
        }
        self.used3.clear();
        self.overflow.clear();
        self.long_syms.clear();
        self.ovf_pending.clear();

        for (id, &(off, len)) in sym_slices.iter().enumerate() {
            if len == 2 {
                let key = usize::from(dict_bytes[off]) | (usize::from(dict_bytes[off + 1]) << 8);
                if self.short2[key] == u16::MAX {
                    self.used2.push(key as u16);
                }
                self.short2[key] = id as u16;
            } else if len >= 3 {
                self.long_syms.push((len as u8, id as u16));
            }
        }
        self.long_syms
            .sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        for &(len_u8, id) in &self.long_syms {
            let (off, len) = sym_slices[usize::from(id)];
            let slice = &dict_bytes[off..off + len];
            let word = read_le_prefix8(slice);
            let bkt = hash3_bucket((word & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
            let slots = &mut self.hash3[bkt];
            if slots[0].len == 0 {
                self.used3.push(bkt as u16);
                self.bkt_nonempty[bkt >> 6] |= 1u64 << (bkt & 63);
            }
            let entry = HashSlot {
                word,
                off: off as u32,
                code: id,
                len: len_u8,
                has_ovf: 0,
            };
            let mut placed = false;
            for slot in slots.iter_mut() {
                if slot.len == 0 {
                    *slot = entry;
                    placed = true;
                    break;
                }
            }
            if !placed {
                self.ovf_pending.push((bkt as u16, entry));
            }
        }

        // Pack any overflowing buckets cleanly into contiguous `overflow` spans (preserving longest-first order!)
        if !self.ovf_pending.is_empty() {
            self.ovf_pending
                .sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len.cmp(&a.1.len)));
            let mut i = 0usize;
            while i < self.ovf_pending.len() {
                let bkt = self.ovf_pending[i].0 as usize;
                let start = self.overflow.len();
                while i < self.ovf_pending.len() && self.ovf_pending[i].0 as usize == bkt {
                    self.overflow.push(self.ovf_pending[i].1);
                    i += 1;
                }
                let count = self.overflow.len() - start;
                self.ovf_span[bkt] = (start as u16, count as u16);
                self.hash3[bkt][3].has_ovf = 1;
            }
        }
    }

    #[inline(always)]
    fn tokenize(&self, src: &[u8], dict_bytes: &[u8], single: &[u16; 256], out: &mut Vec<u16>) {
        out.clear();
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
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
            let rem = n - pos;
            let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
            let mut matched_len = 0usize;
            let mut matched_code = 0u16;
            if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) != 0 {
                let slots = &self.hash3[bkt];
                for slot in slots {
                    let l = usize::from(slot.len);
                    if l == 0 {
                        break;
                    }
                    if l <= 8 {
                        if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                            matched_len = l;
                            matched_code = slot.code;
                            break;
                        }
                    } else if l <= rem && w == slot.word {
                        let off = slot.off as usize;
                        if dict_bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                            matched_len = l;
                            matched_code = slot.code;
                            break;
                        }
                    }
                }
                if matched_len == 0 && slots[3].has_ovf != 0 {
                    let (os, oc) = self.ovf_span[bkt];
                    for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
                        let l = usize::from(slot.len);
                        if l <= 8 {
                            if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                                matched_len = l;
                                matched_code = slot.code;
                                break;
                            }
                        } else if l <= rem && w == slot.word {
                            let off = slot.off as usize;
                            if dict_bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                                matched_len = l;
                                matched_code = slot.code;
                                break;
                            }
                        }
                    }
                }
            }
            if matched_len != 0 {
                out.push(matched_code);
                pos += matched_len;
                continue;
            }
            let c2 = self.short2[(w & 0xFFFF) as usize];
            if c2 != u16::MAX {
                out.push(c2);
                pos += 2;
            } else {
                out.push(single[(w & 0xFF) as usize]);
                pos += 1;
            }
        }
        while pos < n {
            let rem = n - pos;
            if rem >= 3 {
                let mut buf = [0u8; 8];
                buf[..rem].copy_from_slice(&src[pos..n]);
                let w = u64::from_le_bytes(buf);
                let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
                let slots = &self.hash3[bkt];
                let mut matched_len = 0usize;
                let mut matched_code = 0u16;
                for slot in slots {
                    let l = usize::from(slot.len);
                    if l == 0 {
                        break;
                    }
                    if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                        matched_len = l;
                        matched_code = slot.code;
                        break;
                    }
                }
                if matched_len == 0 && slots[3].has_ovf != 0 {
                    let (os, oc) = self.ovf_span[bkt];
                    for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
                        let l = usize::from(slot.len);
                        if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                            matched_len = l;
                            matched_code = slot.code;
                            break;
                        }
                    }
                }
                if matched_len != 0 {
                    out.push(matched_code);
                    pos += matched_len;
                    continue;
                }
                let c2 = self.short2[(w & 0xFFFF) as usize];
                if c2 != u16::MAX {
                    out.push(c2);
                    pos += 2;
                    continue;
                }
            } else if rem == 2 {
                let key = usize::from(src[pos]) | (usize::from(src[pos + 1]) << 8);
                let c2 = self.short2[key];
                if c2 != u16::MAX {
                    out.push(c2);
                    pos += 2;
                    continue;
                }
            }
            out.push(single[usize::from(src[pos])]);
            pos += 1;
        }
    }
}

/// Candidate kind for OptFSST Conflict-Aware Pruning max-heap.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CandKind {
    Single(u16),
    Pair(u16, u16, u32),        // (a, b, ht2_slot)
    Triple(u16, u16, u16, u32), // (a, b, c, ht3_slot)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapCand {
    gain: u64,
    kind: CandKind,
}

impl Ord for HeapCand {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain.cmp(&other.gain)
    }
}

impl PartialOrd for HeapCand {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const HT2_SIZE: usize = 32_768;
const HT2_MASK: usize = HT2_SIZE - 1;
const HT3_SIZE: usize = 32_768;
const HT3_MASK: usize = HT3_SIZE - 1;

/// Thread-local reusable training workspace: ZERO heap allocations per block during `SymDict::train`!
struct TrainScratch {
    train_idx: TrainIndex,
    ht2_keys: Vec<u32>,
    ht2_vals: Vec<u32>,
    touched2: Vec<usize>,
    ht3_keys: Vec<u64>,
    ht3_vals: Vec<u32>,
    touched3: Vec<usize>,
    dedup: FlatPhraseSet,
    dict_bytes: Vec<u8>,
    sym_slices: Vec<(usize, usize)>,
    next_bytes: Vec<u8>,
    next_slices: Vec<(usize, usize)>,
    tok_buf: Vec<u16>,
    c1: Vec<u32>,
    usage: Vec<u64>,
    heap: BinaryHeap<HeapCand>,
}

impl TrainScratch {
    fn new() -> Self {
        Self {
            train_idx: TrainIndex::new(2048),
            ht2_keys: vec![u32::MAX; HT2_SIZE],
            ht2_vals: vec![0u32; HT2_SIZE],
            touched2: Vec::with_capacity(4096),
            ht3_keys: vec![u64::MAX; HT3_SIZE],
            ht3_vals: vec![0u32; HT3_SIZE],
            touched3: Vec::with_capacity(4096),
            dedup: FlatPhraseSet::new(16_384),
            dict_bytes: Vec::with_capacity(48_000),
            sym_slices: Vec::with_capacity(4096),
            next_bytes: Vec::with_capacity(48_000),
            next_slices: Vec::with_capacity(4096),
            tok_buf: Vec::with_capacity(2048),
            c1: Vec::with_capacity(4096),
            usage: Vec::with_capacity(4096),
            heap: BinaryHeap::with_capacity(8192),
        }
    }
}

thread_local! {
    static TRAIN_SCRATCH: RefCell<TrainScratch> = RefCell::new(TrainScratch::new());
    static ENC_SHORT2: RefCell<Vec<u16>> = RefCell::new(vec![u16::MAX; 65_536]);
}

type PaddedTables = (Vec<u8>, Vec<u32>, Vec<[u8; 16]>, Vec<[u8; 32]>, usize);

fn build_padded_tables(bytes: &[u8], offsets: &[u32], lens: &[u8], max_len: u8) -> PaddedTables {
    let n_syms = lens.len();
    let cap = if n_syms <= 256 {
        256
    } else if n_syms <= 512 {
        512
    } else if n_syms <= 1024 {
        1024
    } else if n_syms <= 2048 {
        2048
    } else {
        4096
    };
    let mut lens_pad = vec![0u8; cap];
    lens_pad[..n_syms].copy_from_slice(lens);
    let mut meta = vec![0u32; cap];
    for i in 0..n_syms {
        meta[i] = (u32::from(lens[i]) << 24) | offsets[i];
    }
    if max_len <= 16 {
        let mut t16 = vec![[0u8; 16]; cap];
        for i in 0..n_syms {
            let off = offsets[i] as usize;
            let l = usize::from(lens[i]);
            t16[i][..l].copy_from_slice(&bytes[off..off + l]);
        }
        (lens_pad, meta, t16, Vec::new(), cap - 1)
    } else {
        let mut t32 = vec![[0u8; 32]; cap];
        for i in 0..n_syms {
            let off = offsets[i] as usize;
            let l = usize::from(lens[i]);
            t32[i][..l].copy_from_slice(&bytes[off..off + l]);
        }
        (lens_pad, meta, Vec::new(), t32, cap - 1)
    }
}

impl SymDict {
    /// Empty stub dictionary.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            bytes: vec![0u8; 32],
            offsets: Vec::new(),
            lens: Vec::new(),
            lens_pad: vec![0u8; 256],
            meta: vec![0u32; 256],
            table16: vec![[0u8; 16]; 256],
            table32: Vec::new(),
            cap_mask: 255,
            n_syms: 0,
            max_len: 0,
        }
    }

    /// True if this dictionary uses 16-byte fixed-stride entries (`max_len <= 16`).
    #[inline(always)]
    #[must_use]
    pub const fn is_stride16(&self) -> bool {
        self.max_len <= 16
    }

    /// True if `decode_ra_slice` is self-delimited by compressed length (never needs `row_lens[r]`).
    #[inline(always)]
    #[must_use]
    pub const fn ra_self_delimited(&self) -> bool {
        matches!(
            self.width,
            SymWidth::U8 | SymWidth::U16 | SymWidth::BitPacked { bit_width: 12 }
        )
    }

    /// Exact serialized byte length of this dictionary on the wire.
    #[must_use]
    pub fn wire_bytes(&self) -> usize {
        if self.n_syms == 0 {
            return 2;
        }
        let raw_len = self.bytes.len().saturating_sub(32);
        4 + self.n_syms + raw_len
    }

    /// Serialize dictionary into `out`.
    pub fn write_wire(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.n_syms as u16).to_le_bytes());
        if self.n_syms == 0 {
            return;
        }
        let wtag = match self.width {
            SymWidth::U8 => 0u8,
            SymWidth::U16 => 1u8,
            SymWidth::BitPacked { bit_width } => 2u8 | (bit_width << 2),
        };
        out.push(wtag);
        out.push(self.max_len);
        out.extend_from_slice(&self.lens[..self.n_syms]);
        let raw_len = self.bytes.len().saturating_sub(32);
        out.extend_from_slice(&self.bytes[..raw_len]);
    }

    /// Deserialize dictionary from `buf` starting at `pos`.
    pub fn read_wire(buf: &[u8], pos: &mut usize) -> Option<Self> {
        if *pos + 2 > buf.len() {
            return None;
        }
        let n_syms = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
        *pos += 2;
        if n_syms == 0 {
            return Some(Self::empty());
        }
        if *pos + 2 + n_syms > buf.len() {
            return None;
        }
        let wtag = buf[*pos];
        let max_len = buf[*pos + 1];
        *pos += 2;
        let width = match wtag & 3 {
            0 => SymWidth::U8,
            1 => SymWidth::U16,
            _ => SymWidth::BitPacked {
                bit_width: wtag >> 2,
            },
        };
        let lens = buf[*pos..*pos + n_syms].to_vec();
        *pos += n_syms;
        let mut offsets = Vec::with_capacity(n_syms);
        let mut total_bytes = 0usize;
        for &l in &lens {
            offsets.push(total_bytes as u32);
            total_bytes += usize::from(l);
        }
        if *pos + total_bytes > buf.len() {
            return None;
        }
        let mut bytes = Vec::with_capacity(total_bytes + 32);
        bytes.extend_from_slice(&buf[*pos..*pos + total_bytes]);
        bytes.resize(total_bytes + 32, 0);
        *pos += total_bytes;
        let (lens_pad, meta, table16, table32, cap_mask) =
            build_padded_tables(&bytes, &offsets, &lens, max_len);
        Some(Self {
            width,
            bytes,
            offsets,
            lens,
            lens_pad,
            meta,
            table16,
            table32,
            cap_mask,
            n_syms,
            max_len,
        })
    }

    /// Train the optimal Zero-Escape dictionary (`U8` vs `U12` vs `U16`) using OptFSST-inspired
    /// generation training (triples `count3` + conflict-aware pruning + dict-cost gating)
    /// with ZERO per-block training heap allocations!
    #[must_use]
    pub fn train(rows: &[&[u8]], config: &CodecConfig) -> (Self, SymEncoder) {
        // 1. Single fused pass: total_raw + 8-way unrolled byte-presence scan (guarantees ZERO ESCAPES!)
        let mut total_raw = 0usize;
        let mut present = [0u64; 4];
        for &r in rows {
            total_raw += r.len();
            let (chunks, rem) = r.as_chunks::<8>();
            for ch in chunks {
                present[usize::from(ch[0] >> 6)] |= 1u64 << (ch[0] & 63);
                present[usize::from(ch[1] >> 6)] |= 1u64 << (ch[1] & 63);
                present[usize::from(ch[2] >> 6)] |= 1u64 << (ch[2] & 63);
                present[usize::from(ch[3] >> 6)] |= 1u64 << (ch[3] & 63);
                present[usize::from(ch[4] >> 6)] |= 1u64 << (ch[4] & 63);
                present[usize::from(ch[5] >> 6)] |= 1u64 << (ch[5] & 63);
                present[usize::from(ch[6] >> 6)] |= 1u64 << (ch[6] & 63);
                present[usize::from(ch[7] >> 6)] |= 1u64 << (ch[7] & 63);
            }
            for &b in rem {
                present[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        if total_raw == 0 {
            return (Self::empty(), SymEncoder::empty());
        }
        let distinct_bytes: usize = present.iter().map(|m| m.count_ones() as usize).sum();

        // 2. Coprime strided sample (never aliases periodic columns!)
        let sample_budget = match config.encode_effort {
            0 => 10 * 1024,
            1 => {
                if total_raw >= 256 * 1024 {
                    32 * 1024
                } else {
                    18 * 1024
                }
            }
            _ => 48 * 1024,
        };
        let stride = coprime_stride((total_raw / sample_budget).max(1));
        let mut samples: Vec<&[u8]> = Vec::with_capacity((rows.len() / stride).min(4096) + 16);
        let mut sample_bytes = 0usize;
        let mut idx = 0usize;
        while idx < rows.len() {
            let r = rows[idx];
            if !r.is_empty() {
                samples.push(r);
                sample_bytes += r.len();
                if sample_bytes >= sample_budget + 4096 {
                    break;
                }
            }
            idx += stride;
        }
        if samples.is_empty() {
            for &r in rows {
                if !r.is_empty() {
                    samples.push(r);
                    sample_bytes += r.len();
                    if samples.len() >= 256 || sample_bytes >= sample_budget {
                        break;
                    }
                }
            }
        }
        let scale = (total_raw as f64) / (sample_bytes.max(1) as f64);

        let max_phrase_len = config.max_phrase_len();
        let rounds = match config.encode_effort {
            0 => 3usize,
            1 => 3usize,
            _ => 5usize,
        };
        let enable_triples = config.encode_effort >= 1;

        let cfg_cap = (config.max_dict_bytes / 12).clamp(256, 4096);
        let block_cap = (total_raw / 40).clamp(256, 4096);
        let max_dict_entries = cfg_cap.min(block_cap);

        TRAIN_SCRATCH.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc: &mut TrainScratch = &mut sc_guard;

            // Initial generation: all present single bytes
            sc.dict_bytes.clear();
            sc.sym_slices.clear();
            let mut single_code = [u16::MAX; 256];
            let mut present_bytes = [0u8; 256];
            let mut n_present = 0usize;
            for b in 0u16..256 {
                if ((present[usize::from(b >> 6)] >> (b & 63)) & 1) != 0 {
                    let id = sc.sym_slices.len() as u16;
                    let off = sc.dict_bytes.len();
                    sc.dict_bytes.push(b as u8);
                    sc.sym_slices.push((off, 1));
                    single_code[usize::from(b)] = id;
                    present_bytes[n_present] = b as u8;
                    n_present += 1;
                }
            }

            // Multi-round OptFSST generation loop (triples + conflict-aware pruning!)
            for round in 0..rounds {
                sc.train_idx.rebuild(&sc.dict_bytes, &sc.sym_slices);
                sc.c1.clear();
                sc.c1.resize(sc.sym_slices.len(), 0);
                for &slot in &sc.touched2 {
                    sc.ht2_keys[slot] = u32::MAX;
                    sc.ht2_vals[slot] = 0;
                }
                sc.touched2.clear();
                for &slot in &sc.touched3 {
                    sc.ht3_keys[slot] = u64::MAX;
                    sc.ht3_vals[slot] = 0;
                }
                sc.touched3.clear();

                // Enable triples on rounds 0..=2 (early rounds capture UTF-8 3-byte chars & 3-token idioms
                // while saving hash work in the final refinement round!)
                let do_triples = enable_triples && round < if rounds <= 3 { 2 } else { 3 };

                for &row in &samples {
                    sc.train_idx
                        .tokenize(row, &sc.dict_bytes, &single_code, &mut sc.tok_buf);
                    let tlen = sc.tok_buf.len();
                    for i in 0..tlen {
                        let a = sc.tok_buf[i];
                        sc.c1[usize::from(a)] += 1;
                        if i + 1 < tlen {
                            let b = sc.tok_buf[i + 1];
                            let la = sc.sym_slices[usize::from(a)].1;
                            let lb = sc.sym_slices[usize::from(b)].1;
                            let lab = la + lb;
                            if lab <= max_phrase_len {
                                let key2 = (u32::from(a) << 16) | u32::from(b);
                                let mut h =
                                    (key2.wrapping_mul(0x9E37_79B1) >> 17) as usize & HT2_MASK;
                                for _ in 0..10 {
                                    let cur = sc.ht2_keys[h];
                                    if cur == key2 {
                                        sc.ht2_vals[h] += 1;
                                        break;
                                    }
                                    if cur == u32::MAX {
                                        sc.ht2_keys[h] = key2;
                                        sc.ht2_vals[h] = 1;
                                        sc.touched2.push(h);
                                        break;
                                    }
                                    h = (h + 1) & HT2_MASK;
                                }
                                // OptFSST Innovation #1: Triple frequency counter `count3(a, b, c)`!
                                if do_triples && i + 2 < tlen {
                                    let c = sc.tok_buf[i + 2];
                                    let lc = sc.sym_slices[usize::from(c)].1;
                                    if lab + lc <= max_phrase_len {
                                        let key3 = (u64::from(a) << 32)
                                            | (u64::from(b) << 16)
                                            | u64::from(c);
                                        let mut h3 = ((key3.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                            >> 49)
                                            as usize)
                                            & HT3_MASK;
                                        for _ in 0..6 {
                                            let cur = sc.ht3_keys[h3];
                                            if cur == key3 {
                                                sc.ht3_vals[h3] += 1;
                                                break;
                                            }
                                            if cur == u64::MAX {
                                                sc.ht3_keys[h3] = key3;
                                                sc.ht3_vals[h3] = 1;
                                                sc.touched3.push(h3);
                                                break;
                                            }
                                            h3 = (h3 + 1) & HT3_MASK;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // OptFSST Innovation #2: Conflict-Aware Pruning with lazy max-heap revalidation!
                sc.heap.clear();
                let min_merge_cnt: u32 = 2;
                let min_keep_cnt: u32 = if round + 1 == rounds && total_raw <= 128 * 1024 {
                    2
                } else {
                    1
                };

                for (id, &cnt) in sc.c1.iter().enumerate() {
                    let l = sc.sym_slices[id].1;
                    if l >= 2 && cnt >= min_keep_cnt {
                        sc.heap.push(HeapCand {
                            gain: u64::from(cnt) * (l as u64 - 1),
                            kind: CandKind::Single(id as u16),
                        });
                    }
                }
                for &slot in &sc.touched2 {
                    let cnt = sc.ht2_vals[slot];
                    if cnt < min_merge_cnt {
                        continue;
                    }
                    let key = sc.ht2_keys[slot];
                    let a = (key >> 16) as u16;
                    let b = (key & 0xFFFF) as u16;
                    let l = sc.sym_slices[usize::from(a)].1 + sc.sym_slices[usize::from(b)].1;
                    sc.heap.push(HeapCand {
                        gain: u64::from(cnt) * (l as u64 - 1),
                        kind: CandKind::Pair(a, b, slot as u32),
                    });
                }
                for &slot in &sc.touched3 {
                    let cnt = sc.ht3_vals[slot];
                    if cnt < min_merge_cnt {
                        continue;
                    }
                    let key = sc.ht3_keys[slot];
                    let a = ((key >> 32) & 0xFFFF) as u16;
                    let b = ((key >> 16) & 0xFFFF) as u16;
                    let c = (key & 0xFFFF) as u16;
                    let l = sc.sym_slices[usize::from(a)].1
                        + sc.sym_slices[usize::from(b)].1
                        + sc.sym_slices[usize::from(c)].1;
                    sc.heap.push(HeapCand {
                        gain: u64::from(cnt) * (l as u64 - 1),
                        kind: CandKind::Triple(a, b, c, slot as u32),
                    });
                }

                // Build next generation dictionary cleanly (starting with mandatory single bytes)
                sc.next_bytes.clear();
                sc.next_slices.clear();
                sc.dedup.clear();
                for &b in &present_bytes[..n_present] {
                    let id = sc.next_slices.len() as u16;
                    single_code[usize::from(b)] = id;
                    let h = fnv64_slice(&[b]);
                    let _ = sc.dedup.insert_if_new(
                        h,
                        &[&[b]],
                        1,
                        &mut sc.next_bytes,
                        &mut sc.next_slices,
                    );
                }

                let round_cap = if round == 0 {
                    max_dict_entries.min(distinct_bytes + 1280)
                } else if round == 1 && rounds >= 3 {
                    max_dict_entries.min(distinct_bytes + 2560)
                } else {
                    max_dict_entries
                };

                let is_final_round = round + 1 == rounds;
                let mut new_merges = 0usize;

                let TrainScratch {
                    dict_bytes,
                    sym_slices,
                    next_bytes,
                    next_slices,
                    c1,
                    ht2_keys,
                    ht2_vals,
                    ht3_vals,
                    dedup,
                    heap,
                    ..
                } = &mut *sc;

                while next_slices.len() < round_cap {
                    let Some(top) = heap.pop() else {
                        break;
                    };
                    match top.kind {
                        CandKind::Single(a) => {
                            let live = c1[usize::from(a)];
                            if live < min_keep_cnt {
                                continue;
                            }
                            let (oa, la) = sym_slices[usize::from(a)];
                            let live_gain = u64::from(live) * (la as u64 - 1);
                            if live_gain < top.gain {
                                heap.push(HeapCand {
                                    gain: live_gain,
                                    kind: top.kind,
                                });
                                continue;
                            }
                            if is_final_round
                                && ((live as f64) * scale * ((la as f64) - 1.2)
                                    <= ((1 + la) as f64) * 1.2)
                            {
                                continue;
                            }
                            let sa = &dict_bytes[oa..oa + la];
                            let h = fnv64_slice(sa);
                            let _ = dedup.insert_if_new(h, &[sa], la, next_bytes, next_slices);
                        }
                        CandKind::Pair(a, b, slot) => {
                            let live = ht2_vals[slot as usize];
                            if live < min_merge_cnt {
                                continue;
                            }
                            let (oa, la) = sym_slices[usize::from(a)];
                            let (ob, lb) = sym_slices[usize::from(b)];
                            let lab = la + lb;
                            let live_gain = u64::from(live) * (lab as u64 - 1);
                            if live_gain < top.gain {
                                heap.push(HeapCand {
                                    gain: live_gain,
                                    kind: top.kind,
                                });
                                continue;
                            }
                            if is_final_round
                                && ((live.saturating_sub(1) as f64) * scale * 1.5
                                    <= (1 + lab) as f64)
                            {
                                continue;
                            }
                            let sa = &dict_bytes[oa..oa + la];
                            let sb = &dict_bytes[ob..ob + lb];
                            let h = fnv64_concat2(sa, sb);
                            if dedup.insert_if_new(h, &[sa, sb], lab, next_bytes, next_slices) {
                                c1[usize::from(a)] = c1[usize::from(a)].saturating_sub(live);
                                c1[usize::from(b)] = c1[usize::from(b)].saturating_sub(live);
                                new_merges += 1;
                            }
                        }
                        CandKind::Triple(a, b, c, slot) => {
                            let live = ht3_vals[slot as usize];
                            if live < min_merge_cnt {
                                continue;
                            }
                            let (oa, la) = sym_slices[usize::from(a)];
                            let (ob, lb) = sym_slices[usize::from(b)];
                            let (oc, lc) = sym_slices[usize::from(c)];
                            let labc = la + lb + lc;
                            let live_gain = u64::from(live) * (labc as u64 - 1);
                            if live_gain < top.gain {
                                heap.push(HeapCand {
                                    gain: live_gain,
                                    kind: top.kind,
                                });
                                continue;
                            }
                            if is_final_round
                                && ((live.saturating_sub(1) as f64) * scale * 3.0
                                    <= (1 + labc) as f64)
                            {
                                continue;
                            }
                            let sa = &dict_bytes[oa..oa + la];
                            let sb = &dict_bytes[ob..ob + lb];
                            let sc_slice = &dict_bytes[oc..oc + lc];
                            let h = fnv64_concat3(sa, sb, sc_slice);
                            if dedup.insert_if_new(
                                h,
                                &[sa, sb, sc_slice],
                                labc,
                                next_bytes,
                                next_slices,
                            ) {
                                c1[usize::from(a)] = c1[usize::from(a)].saturating_sub(live);
                                c1[usize::from(b)] = c1[usize::from(b)].saturating_sub(live);
                                c1[usize::from(c)] = c1[usize::from(c)].saturating_sub(live);
                                debit_pair(ht2_keys, ht2_vals, HT2_MASK, a, b, live);
                                debit_pair(ht2_keys, ht2_vals, HT2_MASK, b, c, live);
                                new_merges += 1;
                            }
                        }
                    }
                }

                std::mem::swap(&mut sc.dict_bytes, &mut sc.next_bytes);
                std::mem::swap(&mut sc.sym_slices, &mut sc.next_slices);
                if new_merges == 0 {
                    break;
                }
            }

            // 3. Final usage measurement on the sample (zero-alloc via `train_idx`!)
            sc.train_idx.rebuild(&sc.dict_bytes, &sc.sym_slices);
            sc.usage.clear();
            sc.usage.resize(sc.sym_slices.len(), 0);
            let mut total_tokens_wide = 0usize;
            let mut odd_rows_wide = 0usize;
            for &row in &samples {
                sc.train_idx
                    .tokenize(row, &sc.dict_bytes, &single_code, &mut sc.tok_buf);
                total_tokens_wide += sc.tok_buf.len();
                if (sc.tok_buf.len() & 1) != 0 {
                    odd_rows_wide += 1;
                }
                for &id in &sc.tok_buf {
                    sc.usage[usize::from(id)] += 1;
                }
            }

            // Prune dead / negative-ROI symbols (keep all mandatory single bytes!)
            let min_final_use = if total_raw <= 96 * 1024 { 2u64 } else { 1u64 };
            let active_wide_syms: Vec<usize> = (0..sc.sym_slices.len())
                .filter(|&i| {
                    let l = sc.sym_slices[i].1;
                    l == 1
                        || (sc.usage[i] >= min_final_use
                            && (sc.usage[i] as f64) * scale * ((l as f64) - 1.0) > (1 + l) as f64)
                })
                .collect();

            let wide_dict_bytes: usize = 4 + active_wide_syms
                .iter()
                .map(|&i| 1 + sc.sym_slices[i].1)
                .sum::<usize>();
            let u16_est_total =
                wide_dict_bytes + ((total_tokens_wide as f64) * 2.0 * scale) as usize;
            let u12_sample_bytes = (total_tokens_wide * 3 + odd_rows_wide).div_ceil(2);
            let u12_est_total = wide_dict_bytes + ((u12_sample_bytes as f64) * scale) as usize;

            // 4. Evaluate `Sym8` (`U8`, 1B/code, 256 slots, 4 KB L1d table!) when distinct_bytes <= 240
            let can_u8 = distinct_bytes <= 240;
            let mut u8_selected: Vec<usize> = Vec::new();
            let mut u8_est_total = usize::MAX;
            if can_u8 {
                let mut singles = Vec::with_capacity(distinct_bytes);
                let mut multis: Vec<(u64, usize)> = Vec::with_capacity(sc.sym_slices.len());
                for (i, &(_, l)) in sc.sym_slices.iter().enumerate() {
                    if l == 1 {
                        singles.push(i);
                    } else if sc.usage[i] >= 1 {
                        multis.push((sc.usage[i] * (l as u64 - 1), i));
                    }
                }
                multis.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                u8_selected.extend_from_slice(&singles);
                let slots = 256usize.saturating_sub(singles.len());
                for &(_, sym_i) in multis.iter().take(slots) {
                    u8_selected.push(sym_i);
                }

                sc.next_bytes.clear();
                sc.next_slices.clear();
                let mut u8_single = [u16::MAX; 256];
                for (nid, &old_i) in u8_selected.iter().enumerate() {
                    let (o, l) = sc.sym_slices[old_i];
                    let off = sc.next_bytes.len();
                    sc.next_bytes.extend_from_slice(&sc.dict_bytes[o..o + l]);
                    sc.next_slices.push((off, l));
                    if l == 1 {
                        u8_single[usize::from(sc.dict_bytes[o])] = nid as u16;
                    }
                }
                sc.train_idx.rebuild(&sc.next_bytes, &sc.next_slices);
                let mut u8_tokens = 0usize;
                let mut u8_probe_bytes = 0usize;
                for &row in &samples {
                    sc.train_idx
                        .tokenize(row, &sc.next_bytes, &u8_single, &mut sc.tok_buf);
                    u8_tokens += sc.tok_buf.len();
                    u8_probe_bytes += row.len();
                    if u8_probe_bytes >= 16 * 1024 {
                        break;
                    }
                }
                let u8_scale = (total_raw as f64) / (u8_probe_bytes.max(1) as f64);
                let u8_dict_wire = 4 + u8_selected.len() + sc.next_bytes.len();
                u8_est_total = u8_dict_wire + ((u8_tokens as f64) * u8_scale) as usize;
            }

            // 5. Principled width selection by TRUE estimated total wire bytes!
            let allow_u12 = config.decode_vs_ratio >= 0.40 && active_wide_syms.len() > 256;
            let best_wide_est = if allow_u12 {
                u12_est_total.min(u16_est_total)
            } else {
                u16_est_total
            };

            if can_u8 && (u8_est_total as f64) <= (best_wide_est as f64) * 1.03 {
                build_final_dict(&sc.dict_bytes, &sc.sym_slices, &u8_selected, SymWidth::U8)
            } else if active_wide_syms.len() <= 256 {
                build_final_dict(
                    &sc.dict_bytes,
                    &sc.sym_slices,
                    &active_wide_syms,
                    SymWidth::U8,
                )
            } else if allow_u12 && (u12_est_total as f64) < (u16_est_total as f64) * 0.94 {
                build_final_dict(
                    &sc.dict_bytes,
                    &sc.sym_slices,
                    &active_wide_syms,
                    SymWidth::BitPacked { bit_width: 12 },
                )
            } else {
                let width = if config.use_bitpacked_codes() {
                    let n = active_wide_syms.len().max(2);
                    let bw = (u32::BITS - (n as u32 - 1).leading_zeros()) as u8;
                    if bw < 16 {
                        SymWidth::BitPacked { bit_width: bw }
                    } else {
                        SymWidth::U16
                    }
                } else {
                    SymWidth::U16
                };
                build_final_dict(&sc.dict_bytes, &sc.sym_slices, &active_wide_syms, width)
            }
        })
    }

    /// Build a **Homomorphic Compressed-Symbol Shift-And NFA** for exact compressed-domain `CONTAINS(needle)`.
    #[must_use]
    pub fn build_nfa_filter(&self, needle: &[u8]) -> NfaFilter {
        let cap = self.cap_mask + 1;
        let mut table = vec![0u64; cap];
        let pat = &needle[needle.len().saturating_sub(16)..];
        let m = pat.len();
        let is_exact = needle.len() <= 16;

        let mut char_mask = [0u32; 256];
        for (j, &b) in pat.iter().enumerate() {
            char_mask[usize::from(b)] |= 1u32 << j;
        }
        let state_mask = if m <= 1 { 0 } else { (1u32 << (m - 1)) - 1 };
        let match_bit = if m == 0 { 0 } else { 1u32 << (m - 1) };

        if m == 0 {
            return NfaFilter {
                table,
                cap_mask: self.cap_mask,
                char_mask,
                pat_len: 0,
                state_mask,
                match_bit,
                is_exact: true,
            };
        }

        for s in 0..self.n_syms {
            let off = self.offsets[s] as usize;
            let l = usize::from(self.lens[s]);
            let phrase = &self.bytes[off..off + l];

            let hit_inside: u64 = u64::from(l >= m && phrase_contains(phrase, pat));

            let mut emit = 0u16;
            let mut finish_mask = 0u16;
            let mut cont_mask = 0u16;
            let mut shift = 0u8;

            if m > 1 {
                let max_k = (m - 1).min(l);
                for k in 0..max_k {
                    let plen = k + 1;
                    if phrase[l - plen..] == pat[..plen] {
                        emit |= 1u16 << k;
                    }
                }
                for p in 0..(m - 1) {
                    let rem = m - (p + 1);
                    if l >= rem && phrase[..rem] == pat[p + 1..m] {
                        finish_mask |= 1u16 << p;
                    }
                }
                if l < m - 1 {
                    for k in l..(m - 1) {
                        if phrase == &pat[k + 1 - l..k + 1] {
                            cont_mask |= 1u16 << k;
                        }
                    }
                    if cont_mask != 0 {
                        shift = l as u8;
                    }
                }
            }

            table[s] = u64::from(emit)
                | (u64::from(cont_mask) << 16)
                | (u64::from(finish_mask) << 32)
                | (u64::from(shift) << 48)
                | (hit_inside << 56);
        }

        NfaFilter {
            table,
            cap_mask: self.cap_mask,
            char_mask,
            pat_len: m,
            state_mask,
            match_bit,
            is_exact,
        }
    }

    /// Build 1-byte per-symbol state table for O(1) first-token `filter_starts_with(prefix)`:
    /// `0 = definite reject`, `1 = definite accept`, `2 = check remaining tokens`.
    #[must_use]
    pub fn build_prefix_state_table(&self, prefix: &[u8]) -> Vec<u8> {
        let cap = self.cap_mask + 1;
        let mut st = vec![0u8; cap];
        for s in 0..self.n_syms {
            let off = self.offsets[s] as usize;
            let l = usize::from(self.lens[s]);
            let phrase = &self.bytes[off..off + l];
            let c = l.min(prefix.len());
            if phrase[..c] != prefix[..c] {
                st[s] = 0;
            } else if l >= prefix.len() {
                st[s] = 1;
            } else {
                st[s] = 2;
            }
        }
        st
    }

    /// Build 1-byte per-symbol state table for O(1) first-token `filter_lt(bound)`:
    /// `0 = definite reject (>=)`, `1 = definite accept (<)`, `2 = tie (check remaining tokens)`.
    #[must_use]
    pub fn build_lt_state_table(&self, bound: &[u8]) -> Vec<u8> {
        let cap = self.cap_mask + 1;
        let mut st = vec![0u8; cap];
        for s in 0..self.n_syms {
            let off = self.offsets[s] as usize;
            let l = usize::from(self.lens[s]);
            let phrase = &self.bytes[off..off + l];
            let c = l.min(bound.len());
            match phrase[..c].cmp(&bound[..c]) {
                Ordering::Less => st[s] = 1,
                Ordering::Greater => st[s] = 0,
                Ordering::Equal => {
                    if l >= bound.len() {
                        st[s] = 0;
                    } else {
                        st[s] = 2;
                    }
                }
            }
        }
        st
    }

    // ============================================================================================
    // POWER-OF-2 PADDED ZERO-BOUNDS-CHECK `fearless_simd` & BRANCHLESS RA DECODERS!
    // ============================================================================================

    /// Ultra-fast branchless single-row random-access decode into pre-allocated `dst`
    /// (caller ensures `dst.len() >= rlen + 32`). ZERO branches inside the symbol loop!
    /// For `U8`, `U12`, `U16`, `comp` is self-delimited so `rlen` is unused!
    #[inline(always)]
    pub fn decode_ra_slice(&self, comp: &[u8], rlen: usize, dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        match self.width {
            SymWidth::U8 => {
                if let Ok(lens) = <&[u8; 256]>::try_from(&self.lens_pad[..256]) {
                    if self.is_stride16() {
                        if let Ok(tbl) = <&[[u8; 16]; 256]>::try_from(&self.table16[..256]) {
                            for &c in comp {
                                let idx = usize::from(c);
                                dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                                pos += usize::from(lens[idx]);
                            }
                            return pos;
                        }
                    } else if let Ok(tbl) = <&[[u8; 32]; 256]>::try_from(&self.table32[..256]) {
                        for &c in comp {
                            let idx = usize::from(c);
                            dst[pos..pos + 32].copy_from_slice(&tbl[idx]);
                            pos += usize::from(lens[idx]);
                        }
                        return pos;
                    }
                }
            }
            SymWidth::U16 => {
                let mask = self.cap_mask;
                let lens = &self.lens_pad;
                if self.is_stride16() {
                    let tbl = &self.table16;
                    for pair in comp.as_chunks::<2>().0 {
                        let idx = (u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask;
                        dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                } else {
                    let tbl = &self.table32;
                    for pair in comp.as_chunks::<2>().0 {
                        let idx = (u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask;
                        dst[pos..pos + 32].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                let mask = self.cap_mask;
                let lens = &self.lens_pad;
                let (triples, rem) = comp.as_chunks::<3>();
                if self.is_stride16() {
                    let tbl = &self.table16;
                    for ch in triples {
                        let b0 = usize::from(ch[0]);
                        let b1 = usize::from(ch[1]);
                        let b2 = usize::from(ch[2]);
                        let c0 = (b0 | ((b1 & 0x0F) << 8)) & mask;
                        let c1 = ((b1 >> 4) | (b2 << 4)) & mask;
                        dst[pos..pos + 16].copy_from_slice(&tbl[c0]);
                        pos += usize::from(lens[c0]);
                        dst[pos..pos + 16].copy_from_slice(&tbl[c1]);
                        pos += usize::from(lens[c1]);
                    }
                    if rem.len() >= 2 {
                        let c0 = (usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8)) & mask;
                        dst[pos..pos + 16].copy_from_slice(&tbl[c0]);
                        pos += usize::from(lens[c0]);
                    }
                } else {
                    let tbl = &self.table32;
                    for ch in triples {
                        let b0 = usize::from(ch[0]);
                        let b1 = usize::from(ch[1]);
                        let b2 = usize::from(ch[2]);
                        let c0 = (b0 | ((b1 & 0x0F) << 8)) & mask;
                        let c1 = ((b1 >> 4) | (b2 << 4)) & mask;
                        dst[pos..pos + 32].copy_from_slice(&tbl[c0]);
                        pos += usize::from(lens[c0]);
                        dst[pos..pos + 32].copy_from_slice(&tbl[c1]);
                        pos += usize::from(lens[c1]);
                    }
                    if rem.len() >= 2 {
                        let c0 = (usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8)) & mask;
                        dst[pos..pos + 32].copy_from_slice(&tbl[c0]);
                        pos += usize::from(lens[c0]);
                    }
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let cap_mask = self.cap_mask;
                let lens = &self.lens_pad;
                let bw = usize::from(bit_width);
                let bmask = (1u64 << bw) - 1;
                let mut bi = 0usize;
                let mut bit_buf = 0u64;
                let mut bits = 0usize;
                if self.is_stride16() {
                    let tbl = &self.table16;
                    while pos < rlen {
                        while bits < bw && bi < comp.len() {
                            bit_buf |= u64::from(comp[bi]) << bits;
                            bits += 8;
                            bi += 1;
                        }
                        let idx = ((bit_buf & bmask) as usize) & cap_mask;
                        bit_buf >>= bw;
                        bits -= bw;
                        dst[pos..pos + 16].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                } else {
                    let tbl = &self.table32;
                    while pos < rlen {
                        while bits < bw && bi < comp.len() {
                            bit_buf |= u64::from(comp[bi]) << bits;
                            bits += 8;
                            bi += 1;
                        }
                        let idx = ((bit_buf & bmask) as usize) & cap_mask;
                        bit_buf >>= bw;
                        bits -= bw;
                        dst[pos..pos + 32].copy_from_slice(&tbl[idx]);
                        pos += usize::from(lens[idx]);
                    }
                }
            }
        }
        pos
    }

    /// Single-stream `Sym8` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub fn decode_u8_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mut pos = 0usize;
        let Ok(lens): Result<&[u8; 256], _> = self.lens_pad[..256].try_into() else {
            return 0;
        };
        if self.is_stride16() {
            let Ok(tbl): Result<&[[u8; 16]; 256], _> = self.table16[..256].try_into() else {
                return 0;
            };
            for &c in comp {
                let idx = usize::from(c);
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let Ok(tbl): Result<&[[u8; 32]; 256], _> = self.table32[..256].try_into() else {
                return 0;
            };
            for &c in comp {
                let idx = usize::from(c);
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// Single-stream `Sym16Wide` SIMD decode into `dst` (caller ensures `dst` has >= 32B tail padding).
    #[inline(always)]
    pub fn decode_u16_single<S: Simd>(&self, simd: S, comp: &[u8], dst: &mut [u8]) -> usize {
        let mask = self.cap_mask;
        let lens = &self.lens_pad;
        let mut pos = 0usize;
        if self.is_stride16() {
            let tbl = &self.table16;
            for pair in comp.as_chunks::<2>().0 {
                let idx = (u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask;
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let tbl = &self.table32;
            for pair in comp.as_chunks::<2>().0 {
                let idx = (u16::from_le_bytes([pair[0], pair[1]]) as usize) & mask;
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// Single-stream `BitPacked` SIMD decode into `dst` (branchless 3B->2-code path for `bit_width == 12`!).
    #[inline(always)]
    pub fn decode_bitpacked_single<S: Simd>(
        &self,
        simd: S,
        comp: &[u8],
        bit_width: u8,
        decoded_len: usize,
        dst: &mut [u8],
    ) -> usize {
        if bit_width == 12 {
            let cap_mask = self.cap_mask;
            let lens = &self.lens_pad;
            let mut pos = 0usize;
            let (triples, rem) = comp.as_chunks::<3>();
            if self.is_stride16() {
                let tbl = &self.table16;
                for ch in triples {
                    let b0 = usize::from(ch[0]);
                    let b1 = usize::from(ch[1]);
                    let b2 = usize::from(ch[2]);
                    let c0 = (b0 | ((b1 & 0x0F) << 8)) & cap_mask;
                    let c1 = ((b1 >> 4) | (b2 << 4)) & cap_mask;
                    u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c0]);
                    u8x16::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c1]);
                }
                if rem.len() >= 2 {
                    let c0 = (usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8)) & cap_mask;
                    u8x16::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 16]);
                    pos += usize::from(lens[c0]);
                }
            } else {
                let tbl = &self.table32;
                for ch in triples {
                    let b0 = usize::from(ch[0]);
                    let b1 = usize::from(ch[1]);
                    let b2 = usize::from(ch[2]);
                    let c0 = (b0 | ((b1 & 0x0F) << 8)) & cap_mask;
                    let c1 = ((b1 >> 4) | (b2 << 4)) & cap_mask;
                    u8x32::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 32]);
                    pos += usize::from(lens[c0]);
                    u8x32::from_slice(simd, &tbl[c1]).store_slice(&mut dst[pos..pos + 32]);
                    pos += usize::from(lens[c1]);
                }
                if rem.len() >= 2 {
                    let c0 = (usize::from(rem[0]) | ((usize::from(rem[1]) & 0x0F) << 8)) & cap_mask;
                    u8x32::from_slice(simd, &tbl[c0]).store_slice(&mut dst[pos..pos + 32]);
                    pos += usize::from(lens[c0]);
                }
            }
            return pos;
        }

        let cap_mask = self.cap_mask;
        let lens = &self.lens_pad;
        let bw = usize::from(bit_width);
        let mask = (1u64 << bw) - 1;
        let mut pos = 0usize;
        let mut bi = 0usize;
        let mut bit_buf = 0u64;
        let mut bits = 0usize;
        if self.is_stride16() {
            let tbl = &self.table16;
            while pos < decoded_len {
                while bits < bw && bi < comp.len() {
                    bit_buf |= u64::from(comp[bi]) << bits;
                    bits += 8;
                    bi += 1;
                }
                let idx = ((bit_buf & mask) as usize) & cap_mask;
                bit_buf >>= bw;
                bits -= bw;
                u8x16::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 16]);
                pos += usize::from(lens[idx]);
            }
        } else {
            let tbl = &self.table32;
            while pos < decoded_len {
                while bits < bw && bi < comp.len() {
                    bit_buf |= u64::from(comp[bi]) << bits;
                    bits += 8;
                    bi += 1;
                }
                let idx = ((bit_buf & mask) as usize) & cap_mask;
                bit_buf >>= bw;
                bits -= bw;
                u8x32::from_slice(simd, &tbl[idx]).store_slice(&mut dst[pos..pos + 32]);
                pos += usize::from(lens[idx]);
            }
        }
        pos
    }

    /// **4-QUARTER ZERO-BOUNDS-CHECK `fearless_simd` DECODER** for `Sym8`!
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn decode_4quarter_u8<S: Simd>(
        &self,
        simd: S,
        c0: &[u8],
        q0: &mut [u8],
        c1: &[u8],
        q1: &mut [u8],
        c2: &[u8],
        q2: &mut [u8],
        c3: &[u8],
        q3: &mut [u8],
    ) {
        let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        if q0.len() >= 32 && q1.len() >= 32 && q2.len() >= 32 && q3.len() >= 32 {
            let lim0 = q0.len() - 32;
            let lim1 = q1.len() - 32;
            let lim2 = q2.len() - 32;
            let lim3 = q3.len() - 32;
            if let Ok(lens) = <&[u8; 256]>::try_from(&self.lens_pad[..256]) {
                if self.is_stride16() {
                    if let Ok(tbl) = <&[[u8; 16]; 256]>::try_from(&self.table16[..256]) {
                        while i0 < c0.len()
                            && i1 < c1.len()
                            && i2 < c2.len()
                            && i3 < c3.len()
                            && p0 <= lim0
                            && p1 <= lim1
                            && p2 <= lim2
                            && p3 <= lim3
                        {
                            let x0 = usize::from(c0[i0]);
                            let x1 = usize::from(c1[i1]);
                            let x2 = usize::from(c2[i2]);
                            let x3 = usize::from(c3[i3]);
                            u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                            u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                            u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                            u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                            p0 += usize::from(lens[x0]);
                            p1 += usize::from(lens[x1]);
                            p2 += usize::from(lens[x2]);
                            p3 += usize::from(lens[x3]);
                            i0 += 1;
                            i1 += 1;
                            i2 += 1;
                            i3 += 1;
                        }
                    }
                } else if let Ok(tbl) = <&[[u8; 32]; 256]>::try_from(&self.table32[..256]) {
                    while i0 < c0.len()
                        && i1 < c1.len()
                        && i2 < c2.len()
                        && i3 < c3.len()
                        && p0 <= lim0
                        && p1 <= lim1
                        && p2 <= lim2
                        && p3 <= lim3
                    {
                        let x0 = usize::from(c0[i0]);
                        let x1 = usize::from(c1[i1]);
                        let x2 = usize::from(c2[i2]);
                        let x3 = usize::from(c3[i3]);
                        u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                        u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                        u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                        u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                        p0 += usize::from(lens[x0]);
                        p1 += usize::from(lens[x1]);
                        p2 += usize::from(lens[x2]);
                        p3 += usize::from(lens[x3]);
                        i0 += 1;
                        i1 += 1;
                        i2 += 1;
                        i3 += 1;
                    }
                }
            }
        }
        self.finish_u8_safe(&c0[i0..], q0, p0);
        self.finish_u8_safe(&c1[i1..], q1, p1);
        self.finish_u8_safe(&c2[i2..], q2, p2);
        self.finish_u8_safe(&c3[i3..], q3, p3);
    }

    /// **4-QUARTER ZERO-BOUNDS-CHECK `fearless_simd` DECODER** for `Sym16Wide`!
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn decode_4quarter_u16<S: Simd>(
        &self,
        simd: S,
        c0: &[u8],
        q0: &mut [u8],
        c1: &[u8],
        q1: &mut [u8],
        c2: &[u8],
        q2: &mut [u8],
        c3: &[u8],
        q3: &mut [u8],
    ) {
        let (mut i0, mut i1, mut i2, mut i3) = (0usize, 0usize, 0usize, 0usize);
        let (mut p0, mut p1, mut p2, mut p3) = (0usize, 0usize, 0usize, 0usize);

        if q0.len() >= 32 && q1.len() >= 32 && q2.len() >= 32 && q3.len() >= 32 {
            let lim0 = q0.len() - 32;
            let lim1 = q1.len() - 32;
            let lim2 = q2.len() - 32;
            let lim3 = q3.len() - 32;
            let mask = self.cap_mask;
            let lens = &self.lens_pad;

            if self.is_stride16() {
                let tbl = &self.table16;
                while i0 + 1 < c0.len()
                    && i1 + 1 < c1.len()
                    && i2 + 1 < c2.len()
                    && i3 + 1 < c3.len()
                    && p0 <= lim0
                    && p1 <= lim1
                    && p2 <= lim2
                    && p3 <= lim3
                {
                    let x0 = (u16::from_le_bytes([c0[i0], c0[i0 + 1]]) as usize) & mask;
                    let x1 = (u16::from_le_bytes([c1[i1], c1[i1 + 1]]) as usize) & mask;
                    let x2 = (u16::from_le_bytes([c2[i2], c2[i2 + 1]]) as usize) & mask;
                    let x3 = (u16::from_le_bytes([c3[i3], c3[i3 + 1]]) as usize) & mask;
                    u8x16::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 16]);
                    u8x16::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 16]);
                    u8x16::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 16]);
                    u8x16::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 16]);
                    p0 += usize::from(lens[x0]);
                    p1 += usize::from(lens[x1]);
                    p2 += usize::from(lens[x2]);
                    p3 += usize::from(lens[x3]);
                    i0 += 2;
                    i1 += 2;
                    i2 += 2;
                    i3 += 2;
                }
            } else {
                let tbl = &self.table32;
                while i0 + 1 < c0.len()
                    && i1 + 1 < c1.len()
                    && i2 + 1 < c2.len()
                    && i3 + 1 < c3.len()
                    && p0 <= lim0
                    && p1 <= lim1
                    && p2 <= lim2
                    && p3 <= lim3
                {
                    let x0 = (u16::from_le_bytes([c0[i0], c0[i0 + 1]]) as usize) & mask;
                    let x1 = (u16::from_le_bytes([c1[i1], c1[i1 + 1]]) as usize) & mask;
                    let x2 = (u16::from_le_bytes([c2[i2], c2[i2 + 1]]) as usize) & mask;
                    let x3 = (u16::from_le_bytes([c3[i3], c3[i3 + 1]]) as usize) & mask;
                    u8x32::from_slice(simd, &tbl[x0]).store_slice(&mut q0[p0..p0 + 32]);
                    u8x32::from_slice(simd, &tbl[x1]).store_slice(&mut q1[p1..p1 + 32]);
                    u8x32::from_slice(simd, &tbl[x2]).store_slice(&mut q2[p2..p2 + 32]);
                    u8x32::from_slice(simd, &tbl[x3]).store_slice(&mut q3[p3..p3 + 32]);
                    p0 += usize::from(lens[x0]);
                    p1 += usize::from(lens[x1]);
                    p2 += usize::from(lens[x2]);
                    p3 += usize::from(lens[x3]);
                    i0 += 2;
                    i1 += 2;
                    i2 += 2;
                    i3 += 2;
                }
            }
        }
        self.finish_u16_safe(&c0[i0..], q0, p0);
        self.finish_u16_safe(&c1[i1..], q1, p1);
        self.finish_u16_safe(&c2[i2..], q2, p2);
        self.finish_u16_safe(&c3[i3..], q3, p3);
    }

    #[inline(always)]
    pub fn finish_u8_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for &c in comp {
            let idx = usize::from(c);
            let off = self.offsets[idx] as usize;
            let len = usize::from(self.lens[idx]);
            dst[pos..pos + len].copy_from_slice(&self.bytes[off..off + len]);
            pos += len;
        }
    }

    #[inline(always)]
    pub fn finish_u16_safe(&self, comp: &[u8], dst: &mut [u8], mut pos: usize) {
        for pair in comp.as_chunks::<2>().0 {
            let idx = u16::from_le_bytes([pair[0], pair[1]]) as usize;
            let off = self.offsets[idx] as usize;
            let len = usize::from(self.lens[idx]);
            dst[pos..pos + len].copy_from_slice(&self.bytes[off..off + len]);
            pos += len;
        }
    }
}

#[inline(always)]
fn debit_pair(keys: &[u32], vals: &mut [u32], mask: usize, a: u16, b: u16, amount: u32) {
    let key2 = (u32::from(a) << 16) | u32::from(b);
    let mut h = (key2.wrapping_mul(0x9E37_79B1) >> 17) as usize & mask;
    for _ in 0..10 {
        let cur = keys[h];
        if cur == key2 {
            vals[h] = vals[h].saturating_sub(amount);
            return;
        }
        if cur == u32::MAX {
            return;
        }
        h = (h + 1) & mask;
    }
}

impl SymEncoder {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            width: SymWidth::U8,
            bytes: Vec::new(),
            offsets: Vec::new(),
            single: [0; 256],
            short2: Short2Map::empty(),
            short2_entries: Vec::new(),
            bkt_nonempty: vec![0u64],
            hash3: Vec::new(),
            ovf_span: Vec::new(),
            overflow: Vec::new(),
            hash_mask: 0,
            hash_shift: 24,
        }
    }

    #[inline]
    #[must_use]
    pub fn covers_all_bytes(&self, src: &[u8]) -> bool {
        src.iter().all(|&b| self.single[usize::from(b)] != u16::MAX)
    }

    /// Encode `src` into `out` (clears `out` first).
    #[inline]
    pub fn encode(&self, src: &[u8], effort: u8, out: &mut Vec<u8>) {
        out.clear();
        self.encode_append(src, effort, out);
    }

    /// Encode `src` and append compressed bytes directly into `out` (ZERO temp buffer copy!).
    #[inline]
    pub fn encode_append(&self, src: &[u8], effort: u8, out: &mut Vec<u8>) {
        if src.is_empty() {
            return;
        }
        match self.width {
            SymWidth::U8 => {
                if effort >= 2 && src.len() <= 2048 {
                    self.encode_dp_u8_append(src, out);
                } else {
                    self.encode_u8_append(src, out);
                }
            }
            SymWidth::U16 => {
                if effort >= 2 && src.len() <= 2048 {
                    self.encode_dp_u16_append(src, out);
                } else {
                    self.encode_u16_append(src, out);
                }
            }
            SymWidth::BitPacked { bit_width: 12 } => {
                if effort >= 2 && src.len() <= 2048 {
                    let mut codes = Vec::with_capacity(src.len() / 2 + 4);
                    self.collect_dp_codes(src, &mut codes);
                    pack_codes_12_append(&codes, out);
                } else {
                    self.encode_u12_append(src, out);
                }
            }
            SymWidth::BitPacked { bit_width } => {
                let mut codes = Vec::with_capacity(src.len() / 2 + 4);
                if effort >= 2 && src.len() <= 2048 {
                    self.collect_dp_codes(src, &mut codes);
                } else {
                    self.collect_greedy_codes(src, &mut codes);
                }
                pack_codes_bitwidth_append(&codes, bit_width, out);
            }
        }
    }

    #[inline(never)]
    fn match_overflow_fast8(
        &self,
        bkt: usize,
        w: u64,
        src: &[u8],
        pos: usize,
        rem: usize,
    ) -> Option<(usize, u16)> {
        let (os, oc) = self.ovf_span[bkt];
        for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
            let l = usize::from(slot.len);
            if l <= 8 {
                if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            } else if l <= rem && w == slot.word {
                let off = slot.off as usize;
                if self.bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                    return Some((l, slot.code));
                }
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

    /// Batch-encode all rows of a uniform `Sym` block using the thread-local 1-load direct `[u16; 65536]`
    /// 2-byte LUT (zero heap alloc, 0.5 us sparse setup/teardown) + L1d `bkt_nonempty` filter + 2-token unrolled U12!
    pub fn encode_rows_uniform(
        &self,
        rows: &[&[u8]],
        effort: u8,
        row_payload_offsets: &mut Vec<u32>,
        payload: &mut Vec<u8>,
    ) {
        if effort >= 2 || matches!(self.width, SymWidth::BitPacked { bit_width } if bit_width != 12)
        {
            for &res in rows {
                row_payload_offsets.push(payload.len() as u32);
                if !res.is_empty() {
                    self.encode_append(res, effort, payload);
                }
            }
            row_payload_offsets.push(payload.len() as u32);
            return;
        }

        ENC_SHORT2.with(|cell| {
            let mut lut_guard = cell.borrow_mut();
            let lut: &mut [u16] = &mut lut_guard;
            for &(k, code) in &self.short2_entries {
                lut[usize::from(k)] = code;
            }

            match self.width {
                SymWidth::U8 => {
                    for &src in rows {
                        row_payload_offsets.push(payload.len() as u32);
                        let n = src.len();
                        let mut pos = 0usize;
                        while pos + 8 <= n {
                            let (len, code) = self.match_fast8_lut(src, pos, lut);
                            payload.push(code as u8);
                            pos += len;
                        }
                        while pos < n {
                            let (len, code) = self.match_tail_lut(src, pos, lut);
                            payload.push(code as u8);
                            pos += len;
                        }
                    }
                }
                SymWidth::U16 => {
                    for &src in rows {
                        row_payload_offsets.push(payload.len() as u32);
                        let n = src.len();
                        let mut pos = 0usize;
                        while pos + 8 <= n {
                            let (len, code) = self.match_fast8_lut(src, pos, lut);
                            payload.extend_from_slice(&code.to_le_bytes());
                            pos += len;
                        }
                        while pos < n {
                            let (len, code) = self.match_tail_lut(src, pos, lut);
                            payload.extend_from_slice(&code.to_le_bytes());
                            pos += len;
                        }
                    }
                }
                SymWidth::BitPacked { bit_width: 12 } => {
                    for &src in rows {
                        row_payload_offsets.push(payload.len() as u32);
                        let n = src.len();
                        let mut pos = 0usize;
                        let mut pending: u16 = u16::MAX;
                        while pos + 8 <= n {
                            let (l0, c0) = self.match_fast8_lut(src, pos, lut);
                            pos += l0;
                            if pos + 8 <= n {
                                let (l1, c1) = self.match_fast8_lut(src, pos, lut);
                                pos += l1;
                                payload.extend_from_slice(&[
                                    (c0 & 0xFF) as u8,
                                    (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8,
                                    (c1 >> 4) as u8,
                                ]);
                            } else {
                                pending = c0;
                                break;
                            }
                        }
                        while pos < n {
                            let (len, code) = self.match_tail_lut(src, pos, lut);
                            pos += len;
                            if pending == u16::MAX {
                                pending = code;
                            } else {
                                let c0 = pending;
                                let c1 = code;
                                payload.extend_from_slice(&[
                                    (c0 & 0xFF) as u8,
                                    (((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8,
                                    (c1 >> 4) as u8,
                                ]);
                                pending = u16::MAX;
                            }
                        }
                        if pending != u16::MAX {
                            payload.extend_from_slice(&[
                                (pending & 0xFF) as u8,
                                ((pending >> 8) & 0x0F) as u8,
                            ]);
                        }
                    }
                }
                SymWidth::BitPacked { .. } => {}
            }
            row_payload_offsets.push(payload.len() as u32);

            for &(k, _) in &self.short2_entries {
                lut[usize::from(k)] = u16::MAX;
            }
        });
    }

    /// O(1) L1d-bitmap-guarded Hash3 + direct 1-load `short2` LUT match (`pos + 8 <= src.len()`).
    #[inline(always)]
    fn match_fast8_lut(&self, src: &[u8], pos: usize, short2_lut: &[u16]) -> (usize, u16) {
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
        let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) != 0 {
            let rem = src.len() - pos;
            let slots = &self.hash3[bkt];
            for slot in slots {
                let l = usize::from(slot.len);
                if l == 0 {
                    break;
                }
                if l <= 8 {
                    if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                        return (l, slot.code);
                    }
                } else if l <= rem && w == slot.word {
                    let off = slot.off as usize;
                    if self.bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                        return (l, slot.code);
                    }
                }
            }
            if slots[3].has_ovf != 0
                && let Some(hit) = self.match_overflow_fast8(bkt, w, src, pos, rem)
            {
                return hit;
            }
        }
        let c2 = short2_lut[(w & 0xFFFF) as usize];
        if c2 != u16::MAX {
            return (2, c2);
        }
        (1, self.single[(w & 0xFF) as usize])
    }

    #[inline(always)]
    fn match_tail_lut(&self, src: &[u8], pos: usize, short2_lut: &[u16]) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 3 {
            let mut buf = [0u8; 8];
            buf[..rem].copy_from_slice(&src[pos..]);
            let w = u64::from_le_bytes(buf);
            let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
            if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) != 0 {
                let slots = &self.hash3[bkt];
                for slot in slots {
                    let l = usize::from(slot.len);
                    if l == 0 {
                        break;
                    }
                    if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                        return (l, slot.code);
                    }
                }
                if slots[3].has_ovf != 0
                    && let Some(hit) = self.match_overflow_tail(bkt, w, rem)
                {
                    return hit;
                }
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
        (1, self.single[usize::from(src[pos])])
    }

    /// O(1) Lossless 4-way cache-line Hash3 + L1d Short2 + Single match at `pos` when `pos + 8 <= src.len()`.
    #[inline(always)]
    fn match_fast8(&self, src: &[u8], pos: usize) -> (usize, u16) {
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
        let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
        if ((self.bkt_nonempty[bkt >> 6] >> (bkt & 63)) & 1) != 0 {
            let rem = src.len() - pos;
            let slots = &self.hash3[bkt];
            for slot in slots {
                let l = usize::from(slot.len);
                if l == 0 {
                    break;
                }
                if l <= 8 {
                    if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                        return (l, slot.code);
                    }
                } else if l <= rem && w == slot.word {
                    let off = slot.off as usize;
                    if self.bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                        return (l, slot.code);
                    }
                }
            }
            if slots[3].has_ovf != 0
                && let Some(hit) = self.match_overflow_fast8(bkt, w, src, pos, rem)
            {
                return hit;
            }
        }
        let c2 = self.short2.get((w & 0xFFFF) as u32);
        if c2 != u16::MAX {
            return (2, c2);
        }
        (1, self.single[(w & 0xFF) as usize])
    }

    /// O(1) Lossless tail match when `src.len() - pos < 8`.
    #[inline(always)]
    fn match_tail(&self, src: &[u8], pos: usize) -> (usize, u16) {
        let rem = src.len() - pos;
        if rem >= 3 {
            let mut buf = [0u8; 8];
            buf[..rem].copy_from_slice(&src[pos..]);
            let w = u64::from_le_bytes(buf);
            let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
            let slots = &self.hash3[bkt];
            for slot in slots {
                let l = usize::from(slot.len);
                if l == 0 {
                    break;
                }
                if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return (l, slot.code);
                }
            }
            if slots[3].has_ovf != 0
                && let Some(hit) = self.match_overflow_tail(bkt, w, rem)
            {
                return hit;
            }
            let c2 = self.short2.get((w & 0xFFFF) as u32);
            if c2 != u16::MAX {
                return (2, c2);
            }
        } else if rem == 2 {
            let key = u32::from(src[pos]) | (u32::from(src[pos + 1]) << 8);
            let c2 = self.short2.get(key);
            if c2 != u16::MAX {
                return (2, c2);
            }
        }
        (1, self.single[usize::from(src[pos])])
    }

    #[inline]
    pub fn encode_u8(&self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        self.encode_u8_append(src, out);
    }

    #[inline(always)]
    pub fn encode_u8_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            out.push(code as u8);
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            out.push(code as u8);
            pos += len;
        }
    }

    #[inline]
    pub fn encode_u16(&self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        self.encode_u16_append(src, out);
    }

    #[inline(always)]
    pub fn encode_u16_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            out.extend_from_slice(&code.to_le_bytes());
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            out.extend_from_slice(&code.to_le_bytes());
            pos += len;
        }
    }

    /// Direct-to-output 12-bit packing (2 codes -> 3 bytes, zero intermediate `Vec<u16>`!).
    #[inline(always)]
    pub fn encode_u12_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        let mut pos = 0usize;
        let mut pending: u16 = u16::MAX;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            pos += len;
            if pending == u16::MAX {
                pending = code;
            } else {
                let c0 = pending;
                let c1 = code;
                out.push((c0 & 0xFF) as u8);
                out.push((((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8);
                out.push((c1 >> 4) as u8);
                pending = u16::MAX;
            }
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            pos += len;
            if pending == u16::MAX {
                pending = code;
            } else {
                let c0 = pending;
                let c1 = code;
                out.push((c0 & 0xFF) as u8);
                out.push((((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8);
                out.push((c1 >> 4) as u8);
                pending = u16::MAX;
            }
        }
        if pending != u16::MAX {
            out.push((pending & 0xFF) as u8);
            out.push(((pending >> 8) & 0x0F) as u8);
        }
    }

    #[inline]
    fn collect_greedy_codes(&self, src: &[u8], codes: &mut Vec<u16>) {
        codes.clear();
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self.match_fast8(src, pos);
            codes.push(code);
            pos += len;
        }
        while pos < n {
            let (len, code) = self.match_tail(src, pos);
            codes.push(code);
            pos += len;
        }
    }

    fn collect_dp_codes(&self, src: &[u8], codes: &mut Vec<u16>) {
        codes.clear();
        let n = src.len();
        let mut dp = vec![u32::MAX / 2; n + 1];
        let mut choice: Vec<(u8, u16)> = vec![(1, 0); n];
        dp[n] = 0;

        for pos in (0..n).rev() {
            let mut best_cost = 1 + dp[pos + 1];
            let mut best_len = 1u8;
            let mut best_code = self.single[usize::from(src[pos])];

            let rem = n - pos;
            if rem >= 2 {
                let key = u32::from(src[pos]) | (u32::from(src[pos + 1]) << 8);
                let c2 = self.short2.get(key);
                if c2 != u16::MAX {
                    let cand = 1 + dp[pos + 2];
                    if cand < best_cost {
                        best_cost = cand;
                        best_len = 2;
                        best_code = c2;
                    }
                }
            }
            if rem >= 3 {
                let w = read_le_prefix8(&src[pos..n.min(pos + 8)]);
                let bkt = hash3_bucket((w & 0x00FF_FFFF) as u32, self.hash_shift, self.hash_mask);
                let slots = &self.hash3[bkt];
                for slot in slots {
                    let l = usize::from(slot.len);
                    if l == 0 {
                        break;
                    }
                    if l <= rem {
                        let matched = if l <= 8 {
                            ((w ^ slot.word) & LEN_MASK[l]) == 0
                        } else {
                            let off = slot.off as usize;
                            w == slot.word && self.bytes[off + 8..off + l] == src[pos + 8..pos + l]
                        };
                        if matched {
                            let cand = 1 + dp[pos + l];
                            if cand < best_cost {
                                best_cost = cand;
                                best_len = slot.len;
                                best_code = slot.code;
                            }
                        }
                    }
                }
                if slots[3].has_ovf != 0 {
                    let (os, oc) = self.ovf_span[bkt];
                    for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
                        let l = usize::from(slot.len);
                        if l <= rem {
                            let matched = if l <= 8 {
                                ((w ^ slot.word) & LEN_MASK[l]) == 0
                            } else {
                                let off = slot.off as usize;
                                w == slot.word
                                    && self.bytes[off + 8..off + l] == src[pos + 8..pos + l]
                            };
                            if matched {
                                let cand = 1 + dp[pos + l];
                                if cand < best_cost {
                                    best_cost = cand;
                                    best_len = slot.len;
                                    best_code = slot.code;
                                }
                            }
                        }
                    }
                }
            }
            dp[pos] = best_cost;
            choice[pos] = (best_len, best_code);
        }

        let mut pos = 0usize;
        while pos < n {
            let (len, code) = choice[pos];
            codes.push(code);
            pos += usize::from(len);
        }
    }

    fn encode_dp_u8_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut codes = Vec::with_capacity(src.len() / 2 + 4);
        self.collect_dp_codes(src, &mut codes);
        for c in codes {
            out.push(c as u8);
        }
    }

    fn encode_dp_u16_append(&self, src: &[u8], out: &mut Vec<u8>) {
        let mut codes = Vec::with_capacity(src.len() / 2 + 4);
        self.collect_dp_codes(src, &mut codes);
        for c in codes {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

fn pack_codes_12_append(codes: &[u16], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i + 1 < codes.len() {
        let c0 = codes[i];
        let c1 = codes[i + 1];
        out.push((c0 & 0xFF) as u8);
        out.push((((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)) as u8);
        out.push((c1 >> 4) as u8);
        i += 2;
    }
    if i < codes.len() {
        let c0 = codes[i];
        out.push((c0 & 0xFF) as u8);
        out.push(((c0 >> 8) & 0x0F) as u8);
    }
}

fn pack_codes_bitwidth_append(codes: &[u16], bit_width: u8, out: &mut Vec<u8>) {
    let bw = usize::from(bit_width);
    let mut bit_buf = 0u64;
    let mut bits = 0usize;
    for &c in codes {
        bit_buf |= u64::from(c) << bits;
        bits += bw;
        while bits >= 8 {
            out.push((bit_buf & 0xFF) as u8);
            bit_buf >>= 8;
            bits -= 8;
        }
    }
    if bits > 0 {
        out.push((bit_buf & 0xFF) as u8);
    }
}

fn build_final_dict(
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    selected: &[usize],
    width: SymWidth,
) -> (SymDict, SymEncoder) {
    let n_syms = selected.len();
    let mut bytes = Vec::with_capacity(n_syms * 10 + 32);
    let mut offsets = Vec::with_capacity(n_syms);
    let mut lens = Vec::with_capacity(n_syms);
    let mut max_len = 0u8;
    let mut single = [u16::MAX; 256];
    let mut short2_entries: Vec<(u16, u16)> = Vec::with_capacity(n_syms.min(512));
    let mut long_syms: Vec<(u8, u16, usize)> = Vec::with_capacity(n_syms);

    for (new_id, &old_idx) in selected.iter().enumerate() {
        let (o, l) = sym_slices[old_idx];
        let off = bytes.len();
        bytes.extend_from_slice(&dict_bytes[o..o + l]);
        offsets.push(off as u32);
        lens.push(l as u8);
        if (l as u8) > max_len {
            max_len = l as u8;
        }
        if l == 1 {
            single[usize::from(dict_bytes[o])] = new_id as u16;
        } else if l == 2 {
            let key = u16::from(dict_bytes[o]) | (u16::from(dict_bytes[o + 1]) << 8);
            short2_entries.push((key, new_id as u16));
        } else if l >= 3 {
            long_syms.push((l as u8, new_id as u16, off));
        }
    }

    let (lens_pad, meta, table16, table32, cap_mask) =
        build_padded_tables(&bytes, &offsets, &lens, max_len);
    bytes.resize(bytes.len() + 32, 0);

    let short2 = Short2Map::build(&short2_entries);

    // Sparse L1d-bitmap-guarded 4-way cache-line Hash3 table (+ lossless overflow):
    // 512 buckets for U8 (64B bitmap), 2048 for <=1024 (256B bitmap), 4096 for <=4096 (512B bitmap)!
    let n_buckets: usize = if n_syms <= 256 {
        512
    } else if n_syms <= 1024 {
        2048
    } else {
        4096
    };
    let hash_mask = n_buckets - 1;
    let hash_shift = 32 - n_buckets.trailing_zeros();
    let mut bkt_nonempty = vec![0u64; n_buckets >> 6];
    let mut hash3 = vec![[HashSlot::default(); 4]; n_buckets];
    let mut ovf_span = vec![(0u16, 0u16); n_buckets];
    let mut ovf_pending: Vec<(u16, HashSlot)> = Vec::new();

    long_syms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    for (len_u8, code, off) in long_syms {
        let len = usize::from(len_u8);
        let word = read_le_prefix8(&bytes[off..off + len]);
        let bkt = hash3_bucket((word & 0x00FF_FFFF) as u32, hash_shift, hash_mask);
        bkt_nonempty[bkt >> 6] |= 1u64 << (bkt & 63);
        let entry = HashSlot {
            word,
            off: off as u32,
            code,
            len: len_u8,
            has_ovf: 0,
        };
        let mut placed = false;
        for slot in &mut hash3[bkt] {
            if slot.len == 0 {
                *slot = entry;
                placed = true;
                break;
            }
        }
        if !placed {
            ovf_pending.push((bkt as u16, entry));
        }
    }

    let mut overflow = Vec::with_capacity(ovf_pending.len());
    if !ovf_pending.is_empty() {
        ovf_pending.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len.cmp(&a.1.len)));
        let mut i = 0usize;
        while i < ovf_pending.len() {
            let bkt = ovf_pending[i].0 as usize;
            let start = overflow.len();
            while i < ovf_pending.len() && ovf_pending[i].0 as usize == bkt {
                overflow.push(ovf_pending[i].1);
                i += 1;
            }
            let count = overflow.len() - start;
            ovf_span[bkt] = (start as u16, count as u16);
            hash3[bkt][3].has_ovf = 1;
        }
    }

    let enc = SymEncoder {
        width,
        bytes: bytes.clone(),
        offsets: offsets.clone(),
        single,
        short2,
        short2_entries,
        bkt_nonempty,
        hash3,
        ovf_span,
        overflow,
        hash_mask,
        hash_shift,
    };
    let dict = SymDict {
        width,
        bytes,
        offsets,
        lens,
        lens_pad,
        meta,
        table16,
        table32,
        cap_mask,
        n_syms,
        max_len,
    };
    (dict, enc)
}

#[inline]
fn phrase_contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.len() > hay.len() {
        return false;
    }
    if needle.len() == 1 {
        return hay.contains(&needle[0]);
    }
    let first = needle[0];
    let last = needle[needle.len() - 1];
    let max_i = hay.len() - needle.len();
    for i in 0..=max_i {
        if hay[i] == first
            && hay[i + needle.len() - 1] == last
            && hay[i..i + needle.len()] == *needle
        {
            return true;
        }
    }
    false
}
