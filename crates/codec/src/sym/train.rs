//! OptFSST-inspired multi-round symbol dictionary trainer.
//!
//! Uses a thread-local zero-alloc [`TrainScratch`] workspace, flat phrase deduplication,
//! pair + triple (`count3`) frequency counting, conflict-aware pruning with lazy max-heap
//! revalidation, and out-of-sample total wire-byte gating to pick `U8` vs `U12` vs `U16`.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use super::encode::{Short2Map, SymEncoder};
use super::{
    HashSlot, LEN_MASK, MAX_SYMS, SymDict, SymWidth, build_padded_tables, coprime_stride,
    hash3_bucket, read_le_prefix8,
};
use crate::config::CodecConfig;

const HT2_SIZE: usize = 32_768;
const HT2_MASK: usize = HT2_SIZE - 1;
const HT3_SIZE: usize = 32_768;
const HT3_MASK: usize = HT3_SIZE - 1;

thread_local! {
    static TRAIN_SCRATCH: RefCell<TrainScratch> = RefCell::new(TrainScratch::new());
}

#[inline(always)]
fn fnv64_parts(parts: &[&[u8]]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for part in parts {
        for &b in *part {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
    }
    h | 1
}

/// Open-addressed deduplication set of byte slices stored inside `(dict_bytes, sym_slices)`.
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
            touched: Vec::with_capacity(MAX_SYMS),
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

/// Reusable sparse-cleared lossless O(1) Hash3 (+ overflow) + Short2 training index.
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
            long_syms: Vec::with_capacity(MAX_SYMS),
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
        self.long_syms.sort_unstable_by_key(|a| Reverse(a.0));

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
            if let Some((len, code)) = self.match_hash3_fast8(w, src, pos, rem, dict_bytes) {
                out.push(code);
                pos += len;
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
                let w = read_le_prefix8(&src[pos..n]);
                if let Some((len, code)) = self.match_hash3_tail(w, rem) {
                    out.push(code);
                    pos += len;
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

    #[inline(always)]
    fn match_hash3_fast8(
        &self,
        w: u64,
        src: &[u8],
        pos: usize,
        rem: usize,
        dict_bytes: &[u8],
    ) -> Option<(usize, u16)> {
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
            if l <= 8 {
                if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            } else if l <= rem && w == slot.word {
                let off = slot.off as usize;
                if dict_bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                    return Some((l, slot.code));
                }
            }
        }
        if slots[3].has_ovf != 0 {
            let (os, oc) = self.ovf_span[bkt];
            for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
                let l = usize::from(slot.len);
                if l <= 8 {
                    if ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                        return Some((l, slot.code));
                    }
                } else if l <= rem && w == slot.word {
                    let off = slot.off as usize;
                    if dict_bytes[off + 8..off + l] == src[pos + 8..pos + l] {
                        return Some((l, slot.code));
                    }
                }
            }
        }
        None
    }

    #[inline(always)]
    fn match_hash3_tail(&self, w: u64, rem: usize) -> Option<(usize, u16)> {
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
            let (os, oc) = self.ovf_span[bkt];
            for slot in &self.overflow[usize::from(os)..usize::from(os) + usize::from(oc)] {
                let l = usize::from(slot.len);
                if l <= rem && ((w ^ slot.word) & LEN_MASK[l]) == 0 {
                    return Some((l, slot.code));
                }
            }
        }
        None
    }
}

/// Candidate kind for OptFSST conflict-aware pruning max-heap.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CandKind {
    Single(u16),
    Pair(u16, u16, u32),
    Triple(u16, u16, u16, u32),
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

/// Thread-local reusable training workspace eliminating per-block heap allocations during training.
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
            touched2: Vec::with_capacity(MAX_SYMS),
            ht3_keys: vec![u64::MAX; HT3_SIZE],
            ht3_vals: vec![0u32; HT3_SIZE],
            touched3: Vec::with_capacity(MAX_SYMS),
            dedup: FlatPhraseSet::new(16_384),
            dict_bytes: Vec::with_capacity(48_000),
            sym_slices: Vec::with_capacity(MAX_SYMS),
            next_bytes: Vec::with_capacity(48_000),
            next_slices: Vec::with_capacity(MAX_SYMS),
            tok_buf: Vec::with_capacity(2048),
            c1: Vec::with_capacity(MAX_SYMS),
            usage: Vec::with_capacity(MAX_SYMS),
            heap: BinaryHeap::with_capacity(8192),
        }
    }

    fn reset_counts(&mut self, sym_count: usize) {
        self.c1.clear();
        self.c1.resize(sym_count, 0);
        for &slot in &self.touched2 {
            self.ht2_keys[slot] = u32::MAX;
            self.ht2_vals[slot] = 0;
        }
        self.touched2.clear();
        for &slot in &self.touched3 {
            self.ht3_keys[slot] = u64::MAX;
            self.ht3_vals[slot] = 0;
        }
        self.touched3.clear();
    }
}

impl SymDict {
    /// Train the optimal zero-escape dictionary (`U8` vs `U12` vs `U16`) using OptFSST-inspired
    /// generation training (triples `count3` + conflict-aware pruning + dict-cost gating).
    #[must_use]
    pub(crate) fn train(rows: &[&[u8]], config: &CodecConfig) -> (Self, SymEncoder) {
        let (total_raw, present) = scan_present_bytes(rows);
        if total_raw == 0 {
            return (Self::empty(), SymEncoder::empty());
        }
        let distinct_bytes: usize = present.iter().map(|m| m.count_ones() as usize).sum();
        let (samples, sample_bytes) =
            collect_training_sample(rows, total_raw, config.encode_effort);
        let scale = (total_raw as f64) / (sample_bytes.max(1) as f64);

        let max_phrase_len = config.max_phrase_len();
        let rounds = match config.encode_effort {
            0 | 1 => 3usize,
            _ => 5usize,
        };
        let enable_triples = config.encode_effort >= 1;
        let cfg_cap = (config.max_dict_bytes / 12).clamp(256, MAX_SYMS);
        let block_cap = (total_raw / 40).clamp(256, MAX_SYMS);
        let max_dict_entries = cfg_cap.min(block_cap);

        TRAIN_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let (mut single_code, present_bytes, n_present) =
                init_single_byte_generation(&mut sc, present);

            for round in 0..rounds {
                let round_cap = if round == 0 {
                    max_dict_entries.min(distinct_bytes + 1280)
                } else if round == 1 && rounds >= 3 {
                    max_dict_entries.min(distinct_bytes + 2560)
                } else {
                    max_dict_entries
                };
                let do_triples = enable_triples && round < if rounds <= 3 { 2 } else { 3 };
                let is_final_round = round + 1 == rounds;

                let new_merges = run_generation_round(
                    &mut sc,
                    &samples,
                    &mut single_code,
                    &present_bytes[..n_present],
                    RoundParams {
                        max_phrase_len,
                        round_cap,
                        do_triples,
                        is_final_round,
                        total_raw,
                        scale,
                    },
                );
                if new_merges == 0 {
                    break;
                }
            }

            let (active_wide_syms, u16_est_total, u12_est_total) =
                measure_wide_candidates(&mut sc, &samples, &single_code, total_raw, scale);

            let can_u8 = distinct_bytes <= 240;
            let (u8_selected, u8_est_total) = if can_u8 {
                evaluate_u8_candidate(&mut sc, &samples, distinct_bytes, total_raw)
            } else {
                (Vec::new(), usize::MAX)
            };

            choose_and_build_dict(
                &sc.dict_bytes,
                &sc.sym_slices,
                &active_wide_syms,
                &u8_selected,
                can_u8,
                u8_est_total,
                u12_est_total,
                u16_est_total,
                config,
            )
        })
    }
}

struct RoundParams {
    max_phrase_len: usize,
    round_cap: usize,
    do_triples: bool,
    is_final_round: bool,
    total_raw: usize,
    scale: f64,
}

/// Single fused pass computing total raw bytes and a 256-bit byte-presence bitmap
/// (guaranteeing zero escapes for every byte occurring in the block).
fn scan_present_bytes(rows: &[&[u8]]) -> (usize, [u64; 4]) {
    let mut total_raw = 0usize;
    let mut present = [0u64; 4];
    for &r in rows {
        total_raw += r.len();
        let (chunks, rem) = r.as_chunks::<8>();
        for ch in chunks {
            for &b in ch {
                present[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
        }
        for &b in rem {
            present[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
    }
    (total_raw, present)
}

/// Collect a coprime-strided training sample (never aliases periodic multi-format columns).
fn collect_training_sample<'a>(
    rows: &[&'a [u8]],
    total_raw: usize,
    effort: u8,
) -> (Vec<&'a [u8]>, usize) {
    let sample_budget = match effort {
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
    let mut samples: Vec<&'a [u8]> = Vec::with_capacity((rows.len() / stride).min(MAX_SYMS) + 16);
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
    (samples, sample_bytes)
}

fn init_single_byte_generation(
    sc: &mut TrainScratch,
    present: [u64; 4],
) -> ([u16; 256], [u8; 256], usize) {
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
    (single_code, present_bytes, n_present)
}

fn run_generation_round(
    sc: &mut TrainScratch,
    samples: &[&[u8]],
    single_code: &mut [u16; 256],
    present_bytes: &[u8],
    params: RoundParams,
) -> usize {
    sc.train_idx.rebuild(&sc.dict_bytes, &sc.sym_slices);
    sc.reset_counts(sc.sym_slices.len());

    // 1. Tokenize sample rows and accumulate single, pair, and triple frequencies.
    for &row in samples {
        sc.train_idx
            .tokenize(row, &sc.dict_bytes, single_code, &mut sc.tok_buf);
        let tlen = sc.tok_buf.len();
        for i in 0..tlen {
            let a = sc.tok_buf[i];
            sc.c1[usize::from(a)] += 1;
            if i + 1 < tlen {
                let b = sc.tok_buf[i + 1];
                let lab = sc.sym_slices[usize::from(a)].1 + sc.sym_slices[usize::from(b)].1;
                if lab <= params.max_phrase_len {
                    let key2 = (u32::from(a) << 16) | u32::from(b);
                    let mut h = (key2.wrapping_mul(0x9E37_79B1) >> 17) as usize & HT2_MASK;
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
                    if params.do_triples && i + 2 < tlen {
                        let c = sc.tok_buf[i + 2];
                        let lc = sc.sym_slices[usize::from(c)].1;
                        if lab + lc <= params.max_phrase_len {
                            let key3 = (u64::from(a) << 32) | (u64::from(b) << 16) | u64::from(c);
                            let mut h3 = ((key3.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 49)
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

    // 2. Push candidates into max-heap for conflict-aware lazy-revalidated pruning.
    sc.heap.clear();
    let min_merge_cnt: u32 = 2;
    let min_keep_cnt: u32 = if params.is_final_round && params.total_raw <= 128 * 1024 {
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

    // 3. Build next generation starting with mandatory single bytes.
    sc.next_bytes.clear();
    sc.next_slices.clear();
    sc.dedup.clear();
    for &b in present_bytes {
        let id = sc.next_slices.len() as u16;
        single_code[usize::from(b)] = id;
        let h = fnv64_parts(&[&[b]]);
        let _ = sc
            .dedup
            .insert_if_new(h, &[&[b]], 1, &mut sc.next_bytes, &mut sc.next_slices);
    }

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
    } = sc;

    while next_slices.len() < params.round_cap {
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
                if params.is_final_round
                    && ((live as f64) * params.scale * ((la as f64) - 1.2)
                        <= ((1 + la) as f64) * 1.2)
                {
                    continue;
                }
                let sa = &dict_bytes[oa..oa + la];
                let h = fnv64_parts(&[sa]);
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
                if params.is_final_round
                    && ((live.saturating_sub(1) as f64) * params.scale * 1.5 <= (1 + lab) as f64)
                {
                    continue;
                }
                let sa = &dict_bytes[oa..oa + la];
                let sb = &dict_bytes[ob..ob + lb];
                let h = fnv64_parts(&[sa, sb]);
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
                if params.is_final_round
                    && ((live.saturating_sub(1) as f64) * params.scale * 3.0 <= (1 + labc) as f64)
                {
                    continue;
                }
                let sa = &dict_bytes[oa..oa + la];
                let sb = &dict_bytes[ob..ob + lb];
                let sc_slice = &dict_bytes[oc..oc + lc];
                let h = fnv64_parts(&[sa, sb, sc_slice]);
                if dedup.insert_if_new(h, &[sa, sb, sc_slice], labc, next_bytes, next_slices) {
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

    std::mem::swap(dict_bytes, next_bytes);
    std::mem::swap(sym_slices, next_slices);
    new_merges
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

fn measure_wide_candidates(
    sc: &mut TrainScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
    total_raw: usize,
    scale: f64,
) -> (Vec<usize>, usize, usize) {
    sc.train_idx.rebuild(&sc.dict_bytes, &sc.sym_slices);
    sc.usage.clear();
    sc.usage.resize(sc.sym_slices.len(), 0);
    let mut total_tokens_wide = 0usize;
    let mut odd_rows_wide = 0usize;
    for &row in samples {
        sc.train_idx
            .tokenize(row, &sc.dict_bytes, single_code, &mut sc.tok_buf);
        total_tokens_wide += sc.tok_buf.len();
        if (sc.tok_buf.len() & 1) != 0 {
            odd_rows_wide += 1;
        }
        for &id in &sc.tok_buf {
            sc.usage[usize::from(id)] += 1;
        }
    }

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
    let u16_est_total = wide_dict_bytes + ((total_tokens_wide as f64) * 2.0 * scale) as usize;
    let u12_sample_bytes = (total_tokens_wide * 3 + odd_rows_wide).div_ceil(2);
    let u12_est_total = wide_dict_bytes + ((u12_sample_bytes as f64) * scale) as usize;
    (active_wide_syms, u16_est_total, u12_est_total)
}

fn evaluate_u8_candidate(
    sc: &mut TrainScratch,
    samples: &[&[u8]],
    distinct_bytes: usize,
    total_raw: usize,
) -> (Vec<usize>, usize) {
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(u64, usize)> = Vec::with_capacity(sc.sym_slices.len());
    for (i, &(_, l)) in sc.sym_slices.iter().enumerate() {
        if l == 1 {
            singles.push(i);
        } else if sc.usage[i] >= 1 {
            multis.push((sc.usage[i] * (l as u64 - 1), i));
        }
    }
    multis.sort_unstable_by_key(|a| Reverse(a.0));

    let mut u8_selected = Vec::with_capacity(256);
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
    for &row in samples {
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
    let u8_est_total = u8_dict_wire + ((u8_tokens as f64) * u8_scale) as usize;
    (u8_selected, u8_est_total)
}

#[allow(clippy::too_many_arguments)]
fn choose_and_build_dict(
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    active_wide_syms: &[usize],
    u8_selected: &[usize],
    can_u8: bool,
    u8_est_total: usize,
    u12_est_total: usize,
    u16_est_total: usize,
    config: &CodecConfig,
) -> (SymDict, SymEncoder) {
    let allow_u12 = config.decode_vs_ratio >= 0.40 && active_wide_syms.len() > 256;
    let best_wide_est = if allow_u12 {
        u12_est_total.min(u16_est_total)
    } else {
        u16_est_total
    };

    if can_u8 && (u8_est_total as f64) <= (best_wide_est as f64) * 1.03 {
        build_final_dict(dict_bytes, sym_slices, u8_selected, SymWidth::U8)
    } else if active_wide_syms.len() <= 256 {
        build_final_dict(dict_bytes, sym_slices, active_wide_syms, SymWidth::U8)
    } else if allow_u12 && (u12_est_total as f64) < (u16_est_total as f64) * 0.94 {
        build_final_dict(
            dict_bytes,
            sym_slices,
            active_wide_syms,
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
        build_final_dict(dict_bytes, sym_slices, active_wide_syms, width)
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
        max_len = max_len.max(l as u8);
        if l == 1 {
            single[usize::from(dict_bytes[o])] = new_id as u16;
        } else if l == 2 {
            let key = u16::from(dict_bytes[o]) | (u16::from(dict_bytes[o + 1]) << 8);
            short2_entries.push((key, new_id as u16));
        } else if l >= 3 {
            long_syms.push((l as u8, new_id as u16, off));
        }
    }

    let (lens_pad, table16, table32, cap_mask) =
        build_padded_tables(&bytes, &offsets, &lens, max_len);
    bytes.resize(bytes.len() + 32, 0);

    let short2 = Short2Map::build(&short2_entries);
    let n_buckets: usize = if n_syms <= 256 {
        512
    } else if n_syms <= 1024 {
        2048
    } else {
        MAX_SYMS
    };
    let hash_mask = n_buckets - 1;
    let hash_shift = 32 - n_buckets.trailing_zeros();
    let mut bkt_nonempty = vec![0u64; n_buckets >> 6];
    let mut hash3 = vec![[HashSlot::default(); 4]; n_buckets];
    let mut ovf_span = vec![(0u16, 0u16); n_buckets];
    let mut ovf_pending: Vec<(u16, HashSlot)> = Vec::new();

    long_syms.sort_unstable_by_key(|a| Reverse(a.0));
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
        table16,
        table32,
        cap_mask,
        n_syms,
        max_len,
    };
    (dict, enc)
}
