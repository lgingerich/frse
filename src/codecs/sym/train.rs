//! Multi-round conflict-aware pair-merge symbol dictionary trainer and unified scratch workspace.
//!
//! Uses a reusable [`SymScratch`] workspace (either caller-supplied or lazy, releasable TLS),
//! shared [`PhraseIndex`], flat phrase deduplication, conflict-aware pruning with lazy max-heap
//! revalidation, and out-of-sample total wire-byte gating to select `SymWidth::U8` vs
//! `SymWidth::U12`.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use super::encode::SymEncoder;
use super::index::{IndexScratch, PhraseIndex};
use super::{MAX_SYMS, SymDict, SymWidth, sym_table_cap};
use crate::config::{CodecConfig, MAX_TRAINING_SAMPLE_CHUNK_BYTES};
use crate::util::bytes::{coprime_stride, fnv64_parts};
use crate::util::input::RowSource;

const HT2_SIZE: usize = 32_768;
const HT2_MASK: usize = HT2_SIZE - 1;

// The trainer's fixed-size tables hold `MAX_SYMS` entries and `CodecConfig::max_symbols` is used
// exactly as written, so the largest value the config accepts must equal that capacity.
const _: () = assert!(*CodecConfig::MAX_SYMBOLS_RANGE.end() == MAX_SYMS);

thread_local! {
    static SYM_SCRATCH: RefCell<Option<Box<SymScratch>>> = const { RefCell::new(None) };
}

/// Lazy allocation slot holding a [`SymScratch`] workspace (allocated only on first `Sym` use).
pub(crate) type SymScratchSlot = Option<Box<SymScratch>>;

/// Run `f` with either an explicit caller-owned [`SymScratchSlot`] (touching zero TLS and
/// allocating lazily on first use) or the lazily allocated thread-local scratch (using
/// `try_borrow_mut` for re-entrancy safety).
pub(crate) fn with_sym_scratch<R>(
    explicit: Option<&mut SymScratchSlot>,
    f: impl FnOnce(&mut SymScratch) -> R,
) -> R {
    if let Some(slot) = explicit {
        let sc = slot.get_or_insert_with(|| Box::new(SymScratch::new()));
        return f(sc);
    }
    SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let sc = guard.get_or_insert_with(|| Box::new(SymScratch::new()));
            f(sc)
        } else {
            let mut fallback = SymScratch::new();
            f(&mut fallback)
        }
    })
}

/// Release the current thread's lazily allocated symbol training/encoding scratch buffer.
pub(crate) fn release_sym_thread_scratch() {
    SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = None;
        }
    });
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

/// Candidate kind for conflict-aware pruning max-heap.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CandKind {
    Single(u16),
    Pair(u16, u16, u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapCand {
    gain: u64,
    kind: CandKind,
}

impl Ord for HeapCand {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .cmp(&other.gain)
            .then_with(|| self.kind.cmp(&other.kind))
    }
}

impl PartialOrd for HeapCand {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Unified reusable scratch workspace shared by symbol dictionary training and batch encoding.
pub(crate) struct SymScratch {
    index: PhraseIndex,
    pub(super) idx_scratch: IndexScratch,
    ht2_keys: Vec<u32>,
    ht2_vals: Vec<u32>,
    touched2: Vec<usize>,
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

impl SymScratch {
    pub(crate) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(2048),
            idx_scratch: IndexScratch::new(),
            ht2_keys: vec![u32::MAX; HT2_SIZE],
            ht2_vals: vec![0u32; HT2_SIZE],
            touched2: Vec::with_capacity(MAX_SYMS),
            dedup: FlatPhraseSet::new(16_384),
            dict_bytes: Vec::with_capacity(48_000),
            sym_slices: Vec::with_capacity(MAX_SYMS),
            next_bytes: Vec::with_capacity(48_000),
            next_slices: Vec::with_capacity(MAX_SYMS),
            tok_buf: Vec::with_capacity(MAX_TRAINING_SAMPLE_CHUNK_BYTES),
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
    }

    #[inline(always)]
    fn tokenize(&mut self, src: &[u8], use_next: bool, single: &[u16; 256]) {
        let dict_bytes = if use_next {
            &self.next_bytes
        } else {
            &self.dict_bytes
        };
        let short2 = &self.idx_scratch.short2;
        self.tok_buf.clear();
        let n = src.len();
        let mut pos = 0usize;
        while pos + 8 <= n {
            let (len, code) = self
                .index
                .match_fast8_lut(src, pos, dict_bytes, single, short2);
            self.tok_buf.push(code);
            pos += len;
        }
        while pos < n {
            let (len, code) = self.index.match_tail_lut(src, pos, single, short2);
            self.tok_buf.push(code);
            pos += len;
        }
    }
}

struct RoundParams {
    max_phrase_len: usize,
    round_cap: usize,
    is_final_round: bool,
    total_raw: usize,
    scale: f64,
}

impl SymDict {
    /// Train a column-level seed dictionary (`U12` dictionaries automatically include all 256
    /// single-byte fallback symbols so unseen bytes on future pages never break coverage).
    #[must_use]
    pub(crate) fn train_seed<'a, R: RowSource<'a>>(
        rows: R,
        config: &CodecConfig,
    ) -> (Arc<Self>, SymEncoder) {
        Self::train_impl(&rows, &[], 0, config, true, None)
    }

    /// Train a zero-escape dictionary on `rows`, scaling symbol capacity and `U8` vs `U12` wire
    /// amortization to `target_raw_bytes` when `rows` is a subsample of a larger block.
    #[must_use]
    pub(crate) fn train_scaled<'a, R: RowSource<'a>>(
        rows: &R,
        target_raw_bytes: usize,
        config: &CodecConfig,
        scratch: Option<&mut SymScratchSlot>,
    ) -> (Arc<Self>, SymEncoder) {
        Self::train_impl(rows, &[], target_raw_bytes, config, false, scratch)
    }

    /// Train a zero-escape dictionary covering both `rows` and `extra` slices (e.g. anchor table
    /// bytes) without allocating a combined `Vec<&[u8]>`.
    #[must_use]
    pub(crate) fn train_scaled_with_extra<'a, R: RowSource<'a>>(
        rows: &R,
        extra: &[&'a [u8]],
        target_raw_bytes: usize,
        config: &CodecConfig,
        scratch: Option<&mut SymScratchSlot>,
    ) -> (Arc<Self>, SymEncoder) {
        Self::train_impl(rows, extra, target_raw_bytes, config, false, scratch)
    }

    fn train_impl<'a, R: RowSource<'a>>(
        rows: &R,
        extra: &[&'a [u8]],
        target_raw_bytes: usize,
        config: &CodecConfig,
        universal_u12: bool,
        scratch: Option<&mut SymScratchSlot>,
    ) -> (Arc<Self>, SymEncoder) {
        let (scanned_raw, present) = scan_present_bytes(rows, extra);
        if scanned_raw == 0 {
            return (Arc::new(Self::empty()), SymEncoder::empty());
        }
        let total_raw = target_raw_bytes.max(scanned_raw);
        let distinct_bytes: usize = present.iter().map(|m| m.count_ones() as usize).sum();
        let rounds = usize::from(config.train_rounds);
        let (samples, sample_bytes) = collect_training_sample(rows, extra, scanned_raw, rounds);
        let scale = (total_raw as f64) / (sample_bytes.max(1) as f64);

        const MAX_PHRASE_LEN: usize = 16;
        let max_symbols = config.max_symbols;
        let allow_u12 = max_symbols > 256;
        let block_cap = (total_raw / 40).clamp(256, MAX_SYMS);
        // When capped at `<= 256` (`U8` only), keep a compact candidate pool during merge rounds
        // so the top 256 phrases are still well-selected without paying full 4096-symbol training.
        let max_dict_entries = if allow_u12 {
            max_symbols.min(block_cap)
        } else {
            (distinct_bytes + 512).min(768)
        };

        struct TrainShort2Guard<'a>(&'a mut SymScratch);
        impl Drop for TrainShort2Guard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.idx_scratch.clear_short2();
            }
        }

        with_sym_scratch(scratch, |sc| {
            // RAII guard ensures `idx_scratch.short2` is restored to all `u16::MAX` even on unwind.
            let guard = TrainShort2Guard(sc);
            let sc = &mut *guard.0;
            let (mut single_code, present_bytes, n_present) =
                init_single_byte_generation(sc, present);

            for round in 0..rounds {
                let round_cap = if round == 0 {
                    max_dict_entries.min(distinct_bytes + 1280)
                } else if round == 1 && rounds >= 3 {
                    max_dict_entries.min(distinct_bytes + 2560)
                } else {
                    max_dict_entries
                };
                let is_final_round = round + 1 == rounds;

                let new_merges = run_generation_round(
                    sc,
                    &samples,
                    &mut single_code,
                    &present_bytes[..n_present],
                    RoundParams {
                        max_phrase_len: MAX_PHRASE_LEN,
                        round_cap,
                        is_final_round,
                        total_raw,
                        scale,
                    },
                );
                if new_merges == 0 {
                    break;
                }
            }

            let (active_wide_syms, u12_est_total) =
                measure_wide_candidate(sc, &samples, &single_code, total_raw, scale);

            if !allow_u12 {
                let u8_selected = select_top_u8_syms(&sc.sym_slices, &sc.usage, distinct_bytes);
                build_final_dict(
                    &sc.dict_bytes,
                    &sc.sym_slices,
                    &sc.usage,
                    &u8_selected,
                    SymWidth::U8,
                    None,
                )
            } else {
                let (u8_selected, u8_est_total) =
                    evaluate_u8_candidate(sc, &samples, distinct_bytes, scale);

                let (selected, width) = if active_wide_syms.len() <= 256 {
                    (&active_wide_syms[..], SymWidth::U8)
                } else if (u8_est_total as f64) <= (u12_est_total as f64) * 1.03 {
                    (&u8_selected[..], SymWidth::U8)
                } else {
                    (&active_wide_syms[..], SymWidth::U12)
                };
                let missing_singles = if universal_u12 && width == SymWidth::U12 {
                    Some(present)
                } else {
                    None
                };
                build_final_dict(
                    &sc.dict_bytes,
                    &sc.sym_slices,
                    &sc.usage,
                    selected,
                    width,
                    missing_singles,
                )
            }
        })
    }
}

#[inline(always)]
fn accumulate_present(r: &[u8], total_raw: &mut usize, present: &mut [u64; 4]) {
    *total_raw += r.len();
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

/// Single fused pass computing total raw bytes and a 256-bit byte-presence bitmap
/// (guaranteeing zero escapes for every byte occurring in the block).
fn scan_present_bytes<'a, R: RowSource<'a>>(rows: &R, extra: &[&'a [u8]]) -> (usize, [u64; 4]) {
    let mut total_raw = 0usize;
    let mut present = [0u64; 4];
    for i in 0..rows.len() {
        if !rows.is_valid(i) {
            continue;
        }
        accumulate_present(rows.row(i), &mut total_raw, &mut present);
    }
    for &r in extra {
        accumulate_present(r, &mut total_raw, &mut present);
    }
    (total_raw, present)
}

/// Push a single bounded (`<= MAX_TRAINING_SAMPLE_CHUNK_BYTES`) slice from `row` into `samples`.
///
/// For rows longer than `MAX_TRAINING_SAMPLE_CHUNK_BYTES`, selects a deterministic offset across
/// the row so repeated long rows sample prefixes, middles, and tails without growing `tok_buf`.
#[inline]
fn push_bounded_sample_slice<'a>(
    row: &'a [u8],
    samples: &mut Vec<&'a [u8]>,
    sample_bytes: &mut usize,
) {
    let slice = if row.len() <= MAX_TRAINING_SAMPLE_CHUNK_BYTES {
        row
    } else {
        let slack = row.len() - MAX_TRAINING_SAMPLE_CHUNK_BYTES;
        let off = if samples.is_empty() {
            0
        } else {
            samples.len().wrapping_mul(317) % (slack + 1)
        };
        &row[off..off + MAX_TRAINING_SAMPLE_CHUNK_BYTES]
    };
    samples.push(slice);
    *sample_bytes += slice.len();
}

/// Append strided `MAX_TRAINING_SAMPLE_CHUNK_BYTES` windows from long rows when the per-row pass
/// collected fewer bytes than `target_bytes` (e.g., a small number of multi-megabyte rows).
fn fill_from_long_row<'a>(
    row: &'a [u8],
    target_bytes: usize,
    samples: &mut Vec<&'a [u8]>,
    sample_bytes: &mut usize,
) {
    if row.len() <= MAX_TRAINING_SAMPLE_CHUNK_BYTES || *sample_bytes >= target_bytes {
        return;
    }
    let need_chunks = (target_bytes - *sample_bytes)
        .div_ceil(MAX_TRAINING_SAMPLE_CHUNK_BYTES)
        .max(1);
    let avail = row.len() - MAX_TRAINING_SAMPLE_CHUNK_BYTES;
    let step = (avail / need_chunks).max(MAX_TRAINING_SAMPLE_CHUNK_BYTES);
    let mut off = MAX_TRAINING_SAMPLE_CHUNK_BYTES.min(avail);
    while *sample_bytes < target_bytes && off <= avail {
        samples.push(&row[off..off + MAX_TRAINING_SAMPLE_CHUNK_BYTES]);
        *sample_bytes += MAX_TRAINING_SAMPLE_CHUNK_BYTES;
        if let Some(next) = off.checked_add(step) {
            off = next;
        } else {
            break;
        }
    }
}

/// Collect a coprime-strided training sample (never aliases periodic multi-format columns).
///
/// Every returned slice is strictly `<= MAX_TRAINING_SAMPLE_CHUNK_BYTES` so `SymScratch::tok_buf`
/// never grows past `2 * MAX_TRAINING_SAMPLE_CHUNK_BYTES` regardless of row length.
fn collect_training_sample<'a, R: RowSource<'a>>(
    rows: &R,
    extra: &[&'a [u8]],
    total_raw: usize,
    rounds: usize,
) -> (Vec<&'a [u8]>, usize) {
    let sample_budget = match rounds {
        0..=1 => 6 * 1024,
        2 => 10 * 1024,
        3 => 16 * 1024,
        4 => {
            if total_raw >= 256 * 1024 {
                32 * 1024
            } else {
                18 * 1024
            }
        }
        _ => 48 * 1024,
    };
    let hard_cap = sample_budget + 4096;
    let total_items = rows.len() + extra.len();
    let stride = coprime_stride((total_raw / sample_budget).max(1));
    let mut samples: Vec<&'a [u8]> = Vec::with_capacity((total_items / stride).min(MAX_SYMS) + 16);
    let mut sample_bytes = 0usize;
    let mut idx = 0usize;
    while idx < rows.len() {
        if rows.is_valid(idx) {
            let r = rows.row(idx);
            if !r.is_empty() {
                push_bounded_sample_slice(r, &mut samples, &mut sample_bytes);
                if sample_bytes >= hard_cap {
                    break;
                }
            }
        }
        idx += stride;
    }
    if sample_bytes < hard_cap && !extra.is_empty() {
        let mut eidx = 0usize;
        while eidx < extra.len() {
            let r = extra[eidx];
            if !r.is_empty() {
                push_bounded_sample_slice(r, &mut samples, &mut sample_bytes);
                if sample_bytes >= hard_cap {
                    break;
                }
            }
            eidx += stride;
        }
    }
    if samples.is_empty() {
        collect_fallback_samples(rows, extra, sample_budget, &mut samples, &mut sample_bytes);
    }
    // If a few very long rows caused the single-chunk-per-row pass to undershoot `sample_budget`,
    // sample additional strided 512B windows across those long rows.
    if sample_bytes < sample_budget && total_raw > sample_bytes {
        top_up_long_row_samples(
            rows,
            extra,
            stride,
            sample_budget,
            &mut samples,
            &mut sample_bytes,
        );
    }
    (samples, sample_bytes)
}

fn collect_fallback_samples<'a, R: RowSource<'a>>(
    rows: &R,
    extra: &[&'a [u8]],
    sample_budget: usize,
    samples: &mut Vec<&'a [u8]>,
    sample_bytes: &mut usize,
) {
    for i in 0..rows.len() {
        if !rows.is_valid(i) {
            continue;
        }
        let r = rows.row(i);
        if !r.is_empty() {
            push_bounded_sample_slice(r, samples, sample_bytes);
            if samples.len() >= 256 || *sample_bytes >= sample_budget {
                break;
            }
        }
    }
    if samples.is_empty() {
        for &r in extra {
            if !r.is_empty() {
                push_bounded_sample_slice(r, samples, sample_bytes);
                if samples.len() >= 256 || *sample_bytes >= sample_budget {
                    break;
                }
            }
        }
    }
}

fn top_up_long_row_samples<'a, R: RowSource<'a>>(
    rows: &R,
    extra: &[&'a [u8]],
    stride: usize,
    sample_budget: usize,
    samples: &mut Vec<&'a [u8]>,
    sample_bytes: &mut usize,
) {
    let mut idx = 0usize;
    let step = stride.min(rows.len().max(1));
    while idx < rows.len() && *sample_bytes < sample_budget {
        if rows.is_valid(idx) {
            fill_from_long_row(rows.row(idx), sample_budget, samples, sample_bytes);
        }
        idx += step;
    }
    if *sample_bytes < sample_budget {
        for &r in extra {
            fill_from_long_row(r, sample_budget, samples, sample_bytes);
            if *sample_bytes >= sample_budget {
                break;
            }
        }
    }
}

fn init_single_byte_generation(
    sc: &mut SymScratch,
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

/// Tokenize `samples` under the current generation and accumulate single-symbol and adjacent-pair
/// frequencies into `sc.c1` and `sc.ht2_*`.
fn accumulate_sample_pair_counts(
    sc: &mut SymScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
    max_phrase_len: usize,
) {
    for &row in samples {
        sc.tokenize(row, false, single_code);
        let tlen = sc.tok_buf.len();
        for i in 0..tlen {
            let a = sc.tok_buf[i];
            sc.c1[usize::from(a)] += 1;
            if i + 1 < tlen {
                let b = sc.tok_buf[i + 1];
                let lab = sc.sym_slices[usize::from(a)].1 + sc.sym_slices[usize::from(b)].1;
                if lab <= max_phrase_len {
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
                }
            }
        }
    }
}

/// Populate `sc.heap` with single-symbol and pair-merge candidates for conflict-aware pruning.
fn push_round_candidates(sc: &mut SymScratch, min_keep_cnt: u32, min_merge_cnt: u32) {
    sc.heap.clear();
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
}

fn run_generation_round(
    sc: &mut SymScratch,
    samples: &[&[u8]],
    single_code: &mut [u16; 256],
    present_bytes: &[u8],
    params: RoundParams,
) -> usize {
    sc.index
        .rebuild_sparse(&mut sc.idx_scratch, &sc.dict_bytes, &sc.sym_slices);
    sc.reset_counts(sc.sym_slices.len());

    accumulate_sample_pair_counts(sc, samples, single_code, params.max_phrase_len);

    let min_merge_cnt: u32 = 2;
    let min_keep_cnt: u32 = if params.is_final_round && params.total_raw <= 128 * 1024 {
        2
    } else {
        1
    };
    push_round_candidates(sc, min_keep_cnt, min_merge_cnt);

    // Build next generation starting with mandatory single bytes.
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
    let SymScratch {
        dict_bytes,
        sym_slices,
        next_bytes,
        next_slices,
        c1,
        ht2_vals,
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
        }
    }

    std::mem::swap(dict_bytes, next_bytes);
    std::mem::swap(sym_slices, next_slices);
    new_merges
}

fn measure_wide_candidate(
    sc: &mut SymScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
    total_raw: usize,
    scale: f64,
) -> (Vec<usize>, usize) {
    sc.index
        .rebuild_sparse(&mut sc.idx_scratch, &sc.dict_bytes, &sc.sym_slices);
    sc.usage.clear();
    sc.usage.resize(sc.sym_slices.len(), 0);
    let mut total_tokens_wide = 0usize;
    for &row in samples {
        sc.tokenize(row, false, single_code);
        total_tokens_wide += sc.tok_buf.len();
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
    let u12_sample_bytes = (total_tokens_wide * 3).div_ceil(2);
    let u12_est_total = wide_dict_bytes + ((u12_sample_bytes as f64) * scale) as usize;
    (active_wide_syms, u12_est_total)
}

fn select_top_u8_syms(
    sym_slices: &[(usize, usize)],
    usage: &[u64],
    distinct_bytes: usize,
) -> Vec<usize> {
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(u64, usize)> = Vec::with_capacity(sym_slices.len());
    for (i, &(_, l)) in sym_slices.iter().enumerate() {
        if l == 1 {
            singles.push(i);
        } else if usage[i] >= 1 {
            multis.push((usage[i] * (l as u64 - 1), i));
        }
    }
    multis.sort_unstable_by_key(|a| Reverse(a.0));

    let mut u8_selected = Vec::with_capacity(256);
    u8_selected.extend_from_slice(&singles);
    let slots = 256usize.saturating_sub(singles.len());
    for &(_, sym_i) in multis.iter().take(slots) {
        u8_selected.push(sym_i);
    }
    u8_selected
}

fn evaluate_u8_candidate(
    sc: &mut SymScratch,
    samples: &[&[u8]],
    distinct_bytes: usize,
    scale: f64,
) -> (Vec<usize>, usize) {
    let u8_selected = select_top_u8_syms(&sc.sym_slices, &sc.usage, distinct_bytes);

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
    sc.index
        .rebuild_sparse(&mut sc.idx_scratch, &sc.next_bytes, &sc.next_slices);
    let mut u8_tokens = 0usize;
    for &row in samples {
        sc.tokenize(row, true, &u8_single);
        u8_tokens += sc.tok_buf.len();
    }
    let u8_dict_wire = 4 + u8_selected.len() + sc.next_bytes.len();
    let u8_est_total = u8_dict_wire + ((u8_tokens as f64) * scale) as usize;
    (u8_selected, u8_est_total)
}

fn build_final_dict(
    dict_bytes: &[u8],
    sym_slices: &[(usize, usize)],
    usage: &[u64],
    selected: &[usize],
    width: SymWidth,
    universal_present: Option<[u64; 4]>,
) -> (Arc<SymDict>, SymEncoder) {
    // Assign the lowest symbol IDs to the most frequent symbols so hot phrases pack tightly
    // into the first cache lines of `table16` / `lens_pad` (deterministic tie-break by index).
    let mut ordered = selected.to_vec();
    ordered.sort_unstable_by_key(|&idx| (Reverse(usage.get(idx).copied().unwrap_or(0)), idx));

    let mut missing_bytes = Vec::new();
    if let Some(present) = universal_present {
        for b in 0u16..256 {
            if ((present[usize::from(b >> 6)] >> (b & 63)) & 1) == 0 {
                missing_bytes.push(b as u8);
            }
        }
        // Evict lowest-usage multi-byte phrases if needed to fit all 256 single bytes in 4096.
        if ordered.len() + missing_bytes.len() > MAX_SYMS {
            let mut to_drop = ordered.len() + missing_bytes.len() - MAX_SYMS;
            let mut i = ordered.len();
            while to_drop > 0 && i > 0 {
                i -= 1;
                if sym_slices[ordered[i]].1 > 1 {
                    ordered.remove(i);
                    to_drop -= 1;
                }
            }
        }
    }

    let n_syms = ordered.len() + missing_bytes.len();
    let cap = sym_table_cap(width, n_syms);
    let mut lens_pad = vec![0u8; cap];
    let mut table16 = vec![[0u8; 16]; cap];
    let mut max_len = 0u8;

    for (dst_id, &old_idx) in ordered.iter().enumerate() {
        let (o, l) = sym_slices[old_idx];
        lens_pad[dst_id] = l as u8;
        table16[dst_id][..l].copy_from_slice(&dict_bytes[o..o + l]);
        max_len = max_len.max(l as u8);
    }
    for (offset, &b) in missing_bytes.iter().enumerate() {
        let dst_id = ordered.len() + offset;
        lens_pad[dst_id] = 1;
        table16[dst_id][0] = b;
        max_len = max_len.max(1);
    }

    let dict = Arc::new(SymDict {
        width,
        lens_pad,
        table16,
        n_syms,
        max_len,
    });
    let encoder = SymEncoder::from_dict(Arc::clone(&dict));
    (dict, encoder)
}
