//! Multi-round conflict-aware pair-merge symbol dictionary trainer and unified scratch workspace.
//!
//! Uses a reusable [`SymbolTrainScratch`] workspace (either caller-supplied or lazy, releasable TLS),
//! shared [`PhraseIndex`], flat phrase deduplication, conflict-aware pruning with lazy max-heap
//! revalidation, and out-of-sample total wire-byte gating to select `SymbolWidth::U8` vs
//! `SymbolWidth::U12`.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use super::encode::SymbolEncoder;
use super::index::{IndexScratch, PhraseIndex};
use super::{MAX_PHRASE_LEN, MAX_SYMS, SymbolTable, SymbolWidth, symbol_table_capacity};
use crate::config::{CodecConfig, MAX_TRAINING_SAMPLE_CHUNK_BYTES};
use crate::util::bytes::{coprime_stride, fnv64_parts};
use crate::util::input::RowSource;

const PAIR_TABLE_SIZE: usize = 32_768;
const PAIR_TABLE_MASK: usize = PAIR_TABLE_SIZE - 1;

// The trainer's fixed-size tables hold `MAX_SYMS` entries and `CodecConfig::max_symbols` is used
// exactly as written, so the largest value the config accepts must equal that capacity.
const _: () = assert!(*CodecConfig::MAX_SYMBOLS_RANGE.end() == MAX_SYMS);

thread_local! {
    static SYM_SCRATCH: RefCell<Option<Box<SymbolTrainScratch>>> = const { RefCell::new(None) };
}

/// Lazy allocation slot holding a [`SymbolTrainScratch`] workspace (allocated only on first `Symbol` use).
pub(crate) type SymbolScratchSlot = Option<Box<SymbolTrainScratch>>;

/// Run `callback` with either an explicit caller-owned [`SymbolScratchSlot`] (touching zero TLS and
/// allocating lazily on first use) or the lazily allocated thread-local scratch (using
/// `try_borrow_mut` for re-entrancy safety).
pub(crate) fn with_symbol_scratch<R>(
    explicit: Option<&mut SymbolScratchSlot>,
    callback: impl FnOnce(&mut SymbolTrainScratch) -> R,
) -> R {
    if let Some(slot) = explicit {
        let scratch = slot.get_or_insert_with(|| Box::new(SymbolTrainScratch::new()));
        return callback(scratch);
    }
    SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let scratch = guard.get_or_insert_with(|| Box::new(SymbolTrainScratch::new()));
            callback(scratch)
        } else {
            let mut fallback = SymbolTrainScratch::new();
            callback(&mut fallback)
        }
    })
}

/// Release the current thread's lazily allocated symbol training/encoding scratch buffer.
pub(crate) fn release_symbol_thread_scratch() {
    SYM_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = None;
        }
    });
}

/// Open-addressed deduplication set of byte slices stored inside `(table_bytes, symbol_slices)`.
struct FlatPhraseSet {
    hashes: Vec<u64>,
    ids: Vec<u16>,
    mask: usize,
    touched: Vec<usize>,
}

impl FlatPhraseSet {
    fn new(capacity_pow2: usize) -> Self {
        Self {
            hashes: vec![0u64; capacity_pow2],
            ids: vec![0u16; capacity_pow2],
            mask: capacity_pow2 - 1,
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
        table_bytes: &mut Vec<u8>,
        symbol_slices: &mut Vec<(usize, usize)>,
    ) -> bool {
        let mut slot_idx = (hash as usize) & self.mask;
        loop {
            let existing_hash = self.hashes[slot_idx];
            if existing_hash == 0 {
                let id = symbol_slices.len() as u16;
                let offset = table_bytes.len();
                for part in parts {
                    table_bytes.extend_from_slice(part);
                }
                symbol_slices.push((offset, total_len));
                self.hashes[slot_idx] = hash;
                self.ids[slot_idx] = id;
                self.touched.push(slot_idx);
                return true;
            }
            if existing_hash == hash {
                let (offset, len) = symbol_slices[usize::from(self.ids[slot_idx])];
                if len == total_len {
                    let existing = &table_bytes[offset..offset + len];
                    let mut matches = true;
                    let mut pos = 0usize;
                    for part in parts {
                        if &existing[pos..pos + part.len()] != *part {
                            matches = false;
                            break;
                        }
                        pos += part.len();
                    }
                    if matches {
                        return false;
                    }
                }
            }
            slot_idx = (slot_idx + 1) & self.mask;
        }
    }
}

/// Candidate kind for conflict-aware pruning max-heap.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum CandidateKind {
    Single(u16),
    Pair(u16, u16, u32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapCandidate {
    gain: u64,
    kind: CandidateKind,
}

impl Ord for HeapCandidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .cmp(&other.gain)
            .then_with(|| self.kind.cmp(&other.kind))
    }
}

impl PartialOrd for HeapCandidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Unified reusable scratch workspace shared by symbol dictionary training and batch encoding.
pub(crate) struct SymbolTrainScratch {
    index: PhraseIndex,
    pub(super) index_scratch: IndexScratch,
    pair_keys: Vec<u32>,
    pair_counts: Vec<u32>,
    pair_touched: Vec<usize>,
    dedup: FlatPhraseSet,
    table_bytes: Vec<u8>,
    symbol_slices: Vec<(usize, usize)>,
    next_bytes: Vec<u8>,
    next_slices: Vec<(usize, usize)>,
    token_buffer: Vec<u16>,
    symbol_counts: Vec<u32>,
    usage: Vec<u64>,
    heap: BinaryHeap<HeapCandidate>,
}

impl SymbolTrainScratch {
    pub(crate) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(2048),
            index_scratch: IndexScratch::new(),
            pair_keys: vec![u32::MAX; PAIR_TABLE_SIZE],
            pair_counts: vec![0u32; PAIR_TABLE_SIZE],
            pair_touched: Vec::with_capacity(MAX_SYMS),
            dedup: FlatPhraseSet::new(16_384),
            table_bytes: Vec::with_capacity(48_000),
            symbol_slices: Vec::with_capacity(MAX_SYMS),
            next_bytes: Vec::with_capacity(48_000),
            next_slices: Vec::with_capacity(MAX_SYMS),
            token_buffer: Vec::with_capacity(MAX_TRAINING_SAMPLE_CHUNK_BYTES),
            symbol_counts: Vec::with_capacity(MAX_SYMS),
            usage: Vec::with_capacity(MAX_SYMS),
            heap: BinaryHeap::with_capacity(8192),
        }
    }

    fn reset_counts(&mut self, symbol_count: usize) {
        self.symbol_counts.clear();
        self.symbol_counts.resize(symbol_count, 0);
        for &slot in &self.pair_touched {
            self.pair_keys[slot] = u32::MAX;
            self.pair_counts[slot] = 0;
        }
        self.pair_touched.clear();
    }

    #[inline(always)]
    fn tokenize(&mut self, src: &[u8], use_next: bool, single: &[u16; 256]) {
        let table_bytes = if use_next {
            &self.next_bytes
        } else {
            &self.table_bytes
        };
        let short2 = &self.index_scratch.short2;
        self.token_buffer.clear();
        let src_len = src.len();
        let mut pos = 0usize;
        while pos + 8 <= src_len {
            let (len, code) = self
                .index
                .match_fast8_lut(src, pos, table_bytes, single, short2);
            self.token_buffer.push(code);
            pos += len;
        }
        while pos < src_len {
            let (len, code) = self.index.match_tail_lut(src, pos, single, short2);
            self.token_buffer.push(code);
            pos += len;
        }
    }
}

struct TrainingRoundParams {
    max_phrase_len: usize,
    round_cap: usize,
    is_final_round: bool,
    total_raw: usize,
    scale: f64,
}

impl SymbolTable {
    /// Train a column-level seed dictionary (`U12` dictionaries automatically include all 256
    /// single-byte fallback symbols so unseen bytes on future pages never break coverage).
    #[must_use]
    pub(crate) fn train_seed<'a, R: RowSource<'a>>(
        rows: R,
        config: &CodecConfig,
    ) -> (Arc<Self>, SymbolEncoder) {
        Self::train_impl(&rows, &[], 0, config, true, None)
    }

    /// Train a zero-escape dictionary on `rows`, scaling symbol capacity and `U8` vs `U12` wire
    /// amortization to `target_raw_bytes` when `rows` is a subsample of a larger block.
    #[must_use]
    pub(crate) fn train_scaled<'a, R: RowSource<'a>>(
        rows: &R,
        target_raw_bytes: usize,
        config: &CodecConfig,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> (Arc<Self>, SymbolEncoder) {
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
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> (Arc<Self>, SymbolEncoder) {
        Self::train_impl(rows, extra, target_raw_bytes, config, false, scratch)
    }

    fn train_impl<'a, R: RowSource<'a>>(
        rows: &R,
        extra: &[&'a [u8]],
        target_raw_bytes: usize,
        config: &CodecConfig,
        universal_u12: bool,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> (Arc<Self>, SymbolEncoder) {
        let (scanned_raw, present) = scan_present_bytes(rows, extra);
        if scanned_raw == 0 {
            return (Arc::new(Self::empty()), SymbolEncoder::empty());
        }
        let total_raw = target_raw_bytes.max(scanned_raw);
        let distinct_bytes: usize = present.iter().map(|word| word.count_ones() as usize).sum();
        let rounds = usize::from(config.train_rounds);
        let (samples, sample_bytes) = collect_training_sample(rows, extra, scanned_raw, rounds);
        let scale = (total_raw as f64) / (sample_bytes.max(1) as f64);

        let max_phrase_len = usize::from(MAX_PHRASE_LEN);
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

        struct TrainShort2Guard<'a>(&'a mut SymbolTrainScratch);
        impl Drop for TrainShort2Guard<'_> {
            #[inline]
            fn drop(&mut self) {
                self.0.index_scratch.clear_short2();
            }
        }

        with_symbol_scratch(scratch, |sym_scratch| {
            // RAII guard ensures `index_scratch.short2` is restored to all `u16::MAX` even on unwind.
            let guard = TrainShort2Guard(sym_scratch);
            let sym_scratch = &mut *guard.0;
            let (mut single_code, present_bytes, present_count) =
                init_single_byte_generation(sym_scratch, present);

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
                    sym_scratch,
                    &samples,
                    &mut single_code,
                    &present_bytes[..present_count],
                    TrainingRoundParams {
                        max_phrase_len,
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
                measure_wide_candidate(sym_scratch, &samples, &single_code, total_raw, scale);

            if !allow_u12 {
                let u8_selected = select_top_u8_symbols(
                    &sym_scratch.symbol_slices,
                    &sym_scratch.usage,
                    distinct_bytes,
                );
                build_final_table(
                    &sym_scratch.table_bytes,
                    &sym_scratch.symbol_slices,
                    &sym_scratch.usage,
                    &u8_selected,
                    SymbolWidth::U8,
                    None,
                )
            } else {
                let (u8_selected, u8_est_total) =
                    evaluate_u8_candidate(sym_scratch, &samples, distinct_bytes, scale);

                let (selected, width) = if active_wide_syms.len() <= 256 {
                    (&active_wide_syms[..], SymbolWidth::U8)
                } else if (u8_est_total as f64) <= (u12_est_total as f64) * 1.03 {
                    (&u8_selected[..], SymbolWidth::U8)
                } else {
                    (&active_wide_syms[..], SymbolWidth::U12)
                };
                let missing_singles = if universal_u12 && width == SymbolWidth::U12 {
                    Some(present)
                } else {
                    None
                };
                build_final_table(
                    &sym_scratch.table_bytes,
                    &sym_scratch.symbol_slices,
                    &sym_scratch.usage,
                    selected,
                    width,
                    missing_singles,
                )
            }
        })
    }
}

#[inline(always)]
fn accumulate_present(row: &[u8], total_raw: &mut usize, present: &mut [u64; 4]) {
    *total_raw += row.len();
    let (chunks, remainder) = row.as_chunks::<8>();
    for chunk in chunks {
        for &byte in chunk {
            present[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
        }
    }
    for &byte in remainder {
        present[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
    }
}

/// Single fused pass computing total raw bytes and a 256-bit byte-presence bitmap
/// (guaranteeing zero escapes for every byte occurring in the block).
fn scan_present_bytes<'a, R: RowSource<'a>>(rows: &R, extra: &[&'a [u8]]) -> (usize, [u64; 4]) {
    let mut total_raw = 0usize;
    let mut present = [0u64; 4];
    for row_idx in 0..rows.len() {
        if !rows.is_valid(row_idx) {
            continue;
        }
        accumulate_present(rows.row(row_idx), &mut total_raw, &mut present);
    }
    for &slice in extra {
        accumulate_present(slice, &mut total_raw, &mut present);
    }
    (total_raw, present)
}

/// Push a single bounded (`<= MAX_TRAINING_SAMPLE_CHUNK_BYTES`) slice from `row` into `samples`.
///
/// For rows longer than `MAX_TRAINING_SAMPLE_CHUNK_BYTES`, selects a deterministic offset across
/// the row so repeated long rows sample prefixes, middles, and tails without growing `token_buffer`.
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
        let offset = if samples.is_empty() {
            0
        } else {
            samples.len().wrapping_mul(317) % (slack + 1)
        };
        &row[offset..offset + MAX_TRAINING_SAMPLE_CHUNK_BYTES]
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
    let needed_chunks = (target_bytes - *sample_bytes)
        .div_ceil(MAX_TRAINING_SAMPLE_CHUNK_BYTES)
        .max(1);
    let available = row.len() - MAX_TRAINING_SAMPLE_CHUNK_BYTES;
    let step = (available / needed_chunks).max(MAX_TRAINING_SAMPLE_CHUNK_BYTES);
    let mut offset = MAX_TRAINING_SAMPLE_CHUNK_BYTES.min(available);
    while *sample_bytes < target_bytes && offset <= available {
        samples.push(&row[offset..offset + MAX_TRAINING_SAMPLE_CHUNK_BYTES]);
        *sample_bytes += MAX_TRAINING_SAMPLE_CHUNK_BYTES;
        if let Some(next_offset) = offset.checked_add(step) {
            offset = next_offset;
        } else {
            break;
        }
    }
}

/// Collect a coprime-strided training sample (never aliases periodic multi-format columns).
///
/// Every returned slice is strictly `<= MAX_TRAINING_SAMPLE_CHUNK_BYTES` so `SymbolTrainScratch::token_buffer`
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
    let mut row_idx = 0usize;
    while row_idx < rows.len() {
        if rows.is_valid(row_idx) {
            let row = rows.row(row_idx);
            if !row.is_empty() {
                push_bounded_sample_slice(row, &mut samples, &mut sample_bytes);
                if sample_bytes >= hard_cap {
                    break;
                }
            }
        }
        row_idx += stride;
    }
    if sample_bytes < hard_cap && !extra.is_empty() {
        let mut extra_idx = 0usize;
        while extra_idx < extra.len() {
            let slice = extra[extra_idx];
            if !slice.is_empty() {
                push_bounded_sample_slice(slice, &mut samples, &mut sample_bytes);
                if sample_bytes >= hard_cap {
                    break;
                }
            }
            extra_idx += stride;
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
    for row_idx in 0..rows.len() {
        if !rows.is_valid(row_idx) {
            continue;
        }
        let row = rows.row(row_idx);
        if !row.is_empty() {
            push_bounded_sample_slice(row, samples, sample_bytes);
            if samples.len() >= 256 || *sample_bytes >= sample_budget {
                break;
            }
        }
    }
    if samples.is_empty() {
        for &slice in extra {
            if !slice.is_empty() {
                push_bounded_sample_slice(slice, samples, sample_bytes);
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
    let mut row_idx = 0usize;
    let step = stride.min(rows.len().max(1));
    while row_idx < rows.len() && *sample_bytes < sample_budget {
        if rows.is_valid(row_idx) {
            fill_from_long_row(rows.row(row_idx), sample_budget, samples, sample_bytes);
        }
        row_idx += step;
    }
    if *sample_bytes < sample_budget {
        for &slice in extra {
            fill_from_long_row(slice, sample_budget, samples, sample_bytes);
            if *sample_bytes >= sample_budget {
                break;
            }
        }
    }
}

fn init_single_byte_generation(
    scratch: &mut SymbolTrainScratch,
    present: [u64; 4],
) -> ([u16; 256], [u8; 256], usize) {
    scratch.table_bytes.clear();
    scratch.symbol_slices.clear();
    let mut single_code = [u16::MAX; 256];
    let mut present_bytes = [0u8; 256];
    let mut present_count = 0usize;
    for byte in 0u16..256 {
        if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
            let id = scratch.symbol_slices.len() as u16;
            let offset = scratch.table_bytes.len();
            scratch.table_bytes.push(byte as u8);
            scratch.symbol_slices.push((offset, 1));
            single_code[usize::from(byte)] = id;
            present_bytes[present_count] = byte as u8;
            present_count += 1;
        }
    }
    (single_code, present_bytes, present_count)
}

/// Tokenize `samples` under the current generation and accumulate single-symbol and adjacent-pair
/// frequencies into `scratch.symbol_counts` and `scratch.pair_*`.
fn accumulate_sample_pair_counts(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
    max_phrase_len: usize,
) {
    for &row in samples {
        scratch.tokenize(row, false, single_code);
        let token_len = scratch.token_buffer.len();
        for token_idx in 0..token_len {
            let first = scratch.token_buffer[token_idx];
            scratch.symbol_counts[usize::from(first)] += 1;
            if token_idx + 1 < token_len {
                let second = scratch.token_buffer[token_idx + 1];
                let merged_len = scratch.symbol_slices[usize::from(first)].1
                    + scratch.symbol_slices[usize::from(second)].1;
                if merged_len <= max_phrase_len {
                    let pair_key = (u32::from(first) << 16) | u32::from(second);
                    let mut slot_idx =
                        (pair_key.wrapping_mul(0x9E37_79B1) >> 17) as usize & PAIR_TABLE_MASK;
                    for _ in 0..10 {
                        let existing_key = scratch.pair_keys[slot_idx];
                        if existing_key == pair_key {
                            scratch.pair_counts[slot_idx] += 1;
                            break;
                        }
                        if existing_key == u32::MAX {
                            scratch.pair_keys[slot_idx] = pair_key;
                            scratch.pair_counts[slot_idx] = 1;
                            scratch.pair_touched.push(slot_idx);
                            break;
                        }
                        slot_idx = (slot_idx + 1) & PAIR_TABLE_MASK;
                    }
                }
            }
        }
    }
}

/// Populate `scratch.heap` with single-symbol and pair-merge candidates for conflict-aware pruning.
fn push_round_candidates(
    scratch: &mut SymbolTrainScratch,
    min_keep_count: u32,
    min_merge_count: u32,
) {
    scratch.heap.clear();
    for (id, &count) in scratch.symbol_counts.iter().enumerate() {
        let phrase_len = scratch.symbol_slices[id].1;
        if phrase_len >= 2 && count >= min_keep_count {
            scratch.heap.push(HeapCandidate {
                gain: u64::from(count) * (phrase_len as u64 - 1),
                kind: CandidateKind::Single(id as u16),
            });
        }
    }
    for &slot in &scratch.pair_touched {
        let count = scratch.pair_counts[slot];
        if count < min_merge_count {
            continue;
        }
        let key = scratch.pair_keys[slot];
        let first = (key >> 16) as u16;
        let second = (key & 0xFFFF) as u16;
        let merged_len = scratch.symbol_slices[usize::from(first)].1
            + scratch.symbol_slices[usize::from(second)].1;
        scratch.heap.push(HeapCandidate {
            gain: u64::from(count) * (merged_len as u64 - 1),
            kind: CandidateKind::Pair(first, second, slot as u32),
        });
    }
}

fn run_generation_round(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    single_code: &mut [u16; 256],
    present_bytes: &[u8],
    params: TrainingRoundParams,
) -> usize {
    scratch.index.rebuild_sparse(
        &mut scratch.index_scratch,
        &scratch.table_bytes,
        &scratch.symbol_slices,
    );
    scratch.reset_counts(scratch.symbol_slices.len());

    accumulate_sample_pair_counts(scratch, samples, single_code, params.max_phrase_len);

    let min_merge_count: u32 = 2;
    let min_keep_count: u32 = if params.is_final_round && params.total_raw <= 128 * 1024 {
        2
    } else {
        1
    };
    push_round_candidates(scratch, min_keep_count, min_merge_count);

    // Build next generation starting with mandatory single bytes.
    scratch.next_bytes.clear();
    scratch.next_slices.clear();
    scratch.dedup.clear();
    for &byte in present_bytes {
        let id = scratch.next_slices.len() as u16;
        single_code[usize::from(byte)] = id;
        let hash = fnv64_parts(&[&[byte]]);
        let _ = scratch.dedup.insert_if_new(
            hash,
            &[&[byte]],
            1,
            &mut scratch.next_bytes,
            &mut scratch.next_slices,
        );
    }

    let mut new_merges = 0usize;
    let SymbolTrainScratch {
        table_bytes,
        symbol_slices,
        next_bytes,
        next_slices,
        symbol_counts,
        pair_counts,
        dedup,
        heap,
        ..
    } = scratch;

    while next_slices.len() < params.round_cap {
        let Some(top) = heap.pop() else {
            break;
        };
        match top.kind {
            CandidateKind::Single(first) => {
                let live_count = symbol_counts[usize::from(first)];
                if live_count < min_keep_count {
                    continue;
                }
                let (first_offset, first_len) = symbol_slices[usize::from(first)];
                let live_gain = u64::from(live_count) * (first_len as u64 - 1);
                if live_gain < top.gain {
                    heap.push(HeapCandidate {
                        gain: live_gain,
                        kind: top.kind,
                    });
                    continue;
                }
                if params.is_final_round
                    && ((live_count as f64) * params.scale * ((first_len as f64) - 1.2)
                        <= ((1 + first_len) as f64) * 1.2)
                {
                    continue;
                }
                let first_slice = &table_bytes[first_offset..first_offset + first_len];
                let hash = fnv64_parts(&[first_slice]);
                let _ =
                    dedup.insert_if_new(hash, &[first_slice], first_len, next_bytes, next_slices);
            }
            CandidateKind::Pair(first, second, slot) => {
                let live_count = pair_counts[slot as usize];
                if live_count < min_merge_count {
                    continue;
                }
                let (first_offset, first_len) = symbol_slices[usize::from(first)];
                let (second_offset, second_len) = symbol_slices[usize::from(second)];
                let merged_len = first_len + second_len;
                let live_gain = u64::from(live_count) * (merged_len as u64 - 1);
                if live_gain < top.gain {
                    heap.push(HeapCandidate {
                        gain: live_gain,
                        kind: top.kind,
                    });
                    continue;
                }
                if params.is_final_round
                    && ((live_count.saturating_sub(1) as f64) * params.scale * 1.5
                        <= (1 + merged_len) as f64)
                {
                    continue;
                }
                let first_slice = &table_bytes[first_offset..first_offset + first_len];
                let second_slice = &table_bytes[second_offset..second_offset + second_len];
                let hash = fnv64_parts(&[first_slice, second_slice]);
                if dedup.insert_if_new(
                    hash,
                    &[first_slice, second_slice],
                    merged_len,
                    next_bytes,
                    next_slices,
                ) {
                    symbol_counts[usize::from(first)] =
                        symbol_counts[usize::from(first)].saturating_sub(live_count);
                    symbol_counts[usize::from(second)] =
                        symbol_counts[usize::from(second)].saturating_sub(live_count);
                    new_merges += 1;
                }
            }
        }
    }

    std::mem::swap(table_bytes, next_bytes);
    std::mem::swap(symbol_slices, next_slices);
    new_merges
}

fn measure_wide_candidate(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
    total_raw: usize,
    scale: f64,
) -> (Vec<usize>, usize) {
    scratch.index.rebuild_sparse(
        &mut scratch.index_scratch,
        &scratch.table_bytes,
        &scratch.symbol_slices,
    );
    scratch.usage.clear();
    scratch.usage.resize(scratch.symbol_slices.len(), 0);
    let mut total_tokens_wide = 0usize;
    for &row in samples {
        scratch.tokenize(row, false, single_code);
        total_tokens_wide += scratch.token_buffer.len();
        for &id in &scratch.token_buffer {
            scratch.usage[usize::from(id)] += 1;
        }
    }

    let min_final_use = if total_raw <= 96 * 1024 { 2u64 } else { 1u64 };
    let active_wide_syms: Vec<usize> = (0..scratch.symbol_slices.len())
        .filter(|&symbol_idx| {
            let phrase_len = scratch.symbol_slices[symbol_idx].1;
            phrase_len == 1
                || (scratch.usage[symbol_idx] >= min_final_use
                    && (scratch.usage[symbol_idx] as f64) * scale * ((phrase_len as f64) - 1.0)
                        > (1 + phrase_len) as f64)
        })
        .collect();

    let wide_dict_bytes: usize = 4 + active_wide_syms
        .iter()
        .map(|&symbol_idx| 1 + scratch.symbol_slices[symbol_idx].1)
        .sum::<usize>();
    let u12_sample_bytes = (total_tokens_wide * 3).div_ceil(2);
    let u12_est_total = wide_dict_bytes + ((u12_sample_bytes as f64) * scale) as usize;
    (active_wide_syms, u12_est_total)
}

fn select_top_u8_symbols(
    symbol_slices: &[(usize, usize)],
    usage: &[u64],
    distinct_bytes: usize,
) -> Vec<usize> {
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(u64, usize)> = Vec::with_capacity(symbol_slices.len());
    for (symbol_idx, &(_, phrase_len)) in symbol_slices.iter().enumerate() {
        if phrase_len == 1 {
            singles.push(symbol_idx);
        } else if usage[symbol_idx] >= 1 {
            multis.push((usage[symbol_idx] * (phrase_len as u64 - 1), symbol_idx));
        }
    }
    multis.sort_unstable_by_key(|entry| Reverse(entry.0));

    let mut u8_selected = Vec::with_capacity(256);
    u8_selected.extend_from_slice(&singles);
    let slots = 256usize.saturating_sub(singles.len());
    for &(_, symbol_idx) in multis.iter().take(slots) {
        u8_selected.push(symbol_idx);
    }
    u8_selected
}

fn evaluate_u8_candidate(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    distinct_bytes: usize,
    scale: f64,
) -> (Vec<usize>, usize) {
    let u8_selected = select_top_u8_symbols(&scratch.symbol_slices, &scratch.usage, distinct_bytes);

    scratch.next_bytes.clear();
    scratch.next_slices.clear();
    let mut u8_single = [u16::MAX; 256];
    for (new_id, &old_idx) in u8_selected.iter().enumerate() {
        let (old_offset, phrase_len) = scratch.symbol_slices[old_idx];
        let next_offset = scratch.next_bytes.len();
        scratch
            .next_bytes
            .extend_from_slice(&scratch.table_bytes[old_offset..old_offset + phrase_len]);
        scratch.next_slices.push((next_offset, phrase_len));
        if phrase_len == 1 {
            u8_single[usize::from(scratch.table_bytes[old_offset])] = new_id as u16;
        }
    }
    scratch.index.rebuild_sparse(
        &mut scratch.index_scratch,
        &scratch.next_bytes,
        &scratch.next_slices,
    );
    let mut u8_tokens = 0usize;
    for &row in samples {
        scratch.tokenize(row, true, &u8_single);
        u8_tokens += scratch.token_buffer.len();
    }
    let u8_dict_wire = 4 + u8_selected.len() + scratch.next_bytes.len();
    let u8_est_total = u8_dict_wire + ((u8_tokens as f64) * scale) as usize;
    (u8_selected, u8_est_total)
}

fn build_final_table(
    table_bytes: &[u8],
    symbol_slices: &[(usize, usize)],
    usage: &[u64],
    selected: &[usize],
    width: SymbolWidth,
    universal_present: Option<[u64; 4]>,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    // Assign the lowest symbol IDs to the most frequent symbols so hot phrases pack tightly
    // into the first cache lines of `table16` / `lens_pad` (deterministic tie-break by index).
    let mut ordered = selected.to_vec();
    ordered.sort_unstable_by_key(|&idx| (Reverse(usage.get(idx).copied().unwrap_or(0)), idx));

    let mut missing_bytes = Vec::new();
    if let Some(present) = universal_present {
        for byte in 0u16..256 {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) == 0 {
                missing_bytes.push(byte as u8);
            }
        }
        // Evict lowest-usage multi-byte phrases if needed to fit all 256 single bytes in 4096.
        if ordered.len() + missing_bytes.len() > MAX_SYMS {
            let mut to_drop = ordered.len() + missing_bytes.len() - MAX_SYMS;
            let mut pos = ordered.len();
            while to_drop > 0 && pos > 0 {
                pos -= 1;
                if symbol_slices[ordered[pos]].1 > 1 {
                    ordered.remove(pos);
                    to_drop -= 1;
                }
            }
        }
    }

    let symbol_count = ordered.len() + missing_bytes.len();
    let table_cap = symbol_table_capacity(width, symbol_count);
    let mut lens_pad = vec![0u8; table_cap];
    let mut table16 = vec![[0u8; 16]; table_cap];
    let mut max_len = 0u8;

    for (dst_id, &old_idx) in ordered.iter().enumerate() {
        let (old_offset, phrase_len) = symbol_slices[old_idx];
        lens_pad[dst_id] = phrase_len as u8;
        table16[dst_id][..phrase_len]
            .copy_from_slice(&table_bytes[old_offset..old_offset + phrase_len]);
        max_len = max_len.max(phrase_len as u8);
    }
    for (offset, &byte) in missing_bytes.iter().enumerate() {
        let dst_id = ordered.len() + offset;
        lens_pad[dst_id] = 1;
        table16[dst_id][0] = byte;
        max_len = max_len.max(1);
    }

    let dict = Arc::new(SymbolTable {
        width,
        lens_pad,
        table16,
        symbol_count,
        max_len,
    });
    let encoder = SymbolEncoder::from_table(Arc::clone(&dict));
    (dict, encoder)
}
