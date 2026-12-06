//! Multi-round conflict-aware pair-merge symbol dictionary trainer and unified scratch workspace.
//!
//! Uses a reusable [`SymbolTrainScratch`] workspace (either caller-supplied or lazy, releasable TLS),
//! shared [`PhraseIndex`], flat phrase deduplication, conflict-aware pruning with lazy max-heap
//! revalidation, and out-of-sample total wire-byte gating comparing a clean `U8`-native candidate
//! against a `U12` candidate.

use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;

use super::encode::SymbolEncoder;
use super::index::{IndexScratch, PhraseIndex, PhraseSpan};
use super::{MAX_PHRASE_LEN, MAX_SYMS, SymbolTable, SymbolWidth, symbol_table_capacity};
use crate::config::{CodecConfig, MAX_TRAINING_SAMPLE_CHUNK_BYTES};
use crate::util::bytes::{coprime_stride, fnv64_parts};
use crate::util::input::RowSource;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

const PAIR_TABLE_SIZE: usize = 32_768;
const PAIR_TABLE_MASK: usize = PAIR_TABLE_SIZE - 1;

/// Minimum target raw bytes before `SymbolWidth::U12` is eligible (`> 256`-entry dictionary plus
/// 50% wider codes cannot amortize on smaller anchor tables or blocks).
const U12_MIN_RAW_BYTES: usize = 32 * 1024;

/// Minimum estimated `U8` payload bytes before spending a second training pass on `U12`: even a
/// large `1.7x` phrase-length jump over `U8` saves only `~12%` of payload after the `1.5x`
/// code-width tax, which must still clear the `3%` decode margin plus extra dictionary bytes.
const U12_MIN_PAYLOAD_BYTES: usize = 24 * 1024;

// The trainer's fixed-size tables hold `MAX_SYMS` entries and `CodecConfig::max_symbols` is used
// exactly as written, so the largest value the config accepts must equal that capacity.
const _: () = assert!(*CodecConfig::MAX_SYMBOLS_RANGE.end() as usize == MAX_SYMS);

thread_local! {
    static SYM_SCRATCH: RefCell<Option<Box<SymbolTrainScratch>>> = const { RefCell::new(None) };
}

/// Lazy allocation slot holding a [`SymbolTrainScratch`] workspace (allocated only on first `Symbol` use).
pub(crate) type SymbolScratchSlot = Option<Box<SymbolTrainScratch>>;

/// Run `callback` with either an explicit caller-owned [`SymbolScratchSlot`] (touching zero TLS and
/// allocating lazily on first use) or the lazily allocated thread-local scratch.
pub(crate) fn with_symbol_scratch<R>(
    explicit: Option<&mut SymbolScratchSlot>,
    callback: impl FnOnce(&mut SymbolTrainScratch) -> R,
) -> R {
    if let Some(slot) = explicit {
        let scratch = slot.get_or_insert_with(|| Box::new(SymbolTrainScratch::new()));
        return callback(scratch);
    }
    SYM_SCRATCH.with(|cell| {
        let mut guard = cell
            .try_borrow_mut()
            .expect("no training or encoding path re-enters the thread-local symbol scratch");
        let scratch = guard.get_or_insert_with(|| Box::new(SymbolTrainScratch::new()));
        callback(scratch)
    })
}

/// Release the current thread's lazily allocated symbol training/encoding scratch buffer.
pub(crate) fn release_symbol_thread_scratch() {
    SYM_SCRATCH.with(|cell| {
        // `try_borrow_mut` rather than a panicking borrow: if this runs while the scratch is
        // borrowed (e.g. from a drop during unwind), skipping the release avoids a double panic.
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = None;
        }
    });
}

/// Open-addressed deduplication set of byte slices stored inside `(table_bytes, symbol_slices)`.
struct FlatPhraseSet {
    hashes: Vec<u64>,
    ids: Vec<u16>,
    /// `capacity - 1` for a power-of-two capacity.
    mask: u32,
    /// Occupied slot indices, so `clear` touches only those.
    touched: Vec<u32>,
}

impl FlatPhraseSet {
    fn new(capacity_pow2: usize) -> Self {
        assert!(
            capacity_pow2.is_power_of_two(),
            "mask = capacity - 1 needs a power of two"
        );
        Self {
            hashes: vec![0u64; capacity_pow2],
            ids: vec![0u16; capacity_pow2],
            mask: narrow(capacity_pow2 - 1),
            touched: Vec::with_capacity(MAX_SYMS),
        }
    }

    fn clear(&mut self) {
        for &slot in &self.touched {
            self.hashes[slot as usize] = 0;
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
        symbol_slices: &mut Vec<PhraseSpan>,
    ) -> bool {
        // Hash `0` marks an empty slot, so a phrase that hashes to `0` is stored as `1`;
        // colliding phrases are still told apart by the byte comparison below.
        let hash = if hash == 0 { 1 } else { hash };
        assert!(
            self.touched.len() * 2 < self.hashes.len(),
            "round_cap <= MAX_SYMS keeps the phrase set under half full"
        );
        let mut slot_idx = u64_to_usize(hash & u64::from(self.mask));
        for _ in 0..self.hashes.len() {
            let existing_hash = self.hashes[slot_idx];
            if existing_hash == 0 {
                let id: u16 = narrow(symbol_slices.len());
                let offset = table_bytes.len();
                for part in parts {
                    table_bytes.extend_from_slice(part);
                }
                symbol_slices.push(PhraseSpan::new(offset, total_len));
                self.hashes[slot_idx] = hash;
                self.ids[slot_idx] = id;
                self.touched.push(narrow(slot_idx));
                return true;
            }
            if existing_hash == hash {
                let span = symbol_slices[usize::from(self.ids[slot_idx])];
                if span.len() == total_len {
                    let existing = span.bytes(table_bytes);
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
            slot_idx = (slot_idx + 1) & self.mask as usize;
        }
        unreachable!("the phrase set is under half full (asserted above), so a slot is empty")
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
    /// Occupied `pair_keys` slot indices, so `reset_counts` touches only those.
    pair_touched: Vec<u32>,
    dedup: FlatPhraseSet,
    table_bytes: Vec<u8>,
    symbol_slices: Vec<PhraseSpan>,
    next_bytes: Vec<u8>,
    next_slices: Vec<PhraseSpan>,
    u8_bytes: Vec<u8>,
    u8_slices: Vec<PhraseSpan>,
    u8_usage: Vec<u64>,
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
            u8_bytes: Vec::with_capacity(4096),
            u8_slices: Vec::with_capacity(256),
            u8_usage: Vec::with_capacity(256),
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
            self.pair_keys[slot as usize] = u32::MAX;
            self.pair_counts[slot as usize] = 0;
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
    /// Phrases the next generation may hold (at most `MAX_SYMS`).
    round_cap: u32,
    is_final_round: bool,
    total_raw: u64,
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
        let (scanned_raw, valid_nonempty, present) = scan_present_bytes(rows, extra);
        if scanned_raw == 0 {
            return (Arc::new(Self::empty()), SymbolEncoder::empty());
        }
        let total_raw = target_raw_bytes.max(scanned_raw);
        let distinct_bytes: usize = present.iter().map(|word| word.count_ones() as usize).sum();
        let rounds = usize::from(config.train_rounds);
        let max_symbols = usize::from(config.max_symbols);
        let block_cap = (total_raw / 40).clamp(256, MAX_SYMS);
        let allow_u12 = max_symbols > 256 && block_cap > 256 && total_raw >= U12_MIN_RAW_BYTES;
        let split_sample = collect_training_and_val_samples(
            rows,
            extra,
            scanned_raw,
            total_raw,
            valid_nonempty,
            rounds,
            allow_u12,
        );
        let train_samples = &split_sample.train;
        let train_scale = (total_raw as f64) / (split_sample.train_bytes as f64);
        let (eval_samples, eval_scale, has_holdout) = if split_sample.val_bytes > 0 {
            (
                split_sample.val.as_slice(),
                (total_raw as f64) / (split_sample.val_bytes as f64),
                true,
            )
        } else {
            (train_samples.as_slice(), train_scale, false)
        };
        let u8_pool_cap = (distinct_bytes + 512).min(768);
        let train_ctx = TrainContext {
            train_samples,
            present,
            distinct_bytes: narrow(distinct_bytes),
            rounds: config.train_rounds,
            total_raw: total_raw as u64,
            train_scale,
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

            // Stage 1: Always train a clean `U8`-native table (compact `<= 768` merge pool) so
            // `U8` is never a degraded top-256 slice of a fragmented 1,600–4,096-entry `U12` pool,
            // and so `U12` competes apples-to-apples against a real `U8` dictionary on `eval_samples`.
            let Some(u8_est_total) = train_u8_stage(
                sym_scratch,
                &train_ctx,
                eval_samples,
                eval_scale,
                u8_pool_cap,
                allow_u12,
            ) else {
                return build_final_table_slice(
                    &sym_scratch.u8_bytes,
                    &sym_scratch.u8_slices,
                    &sym_scratch.u8_usage,
                    SymbolWidth::U8,
                    None,
                );
            };

            // Stage 2: Train a dedicated `U12` table cleanly from single bytes and accept it iff
            // it beats the native `U8` candidate by `> 3%` out-of-sample (amortizing `U12`'s
            // slower 12-bit decode path and larger dictionary).
            let wide_cap = max_symbols.min(block_cap);
            let wide_single = run_generation_rounds(sym_scratch, &train_ctx, wide_cap);
            let (active_wide_syms, u12_est_total) = measure_wide_candidate(
                sym_scratch,
                train_samples,
                eval_samples,
                &wide_single,
                train_scale,
                eval_scale,
                has_holdout,
            );

            if active_wide_syms.len() > 256 && (u8_est_total as f64) > (u12_est_total as f64) * 1.03
            {
                let missing_singles = if universal_u12 { Some(present) } else { None };
                build_final_table(
                    &sym_scratch.table_bytes,
                    &sym_scratch.symbol_slices,
                    &sym_scratch.usage,
                    &active_wide_syms,
                    SymbolWidth::U12,
                    missing_singles,
                )
            } else {
                build_final_table_slice(
                    &sym_scratch.u8_bytes,
                    &sym_scratch.u8_slices,
                    &sym_scratch.u8_usage,
                    SymbolWidth::U8,
                    None,
                )
            }
        })
    }
}

/// Immutable sample statistics and schedule shared across Stage 1 (`U8`) and Stage 2 (`U12`)
/// dictionary training.
struct TrainContext<'a> {
    train_samples: &'a [&'a [u8]],
    present: [u64; 4],
    /// Distinct byte values in the sample (`<= 256`).
    distinct_bytes: u16,
    rounds: u8,
    total_raw: u64,
    train_scale: f64,
}

/// Train the clean `U8`-native candidate into `sym_scratch.u8_*`.
/// Returns `Some(u8_est_total)` when Stage 2 (`U12`) should compete against it, or `None` when
/// `sym_scratch.u8_*` should be emitted immediately.
fn train_u8_stage(
    sym_scratch: &mut SymbolTrainScratch,
    ctx: &TrainContext<'_>,
    eval_samples: &[&[u8]],
    eval_scale: f64,
    u8_pool_cap: usize,
    allow_u12: bool,
) -> Option<usize> {
    if ctx.distinct_bytes == 256 {
        // All 256 byte values are present: `U8` has zero slots for multi-byte phrases.
        seed_single_byte_symbols(sym_scratch, ctx.present);
        sym_scratch.u8_bytes.clear();
        sym_scratch.u8_slices.clear();
        sym_scratch.u8_usage.clear();
        sym_scratch
            .u8_bytes
            .extend_from_slice(&sym_scratch.table_bytes);
        sym_scratch
            .u8_slices
            .extend_from_slice(&sym_scratch.symbol_slices);
        sym_scratch.u8_usage.resize(256, 1);
        if !allow_u12 || ctx.total_raw < U12_MIN_PAYLOAD_BYTES as u64 {
            return None;
        }
        return Some(4 + 256 + 256 + u64_to_usize(ctx.total_raw));
    }

    let u8_single = run_generation_rounds(sym_scratch, ctx, u8_pool_cap);
    count_train_usage(sym_scratch, ctx.train_samples, &u8_single);
    let u8_selected = select_top_u8_symbols(
        &sym_scratch.symbol_slices,
        &sym_scratch.usage,
        usize::from(ctx.distinct_bytes),
        ctx.train_scale,
    );
    if !allow_u12 || u8_selected.len() < 256 {
        sym_scratch.u8_bytes.clear();
        sym_scratch.u8_slices.clear();
        sym_scratch.u8_usage.clear();
        for &old_idx in &u8_selected {
            let span = sym_scratch.symbol_slices[old_idx];
            let dst_offset = sym_scratch.u8_bytes.len();
            sym_scratch
                .u8_bytes
                .extend_from_slice(span.bytes(&sym_scratch.table_bytes));
            sym_scratch
                .u8_slices
                .push(PhraseSpan::new(dst_offset, span.len()));
            sym_scratch.u8_usage.push(sym_scratch.usage[old_idx]);
        }
        return None;
    }
    let (payload_est, total_est) =
        stash_and_evaluate_u8_candidate(sym_scratch, &u8_selected, eval_samples, eval_scale);
    if payload_est < U12_MIN_PAYLOAD_BYTES {
        return None;
    }
    Some(total_est)
}

fn run_generation_rounds(
    sym_scratch: &mut SymbolTrainScratch,
    ctx: &TrainContext<'_>,
    max_dict_entries: usize,
) -> [u16; 256] {
    let (mut single_code, present_bytes, present_count) =
        init_single_byte_generation(sym_scratch, ctx.present);
    let distinct_bytes = usize::from(ctx.distinct_bytes);
    for round in 0..ctx.rounds {
        let round_cap = if round == 0 {
            max_dict_entries.min(distinct_bytes + 1280)
        } else if round == 1 && ctx.rounds >= 3 {
            max_dict_entries.min(distinct_bytes + 2560)
        } else {
            max_dict_entries
        };
        let is_final_round = round + 1 == ctx.rounds;

        let new_merges = run_generation_round(
            sym_scratch,
            ctx.train_samples,
            &mut single_code,
            &present_bytes[..present_count],
            TrainingRoundParams {
                round_cap: narrow(round_cap),
                is_final_round,
                total_raw: ctx.total_raw,
                scale: ctx.train_scale,
            },
        );
        if new_merges == 0 {
            break;
        }
    }
    single_code
}

fn count_train_usage(
    scratch: &mut SymbolTrainScratch,
    train_samples: &[&[u8]],
    single_code: &[u16; 256],
) -> usize {
    scratch.index.rebuild_sparse(
        &mut scratch.index_scratch,
        &scratch.table_bytes,
        &scratch.symbol_slices,
    );
    scratch.usage.clear();
    scratch.usage.resize(scratch.symbol_slices.len(), 0);
    let mut train_tokens = 0usize;
    for &row in train_samples {
        scratch.tokenize(row, false, single_code);
        train_tokens += scratch.token_buffer.len();
        for &id in &scratch.token_buffer {
            scratch.usage[usize::from(id)] += 1;
        }
    }
    train_tokens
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

/// Single fused pass computing total raw bytes, non-empty valid item count, and a 256-bit
/// byte-presence bitmap (guaranteeing zero escapes for every byte occurring in the block).
fn scan_present_bytes<'a, R: RowSource<'a>>(
    rows: &R,
    extra: &[&'a [u8]],
) -> (usize, usize, [u64; 4]) {
    let mut total_raw = 0usize;
    let mut valid_nonempty = 0usize;
    let mut present = [0u64; 4];
    for row_idx in 0..rows.len() {
        if !rows.is_valid(row_idx) {
            continue;
        }
        let row = rows.row(row_idx);
        if !row.is_empty() {
            valid_nonempty += 1;
            accumulate_present(row, &mut total_raw, &mut present);
        }
    }
    for &slice in extra {
        if !slice.is_empty() {
            valid_nonempty += 1;
            accumulate_present(slice, &mut total_raw, &mut present);
        }
    }
    (total_raw, valid_nonempty, present)
}

/// Disjoint training and out-of-sample validation slices collected for symbol dictionary training.
///
/// Each side holds at most the sampling budget plus one tile, far below 4 GiB.
struct TrainingSplit<'a> {
    train: Vec<&'a [u8]>,
    train_bytes: u32,
    val: Vec<&'a [u8]>,
    val_bytes: u32,
}

impl<'a> TrainingSplit<'a> {
    fn total_bytes(&self) -> usize {
        self.train_bytes as usize + self.val_bytes as usize
    }

    #[inline]
    fn push_slice(&mut self, slice: &'a [u8], to_val: bool) {
        let slice_bytes: u32 = narrow(slice.len());
        if to_val {
            self.val.push(slice);
            self.val_bytes += slice_bytes;
        } else {
            self.train.push(slice);
            self.train_bytes += slice_bytes;
        }
    }
}

/// Accumulator building the disjoint train/validation tile split while tracking long rows for
/// round-robin top-up.
struct SampleCollector<'a> {
    split: TrainingSplit<'a>,
    /// Rows longer than one tile, each with the tile index it was first sampled at.
    long_rows: Vec<(&'a [u8], u32)>,
    /// Tiles taken so far (bounded by the sampling budget, as each tile holds a byte or more).
    taken: u32,
    want_val: bool,
}

impl<'a> SampleCollector<'a> {
    #[inline]
    fn total_bytes(&self) -> usize {
        self.split.total_bytes()
    }

    /// Record one row's initial bounded (`<= MAX_TRAINING_SAMPLE_CHUNK_BYTES`) tile into `split`,
    /// remembering long rows for optional round-robin tiling.
    #[inline]
    fn take_initial_row_tile(&mut self, row: &'a [u8]) {
        let cur_taken = self.taken as usize;
        self.taken += 1;
        let to_val = self.want_val && (cur_taken % 4 == 3);
        if row.len() <= MAX_TRAINING_SAMPLE_CHUNK_BYTES {
            self.split.push_slice(row, to_val);
            return;
        }
        let num_tiles = row.len() / MAX_TRAINING_SAMPLE_CHUNK_BYTES;
        let init_tile = if num_tiles <= 1 {
            0
        } else {
            cur_taken.wrapping_mul(7) % num_tiles
        };
        self.long_rows.push((row, narrow(init_tile)));
        let start = init_tile * MAX_TRAINING_SAMPLE_CHUNK_BYTES;
        self.split
            .push_slice(&row[start..start + MAX_TRAINING_SAMPLE_CHUNK_BYTES], to_val);
    }

    fn top_up_long_row_tiles(&mut self, combined_budget: usize) {
        let mut offset_step = 1usize;
        while self.split.total_bytes() < combined_budget {
            let mut added_any = false;
            for &(row, init_tile) in &self.long_rows {
                let num_tiles = row.len() / MAX_TRAINING_SAMPLE_CHUNK_BYTES;
                if offset_step >= num_tiles {
                    continue;
                }
                let tile_idx = (init_tile as usize + offset_step) % num_tiles;
                let start = tile_idx * MAX_TRAINING_SAMPLE_CHUNK_BYTES;
                let to_val = self.want_val && (self.taken % 4 == 3);
                self.taken += 1;
                self.split
                    .push_slice(&row[start..start + MAX_TRAINING_SAMPLE_CHUNK_BYTES], to_val);
                added_any = true;
                if self.split.total_bytes() >= combined_budget {
                    break;
                }
            }
            if !added_any {
                break;
            }
            offset_step += 1;
        }
    }
}

fn sample_rows_strided<'a, R: RowSource<'a>>(
    rows: &R,
    stride: usize,
    dense_rows: bool,
    combined_budget: usize,
    hard_cap: usize,
    collector: &mut SampleCollector<'a>,
) {
    // When `coprime_stride` rounds up (e.g. raw stride 2..5 -> 7), a single pass at offset 0
    // under-samples `combined_budget`. Stepping through disjoint phases `p * (stride / 2) % stride`
    // (guaranteed to visit all residues since `gcd(2k + 1, k) == 1`) fills the budget evenly
    // without ever revisiting a row. With `stride == 1` there is one pass at phase 0, and the
    // floor of 1 only keeps the step well defined.
    let phase_step = (stride / 2).max(1);
    for pass in 0..stride {
        let phase = (pass * phase_step) % stride;
        let pass_cap = if pass == 0 { hard_cap } else { combined_budget };
        if dense_rows {
            let mut row_idx = phase;
            while row_idx < rows.len() {
                let row = rows.row(row_idx);
                if !row.is_empty() {
                    collector.take_initial_row_tile(row);
                    if collector.total_bytes() >= pass_cap {
                        return;
                    }
                }
                row_idx += stride;
            }
        } else {
            let mut valid_seen = 0usize;
            for row_idx in 0..rows.len() {
                if !rows.is_valid(row_idx) {
                    continue;
                }
                let row = rows.row(row_idx);
                if row.is_empty() {
                    continue;
                }
                if valid_seen % stride == phase {
                    collector.take_initial_row_tile(row);
                    if collector.total_bytes() >= pass_cap {
                        return;
                    }
                }
                valid_seen += 1;
            }
        }
        if collector.total_bytes() >= combined_budget {
            break;
        }
    }
}

/// Collect a chunk-aware coprime-strided training sample plus a strictly disjoint out-of-sample
/// validation split whenever `allow_u12` is active and training subsamples the target block.
fn collect_training_and_val_samples<'a, R: RowSource<'a>>(
    rows: &R,
    extra: &[&'a [u8]],
    scanned_raw: usize,
    total_raw: usize,
    valid_nonempty: usize,
    rounds: usize,
    allow_u12: bool,
) -> TrainingSplit<'a> {
    let train_budget = match rounds {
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
    let needs_generalization = total_raw > scanned_raw || scanned_raw > train_budget;
    let want_val =
        allow_u12 && needs_generalization && (valid_nonempty >= 6 || scanned_raw >= 4 * 1024);
    let val_budget = if want_val {
        (train_budget / 3).clamp(4 * 1024, 12 * 1024)
    } else {
        0
    };
    let combined_budget = train_budget + val_budget;
    let hard_cap = combined_budget + 4096;

    assert!(
        valid_nonempty > 0,
        "train_impl returns early when no row has bytes"
    );
    let avg_chunk = (scanned_raw / valid_nonempty).clamp(1, MAX_TRAINING_SAMPLE_CHUNK_BYTES);
    // Rows longer than the whole budget still yield one sampled item, not zero.
    let target_items = (combined_budget / avg_chunk).max(1);
    let stride = if valid_nonempty <= target_items {
        1
    } else {
        coprime_stride(valid_nonempty / target_items)
    };

    let split = TrainingSplit {
        train: Vec::with_capacity(target_items.min(MAX_SYMS) + 16),
        train_bytes: 0,
        val: Vec::with_capacity(if want_val {
            (target_items / 2).min(MAX_SYMS) + 16
        } else {
            0
        }),
        val_bytes: 0,
    };

    let dense_rows = !rows.has_nulls() && valid_nonempty * 2 >= rows.len() + extra.len();
    let mut collector = SampleCollector {
        split,
        long_rows: Vec::new(),
        taken: 0,
        want_val,
    };
    sample_rows_strided(
        rows,
        stride,
        dense_rows,
        combined_budget,
        hard_cap,
        &mut collector,
    );

    if collector.total_bytes() < hard_cap && !extra.is_empty() {
        let mut extra_idx = 0usize;
        while extra_idx < extra.len() {
            let slice = extra[extra_idx];
            if !slice.is_empty() {
                collector.take_initial_row_tile(slice);
                if collector.total_bytes() >= hard_cap {
                    break;
                }
            }
            extra_idx += stride;
        }
    }

    if collector.total_bytes() < combined_budget && !collector.long_rows.is_empty() {
        collector.top_up_long_row_tiles(combined_budget);
    }

    let mut split = collector.split;
    if split.train.is_empty() && !split.val.is_empty() {
        std::mem::swap(&mut split.train, &mut split.val);
        std::mem::swap(&mut split.train_bytes, &mut split.val_bytes);
    }
    assert!(
        split.train_bytes > 0,
        "some row has bytes (valid_nonempty > 0), and sampling takes rows until its budget is met"
    );

    split
}

/// Reset `scratch`'s symbol table to one single-byte symbol per byte in `present`, in byte order.
fn seed_single_byte_symbols(scratch: &mut SymbolTrainScratch, present: [u64; 4]) {
    scratch.table_bytes.clear();
    scratch.symbol_slices.clear();
    for byte in 0u8..=u8::MAX {
        if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
            let offset = scratch.table_bytes.len();
            scratch.table_bytes.push(byte);
            scratch.symbol_slices.push(PhraseSpan::new(offset, 1));
        }
    }
}

/// Seed the single-byte generation and return `(single_code, present_bytes, present_count)`:
/// each present byte's symbol id (`u16::MAX` if absent) and the present bytes in order.
fn init_single_byte_generation(
    scratch: &mut SymbolTrainScratch,
    present: [u64; 4],
) -> ([u16; 256], [u8; 256], usize) {
    seed_single_byte_symbols(scratch, present);
    let mut single_code = [u16::MAX; 256];
    let mut present_bytes = [0u8; 256];
    let mut present_count = 0usize;
    for span in &scratch.symbol_slices {
        let byte = scratch.table_bytes[span.offset()];
        single_code[usize::from(byte)] = narrow(present_count);
        present_bytes[present_count] = byte;
        present_count += 1;
    }
    (single_code, present_bytes, present_count)
}

/// Tokenize `samples` under the current generation and accumulate single-symbol and adjacent-pair
/// frequencies into `scratch.symbol_counts` and `scratch.pair_*`.
fn accumulate_sample_pair_counts(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
) {
    let max_phrase_len = usize::from(MAX_PHRASE_LEN);
    for &row in samples {
        scratch.tokenize(row, false, single_code);
        let token_len = scratch.token_buffer.len();
        for token_idx in 0..token_len {
            let first = scratch.token_buffer[token_idx];
            scratch.symbol_counts[usize::from(first)] += 1;
            if token_idx + 1 < token_len {
                let second = scratch.token_buffer[token_idx + 1];
                let merged_len = scratch.symbol_slices[usize::from(first)].len()
                    + scratch.symbol_slices[usize::from(second)].len();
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
                            scratch.pair_touched.push(narrow(slot_idx));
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
        let phrase_len = scratch.symbol_slices[id].len();
        if phrase_len >= 2 && count >= min_keep_count {
            scratch.heap.push(HeapCandidate {
                gain: u64::from(count) * (phrase_len as u64 - 1),
                kind: CandidateKind::Single(narrow(id)),
            });
        }
    }
    for &slot in &scratch.pair_touched {
        let count = scratch.pair_counts[slot as usize];
        if count < min_merge_count {
            continue;
        }
        let key = scratch.pair_keys[slot as usize];
        let first = (key >> 16) as u16;
        let second = (key & 0xFFFF) as u16;
        let merged_len = scratch.symbol_slices[usize::from(first)].len()
            + scratch.symbol_slices[usize::from(second)].len();
        scratch.heap.push(HeapCandidate {
            gain: u64::from(count) * (merged_len as u64 - 1),
            kind: CandidateKind::Pair(first, second, slot),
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

    accumulate_sample_pair_counts(scratch, samples, single_code);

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
        let id: u16 = narrow(scratch.next_slices.len());
        single_code[usize::from(byte)] = id;
        let hash = fnv64_parts(&[&[byte]]);
        let inserted = scratch.dedup.insert_if_new(
            hash,
            &[&[byte]],
            1,
            &mut scratch.next_bytes,
            &mut scratch.next_slices,
        );
        assert!(
            inserted,
            "single bytes go first into a cleared set, and present_bytes has no duplicates"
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

    while next_slices.len() < params.round_cap as usize {
        let Some(top) = heap.pop() else {
            break;
        };
        match top.kind {
            CandidateKind::Single(first) => {
                let live_count = symbol_counts[usize::from(first)];
                if live_count < min_keep_count {
                    continue;
                }
                let first_span = symbol_slices[usize::from(first)];
                let first_len = first_span.len();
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
                let first_slice = first_span.bytes(table_bytes);
                let hash = fnv64_parts(&[first_slice]);
                // A phrase already kept this round (e.g. produced by an earlier merge) is not
                // added twice, so a `false` (duplicate) result is intentionally ignored.
                let _ =
                    dedup.insert_if_new(hash, &[first_slice], first_len, next_bytes, next_slices);
            }
            CandidateKind::Pair(first, second, slot) => {
                let live_count = pair_counts[slot as usize];
                if live_count < min_merge_count {
                    continue;
                }
                let first_span = symbol_slices[usize::from(first)];
                let second_span = symbol_slices[usize::from(second)];
                let merged_len = first_span.len() + second_span.len();
                let live_gain = u64::from(live_count) * (merged_len as u64 - 1);
                if live_gain < top.gain {
                    heap.push(HeapCandidate {
                        gain: live_gain,
                        kind: top.kind,
                    });
                    continue;
                }
                // `live_count >= min_merge_count` (2) here, so `live_count - 1` cannot underflow.
                if params.is_final_round
                    && (((live_count - 1) as f64) * params.scale * 1.5 <= (1 + merged_len) as f64)
                {
                    continue;
                }
                let first_slice = first_span.bytes(table_bytes);
                let second_slice = second_span.bytes(table_bytes);
                let hash = fnv64_parts(&[first_slice, second_slice]);
                if dedup.insert_if_new(
                    hash,
                    &[first_slice, second_slice],
                    merged_len,
                    next_bytes,
                    next_slices,
                ) {
                    // Heuristic remaining-count estimate: one occurrence can sit in two merged
                    // pairs (as left and as right element), so the subtractions can exceed the
                    // count; saturating at 0 ("no occurrences left") is the intended floor.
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
    train_samples: &[&[u8]],
    eval_samples: &[&[u8]],
    single_code: &[u16; 256],
    train_scale: f64,
    eval_scale: f64,
    has_holdout: bool,
) -> (Vec<usize>, usize) {
    let train_tokens_wide = count_train_usage(scratch, train_samples, single_code);

    // Prune `active_wide_syms` strictly using `train_usage` (zero validation leakage):
    // when subsampling (`has_holdout`), apply Good-Turing shrinkage for pair-merge selection bias
    // and require each kept phrase's expected incremental savings to exceed its `1 + phrase_len`
    // dictionary wire cost.
    let active_wide_syms: Vec<usize> = (0..scratch.symbol_slices.len())
        .filter(|&symbol_idx| {
            let phrase_len = scratch.symbol_slices[symbol_idx].len();
            if phrase_len == 1 {
                return true;
            }
            let hits = scratch.usage[symbol_idx];
            if hits == 0 {
                return false;
            }
            let expected_hits = if has_holdout {
                (hits as f64) + ((hits as f64) - 0.75).max(0.0) * (train_scale - 1.0)
            } else {
                hits as f64
            };
            let min_hits = if !has_holdout || train_scale < 6.0 {
                2
            } else {
                1
            };
            let gain_per_hit = if train_scale < 6.0 {
                1.5
            } else {
                ((phrase_len as f64) - 1.5).max(0.5)
            };
            hits >= min_hits && expected_hits * gain_per_hit > (1 + phrase_len) as f64
        })
        .collect();

    let wide_dict_bytes: usize = 4 + active_wide_syms
        .iter()
        .map(|&symbol_idx| 1 + scratch.symbol_slices[symbol_idx].len())
        .sum::<usize>();

    let eval_tokens_wide = if !has_holdout && active_wide_syms.len() == scratch.symbol_slices.len()
    {
        train_tokens_wide
    } else {
        // Measure the exact pruned `active_wide_syms` table on `eval_samples` (disjoint holdout
        // when subsampling) so `U12` vs `U8` gating is strictly out-of-sample.
        scratch.next_bytes.clear();
        scratch.next_slices.clear();
        let mut wide_single = [u16::MAX; 256];
        for (new_id, &old_idx) in active_wide_syms.iter().enumerate() {
            let span = scratch.symbol_slices[old_idx];
            let phrase = span.bytes(&scratch.table_bytes);
            let next_offset = scratch.next_bytes.len();
            scratch.next_bytes.extend_from_slice(phrase);
            scratch
                .next_slices
                .push(PhraseSpan::new(next_offset, span.len()));
            if span.len() == 1 {
                wide_single[usize::from(phrase[0])] = narrow(new_id);
            }
        }
        scratch.index.rebuild_sparse(
            &mut scratch.index_scratch,
            &scratch.next_bytes,
            &scratch.next_slices,
        );
        let mut tokens = 0usize;
        for &row in eval_samples {
            scratch.tokenize(row, true, &wide_single);
            tokens += scratch.token_buffer.len();
        }
        tokens
    };

    let u12_eval_bytes = (eval_tokens_wide * 3).div_ceil(2);
    let u12_est_total = wide_dict_bytes + f64_to_usize((u12_eval_bytes as f64) * eval_scale);
    (active_wide_syms, u12_est_total)
}

/// Select the top `<= 256` `U8` symbols, pruning multi-byte phrases whose expected payload savings
/// do not pay for their `1 + phrase_len` dictionary wire cost.
fn select_top_u8_symbols(
    symbol_slices: &[PhraseSpan],
    usage: &[u64],
    distinct_bytes: usize,
    train_scale: f64,
) -> Vec<usize> {
    let subsampled = train_scale > 1.05;
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(u64, usize)> = Vec::with_capacity(symbol_slices.len());
    for (symbol_idx, span) in symbol_slices.iter().enumerate() {
        let phrase_len = span.len();
        if phrase_len == 1 {
            singles.push(symbol_idx);
            continue;
        }
        let hits = usage[symbol_idx];
        if hits == 0 {
            continue;
        }
        let expected_hits = if subsampled {
            (hits as f64) + ((hits as f64) - 0.75).max(0.0) * (train_scale - 1.0)
        } else {
            (hits as f64) * train_scale
        };
        let min_hits = if subsampled { 1 } else { 2 };
        if hits >= min_hits && expected_hits * ((phrase_len - 1) as f64) > (1 + phrase_len) as f64 {
            multis.push((hits * (phrase_len as u64 - 1), symbol_idx));
        }
    }
    multis.sort_unstable_by_key(|entry| Reverse(entry.0));

    let mut u8_selected = Vec::with_capacity(256);
    u8_selected.extend_from_slice(&singles);
    assert!(
        singles.len() <= 256,
        "a table holds each single-byte symbol at most once"
    );
    let slots = 256 - singles.len();
    for &(_, symbol_idx) in multis.iter().take(slots) {
        u8_selected.push(symbol_idx);
    }
    u8_selected
}

/// Pack the clean `U8` candidate into `scratch.u8_*`, evaluate its exact out-of-sample wire cost
/// on `eval_samples`, and return `(est_payload_bytes, est_total_bytes)`.
fn stash_and_evaluate_u8_candidate(
    scratch: &mut SymbolTrainScratch,
    u8_selected: &[usize],
    eval_samples: &[&[u8]],
    eval_scale: f64,
) -> (usize, usize) {
    scratch.next_bytes.clear();
    scratch.next_slices.clear();
    scratch.u8_usage.clear();
    let mut u8_single = [u16::MAX; 256];
    for (new_id, &old_idx) in u8_selected.iter().enumerate() {
        let span = scratch.symbol_slices[old_idx];
        let phrase = span.bytes(&scratch.table_bytes);
        let next_offset = scratch.next_bytes.len();
        scratch.next_bytes.extend_from_slice(phrase);
        scratch
            .next_slices
            .push(PhraseSpan::new(next_offset, span.len()));
        scratch.u8_usage.push(scratch.usage[old_idx]);
        if span.len() == 1 {
            u8_single[usize::from(phrase[0])] = narrow(new_id);
        }
    }
    scratch.index.rebuild_sparse(
        &mut scratch.index_scratch,
        &scratch.next_bytes,
        &scratch.next_slices,
    );
    let mut u8_tokens = 0usize;
    for &row in eval_samples {
        scratch.tokenize(row, true, &u8_single);
        u8_tokens += scratch.token_buffer.len();
    }
    let u8_dict_wire = 4 + scratch.next_slices.len() + scratch.next_bytes.len();
    let u8_est_payload = f64_to_usize((u8_tokens as f64) * eval_scale);
    std::mem::swap(&mut scratch.u8_bytes, &mut scratch.next_bytes);
    std::mem::swap(&mut scratch.u8_slices, &mut scratch.next_slices);
    (u8_est_payload, u8_dict_wire + u8_est_payload)
}

fn build_final_table_slice(
    table_bytes: &[u8],
    symbol_slices: &[PhraseSpan],
    usage: &[u64],
    width: SymbolWidth,
    universal_present: Option<[u64; 4]>,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    let all_indices: Vec<usize> = (0..symbol_slices.len()).collect();
    build_final_table(
        table_bytes,
        symbol_slices,
        usage,
        &all_indices,
        width,
        universal_present,
    )
}

fn build_final_table(
    table_bytes: &[u8],
    symbol_slices: &[PhraseSpan],
    usage: &[u64],
    selected: &[usize],
    width: SymbolWidth,
    universal_present: Option<[u64; 4]>,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    // Assign the lowest symbol IDs to the most frequent symbols so hot phrases pack tightly
    // into the first cache lines of `table16` / `lens_pad` (deterministic tie-break by index).
    let mut ordered = selected.to_vec();
    ordered.sort_unstable_by_key(|&idx| (Reverse(usage[idx]), idx));

    let mut missing_bytes = Vec::new();
    if let Some(present) = universal_present {
        for byte in 0u8..=u8::MAX {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) == 0 {
                missing_bytes.push(byte);
            }
        }
        // Evict lowest-usage multi-byte phrases if needed to fit all 256 single bytes in 4096.
        if ordered.len() + missing_bytes.len() > MAX_SYMS {
            let mut to_drop = ordered.len() + missing_bytes.len() - MAX_SYMS;
            let mut pos = ordered.len();
            while to_drop > 0 && pos > 0 {
                pos -= 1;
                if symbol_slices[ordered[pos]].len() > 1 {
                    ordered.remove(pos);
                    to_drop -= 1;
                }
            }
            assert_eq!(
                to_drop, 0,
                "single bytes number at most 256, so enough multi-byte phrases exist to evict"
            );
        }
    }

    let symbol_count = ordered.len() + missing_bytes.len();
    let table_cap = symbol_table_capacity(width, symbol_count);
    let mut lens_pad = vec![0u8; table_cap];
    let mut table16 = vec![[0u8; 16]; table_cap];
    let mut max_len = 0u8;

    for (dst_id, &old_idx) in ordered.iter().enumerate() {
        let span = symbol_slices[old_idx];
        let phrase_len = span.len();
        lens_pad[dst_id] = narrow(phrase_len);
        table16[dst_id][..phrase_len].copy_from_slice(span.bytes(table_bytes));
        max_len = max_len.max(lens_pad[dst_id]);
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
        symbol_count: narrow(symbol_count),
        max_len,
    });
    dict.assert_wire_rules();
    let encoder = SymbolEncoder::from_table(Arc::clone(&dict));
    (dict, encoder)
}
