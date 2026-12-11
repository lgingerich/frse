//! Unified deterministic in-place token-BPE symbol dictionary trainer and reusable scratch
//! workspace.
//!
//! Uses a reusable [`SymbolTrainScratch`] workspace (lazy, releasable TLS), a `K`-proportional
//! training sample (`64 * K` bytes: `16 KiB` for `U8`, up to `256 KiB` for `U12`), flat in-place
//! token-stream BPE with automatic dead-stepping-stone reclamation, principled wire-cost pruning,
//! and out-of-sample total wire-byte gating comparing a clean `U8`-native candidate against a
//! `U12` candidate.

use std::cell::Cell;
use std::cmp::Reverse;
use std::marker::PhantomData;
use std::sync::Arc;

use super::encode::SymbolEncoder;
use super::index::{IndexScratch, PhraseIndex, PhraseSpan, Short2LutGuard};
use super::{PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolTable, SymbolWidth, symbol_table_capacity};
use crate::config::{CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, coprime_stride, fnv64_parts};
use crate::util::input::RowSource;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Slots in the open-addressed pair-count and round-merge table (`131_072` slots).
const PAIR_TABLE_SIZE: usize = 131_072;
const PAIR_TABLE_MASK: usize = PAIR_TABLE_SIZE - 1;
/// Right shift that keeps the top `log2(PAIR_TABLE_SIZE)` bits of a Fibonacci hash as the slot.
const PAIR_TABLE_HASH_SHIFT: u32 = u32::BITS - PAIR_TABLE_SIZE.trailing_zeros();
/// Linear-probe steps before a pair is left uncounted for this round. Pair counts only rank
/// merge candidates, so a dropped pair costs at most one missed merge, never correctness.
const PAIR_TABLE_PROBES_MAX: usize = 12;
const _: () = assert!(PAIR_TABLE_SIZE.is_power_of_two());

/// Maximum cumulative symbols (including reclaimed dead stepping stones) materialized across BPE
/// rounds before final pruning down to `<= final_cap <= SYMBOLS_MAX`.
const POOL_CAP: usize = 16_384;
/// Capacity of `FlatPhraseSet` (`2 * POOL_CAP`), keeping load factor strictly `< 50%`.
const DEDUP_CAPACITY: usize = 2 * POOL_CAP;
/// Row separator in the flat in-place token stream (disjoint from all symbol IDs `< POOL_CAP`).
const TOKEN_SENTINEL: u16 = u16::MAX;
const _: () = assert!(POOL_CAP < TOKEN_SENTINEL as usize);
const _: () = assert!(DEDUP_CAPACITY.is_power_of_two());

/// Training sample bytes budgeted per target dictionary slot (`64 * K`: `16 KiB` for `U8`, up to
/// `256 KiB` for `U12`).
const BYTES_PER_SLOT: usize = 64;
/// Minimum training sample budget (capped by available scanned raw bytes).
const MIN_SAMPLE_BUDGET: usize = 4096;
/// Minimum non-empty rows required for strictly row-disjoint train/validation splitting.
/// Below this count (e.g. a few multi-kilobyte blobs), we fall back to tile-disjoint splitting so
/// validation still receives slices.
const ROW_DISJOINT_MIN_ROWS: usize = 8;
/// Maximum bounded refill rounds after the scheduled `stage.rounds` to reclaim dictionary slots
/// vacated by dead stepping stones or overlapping merges in the final round.
const REFILL_ROUNDS_MAX: usize = 4;

/// Wide-candidate (`U12`) code width in bytes: a kept phrase of `len` bytes saves `len - 1.5`
/// bytes per hit.
const U12_CODE_BYTES: f64 = 1.5;
/// Lowest per-hit saving credited to a wide phrase, so a 2-byte phrase (`2 - 1.5`) is not
/// pruned on a saving estimate that rounds to nothing.
const U12_SAVING_BYTES_PER_HIT_MIN: f64 = 0.5;
/// Good-Turing-style discount on each training hit before scaling it to the block: phrases were
/// merged because they were frequent in the training sample, which overstates their true rate.
const TRAIN_HIT_DISCOUNT: f64 = 0.75;
/// Scale threshold above which training counts are treated as subsampled for Good-Turing shrinkage.
const SUBSAMPLE_SCALE_THRESHOLD: f64 = 1.05;

/// Minimum target raw bytes before `SymbolWidth::U12` is eligible (`> 256`-entry dictionary plus
/// 50% wider codes cannot amortize on smaller anchor tables or blocks).
const U12_RAW_BYTES_MIN: usize = 32 * 1024;

/// Minimum estimated `U8` payload bytes before spending a second training pass on `U12`: even a
/// large `1.7x` phrase-length jump over `U8` saves only `~12%` of payload after the `1.5x`
/// code-width tax, which must still clear the `3%` decode margin plus extra dictionary bytes.
const U12_PAYLOAD_BYTES_MIN: usize = 24 * 1024;

/// Map `CodecConfig::train_rounds` (`1..=5`, default `4`) to the number of fast in-place token-BPE
/// rounds (`default 4 -> 10` rounds, `small-block 2 -> 5` rounds, `probe 3 -> 8` rounds).
#[inline]
const fn bpe_rounds_for(train_rounds: u8) -> usize {
    match train_rounds {
        0 => 0,
        1 => 3,
        2 => 5,
        3 => 8,
        4 => 10,
        _ => 12,
    }
}

/// `K`-proportional sample byte budget (`64 * K`, capped by `scanned_raw`).
#[inline]
fn stage_sample_budget(final_cap: usize, scanned_raw: usize) -> usize {
    (BYTES_PER_SLOT * final_cap)
        .min(scanned_raw)
        .max(MIN_SAMPLE_BUDGET.min(scanned_raw))
}

/// Target slices measured by [`SymbolTable::probe_wire_sizes`].
#[derive(Clone, Copy)]
pub(crate) struct SymbolProbeTargets<'a> {
    /// Residual rows whose per-row token offsets and total payload bytes are measured.
    pub(crate) rows: &'a [&'a [u8]],
    /// Optional anchor slices concatenated as one contiguous stream for anchor-payload sizing.
    pub(crate) anchor_slices: &'a [&'a [u8]],
}

/// Result of a scratch-resident symbol wire-size probe (no `SymbolTable` / `SymbolEncoder`
/// allocation).
pub(crate) struct SymbolProbeResult {
    /// Exact `SymbolTable::wire_len()` of the trained table.
    pub(crate) table_wire_len: u32,
    /// Packed payload byte length of `eval_rows` (`payload_byte_len(total_tokens)`).
    pub(crate) residual_payload_bytes: u32,
    /// Cumulative per-row token offsets over `eval_rows` (`eval_rows.len() + 1` entries, or empty
    /// when `eval_rows` is empty).
    pub(crate) residual_token_offsets: Vec<u32>,
    /// Packed payload byte length of `eval_anchor_slices` concatenated as one contiguous slice
    /// (matching `SymbolEncoder::encode`), or `0` when `eval_anchor_slices` is empty.
    pub(crate) anchor_payload_bytes: u32,
}

impl SymbolTable {
    /// Train a zero-escape dictionary on `rows`, scaling symbol capacity and `U8` vs `U12` wire
    /// amortization to `target_raw_bytes` when `rows` is a subsample of a larger block.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn train_scaled<'a, R: RowSource<'a>>(
        rows: &R,
        target_raw_bytes: usize,
        config: &CodecConfig,
    ) -> (Arc<Self>, SymbolEncoder) {
        let empty: &[&'a [u8]] = &[];
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
        };
        Self::train_impl(rows, &empty, options, None)
    }

    /// Train a zero-escape dictionary covering both `rows` and `extra` without allocating a
    /// combined `Vec<&[u8]>`.
    #[must_use]
    pub(crate) fn train_scaled_with_extra<'a, R: RowSource<'a>, E: RowSource<'a>>(
        rows: &R,
        extra: &E,
        target_raw_bytes: usize,
        config: &CodecConfig,
        precomputed_scan: Option<ByteScan>,
    ) -> (Arc<Self>, SymbolEncoder) {
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
        };
        Self::train_impl(rows, extra, options, precomputed_scan)
    }

    /// Train a zero-escape dictionary directly inside [`SymbolTrainScratch`] and measure exact
    /// wire sizes for `targets` without constructing `Arc<SymbolTable>`, `SymbolEncoder`,
    /// or an owned `PhraseIndex`.
    ///
    /// Returns `None` when the training input contains zero bytes (matching an empty
    /// [`SymbolTable`]).
    #[must_use]
    pub(crate) fn probe_wire_sizes<'a, R: RowSource<'a>>(
        rows: &R,
        extra: &[&'a [u8]],
        target_raw_bytes: usize,
        config: &CodecConfig,
        targets: SymbolProbeTargets<'_>,
    ) -> Option<SymbolProbeResult> {
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
        };
        run_training_and_select(rows, &extra, options, None, |session, _distinct, winner| {
            session.probe_winning_candidate(winner, targets)
        })
    }

    fn train_impl<'a, R: RowSource<'a>, E: RowSource<'a>>(
        rows: &R,
        extra: &E,
        options: TrainOptions<'_>,
        precomputed_scan: Option<ByteScan>,
    ) -> (Arc<Self>, SymbolEncoder) {
        run_training_and_select(
            rows,
            extra,
            options,
            precomputed_scan,
            |session, distinct_bytes, winner| {
                let (symbol_table, encoder) = session.materialize_winner(winner);
                assert!(
                    usize::from(symbol_table.symbol_count()) >= distinct_bytes,
                    "every present byte keeps its single-byte fallback, so encoding needs no escapes"
                );
                (symbol_table, encoder)
            },
        )
        .unwrap_or_else(|| (Arc::new(Self::empty()), SymbolEncoder::empty()))
    }
}

/// Result of the two-stage `U8` vs `U12` training tournament inside [`SymbolTrainScratch`].
enum WinningCandidate {
    /// Keep the `U8`-native table stashed in `scratch.u8_*`.
    U8,
    /// Promote the `U12` symbols indexed in `scratch.symbol_slices` / `scratch.table_bytes`.
    U12(Vec<usize>),
}

/// Shared training pipeline for [`SymbolTable::probe_wire_sizes`] and [`SymbolTable::train_impl`]:
/// scans bytes, runs Stage 1 (`U8`) on a `16 KiB` sample, optionally runs Stage 2 (`U12`) on a
/// `K`-proportional sample (up to `256 KiB`) with out-of-sample gating, and hands the winner to
/// `finish`.
fn run_training_and_select<'a, R: RowSource<'a>, E: RowSource<'a>, T>(
    rows: &R,
    extra: &E,
    options: TrainOptions<'_>,
    precomputed_scan: Option<ByteScan>,
    finish: impl FnOnce(TrainingSession<'_, U8Trained>, usize, WinningCandidate) -> T,
) -> Option<T> {
    let TrainOptions {
        target_raw_bytes,
        config,
    } = options;
    let scan = precomputed_scan.unwrap_or_else(|| scan_present_bytes(rows, extra));
    if scan.scanned_raw == 0 {
        return None;
    }
    let scanned_raw = u64_to_usize(scan.scanned_raw);
    let projected_raw =
        u64_to_usize(target_raw_bytes.max(scan.scanned_raw)).saturating_mul(config.sample_scale());
    let distinct_bytes: usize = scan
        .present
        .iter()
        .map(|word| word.count_ones() as usize)
        .sum();
    let symbols_max = usize::from(config.symbols_max());
    let block_capacity = (projected_raw / 40).clamp(256, SYMBOLS_MAX);
    let allow_u12 = symbols_max > 256 && block_capacity > 256 && projected_raw >= U12_RAW_BYTES_MIN;
    let wide_capacity = symbols_max.min(block_capacity);
    let bpe_rounds = bpe_rounds_for(config.train_rounds());

    let schedule = StageSchedule {
        projected_raw,
        distinct_bytes,
        bpe_rounds,
        allow_u12,
    };

    Some(with_symbol_scratch(|symbol_scratch| {
        let (mut session, try_u12) =
            run_u8_stage_with_sample(symbol_scratch, rows, extra, &scan, schedule);
        let winner = if try_u12 {
            let u12_budget = stage_sample_budget(wide_capacity, scanned_raw);
            let u12_split = collect_training_and_validation_samples(
                rows,
                extra,
                &scan,
                projected_raw,
                u12_budget,
                true,
            );
            let u12_train_scale = (projected_raw as f64) / f64::from(u12_split.train_bytes);
            let (eval_samples, eval_scale, _has_holdout) = u12_split.eval_samples(projected_raw);
            let stage = BpeStageParams {
                train_samples: &u12_split.train,
                present: scan.present,
                distinct_bytes,
                final_cap: wide_capacity,
                rounds: bpe_rounds,
                train_scale: u12_train_scale,
                is_u12: true,
            };
            session.select_winner(&stage, eval_samples, eval_scale)
        } else {
            WinningCandidate::U8
        };
        finish(session, distinct_bytes, winner)
    }))
}

#[derive(Clone, Copy)]
struct StageSchedule {
    projected_raw: usize,
    distinct_bytes: usize,
    bpe_rounds: usize,
    allow_u12: bool,
}

fn run_u8_stage_with_sample<'a, 's, R: RowSource<'a>, E: RowSource<'a>>(
    symbol_scratch: &'s mut SymbolTrainScratch,
    rows: &R,
    extra: &E,
    scan: &ByteScan,
    schedule: StageSchedule,
) -> (TrainingSession<'s, U8Trained>, bool) {
    let StageSchedule {
        projected_raw,
        distinct_bytes,
        bpe_rounds,
        allow_u12,
    } = schedule;
    if distinct_bytes == 256 {
        return symbol_scratch.start_training().train_u8_all_singles(
            scan.present,
            projected_raw,
            allow_u12,
        );
    }
    let u8_budget = stage_sample_budget(256, u64_to_usize(scan.scanned_raw));
    let u8_split =
        collect_training_and_validation_samples(rows, extra, scan, projected_raw, u8_budget, false);
    let u8_train_scale = (projected_raw as f64) / f64::from(u8_split.train_bytes);
    let stage = BpeStageParams {
        train_samples: &u8_split.train,
        present: scan.present,
        distinct_bytes,
        final_cap: 256,
        rounds: bpe_rounds,
        train_scale: u8_train_scale,
        is_u12: false,
    };
    symbol_scratch
        .start_training()
        .train_u8_stage(&stage, allow_u12)
}

/// Training policy parameters passed to [`SymbolTable::train_impl`].
struct TrainOptions<'a> {
    target_raw_bytes: u64,
    config: &'a CodecConfig,
}

/// Immutable per-stage parameters for [`run_token_bpe`].
struct BpeStageParams<'a> {
    train_samples: &'a [&'a [u8]],
    present: [u64; 4],
    distinct_bytes: usize,
    final_cap: usize,
    rounds: usize,
    train_scale: f64,
    is_u12: bool,
}

/// RAII guard that restores `index_scratch.short2` to all `u16::MAX` when training ends, even on
/// unwind, so the next user of the shared scratch sees an empty table.
struct TrainShort2Guard<'a>(&'a mut SymbolTrainScratch);

impl Drop for TrainShort2Guard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.index_scratch.clear_short2();
    }
}

/// Type-state marker for a [`TrainingSession`] before Stage 1 (`U8`) has populated `u8_*`.
struct Idle;

/// Type-state marker for a [`TrainingSession`] whose Stage 1 (`U8`) candidate is populated in
/// `u8_bytes` / `u8_slices` / `u8_usage`.
struct U8Trained;

/// Scoped training session over [`SymbolTrainScratch`] that:
/// 1. guarantees `index_scratch.short2` is restored to `u16::MAX` on drop (even on unwind), and
/// 2. enforces that Stage 1 (`U8`) populates `u8_*` before `into_u8_table` or Stage 2 (`U12`) runs.
struct TrainingSession<'a, S> {
    guard: TrainShort2Guard<'a>,
    state: PhantomData<S>,
}

impl<'a> TrainingSession<'a, Idle> {
    /// Stage 1 fast path when all 256 byte values are present: `U8` has zero slots for multi-byte
    /// phrases, so seed all 256 single bytes directly without sampling.
    fn train_u8_all_singles(
        self,
        present: [u64; 4],
        projected_raw: usize,
        allow_u12: bool,
    ) -> (TrainingSession<'a, U8Trained>, bool) {
        let scratch = &mut *self.guard.0;
        seed_single_byte_symbols(scratch, present);
        assert_eq!(
            scratch.symbol_slices.len(),
            256,
            "all 256 bytes present seed exactly 256 single-byte phrases"
        );
        scratch.u8_bytes.clear();
        scratch.u8_slices.clear();
        scratch.u8_usage.clear();
        scratch.u8_bytes.extend_from_slice(&scratch.table_bytes);
        scratch.u8_slices.extend_from_slice(&scratch.symbol_slices);
        scratch.u8_usage.resize(256, 1);
        let try_u12 = allow_u12 && projected_raw >= U12_PAYLOAD_BYTES_MIN;
        let trained = TrainingSession {
            guard: self.guard,
            state: PhantomData::<U8Trained>,
        };
        (trained, try_u12)
    }

    /// Stage 1: Train a clean `U8`-native table (`final_cap = 256`, `<= 16 KiB` sample) and stash
    /// it in `scratch.u8_*`.
    ///
    /// Returns the transitioned [`U8Trained`] session plus `true` when Stage 2 (`U12`) should
    /// compete against it, or `false` when the `U8` table should be emitted directly.
    fn train_u8_stage(
        self,
        stage: &BpeStageParams<'_>,
        allow_u12: bool,
    ) -> (TrainingSession<'a, U8Trained>, bool) {
        let try_u12 = train_u8_stage(self.guard.0, stage, allow_u12);
        let trained = TrainingSession {
            guard: self.guard,
            state: PhantomData::<U8Trained>,
        };
        (trained, try_u12)
    }
}

impl TrainingSession<'_, U8Trained> {
    /// Materialize the final table of the trained `U8` stage (`u8_bytes`, `u8_slices`, `u8_usage`).
    fn into_u8_table(self) -> (Arc<SymbolTable>, SymbolEncoder) {
        let scratch = &*self.guard.0;
        assert!(
            scratch.u8_slices.len() <= 256,
            "U8 symbol codes are one byte"
        );
        assert_eq!(
            scratch.u8_usage.len(),
            scratch.u8_slices.len(),
            "the U8 stage stores one usage count per phrase"
        );
        build_final_table(
            &scratch.u8_bytes,
            &scratch.u8_slices,
            &scratch.u8_usage,
            (0..scratch.u8_slices.len()).collect(),
            SymbolWidth::U8,
            None,
        )
    }

    /// Stage 2: Train a dedicated `U12` table cleanly from single bytes on a `K`-proportional
    /// sample and accept it iff it beats the native `U8` candidate by `> 3%` on `eval_samples`
    /// (amortizing `U12`'s slower 12-bit decode path and larger dictionary).
    fn select_winner(
        &mut self,
        stage: &BpeStageParams<'_>,
        eval_samples: &[&[u8]],
        eval_scale: f64,
    ) -> WinningCandidate {
        let scratch = &mut *self.guard.0;
        let (active_wide_symbols, _) = run_token_bpe(scratch, stage);
        if active_wide_symbols.len() <= 256 {
            return WinningCandidate::U8;
        }
        let u12_total_estimate =
            evaluate_wide_candidate(scratch, &active_wide_symbols, eval_samples, eval_scale);
        let u8_total_estimate =
            evaluate_stashed_u8(scratch, stage.distinct_bytes, eval_samples, eval_scale);
        if (u8_total_estimate as f64) > (u12_total_estimate as f64) * 1.03 {
            WinningCandidate::U12(active_wide_symbols)
        } else {
            WinningCandidate::U8
        }
    }

    /// Materialize the winning `U8` or `U12` candidate as `(Arc<SymbolTable>, SymbolEncoder)`.
    fn materialize_winner(self, winner: WinningCandidate) -> (Arc<SymbolTable>, SymbolEncoder) {
        match winner {
            WinningCandidate::U8 => self.into_u8_table(),
            WinningCandidate::U12(active_wide_symbols) => {
                let scratch = &*self.guard.0;
                build_final_table(
                    &scratch.table_bytes,
                    &scratch.symbol_slices,
                    &scratch.usage,
                    active_wide_symbols,
                    SymbolWidth::U12,
                    None,
                )
            }
        }
    }

    /// Count exact wire sizes for `targets` directly in `SymbolTrainScratch` for `winner` without
    /// constructing `SymbolTable` or `SymbolEncoder`.
    fn probe_winning_candidate(
        self,
        winner: WinningCandidate,
        targets: SymbolProbeTargets<'_>,
    ) -> SymbolProbeResult {
        let scratch = &mut *self.guard.0;
        let winning_width = match winner {
            WinningCandidate::U8 => SymbolWidth::U8,
            WinningCandidate::U12(active_wide_symbols) => {
                scratch.next_bytes.clear();
                scratch.next_slices.clear();
                for &old_index in &active_wide_symbols {
                    let span = scratch.symbol_slices[old_index];
                    let phrase = span.bytes(&scratch.table_bytes);
                    let next_offset = scratch.next_bytes.len();
                    scratch.next_bytes.extend_from_slice(phrase);
                    scratch
                        .next_slices
                        .push(PhraseSpan::new(next_offset, span.len()));
                }
                SymbolWidth::U12
            }
        };
        measure_probe_targets(scratch, winning_width, targets)
    }
}

/// Rebuild `scratch.index` once on the winning candidate (`u8_*` or `next_*`) and count exact
/// wire sizes for `targets` directly in `scratch`.
fn measure_probe_targets(
    scratch: &mut SymbolTrainScratch,
    winning_width: SymbolWidth,
    targets: SymbolProbeTargets<'_>,
) -> SymbolProbeResult {
    let (phrase_bytes, phrase_slices) = match winning_width {
        SymbolWidth::U8 => (&scratch.u8_bytes, &scratch.u8_slices),
        SymbolWidth::U12 => (&scratch.next_bytes, &scratch.next_slices),
    };
    let mut single = [u16::MAX; 256];
    for (id, span) in phrase_slices.iter().enumerate() {
        if span.len() == 1 {
            let byte = phrase_bytes[span.offset()];
            single[usize::from(byte)] = narrow(id);
        }
    }
    scratch
        .index
        .rebuild_sparse(&mut scratch.index_scratch, phrase_bytes, phrase_slices);
    // `SymbolTable::write_wire` writes 4 header bytes + 1 length byte per symbol + phrase bytes.
    let table_wire_len = 4 + phrase_slices.len() + phrase_bytes.len();
    let payload_bytes_for = |tokens: usize| match winning_width {
        SymbolWidth::U8 => tokens,
        SymbolWidth::U12 => tokens + tokens.div_ceil(2),
    };

    let (residual_token_offsets, residual_payload_bytes) = if targets.rows.is_empty() {
        (Vec::new(), 0u32)
    } else {
        let mut token_offsets = Vec::with_capacity(targets.rows.len() + 1);
        let mut total_tokens = 0usize;
        for &row in targets.rows {
            token_offsets.push(narrow(total_tokens));
            total_tokens += count_tokens_with(
                &scratch.index,
                &scratch.index_scratch,
                row,
                phrase_bytes,
                &single,
            );
        }
        token_offsets.push(narrow(total_tokens));
        (token_offsets, narrow(payload_bytes_for(total_tokens)))
    };

    // `scratch.table_bytes` is disjoint from both `u8_bytes` and `next_bytes`, so reuse it as
    // the contiguous staging buffer for `anchor_slices` with zero extra heap allocation.
    let anchor_payload_bytes = if targets.anchor_slices.is_empty() {
        0u32
    } else {
        scratch.table_bytes.clear();
        for &anchor in targets.anchor_slices {
            scratch.table_bytes.extend_from_slice(anchor);
        }
        if scratch.table_bytes.is_empty() {
            0u32
        } else {
            let winning_phrase_bytes = match winning_width {
                SymbolWidth::U8 => &scratch.u8_bytes,
                SymbolWidth::U12 => &scratch.next_bytes,
            };
            let anchor_tokens = count_tokens_with(
                &scratch.index,
                &scratch.index_scratch,
                &scratch.table_bytes,
                winning_phrase_bytes,
                &single,
            );
            narrow(payload_bytes_for(anchor_tokens))
        }
    };

    SymbolProbeResult {
        table_wire_len: narrow(table_wire_len),
        residual_payload_bytes,
        residual_token_offsets,
        anchor_payload_bytes,
    }
}

thread_local! {
    static SYM_SCRATCH: Cell<Option<Box<SymbolTrainScratch>>> = const { Cell::new(None) };
}

/// Run `callback` with the lazily allocated thread-local [`SymbolTrainScratch`] workspace.
pub(crate) fn with_symbol_scratch<R>(callback: impl FnOnce(&mut SymbolTrainScratch) -> R) -> R {
    crate::util::scratch::with_lazy_scratch(
        &SYM_SCRATCH,
        || Box::new(SymbolTrainScratch::new()),
        |boxed| callback(boxed),
    )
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
            touched: Vec::with_capacity(SYMBOLS_MAX),
        }
    }

    fn clear(&mut self) {
        for &slot in &self.touched {
            self.hashes[slot as usize] = 0;
        }
        self.touched.clear();
    }

    #[inline]
    fn insert_or_get(
        &mut self,
        hash: u64,
        parts: &[&[u8]],
        total_len: usize,
        table_bytes: &mut Vec<u8>,
        symbol_slices: &mut Vec<PhraseSpan>,
    ) -> (u16, bool) {
        // Hash `0` marks an empty slot, so a phrase that hashes to `0` is stored as `1`;
        // colliding phrases are still told apart by the byte comparison below.
        let hash = if hash == 0 { 1 } else { hash };
        assert!(
            self.touched.len() * 2 < self.hashes.len(),
            "POOL_CAP < DEDUP_CAPACITY / 2 keeps the phrase set under half full"
        );
        // `fnv64_parts` sets bit 0 to 1, so shift right by 1 to use every bucket instead of only
        // odd slots.
        let mut slot_index = u64_to_usize((hash >> 1) & u64::from(self.mask));
        for _ in 0..self.hashes.len() {
            let existing_hash = self.hashes[slot_index];
            if existing_hash == 0 {
                let id: u16 = narrow(symbol_slices.len());
                let offset = table_bytes.len();
                for part in parts {
                    table_bytes.extend_from_slice(part);
                }
                symbol_slices.push(PhraseSpan::new(offset, total_len));
                self.hashes[slot_index] = hash;
                self.ids[slot_index] = id;
                self.touched.push(narrow(slot_index));
                return (id, true);
            }
            if existing_hash == hash {
                let id = self.ids[slot_index];
                let span = symbol_slices[usize::from(id)];
                if span.len() == total_len {
                    let existing = span.bytes(table_bytes);
                    let mut matches = true;
                    let mut position = 0usize;
                    for part in parts {
                        if &existing[position..position + part.len()] != *part {
                            matches = false;
                            break;
                        }
                        position += part.len();
                    }
                    if matches {
                        return (id, false);
                    }
                }
            }
            slot_index = (slot_index + 1) & self.mask as usize;
        }
        unreachable!("the phrase set is under half full (asserted above), so a slot is empty")
    }
}

/// Unified reusable scratch workspace shared by symbol dictionary training and batch encoding.
pub(crate) struct SymbolTrainScratch {
    index: PhraseIndex,
    index_scratch: IndexScratch,
    pair_keys: Vec<u32>,
    pair_counts: Vec<u32>,
    /// Merged symbol ID for pairs selected in the current BPE round (`TOKEN_SENTINEL` otherwise).
    pair_merge_id: Vec<u16>,
    /// Occupied `pair_keys` slot indices, so `reset_round_tables` touches only those.
    pair_touched: Vec<u32>,
    /// Reusable per-round merge candidate list `(count, pair_slot)`.
    pair_cands: Vec<(u64, u32)>,
    dedup: FlatPhraseSet,
    table_bytes: Vec<u8>,
    symbol_slices: Vec<PhraseSpan>,
    next_bytes: Vec<u8>,
    next_slices: Vec<PhraseSpan>,
    u8_bytes: Vec<u8>,
    u8_slices: Vec<PhraseSpan>,
    u8_usage: Vec<u64>,
    /// Flat in-place token stream with [`TOKEN_SENTINEL`] row separators.
    token_buffer: Vec<u16>,
    /// Per-symbol active token counts during each BPE round (`sym_used`).
    symbol_counts: Vec<u32>,
    usage: Vec<u64>,
}

impl SymbolTrainScratch {
    /// Start a scoped training session that guarantees `short2` cleanup on drop and enforces the
    /// Stage 1 (`U8`) -> Stage 2 (`U12`) lifecycle.
    fn start_training(&mut self) -> TrainingSession<'_, Idle> {
        TrainingSession {
            guard: TrainShort2Guard(self),
            state: PhantomData,
        }
    }

    /// Populate the shared 64K 2-byte LUT for batch encoding, returning an RAII guard that
    /// restores all loaded keys back to `u16::MAX` on drop.
    #[inline]
    pub(super) fn load_short2<'a>(&'a mut self, entries: &'a [(u16, u16)]) -> Short2LutGuard<'a> {
        self.index_scratch.load_short2(entries)
    }

    /// Allocate the workspace. Fixed-size tables are the phrase index (2048 4-way buckets), the
    /// dedup set ([`DEDUP_CAPACITY`]), and the pair/merge table ([`PAIR_TABLE_SIZE`]).
    pub(crate) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(2048),
            index_scratch: IndexScratch::new(),
            pair_keys: vec![u32::MAX; PAIR_TABLE_SIZE],
            pair_counts: vec![0u32; PAIR_TABLE_SIZE],
            pair_merge_id: vec![TOKEN_SENTINEL; PAIR_TABLE_SIZE],
            pair_touched: Vec::with_capacity(POOL_CAP),
            pair_cands: Vec::with_capacity(POOL_CAP),
            dedup: FlatPhraseSet::new(DEDUP_CAPACITY),
            table_bytes: Vec::with_capacity(POOL_CAP * 8),
            symbol_slices: Vec::with_capacity(POOL_CAP),
            next_bytes: Vec::with_capacity(48_000),
            next_slices: Vec::with_capacity(SYMBOLS_MAX),
            u8_bytes: Vec::with_capacity(256 * usize::from(PHRASE_LEN_MAX)),
            u8_slices: Vec::with_capacity(256),
            u8_usage: Vec::with_capacity(256),
            token_buffer: Vec::with_capacity(BYTES_PER_SLOT * 256),
            symbol_counts: Vec::with_capacity(POOL_CAP),
            usage: Vec::with_capacity(POOL_CAP),
        }
    }

    fn reset_round_tables(&mut self, symbol_count: usize) {
        assert!(
            symbol_count <= POOL_CAP,
            "the BPE symbol pool holds at most POOL_CAP phrases"
        );
        self.symbol_counts.clear();
        self.symbol_counts.resize(symbol_count, 0);
        for &slot in &self.pair_touched {
            let slot_index = slot as usize;
            self.pair_keys[slot_index] = u32::MAX;
            self.pair_counts[slot_index] = 0;
            self.pair_merge_id[slot_index] = TOKEN_SENTINEL;
        }
        self.pair_touched.clear();
    }

    #[inline(always)]
    fn inc_pair(&mut self, first: u16, second: u16) {
        let pair_key = (u32::from(first) << 16) | u32::from(second);
        let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
            >> PAIR_TABLE_HASH_SHIFT) as usize
            & PAIR_TABLE_MASK;
        for _ in 0..PAIR_TABLE_PROBES_MAX {
            let existing_key = self.pair_keys[slot_index];
            if existing_key == pair_key {
                self.pair_counts[slot_index] += 1;
                return;
            }
            if existing_key == u32::MAX {
                self.pair_keys[slot_index] = pair_key;
                self.pair_counts[slot_index] = 1;
                self.pair_touched.push(narrow(slot_index));
                return;
            }
            slot_index = (slot_index + 1) & PAIR_TABLE_MASK;
        }
    }

    #[inline(always)]
    fn lookup_pair_merge(&self, first: u16, second: u16) -> u16 {
        let pair_key = (u32::from(first) << 16) | u32::from(second);
        let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
            >> PAIR_TABLE_HASH_SHIFT) as usize
            & PAIR_TABLE_MASK;
        for _ in 0..PAIR_TABLE_PROBES_MAX {
            let existing_key = self.pair_keys[slot_index];
            if existing_key == pair_key {
                return self.pair_merge_id[slot_index];
            }
            if existing_key == u32::MAX {
                return TOKEN_SENTINEL;
            }
            slot_index = (slot_index + 1) & PAIR_TABLE_MASK;
        }
        TOKEN_SENTINEL
    }
}

/// Count greedy longest-match tokens for `source` directly against `index` and `index_scratch`
/// without materializing `token_buffer`, `SymbolTable`, or `SymbolEncoder`.
#[inline(always)]
fn count_tokens_with(
    index: &PhraseIndex,
    index_scratch: &IndexScratch,
    source: &[u8],
    table_bytes: &[u8],
    single: &[u16; 256],
) -> usize {
    let mut tokens = 0usize;
    index.for_each_match(
        source,
        table_bytes,
        single,
        index_scratch.short2_lut(),
        |code| {
            assert_ne!(
                code,
                u16::MAX,
                "every byte in probed input has a single-byte fallback"
            );
            tokens += 1;
        },
    );
    tokens
}

/// Train the clean `U8`-native candidate into `symbol_scratch.u8_*`.
/// Returns `true` when Stage 2 (`U12`) should compete against it, or `false` when
/// `symbol_scratch.u8_*` should be emitted immediately.
fn train_u8_stage(
    symbol_scratch: &mut SymbolTrainScratch,
    stage: &BpeStageParams<'_>,
    allow_u12: bool,
) -> bool {
    let (u8_selected, u8_train_tokens) = run_token_bpe(symbol_scratch, stage);
    assert!(u8_selected.len() <= 256, "U8 symbol codes are one byte");
    symbol_scratch.u8_bytes.clear();
    symbol_scratch.u8_slices.clear();
    symbol_scratch.u8_usage.clear();
    for &old_index in &u8_selected {
        let span = symbol_scratch.symbol_slices[old_index];
        let target_offset = symbol_scratch.u8_bytes.len();
        symbol_scratch
            .u8_bytes
            .extend_from_slice(span.bytes(&symbol_scratch.table_bytes));
        symbol_scratch
            .u8_slices
            .push(PhraseSpan::new(target_offset, span.len()));
        symbol_scratch
            .u8_usage
            .push(symbol_scratch.usage[old_index]);
    }
    if !allow_u12 {
        return false;
    }
    let u8_payload_estimate = f64_to_usize((u8_train_tokens as f64) * stage.train_scale);
    u8_payload_estimate >= U12_PAYLOAD_BYTES_MIN
}

/// Unified deterministic in-place token-BPE trainer (`TokBPE-64B-10r-reclaim`) shared by both
/// `U8` (`final_cap = 256`) and `U12` (`final_cap <= SYMBOLS_MAX`).
///
/// Populates `scratch.table_bytes`, `scratch.symbol_slices`, and `scratch.usage`, and returns
/// `(selected_symbol_indices, final_token_count)` where `selected_symbol_indices.len() <= final_cap`.
fn run_token_bpe(
    scratch: &mut SymbolTrainScratch,
    stage: &BpeStageParams<'_>,
) -> (Vec<usize>, usize) {
    assert!(
        stage.final_cap <= SYMBOLS_MAX,
        "final dictionary capacity fits within SYMBOLS_MAX"
    );
    assert!(
        stage.final_cap >= stage.distinct_bytes,
        "all mandatory single-byte fallback phrases fit in final_cap"
    );

    seed_token_stream(
        scratch,
        stage.train_samples,
        stage.present,
        stage.distinct_bytes,
    );

    let code_bytes = if stage.is_u12 { U12_CODE_BYTES } else { 1.0 };
    let max_rounds = if stage.rounds == 0 {
        0
    } else {
        stage.rounds + REFILL_ROUNDS_MAX
    };
    for round in 0..max_rounds {
        if scratch.token_buffer.len() < 2 || scratch.symbol_slices.len() >= POOL_CAP {
            break;
        }
        let active_syms = count_active_and_pairs(scratch, stage);
        let rem_slots = stage.final_cap.saturating_sub(active_syms);
        if rem_slots == 0 {
            break;
        }
        let add_budget = if round < stage.rounds {
            rem_slots.div_ceil(stage.rounds - round)
        } else {
            rem_slots
        };
        let added =
            select_and_materialize_merges(scratch, add_budget, code_bytes, stage.train_scale);
        if added == 0 {
            break;
        }
        rewrite_token_stream_in_place(scratch);
    }

    prune_token_bpe_symbols(scratch, stage)
}

/// Seed mandatory single-byte symbols into `scratch` and build the flat token stream with
/// [`TOKEN_SENTINEL`] row separators.
fn seed_token_stream(
    scratch: &mut SymbolTrainScratch,
    train_samples: &[&[u8]],
    present: [u64; 4],
    distinct_bytes: usize,
) {
    scratch.table_bytes.clear();
    scratch.symbol_slices.clear();
    scratch.dedup.clear();
    let mut single_code = [TOKEN_SENTINEL; 256];
    for byte in 0u8..=u8::MAX {
        if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) != 0 {
            let hash = fnv64_parts(&[&[byte]]);
            let (id, is_new) = scratch.dedup.insert_or_get(
                hash,
                &[&[byte]],
                1,
                &mut scratch.table_bytes,
                &mut scratch.symbol_slices,
            );
            assert!(
                is_new,
                "single bytes are inserted once in ascending byte order"
            );
            single_code[usize::from(byte)] = id;
        }
    }
    assert_eq!(
        scratch.symbol_slices.len(),
        distinct_bytes,
        "one single-byte phrase per present byte"
    );

    scratch.token_buffer.clear();
    for &row in train_samples {
        if row.is_empty() {
            continue;
        }
        for &byte in row {
            let code = single_code[usize::from(byte)];
            assert_ne!(
                code, TOKEN_SENTINEL,
                "every byte in training samples was scanned into present"
            );
            scratch.token_buffer.push(code);
        }
        scratch.token_buffer.push(TOKEN_SENTINEL);
    }
}

/// Expected net wire bytes saved by keeping a multi-byte phrase of length `phrase_len` that
/// occurred `hits` times in the training token stream, or `None` if it fails the minimum-hit or
/// positive-net-gain gate.
#[inline]
fn multi_byte_net_gain(
    hits: u64,
    phrase_len: usize,
    train_scale: f64,
    subsampled: bool,
    is_u12: bool,
) -> Option<f64> {
    let hits_min = if subsampled { 1 } else { 2 };
    if hits < hits_min {
        return None;
    }
    let expected = if subsampled {
        (hits as f64) + ((hits as f64) - TRAIN_HIT_DISCOUNT).max(0.0) * (train_scale - 1.0)
    } else {
        (hits as f64) * train_scale
    };
    let saving_per_hit = if is_u12 {
        ((phrase_len as f64) - U12_CODE_BYTES).max(U12_SAVING_BYTES_PER_HIT_MIN)
    } else {
        (phrase_len - 1) as f64
    };
    let wire_cost = (1 + phrase_len) as f64;
    let net_gain = expected * saving_per_hit - wire_cost;
    (net_gain > 0.0).then_some(net_gain)
}

/// Count profitable active symbols and adjacent pair frequencies (`len(a) + len(b) <= PHRASE_LEN_MAX`)
/// in a single linear pass over `scratch.token_buffer`, returning `active_syms` (distinct bytes
/// plus active multi-byte symbols that pass [`multi_byte_net_gain`]).
fn count_active_and_pairs(scratch: &mut SymbolTrainScratch, stage: &BpeStageParams<'_>) -> usize {
    let token_len = scratch.token_buffer.len();
    let cur_syms = scratch.symbol_slices.len();
    scratch.reset_round_tables(cur_syms);

    let phrase_len_max = usize::from(PHRASE_LEN_MAX);
    let mut i = 0usize;
    while i + 1 < token_len {
        let first = scratch.token_buffer[i];
        if first == TOKEN_SENTINEL {
            i += 1;
            continue;
        }
        scratch.symbol_counts[usize::from(first)] += 1;
        let second = scratch.token_buffer[i + 1];
        if second == TOKEN_SENTINEL {
            i += 2;
            continue;
        }
        let merged_len = scratch.symbol_slices[usize::from(first)].len()
            + scratch.symbol_slices[usize::from(second)].len();
        if merged_len <= phrase_len_max {
            scratch.inc_pair(first, second);
        }
        i += 1;
    }
    if scratch.token_buffer[token_len - 1] != TOKEN_SENTINEL {
        let last = scratch.token_buffer[token_len - 1];
        scratch.symbol_counts[usize::from(last)] += 1;
    }

    let subsampled = stage.train_scale > SUBSAMPLE_SCALE_THRESHOLD;
    let mut active_syms = stage.distinct_bytes;
    for id in stage.distinct_bytes..cur_syms {
        let count = u64::from(scratch.symbol_counts[id]);
        if count > 0
            && multi_byte_net_gain(
                count,
                scratch.symbol_slices[id].len(),
                stage.train_scale,
                subsampled,
                stage.is_u12,
            )
            .is_some()
        {
            active_syms += 1;
        }
    }
    active_syms
}

/// Gate adjacent pairs by `count >= 2` and Good-Turing wire cost, rank by exact token savings
/// (`count`, deterministic tie-break by pair key), and materialize up to `add_budget` new phrases.
fn select_and_materialize_merges(
    scratch: &mut SymbolTrainScratch,
    add_budget: usize,
    code_bytes: f64,
    train_scale: f64,
) -> usize {
    let subsampled = train_scale > SUBSAMPLE_SCALE_THRESHOLD;
    scratch.pair_cands.clear();
    for &slot in &scratch.pair_touched {
        let cnt = scratch.pair_counts[slot as usize];
        if cnt < 2 {
            continue;
        }
        let key = scratch.pair_keys[slot as usize];
        let first = (key >> 16) as usize;
        let second = (key & 0xFFFF) as usize;
        let merged_len = scratch.symbol_slices[first].len() + scratch.symbol_slices[second].len();
        let expected = if subsampled {
            f64::from(cnt) + (f64::from(cnt) - TRAIN_HIT_DISCOUNT).max(0.0) * (train_scale - 1.0)
        } else {
            f64::from(cnt)
        };
        if expected * code_bytes <= (1 + merged_len) as f64 {
            continue;
        }
        scratch.pair_cands.push((u64::from(cnt), slot));
    }
    if scratch.pair_cands.is_empty() {
        return 0;
    }

    let pair_keys = &scratch.pair_keys;
    let cmp_cands = |a: &(u64, u32), b: &(u64, u32)| {
        b.0.cmp(&a.0)
            .then_with(|| pair_keys[a.1 as usize].cmp(&pair_keys[b.1 as usize]))
    };
    let select_cap = add_budget.saturating_mul(2);
    if scratch.pair_cands.len() > select_cap {
        scratch
            .pair_cands
            .select_nth_unstable_by(select_cap, cmp_cands);
        scratch.pair_cands.truncate(select_cap);
    }
    scratch.pair_cands.sort_unstable_by(cmp_cands);

    let mut added = 0usize;
    let mut tmp = [0u8; PHRASE_LEN_MAX as usize];
    for cand_idx in 0..scratch.pair_cands.len() {
        if added >= add_budget || scratch.symbol_slices.len() >= POOL_CAP {
            break;
        }
        let slot = scratch.pair_cands[cand_idx].1 as usize;
        let key = scratch.pair_keys[slot];
        let first = (key >> 16) as usize;
        let second = (key & 0xFFFF) as usize;
        let first_span = scratch.symbol_slices[first];
        let second_span = scratch.symbol_slices[second];
        let first_len = first_span.len();
        let merged_len = first_len + second_span.len();
        tmp[..first_len].copy_from_slice(first_span.bytes(&scratch.table_bytes));
        tmp[first_len..merged_len].copy_from_slice(second_span.bytes(&scratch.table_bytes));
        let phrase = &tmp[..merged_len];
        let hash = fnv64_parts(&[phrase]);
        let (new_id, is_new) = scratch.dedup.insert_or_get(
            hash,
            &[phrase],
            merged_len,
            &mut scratch.table_bytes,
            &mut scratch.symbol_slices,
        );
        scratch.pair_merge_id[slot] = new_id;
        if is_new {
            added += 1;
        }
    }
    added
}

/// Linear in-place rewrite of `scratch.token_buffer`, replacing adjacent pairs selected in the
/// current round with their merged symbol IDs.
fn rewrite_token_stream_in_place(scratch: &mut SymbolTrainScratch) {
    let token_len = scratch.token_buffer.len();
    let mut read = 0usize;
    let mut write = 0usize;
    while read < token_len {
        let first = scratch.token_buffer[read];
        if first != TOKEN_SENTINEL && read + 1 < token_len {
            let second = scratch.token_buffer[read + 1];
            if second != TOKEN_SENTINEL {
                let merged_id = scratch.lookup_pair_merge(first, second);
                if merged_id != TOKEN_SENTINEL {
                    scratch.token_buffer[write] = merged_id;
                    write += 1;
                    read += 2;
                    continue;
                }
            }
        }
        scratch.token_buffer[write] = first;
        write += 1;
        read += 1;
    }
    scratch.token_buffer.truncate(write);
}

/// Count final token usage from `scratch.token_buffer` and prune active multi-byte symbols to
/// `<= stage.final_cap` by net wire gain.
fn prune_token_bpe_symbols(
    scratch: &mut SymbolTrainScratch,
    stage: &BpeStageParams<'_>,
) -> (Vec<usize>, usize) {
    scratch.usage.clear();
    scratch.usage.resize(scratch.symbol_slices.len(), 0);
    let mut final_tokens = 0usize;
    for &token in &scratch.token_buffer {
        if token != TOKEN_SENTINEL {
            scratch.usage[usize::from(token)] += 1;
            final_tokens += 1;
        }
    }

    let subsampled = stage.train_scale > SUBSAMPLE_SCALE_THRESHOLD;
    let mut singles = Vec::with_capacity(stage.distinct_bytes);
    let mut multis: Vec<(usize, usize)> = Vec::with_capacity(scratch.symbol_slices.len());
    for (id, span) in scratch.symbol_slices.iter().enumerate() {
        let phrase_len = span.len();
        if phrase_len == 1 {
            singles.push(id);
            continue;
        }
        let hits = scratch.usage[id];
        if let Some(net_gain) = multi_byte_net_gain(
            hits,
            phrase_len,
            stage.train_scale,
            subsampled,
            stage.is_u12,
        ) {
            multis.push((f64_to_usize(net_gain * 100.0), id));
        }
    }
    assert_eq!(
        singles.len(),
        stage.distinct_bytes,
        "every present byte keeps its single-byte fallback"
    );
    if singles.len() + multis.len() > stage.final_cap {
        multis.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        multis.truncate(stage.final_cap - singles.len());
    }

    let mut selected = Vec::with_capacity(singles.len() + multis.len());
    selected.extend_from_slice(&singles);
    for &(_, id) in &multis {
        selected.push(id);
    }
    assert!(
        selected.len() <= stage.final_cap,
        "pruned selection fits within final_cap"
    );
    (selected, final_tokens)
}

/// Evaluate the pruned `U12` candidate (`active_wide_symbols`) on `eval_samples` and return its
/// estimated total wire bytes (table + projected 12-bit payload).
fn evaluate_wide_candidate(
    scratch: &mut SymbolTrainScratch,
    active_wide_symbols: &[usize],
    eval_samples: &[&[u8]],
    eval_scale: f64,
) -> usize {
    scratch.next_bytes.clear();
    scratch.next_slices.clear();
    let mut wide_single = [u16::MAX; 256];
    for (new_id, &old_index) in active_wide_symbols.iter().enumerate() {
        let span = scratch.symbol_slices[old_index];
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
    let mut eval_tokens = 0usize;
    for &row in eval_samples {
        eval_tokens += count_tokens_with(
            &scratch.index,
            &scratch.index_scratch,
            row,
            &scratch.next_bytes,
            &wide_single,
        );
    }
    let table_wire_bytes = 4 + scratch.next_slices.len() + scratch.next_bytes.len();
    let payload_eval_bytes = (eval_tokens * 3).div_ceil(2);
    table_wire_bytes + f64_to_usize((payload_eval_bytes as f64) * eval_scale)
}

/// Evaluate the stashed `U8` candidate (`scratch.u8_*`) on `eval_samples` and return its estimated
/// total wire bytes (table + projected 8-bit payload).
fn evaluate_stashed_u8(
    scratch: &mut SymbolTrainScratch,
    distinct_bytes: usize,
    eval_samples: &[&[u8]],
    eval_scale: f64,
) -> usize {
    let table_wire_bytes = 4 + scratch.u8_slices.len() + scratch.u8_bytes.len();
    let eval_tokens = if distinct_bytes == 256 {
        // All 256 single bytes only: every input byte emits exactly one U8 token.
        eval_samples.iter().map(|row| row.len()).sum()
    } else {
        let mut u8_single = [u16::MAX; 256];
        for (id, span) in scratch.u8_slices.iter().enumerate() {
            if span.len() == 1 {
                let byte = scratch.u8_bytes[span.offset()];
                u8_single[usize::from(byte)] = narrow(id);
            }
        }
        scratch.index.rebuild_sparse(
            &mut scratch.index_scratch,
            &scratch.u8_bytes,
            &scratch.u8_slices,
        );
        let mut tokens = 0usize;
        for &row in eval_samples {
            tokens += count_tokens_with(
                &scratch.index,
                &scratch.index_scratch,
                row,
                &scratch.u8_bytes,
                &u8_single,
            );
        }
        tokens
    };
    table_wire_bytes + f64_to_usize((eval_tokens as f64) * eval_scale)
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

/// What one pass over the training input found.
#[derive(Clone, Copy)]
pub(crate) struct ByteScan {
    /// Raw bytes in valid rows and `extra` slices.
    scanned_raw: u64,
    /// Valid non-empty rows plus non-empty `extra` slices.
    valid_nonempty: u64,
    /// 256-bit byte-presence bitmap.
    present: [u64; 4],
}

/// Single fused pass computing total raw bytes, non-empty valid item count, and a 256-bit
/// byte-presence bitmap (guaranteeing zero escapes for every byte occurring in the block).
pub(crate) fn scan_present_bytes<'a, R: RowSource<'a>, E: RowSource<'a>>(
    rows: &R,
    extra: &E,
) -> ByteScan {
    let mut total_raw = 0usize;
    let mut valid_nonempty = 0usize;
    let mut present = [0u64; 4];
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if !row.is_empty() {
            valid_nonempty += 1;
            accumulate_present(row, &mut total_raw, &mut present);
        }
    }
    for row_index in 0..extra.len() {
        let Some(slice) = extra.row_opt(row_index) else {
            continue;
        };
        if !slice.is_empty() {
            valid_nonempty += 1;
            accumulate_present(slice, &mut total_raw, &mut present);
        }
    }
    assert!(
        valid_nonempty <= total_raw,
        "each counted row or slice holds at least one byte"
    );
    assert_eq!(
        total_raw == 0,
        present == [0u64; 4],
        "a byte is marked present exactly when it is scanned"
    );
    ByteScan {
        scanned_raw: narrow(total_raw),
        valid_nonempty: narrow(valid_nonempty),
        present,
    }
}

/// Disjoint training and out-of-sample validation slices collected for symbol dictionary training.
///
/// Each side holds at most the sampling budget plus one tile, far below 4 GiB.
struct TrainingSplit<'a> {
    train: Vec<&'a [u8]>,
    train_bytes: u32,
    validation: Vec<&'a [u8]>,
    validation_bytes: u32,
}

impl<'a> TrainingSplit<'a> {
    /// The samples that judge candidate tables, their raw-byte scale up to `total_raw`, and
    /// whether they are a disjoint holdout (else the training samples judge themselves).
    fn eval_samples(&self, total_raw: usize) -> (&[&'a [u8]], f64, bool) {
        if self.validation_bytes > 0 {
            (
                self.validation.as_slice(),
                (total_raw as f64) / f64::from(self.validation_bytes),
                true,
            )
        } else {
            assert!(
                self.train_bytes > 0,
                "sampling always takes training bytes, so the scale is finite"
            );
            (
                self.train.as_slice(),
                (total_raw as f64) / f64::from(self.train_bytes),
                false,
            )
        }
    }

    fn total_bytes(&self) -> usize {
        self.train_bytes as usize + self.validation_bytes as usize
    }

    #[inline]
    fn push_slice(&mut self, slice: &'a [u8], to_value: bool) {
        let slice_bytes: u32 = narrow(slice.len());
        if to_value {
            self.validation.push(slice);
            self.validation_bytes += slice_bytes;
        } else {
            self.train.push(slice);
            self.train_bytes += slice_bytes;
        }
    }
}

/// Accumulator building the disjoint train/validation split while tracking long rows for
/// round-robin top-up.
struct SampleCollector<'a> {
    split: TrainingSplit<'a>,
    /// Rows longer than one tile: `(row, init_tile, to_val)`.
    long_rows: Vec<(&'a [u8], u32, bool)>,
    /// Rows (when `row_disjoint`) or tiles (when `!row_disjoint`) taken so far.
    taken: u32,
    /// Send every `val_stride`-th row/tile to `validation` (`0` disables validation splitting).
    val_stride: usize,
    /// When true, every row is assigned wholly to `train` or wholly to `validation` so
    /// row-internal repeated patterns never leak across the split.
    row_disjoint: bool,
}

impl<'a> SampleCollector<'a> {
    #[inline]
    fn total_bytes(&self) -> usize {
        self.split.total_bytes()
    }

    #[inline]
    fn is_validation_tile(&self, tile_index: usize) -> bool {
        self.val_stride > 0 && (tile_index % self.val_stride == self.val_stride - 1)
    }

    /// Samples every `stride`-th non-empty `extra` row's first tile until `hard_capacity` bytes.
    fn take_extra_row_tiles<E: RowSource<'a>>(
        &mut self,
        extra: &E,
        stride: usize,
        hard_capacity: usize,
    ) {
        for index in (0..extra.len()).step_by(stride) {
            if let Some(slice) = extra.row_opt(index)
                && !slice.is_empty()
            {
                self.take_initial_row_tile(slice);
                if self.total_bytes() >= hard_capacity {
                    break;
                }
            }
        }
    }

    /// Record one row's initial bounded (`<= TRAINING_SAMPLE_CHUNK_BYTES_MAX`) tile into `split`,
    /// remembering long rows (and their train/validation assignment) for optional round-robin
    /// tiling.
    #[inline]
    fn take_initial_row_tile(&mut self, row: &'a [u8]) {
        let current_taken = self.taken as usize;
        self.taken += 1;
        let to_val = self.is_validation_tile(current_taken);
        if row.len() <= TRAINING_SAMPLE_CHUNK_BYTES_MAX {
            self.split.push_slice(row, to_val);
            return;
        }
        let tile_count = row.len() / TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        let init_tile = if tile_count <= 1 {
            0
        } else {
            current_taken.wrapping_mul(7) % tile_count
        };
        self.long_rows.push((row, narrow(init_tile), to_val));
        let start = init_tile * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        self.split
            .push_slice(&row[start..start + TRAINING_SAMPLE_CHUNK_BYTES_MAX], to_val);
    }

    fn top_up_long_row_tiles(&mut self, combined_budget: usize) {
        let mut offset_step = 1usize;
        while self.split.total_bytes() < combined_budget {
            let mut added_any = false;
            for &(row, init_tile, row_to_val) in &self.long_rows {
                let tile_count = row.len() / TRAINING_SAMPLE_CHUNK_BYTES_MAX;
                if offset_step >= tile_count {
                    continue;
                }
                let tile_index = (init_tile as usize + offset_step) % tile_count;
                let start = tile_index * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
                let to_val = if self.row_disjoint {
                    row_to_val
                } else {
                    let tile_to_val = self.is_validation_tile(self.taken as usize);
                    self.taken += 1;
                    tile_to_val
                };
                self.split
                    .push_slice(&row[start..start + TRAINING_SAMPLE_CHUNK_BYTES_MAX], to_val);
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

/// Which rows `sample_rows_strided` steps through.
#[derive(Debug, Clone, Copy)]
enum StrideDomain {
    /// Every row index (no NULLs and at least half the rows non-empty, so empty rows are rare).
    AllRows { stride: usize },
    /// Only the valid non-empty rows (NULLs or many empty rows), sampled in a single deterministic
    /// Bresenham pass (with at most one fallback pass if skewed row lengths under-fill
    /// `combined_budget`).
    ValidNonEmptyRows {
        valid_nonempty: usize,
        target_items: usize,
    },
}

fn sample_rows_strided<'a, R: RowSource<'a>>(
    rows: &R,
    domain: StrideDomain,
    combined_budget: usize,
    hard_capacity: usize,
    collector: &mut SampleCollector<'a>,
) {
    assert!(
        combined_budget <= hard_capacity,
        "the first pass may overshoot the budget up to hard_capacity"
    );
    match domain {
        StrideDomain::AllRows { stride } => {
            assert!(stride >= 1, "coprime_stride returns at least 1");
            // When `coprime_stride` rounds up (e.g. raw stride 2..5 -> 7), a single pass at offset
            // 0 under-samples `combined_budget`. Stepping through disjoint phases
            // `p * (stride / 2) % stride` (guaranteed to visit all residues since
            // `gcd(2k + 1, k) == 1`) fills the budget evenly without ever revisiting a row. With
            // `stride == 1` there is one pass at phase 0, and the floor of 1 only keeps the step
            // well defined.
            let phase_step = (stride / 2).max(1);
            for pass in 0..stride {
                let phase = (pass * phase_step) % stride;
                let pass_capacity = if pass == 0 {
                    hard_capacity
                } else {
                    combined_budget
                };
                let mut row_index = phase;
                while row_index < rows.len() {
                    let row = rows.row(row_index);
                    if !row.is_empty() {
                        collector.take_initial_row_tile(row);
                        if collector.total_bytes() >= pass_capacity {
                            return;
                        }
                    }
                    row_index += stride;
                }
                if collector.total_bytes() >= combined_budget {
                    break;
                }
            }
        }
        StrideDomain::ValidNonEmptyRows {
            valid_nonempty,
            target_items,
        } => {
            sample_valid_nonempty_rows(
                rows,
                valid_nonempty,
                target_items,
                combined_budget,
                hard_capacity,
                collector,
            );
        }
    }
}

/// Sample valid non-empty rows in a single deterministic Bresenham pass (with at most one fallback
/// pass if skewed row lengths under-fill `combined_budget`).
fn sample_valid_nonempty_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_nonempty: usize,
    target_items: usize,
    combined_budget: usize,
    hard_capacity: usize,
    collector: &mut SampleCollector<'a>,
) {
    assert!(
        valid_nonempty >= 1,
        "train_impl returns early when no row has bytes"
    );
    let step = target_items.clamp(1, valid_nonempty);
    let mut acc = valid_nonempty - step;
    let mut skipped_any = false;
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if row.is_empty() {
            continue;
        }
        acc += step;
        if acc >= valid_nonempty {
            acc -= valid_nonempty;
            collector.take_initial_row_tile(row);
            if collector.total_bytes() >= hard_capacity {
                return;
            }
        } else {
            skipped_any = true;
        }
    }
    // Skewed row lengths (e.g. mostly short rows plus a few long rows) can leave the single
    // Bresenham pass short of `combined_budget`; top up from the unsampled rows in at most one
    // additional pass, skipping every row already taken above.
    if collector.total_bytes() < combined_budget && skipped_any {
        acc = valid_nonempty - step;
        for row_index in 0..rows.len() {
            let Some(row) = rows.row_opt(row_index) else {
                continue;
            };
            if row.is_empty() {
                continue;
            }
            acc += step;
            if acc >= valid_nonempty {
                acc -= valid_nonempty;
                continue;
            }
            collector.take_initial_row_tile(row);
            if collector.total_bytes() >= combined_budget {
                return;
            }
        }
    }
}

/// Compute `(validation_budget, val_stride, row_disjoint)` for a training/validation split.
fn validation_split_plan(
    scanned_raw: usize,
    valid_nonempty: usize,
    projected_raw: usize,
    train_budget: usize,
    allow_validation: bool,
) -> (usize, usize, bool) {
    let needs_generalization = projected_raw > scanned_raw || scanned_raw > train_budget;
    let want_val = allow_validation
        && needs_generalization
        && (valid_nonempty >= 6 || scanned_raw >= 4 * 1024);
    let row_disjoint = valid_nonempty >= ROW_DISJOINT_MIN_ROWS;
    if !want_val {
        return (0, 0, row_disjoint);
    }
    let validation_budget = if scanned_raw <= train_budget {
        // Input is already smaller than the training budget (e.g. a `sample_scale > 1`
        // subsample): keep validation compact (~1/12) so `U12` is not starved of training
        // vocabulary while still gating overfitting on a row-disjoint holdout.
        (scanned_raw / 12).clamp(2 * 1024, 16 * 1024)
    } else {
        (train_budget / 4).clamp(4 * 1024, 16 * 1024)
    };
    let combined_budget = train_budget + validation_budget;
    let stride = coprime_stride((combined_budget / validation_budget).max(4));
    let val_stride = if row_disjoint && stride > valid_nonempty {
        // Ensure at least one row is assigned to validation when `valid_nonempty` is small
        // (e.g. 8..16 long rows where `coprime_stride(17) = 17 > valid_nonempty`).
        valid_nonempty
    } else {
        stride
    };
    (validation_budget, val_stride, row_disjoint)
}

/// Collect a chunk-aware coprime-strided training sample of `train_budget` bytes, plus a strictly
/// disjoint out-of-sample validation split whenever `allow_validation` is true and training
/// subsamples the target block.
fn collect_training_and_validation_samples<'a, R: RowSource<'a>, E: RowSource<'a>>(
    rows: &R,
    extra: &E,
    scan: &ByteScan,
    projected_raw: usize,
    train_budget: usize,
    allow_validation: bool,
) -> TrainingSplit<'a> {
    let scanned_raw = u64_to_usize(scan.scanned_raw);
    let valid_nonempty = u64_to_usize(scan.valid_nonempty);
    let (validation_budget, val_stride, row_disjoint) = validation_split_plan(
        scanned_raw,
        valid_nonempty,
        projected_raw,
        train_budget,
        allow_validation,
    );
    let combined_budget = train_budget + validation_budget;
    let hard_capacity = combined_budget + 4096;

    assert!(
        valid_nonempty > 0,
        "train_impl returns early when no row has bytes"
    );
    let chunk_average = (scanned_raw / valid_nonempty).clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    // Rows longer than the whole budget still yield one sampled item, not zero.
    let target_items = combined_budget.div_ceil(chunk_average).max(1);
    let stride = if valid_nonempty <= target_items {
        1
    } else {
        coprime_stride(valid_nonempty / target_items)
    };

    // Stride over every row only when no row is NULL and at least half are non-empty.
    let mostly_sampleable = !rows.has_nulls() && valid_nonempty * 2 >= rows.len() + extra.len();
    let domain = if mostly_sampleable {
        StrideDomain::AllRows { stride }
    } else {
        StrideDomain::ValidNonEmptyRows {
            valid_nonempty,
            target_items,
        }
    };
    let mut collector = SampleCollector {
        split: TrainingSplit {
            train: Vec::with_capacity(target_items.min(SYMBOLS_MAX) + 16),
            train_bytes: 0,
            validation: Vec::with_capacity(
                target_items
                    .checked_div(val_stride)
                    .map_or(0, |n| n.min(SYMBOLS_MAX) + 16),
            ),
            validation_bytes: 0,
        },
        long_rows: Vec::new(),
        taken: 0,
        val_stride,
        row_disjoint,
    };
    sample_rows_strided(rows, domain, combined_budget, hard_capacity, &mut collector);

    if collector.total_bytes() < hard_capacity {
        collector.take_extra_row_tiles(extra, stride, hard_capacity);
    }

    if collector.total_bytes() < combined_budget && !collector.long_rows.is_empty() {
        collector.top_up_long_row_tiles(combined_budget);
    }

    let mut split = collector.split;
    if split.train.is_empty() && !split.validation.is_empty() {
        std::mem::swap(&mut split.train, &mut split.validation);
        std::mem::swap(&mut split.train_bytes, &mut split.validation_bytes);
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
    let present_count: u32 = present.iter().map(|word| word.count_ones()).sum();
    assert_eq!(
        scratch.symbol_slices.len(),
        present_count as usize,
        "one single-byte phrase per present byte"
    );
}

/// Build the final table from the selected phrase indices in `ordered`, which this reorders by
/// usage into symbol IDs.
fn build_final_table(
    table_bytes: &[u8],
    symbol_slices: &[PhraseSpan],
    usage: &[u64],
    mut ordered: Vec<usize>,
    width: SymbolWidth,
    universal_present: Option<[u64; 4]>,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    assert_eq!(
        usage.len(),
        symbol_slices.len(),
        "usage holds one count per phrase, so ordering by it ranks the right phrases"
    );
    assert!(
        ordered.len() <= symbol_slices.len(),
        "the selection is a subset of the phrases"
    );
    // Assign the lowest symbol IDs to the most frequent symbols so hot phrases pack tightly
    // into the first cache lines of `table16` / `lens_pad` (deterministic tie-break by index).
    ordered.sort_unstable_by_key(|&index| (Reverse(usage[index]), index));

    let mut missing_bytes = Vec::new();
    if let Some(present) = universal_present {
        for byte in 0u8..=u8::MAX {
            if ((present[usize::from(byte >> 6)] >> (byte & 63)) & 1) == 0 {
                missing_bytes.push(byte);
            }
        }
        // Evict lowest-usage multi-byte phrases if needed to fit all 256 single bytes in 4096.
        if ordered.len() + missing_bytes.len() > SYMBOLS_MAX {
            let drop_count = ordered.len() + missing_bytes.len() - SYMBOLS_MAX;
            evict_last_multi_byte_phrases(&mut ordered, symbol_slices, drop_count);
        }
    }

    let symbol_count = ordered.len() + missing_bytes.len();
    let table_capacity = symbol_table_capacity(width, symbol_count);
    let mut lens_pad = vec![0u8; table_capacity];
    let mut table16 = vec![[0u8; 16]; table_capacity];
    let mut len_max = 0u8;

    for (target_id, &old_index) in ordered.iter().enumerate() {
        let span = symbol_slices[old_index];
        let phrase_len = span.len();
        lens_pad[target_id] = narrow(phrase_len);
        table16[target_id][..phrase_len].copy_from_slice(span.bytes(table_bytes));
        len_max = len_max.max(lens_pad[target_id]);
    }
    for (offset, &byte) in missing_bytes.iter().enumerate() {
        let target_id = ordered.len() + offset;
        lens_pad[target_id] = 1;
        table16[target_id][0] = byte;
        len_max = len_max.max(1);
    }

    let symbol_table = Arc::new(SymbolTable::new(
        width,
        lens_pad,
        table16,
        narrow(symbol_count),
        len_max,
    ));
    symbol_table.assert_wire_rules();
    let encoder = SymbolEncoder::from_symbol_table(Arc::clone(&symbol_table));
    (symbol_table, encoder)
}

/// Drop the last `drop_count` multi-byte phrases of `ordered` (the lowest-usage ones, as it is
/// sorted by descending usage), keeping every single-byte phrase and the order of the rest.
fn evict_last_multi_byte_phrases(
    ordered: &mut Vec<usize>,
    symbol_slices: &[PhraseSpan],
    drop_count: usize,
) {
    let mut to_drop = drop_count;
    let mut cutoff = ordered.len();
    while to_drop > 0 && cutoff > 0 {
        cutoff -= 1;
        if symbol_slices[ordered[cutoff]].len() > 1 {
            to_drop -= 1;
        }
    }
    assert_eq!(
        to_drop, 0,
        "single bytes number at most 256, so enough multi-byte phrases exist to evict"
    );
    // Every multi-byte phrase at or after `cutoff` is one of the `drop_count` evicted.
    let mut position = 0usize;
    ordered.retain(|&phrase_index| {
        let keep = position < cutoff || symbol_slices[phrase_index].len() <= 1;
        position += 1;
        keep
    });
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashSet;

    use super::*;

    struct CountingRows<'a>(&'a [Option<&'a [u8]>], usize, Cell<usize>);

    impl<'a> CountingRows<'a> {
        fn new(rows: &'a [Option<&'a [u8]>]) -> Self {
            Self(
                rows,
                rows.iter().filter(|r| r.is_none()).count(),
                Cell::new(0),
            )
        }
    }

    impl<'a> RowSource<'a> for CountingRows<'a> {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn has_nulls(&self) -> bool {
            self.1 > 0
        }
        fn null_count(&self) -> usize {
            self.1
        }
        fn row(&self, i: usize) -> &'a [u8] {
            self.0[i].unwrap_or(&[])
        }
        fn row_opt(&self, i: usize) -> Option<&'a [u8]> {
            self.2.set(self.2.get() + 1);
            self.0[i]
        }
    }

    #[test]
    fn eviction_drops_the_last_multi_byte_phrases_and_keeps_order() {
        let slices: Vec<PhraseSpan> = [2, 3, 2, 4, 1, 1]
            .iter()
            .map(|&l| PhraseSpan::new(0, l))
            .collect();
        let mut ordered = vec![1, 4, 0, 2, 5, 3];
        evict_last_multi_byte_phrases(&mut ordered, &slices, 2);
        assert_eq!(ordered, vec![1, 4, 0, 5]);
        evict_last_multi_byte_phrases(&mut ordered, &slices, 0);
        assert_eq!(ordered, vec![1, 4, 0, 5]);
    }

    #[test]
    fn valid_nonempty_sampling_single_pass_determinism() {
        // Uniform nullable block: single pass, deterministic, disjoint train/val, spans block.
        let s1: Vec<Vec<u8>> = (0..4000usize)
            .map(|i| {
                format!("row-{i:05}-payload-abcdefghijklmnopqrstuvwxyz-0123456789").into_bytes()
            })
            .collect();
        let o1: Vec<Option<&[u8]>> = s1
            .iter()
            .enumerate()
            .map(|(i, b)| (i % 4 != 0).then_some(b.as_slice()))
            .collect();
        let src = CountingRows::new(&o1);
        let empty: &[&[u8]] = &[];
        let scan = scan_present_bytes(&src, &empty);
        src.2.set(0);
        let raw = u64_to_usize(scan.scanned_raw);
        let train_budget = 32 * 1024;
        let a =
            collect_training_and_validation_samples(&src, &empty, &scan, raw, train_budget, true);
        assert!(src.2.get() <= src.len());
        let b =
            collect_training_and_validation_samples(&src, &empty, &scan, raw, train_budget, true);
        assert_eq!((&a.train, &a.validation), (&b.train, &b.validation));
        assert!(a.train_bytes > 0 && a.validation_bytes > 0);
        let bud = train_budget + (train_budget / 4).clamp(4096, 16 * 1024);
        assert!(
            a.total_bytes() >= bud
                && a.total_bytes() <= bud + 4096 + TRAINING_SAMPLE_CHUNK_BYTES_MAX
        );
        let (ts, vs): (HashSet<&[u8]>, HashSet<&[u8]>) = (
            a.train.iter().copied().collect(),
            a.validation.iter().copied().collect(),
        );
        assert_eq!(
            (ts.len(), vs.len(), ts.is_disjoint(&vs)),
            (a.train.len(), a.validation.len(), true)
        );
        assert!(
            a.train
                .iter()
                .chain(&a.validation)
                .any(|r| r.starts_with(b"row-000"))
        );
        assert!(
            a.train
                .iter()
                .chain(&a.validation)
                .any(|r| r.starts_with(b"row-039"))
        );
    }

    #[test]
    fn valid_nonempty_sampling_skewed_fallback() {
        // 60% empty + skewed lengths: at most 2 passes, no duplicates, trained encoder covers all bytes.
        let empty: &[&[u8]] = &[];
        let s2: Vec<Vec<u8>> = (0..5000usize)
            .map(|i| match i {
                _ if i % 5 < 3 => Vec::new(),
                _ if i % 50 == 4 => [format!("L{i:04}:").into_bytes(), vec![b'x'; 234]].concat(),
                _ => format!("s{i:04}").into_bytes(),
            })
            .collect();
        let o2: Vec<Option<&[u8]>> = s2.iter().map(|row| Some(row.as_slice())).collect();
        let src2 = CountingRows::new(&o2);
        let scan2 = scan_present_bytes(&src2, &empty);
        src2.2.set(0);
        let raw2 = u64_to_usize(scan2.scanned_raw);
        let sp =
            collect_training_and_validation_samples(&src2, &empty, &scan2, raw2, 16 * 1024, true);
        assert!(src2.2.get() <= src2.len() * 2);
        let mut seen = HashSet::new();
        assert!(
            sp.train
                .iter()
                .chain(&sp.validation)
                .all(|&r| seen.insert(r))
        );
        let (tbl, enc) = SymbolTable::train_scaled(&src2, raw2, &CodecConfig::default());
        assert!(tbl.symbol_count() > 0 && s2.iter().all(|row| enc.covers_all_bytes(row)));
    }

    fn assert_probe_matches(rows: &[&[u8]], extra: &[&[u8]], target: usize, want_w: SymbolWidth) {
        let cfg = CodecConfig::default();
        let (tbl, enc) = SymbolTable::train_scaled_with_extra(&rows, &extra, target, &cfg, None);
        let (mut ref_off, mut ref_pay, mut ref_anc) = (Vec::new(), Vec::new(), Vec::new());
        enc.encode_rows_uniform(&rows, &mut ref_off, &mut ref_pay);
        let flat: Vec<u8> = extra.iter().flat_map(|s| s.iter().copied()).collect();
        if !flat.is_empty() {
            enc.encode(&flat, &mut ref_anc);
        }
        let p = SymbolTable::probe_wire_sizes(
            &rows,
            extra,
            target,
            &cfg,
            SymbolProbeTargets {
                rows,
                anchor_slices: extra,
            },
        )
        .expect("probe");
        assert_eq!(
            (
                p.table_wire_len as usize,
                &p.residual_token_offsets,
                p.residual_payload_bytes as usize,
                p.anchor_payload_bytes as usize,
                tbl.width()
            ),
            (
                tbl.wire_len(),
                &ref_off,
                ref_pay.len(),
                ref_anc.len(),
                want_w
            )
        );
    }

    #[test]
    fn scratch_probe_matches_symbol_table_and_encoder_on_u8_u12_and_empty() {
        let u8_s: Vec<Vec<u8>> = (0..128usize)
            .map(|i| {
                format!(
                    "/v1/items/cat-{:02}/item-{i:04}?region=us-east-{}&active=true",
                    i % 7,
                    i % 3
                )
                .into_bytes()
            })
            .collect();
        let u8_r: Vec<&[u8]> = u8_s.iter().map(Vec::as_slice).collect();
        assert_probe_matches(
            &u8_r,
            &[b"https://api.example.com", b"https://cdn.example.com"],
            8 * 1024,
            SymbolWidth::U8,
        );

        let vocab: Vec<Vec<u8>> = (0..320usize)
            .map(|id| {
                [
                    format!("P{id:03}_tok_{id:03}").into_bytes(),
                    vec![
                        0x80 + narrow::<u8, _>(id % 120),
                        0x21 + narrow::<u8, _>((id / 3) % 60),
                    ],
                ]
                .concat()
            })
            .collect();
        let u12_s: Vec<Vec<u8>> = (0..1024usize)
            .map(|i| {
                (0..4)
                    .map(|k| vocab[(i * 7 + k * 79) % vocab.len()].as_slice())
                    .collect::<Vec<_>>()
                    .join(&b'|')
            })
            .collect();
        let u12_r: Vec<&[u8]> = u12_s.iter().map(Vec::as_slice).collect();
        assert_probe_matches(
            &u12_r,
            &[&vocab[0], &vocab[1], &vocab[2]],
            512 * 1024,
            SymbolWidth::U12,
        );

        let empty: &[&[u8]] = &[b"", b""];
        assert!(
            SymbolTable::probe_wire_sizes(
                &empty,
                &[],
                0,
                &CodecConfig::default(),
                SymbolProbeTargets {
                    rows: empty,
                    anchor_slices: &[]
                },
            )
            .is_none()
        );
    }

    fn make_tagged_long_rows(row_count: usize, tiles_per_row: usize) -> Vec<Vec<u8>> {
        (0..row_count)
            .map(|row_id| {
                let mut row = Vec::with_capacity(tiles_per_row * TRAINING_SAMPLE_CHUNK_BYTES_MAX);
                for tile in 0..tiles_per_row {
                    let tag = format!("R{row_id:04}:T{tile:03}:");
                    row.extend_from_slice(tag.as_bytes());
                    row.resize(
                        (tile + 1) * TRAINING_SAMPLE_CHUNK_BYTES_MAX,
                        b'a' + narrow::<u8, _>((row_id + tile) % 26),
                    );
                }
                row
            })
            .collect()
    }

    fn tagged_tile_row_id(tile: &[u8]) -> usize {
        assert_eq!(tile[0], b'R');
        std::str::from_utf8(&tile[1..5])
            .expect("ascii row id")
            .parse()
            .expect("numeric row id")
    }

    #[test]
    fn train_validation_split_is_row_disjoint_for_long_rows_and_falls_back_below_eight() {
        let empty: &[&[u8]] = &[];

        // 1. 64 long rows (3,072 B each, 12 tiles/row, ~192 KiB total): top-up tiling runs and
        //    every row lands wholly in train or wholly in validation (zero row leakage).
        let long_owned = make_tagged_long_rows(64, 12);
        let long_vec: Vec<&[u8]> = long_owned.iter().map(Vec::as_slice).collect();
        let long_rows = long_vec.as_slice();
        let scan = scan_present_bytes(&long_rows, &empty);
        let raw = u64_to_usize(scan.scanned_raw);
        let split = collect_training_and_validation_samples(
            &long_rows,
            &empty,
            &scan,
            raw * 16,
            128 * 1024,
            true,
        );
        assert!(split.train_bytes > 0 && split.validation_bytes > 0);
        assert!(
            split.train.len() + split.validation.len() > long_rows.len(),
            "top_up_long_row_tiles should emit multiple tiles per row"
        );
        let train_rows: HashSet<usize> =
            split.train.iter().map(|t| tagged_tile_row_id(t)).collect();
        let val_rows: HashSet<usize> = split
            .validation
            .iter()
            .map(|t| tagged_tile_row_id(t))
            .collect();
        assert!(
            train_rows.is_disjoint(&val_rows),
            "train and validation must be strictly row-disjoint when row_count >= {ROW_DISJOINT_MIN_ROWS}"
        );

        // 2. Small row count >= 8 (10 rows of 32 KiB each) where default `val_stride` (17)
        //    exceeds `valid_nonempty`: still produces non-empty, strictly row-disjoint validation.
        let ten_owned = make_tagged_long_rows(10, 128);
        let ten_vec: Vec<&[u8]> = ten_owned.iter().map(Vec::as_slice).collect();
        let ten_rows = ten_vec.as_slice();
        let scan10 = scan_present_bytes(&ten_rows, &empty);
        let raw10 = u64_to_usize(scan10.scanned_raw);
        let split10 = collect_training_and_validation_samples(
            &ten_rows,
            &empty,
            &scan10,
            raw10,
            256 * 1024,
            true,
        );
        assert!(split10.train_bytes > 0 && split10.validation_bytes > 0);
        let train10: HashSet<usize> = split10
            .train
            .iter()
            .map(|t| tagged_tile_row_id(t))
            .collect();
        let val10: HashSet<usize> = split10
            .validation
            .iter()
            .map(|t| tagged_tile_row_id(t))
            .collect();
        assert!(train10.is_disjoint(&val10));
    }

    #[test]
    fn train_validation_split_falls_back_to_tile_disjoint_below_eight() {
        // Fewer than 8 rows (4 rows of 40 KiB each): falls back to tile-disjoint splitting so
        // validation still receives slices with no duplicate tiles across train/validation.
        let empty: &[&[u8]] = &[];
        let four_owned = make_tagged_long_rows(4, 160);
        let four_vec: Vec<&[u8]> = four_owned.iter().map(Vec::as_slice).collect();
        let four_rows = four_vec.as_slice();
        let scan4 = scan_present_bytes(&four_rows, &empty);
        let raw4 = u64_to_usize(scan4.scanned_raw);
        let split4 = collect_training_and_validation_samples(
            &four_rows,
            &empty,
            &scan4,
            raw4,
            96 * 1024,
            true,
        );
        assert!(split4.train_bytes > 0 && split4.validation_bytes > 0);
        let train_tiles: HashSet<&[u8]> = split4.train.iter().copied().collect();
        let val_tiles: HashSet<&[u8]> = split4.validation.iter().copied().collect();
        assert!(train_tiles.is_disjoint(&val_tiles));
    }

    #[test]
    fn small_subsample_keeps_compact_row_disjoint_validation() {
        let empty: &[&[u8]] = &[];
        let small_owned: Vec<Vec<u8>> = (0..1024usize)
            .map(|i| {
                format!(
                    "query-{i:04}-word-{:03}-extra-text-segment-payload-end",
                    i % 197
                )
                .into_bytes()
            })
            .collect();
        let small_vec: Vec<&[u8]> = small_owned.iter().map(Vec::as_slice).collect();
        let small_rows = small_vec.as_slice();
        let scan_small = scan_present_bytes(&small_rows, &empty);
        let raw_small = u64_to_usize(scan_small.scanned_raw);
        let split_small = collect_training_and_validation_samples(
            &small_rows,
            &empty,
            &scan_small,
            raw_small * 26,
            stage_sample_budget(SYMBOLS_MAX, raw_small),
            true,
        );
        assert!(split_small.validation_bytes > 0);
        assert!(
            (split_small.train_bytes as usize) * 10 >= raw_small * 9,
            "expected >= 90% of small subsample in train, got {} / {raw_small}",
            split_small.train_bytes
        );
        let small_train: HashSet<&[u8]> = split_small.train.iter().copied().collect();
        let small_val: HashSet<&[u8]> = split_small.validation.iter().copied().collect();
        assert!(small_train.is_disjoint(&small_val));
    }

    #[test]
    fn token_bpe_u12_fills_close_to_final_cap_on_high_vocabulary_text() {
        // Generate rich high-vocabulary text with ~3,600 distinct recurring 8-byte words across a
        // 64-symbol alphabet so `U8` (256 slots) cannot cover the vocabulary while `U12` (4,096
        // slots) has ample profitable merges to fill close to `SYMBOLS_MAX` instead of stopping at
        // ~3,400.
        let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
        let words: Vec<Vec<u8>> = (0..3600usize)
            .map(|id| {
                let mut x = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
                (0..8)
                    .map(|_| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        alphabet[((x >> 33) as usize) & 63]
                    })
                    .collect()
            })
            .collect();
        let rows_owned: Vec<Vec<u8>> = (0..12_000usize)
            .map(|i| {
                (0..6)
                    .map(|k| words[(i * 7 + k * 593) % words.len()].as_slice())
                    .collect::<Vec<_>>()
                    .join(&b'/')
            })
            .collect();
        let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let rows = rows_vec.as_slice();
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();
        let (tbl, _enc) = SymbolTable::train_scaled(&rows, total_raw * 4, &CodecConfig::default());
        assert_eq!(tbl.width(), SymbolWidth::U12);
        assert!(
            usize::from(tbl.symbol_count()) >= 3900,
            "expected U12 TokBPE to fill close to {SYMBOLS_MAX} slots, got {}",
            tbl.symbol_count()
        );
    }
}
