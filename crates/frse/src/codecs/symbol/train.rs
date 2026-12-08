//! Multi-round conflict-aware pair-merge symbol dictionary trainer and unified scratch workspace.
//!
//! Uses a reusable [`SymbolTrainScratch`] workspace (either caller-supplied or lazy, releasable
//! TLS), shared [`PhraseIndex`], flat phrase deduplication, conflict-aware pruning with lazy
//! max-heap revalidation, and out-of-sample total wire-byte gating comparing a clean `U8`-native
//! candidate against a `U12` candidate.

use std::cell::Cell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::marker::PhantomData;
use std::sync::Arc;

use super::encode::SymbolEncoder;
use super::index::{IndexScratch, PhraseIndex, PhraseSpan, Short2LutGuard};
use super::{PHRASE_LEN_MAX, SYMBOLS_MAX, SymbolTable, SymbolWidth, symbol_table_capacity};
use crate::config::{CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, coprime_stride, fnv64_parts};
use crate::util::input::RowSource;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Slots in the open-addressed pair-count table: eight per possible `SYMBOLS_MAX` phrase, so
/// probe runs stay short.
const PAIR_TABLE_SIZE: usize = 32_768;
const PAIR_TABLE_MASK: usize = PAIR_TABLE_SIZE - 1;
/// Right shift that keeps the top `log2(PAIR_TABLE_SIZE)` bits of a Fibonacci hash as the slot.
const PAIR_TABLE_HASH_SHIFT: u32 = u32::BITS - PAIR_TABLE_SIZE.trailing_zeros();
/// Linear-probe steps before a pair is left uncounted for this round. Pair counts only rank
/// merge candidates, so a dropped pair costs at most one missed merge, never correctness.
const PAIR_TABLE_PROBES_MAX: usize = 10;
const _: () = assert!(PAIR_TABLE_SIZE.is_power_of_two());

/// Wire bytes of the `U8` table holding all 256 single-byte phrases: the 4-byte header
/// (`n_syms`, `width_tag`, `max_len`), 256 length bytes, and 256 phrase bytes.
const U8_ALL_SINGLES_TABLE_WIRE_BYTES: usize = 4 + 256 + 256;

/// Estimated code bytes per kept phrase occurrence, between the 1-byte `U8` and 1.5-byte `U12`
/// code widths, since the same final-round pruning serves both training stages.
const CODE_BYTES_ESTIMATE: f64 = 1.2;
/// Safety factor a final-round single phrase's estimated saving must clear over its
/// `1 + len` table wire bytes, since the sample-scaled hit count is an estimate.
const PHRASE_WIRE_COST_MARGIN: f64 = 1.2;
/// Payload bytes one merge saves per occurrence: two codes become one, so it saves one code,
/// taken at the wider `U12` width (1.5 bytes).
const MERGE_SAVING_BYTES_PER_HIT: f64 = 1.5;
/// Wide-candidate (`U12`) code width in bytes: a kept phrase of `len` bytes saves `len - 1.5`
/// bytes per hit.
const U12_CODE_BYTES: f64 = 1.5;
/// Lowest per-hit saving credited to a wide phrase, so a 2-byte phrase (`2 - 1.5`) is not
/// pruned on a saving estimate that rounds to nothing.
const U12_SAVING_BYTES_PER_HIT_MIN: f64 = 0.5;
/// Sample-to-block scale from which wide-candidate pruning credits per-phrase savings
/// (`len - 1.5`) and, with a holdout, keeps a phrase on a single training hit. Below it every
/// phrase is credited the flat [`WIDE_SAVING_BYTES_PER_HIT_FLAT`] and needs two hits.
const WIDE_PRUNE_SCALE_MIN: f64 = 6.0;
/// Conservative per-hit saving credited to every wide phrase below [`WIDE_PRUNE_SCALE_MIN`].
const WIDE_SAVING_BYTES_PER_HIT_FLAT: f64 = 1.5;
/// Good-Turing-style discount on each training hit before scaling it to the block: phrases were
/// merged because they were frequent in the training sample, which overstates their true rate.
const TRAIN_HIT_DISCOUNT: f64 = 0.75;

/// Minimum target raw bytes before `SymbolWidth::U12` is eligible (`> 256`-entry dictionary plus
/// 50% wider codes cannot amortize on smaller anchor tables or blocks).
const U12_RAW_BYTES_MIN: usize = 32 * 1024;

/// Minimum estimated `U8` payload bytes before spending a second training pass on `U12`: even a
/// large `1.7x` phrase-length jump over `U8` saves only `~12%` of payload after the `1.5x`
/// code-width tax, which must still clear the `3%` decode margin plus extra dictionary bytes.
const U12_PAYLOAD_BYTES_MIN: usize = 24 * 1024;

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
    /// Train a column-level seed dictionary (`U12` dictionaries automatically include all 256
    /// single-byte fallback symbols so unseen bytes on future pages never break coverage).
    #[must_use]
    pub(crate) fn train_seed<'a, R: RowSource<'a>>(
        rows: R,
        config: &CodecConfig,
    ) -> (Arc<Self>, SymbolEncoder) {
        let empty: &[&'a [u8]] = &[];
        let options = TrainOptions {
            target_raw_bytes: 0,
            config,
            coverage: U12ByteCoverage::All,
        };
        Self::train_impl(&rows, &empty, options, None, None)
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
        let empty: &[&'a [u8]] = &[];
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            coverage: U12ByteCoverage::Present,
        };
        Self::train_impl(rows, &empty, options, None, scratch)
    }

    /// Train a zero-escape dictionary covering both `rows` and `extra` without allocating a
    /// combined `Vec<&[u8]>`, reusing `precomputed_scan` when a prior seed-coverage check already
    /// scanned both inputs.
    #[must_use]
    pub(crate) fn train_scaled_with_extra<'a, R: RowSource<'a>, E: RowSource<'a>>(
        rows: &R,
        extra: &E,
        target_raw_bytes: usize,
        config: &CodecConfig,
        precomputed_scan: Option<ByteScan>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> (Arc<Self>, SymbolEncoder) {
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            coverage: U12ByteCoverage::Present,
        };
        Self::train_impl(rows, extra, options, precomputed_scan, scratch)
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
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Option<SymbolProbeResult> {
        let scan = scan_present_bytes(rows, &extra);
        if scan.scanned_raw == 0 {
            return None;
        }
        let present = scan.present;
        let total_raw = target_raw_bytes.max(u64_to_usize(scan.scanned_raw));
        let distinct_bytes: usize = present.iter().map(|word| word.count_ones() as usize).sum();
        let symbols_max = usize::from(config.symbols_max());
        let block_capacity = (total_raw / 40).clamp(256, SYMBOLS_MAX);
        let allow_u12 = symbols_max > 256 && block_capacity > 256 && total_raw >= U12_RAW_BYTES_MIN;
        let split_sample = collect_training_and_validation_samples(
            rows,
            &extra,
            &scan,
            total_raw,
            config.train_rounds(),
            allow_u12,
        );
        let train_samples = &split_sample.train;
        let train_scale = (total_raw as f64) / (split_sample.train_bytes as f64);
        let (eval_samples, eval_scale, has_holdout) = split_sample.eval_samples(total_raw);
        let u8_pool_capacity = (distinct_bytes + 512).min(768);
        let wide_capacity = symbols_max.min(block_capacity);
        let train_context = TrainContext {
            train_samples,
            present,
            distinct_bytes: narrow(distinct_bytes),
            rounds: config.train_rounds(),
            total_raw: total_raw as u64,
            train_scale,
            eval_samples,
            eval_scale,
            has_holdout,
        };

        let result = with_symbol_scratch(scratch, |symbol_scratch| {
            let (session, u8_total_estimate) = symbol_scratch.start_training().train_u8_stage(
                &train_context,
                u8_pool_capacity,
                allow_u12,
            );
            session.probe_winning_candidate(
                &train_context,
                wide_capacity,
                u8_total_estimate,
                targets,
            )
        });
        Some(result)
    }

    fn train_impl<'a, R: RowSource<'a>, E: RowSource<'a>>(
        rows: &R,
        extra: &E,
        options: TrainOptions<'_>,
        precomputed_scan: Option<ByteScan>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> (Arc<Self>, SymbolEncoder) {
        let TrainOptions {
            target_raw_bytes,
            config,
            coverage,
        } = options;
        let scan = match precomputed_scan {
            Some(scan) => scan,
            None => scan_present_bytes(rows, extra),
        };
        if scan.scanned_raw == 0 {
            return (Arc::new(Self::empty()), SymbolEncoder::empty());
        }
        let present = scan.present;
        let total_raw = u64_to_usize(target_raw_bytes.max(scan.scanned_raw));
        let distinct_bytes: usize = present.iter().map(|word| word.count_ones() as usize).sum();
        let symbols_max = usize::from(config.symbols_max());
        let block_capacity = (total_raw / 40).clamp(256, SYMBOLS_MAX);
        let allow_u12 = symbols_max > 256 && block_capacity > 256 && total_raw >= U12_RAW_BYTES_MIN;
        let split_sample = collect_training_and_validation_samples(
            rows,
            extra,
            &scan,
            total_raw,
            config.train_rounds(),
            allow_u12,
        );
        let train_samples = &split_sample.train;
        let train_scale = (total_raw as f64) / (split_sample.train_bytes as f64);
        let (eval_samples, eval_scale, has_holdout) = split_sample.eval_samples(total_raw);
        let u8_pool_capacity = (distinct_bytes + 512).min(768);
        let train_context = TrainContext {
            train_samples,
            present,
            distinct_bytes: narrow(distinct_bytes),
            rounds: config.train_rounds(),
            total_raw: total_raw as u64,
            train_scale,
            eval_samples,
            eval_scale,
            has_holdout,
        };

        let (symbol_table, encoder) = with_symbol_scratch(scratch, |symbol_scratch| {
            // Scoped training session restores `index_scratch.short2` to all `u16::MAX` on drop
            // (even on unwind) and enforces Stage 1 (`U8`) before `into_u8_table` or Stage 2
            // (`U12`).
            let (session, u8_total_estimate) = symbol_scratch.start_training().train_u8_stage(
                &train_context,
                u8_pool_capacity,
                allow_u12,
            );
            match u8_total_estimate {
                None => session.into_u8_table(),
                Some(u8_total_estimate) => {
                    let wide_capacity = symbols_max.min(block_capacity);
                    session.train_u12_or_u8(
                        &train_context,
                        wide_capacity,
                        u8_total_estimate,
                        coverage,
                    )
                }
            }
        });
        assert!(
            usize::from(symbol_table.symbol_count()) >= distinct_bytes,
            "every present byte keeps its single-byte fallback, so encoding needs no escapes"
        );
        (symbol_table, encoder)
    }
}

/// Training policy parameters passed to [`SymbolTable::train_impl`].
struct TrainOptions<'a> {
    target_raw_bytes: u64,
    config: &'a CodecConfig,
    coverage: U12ByteCoverage,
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
    /// Rows that score candidate tables: the disjoint validation split when sampling held one
    /// out (`has_holdout`), else `train_samples` again.
    eval_samples: &'a [&'a [u8]],
    eval_scale: f64,
    has_holdout: bool,
}

/// Which single-byte phrases a trained `U12` table must hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum U12ByteCoverage {
    /// Only the bytes present in the training rows (a per-block table).
    Present,
    /// All 256 byte values, so a seed dictionary covers bytes unseen in its sample.
    All,
}

struct TrainingRoundParams {
    /// Phrases the next generation may hold (at most `SYMBOLS_MAX`).
    round_capacity: u32,
    is_final_round: bool,
    total_raw: u64,
    scale: f64,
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
    /// Stage 1: Train a clean `U8`-native table (compact `<= 768` merge pool) so `U8` is never a
    /// degraded top-256 slice of a fragmented 1,600–4,096-entry `U12` pool, and so `U12` competes
    /// apples-to-apples against a real `U8` dictionary on `eval_samples`.
    ///
    /// Returns the transitioned [`U8Trained`] session plus `Some(u8_total_estimate)` when Stage 2
    /// (`U12`) should compete against it, or `None` when the `U8` table should be emitted directly.
    fn train_u8_stage(
        self,
        context: &TrainContext<'_>,
        u8_pool_capacity: usize,
        allow_u12: bool,
    ) -> (TrainingSession<'a, U8Trained>, Option<usize>) {
        let u8_estimate = train_u8_stage(self.guard.0, context, u8_pool_capacity, allow_u12);
        let trained = TrainingSession {
            guard: self.guard,
            state: PhantomData::<U8Trained>,
        };
        (trained, u8_estimate)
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

    /// Stage 2: Train a dedicated `U12` table cleanly from single bytes and accept it iff it beats
    /// the native `U8` candidate by `> 3%` out-of-sample (amortizing `U12`'s slower 12-bit decode
    /// path and larger dictionary).
    fn train_u12_or_u8(
        self,
        context: &TrainContext<'_>,
        wide_capacity: usize,
        u8_total_estimate: usize,
        coverage: U12ByteCoverage,
    ) -> (Arc<SymbolTable>, SymbolEncoder) {
        let scratch = &mut *self.guard.0;
        let wide_single = run_generation_rounds(scratch, context, wide_capacity);
        let (active_wide_symbols, u12_total_estimate) =
            measure_wide_candidate(scratch, context, &wide_single);

        if active_wide_symbols.len() > 256
            && (u8_total_estimate as f64) > (u12_total_estimate as f64) * 1.03
        {
            let missing_singles = match coverage {
                U12ByteCoverage::All => Some(context.present),
                U12ByteCoverage::Present => None,
            };
            build_final_table(
                &scratch.table_bytes,
                &scratch.symbol_slices,
                &scratch.usage,
                active_wide_symbols,
                SymbolWidth::U12,
                missing_singles,
            )
        } else {
            self.into_u8_table()
        }
    }

    /// Finish training (`U8` vs optional `U12`) and count exact wire sizes for `targets` directly
    /// in `SymbolTrainScratch` without constructing `SymbolTable` or `SymbolEncoder`.
    fn probe_winning_candidate(
        self,
        context: &TrainContext<'_>,
        wide_capacity: usize,
        u8_total_estimate: Option<usize>,
        targets: SymbolProbeTargets<'_>,
    ) -> SymbolProbeResult {
        let scratch = &mut *self.guard.0;
        let winning_width =
            select_winning_candidate_in_scratch(scratch, context, wide_capacity, u8_total_estimate);
        measure_probe_targets(scratch, winning_width, targets)
    }
}

/// Run Stage 2 (`U12`) if `u8_total_estimate` is `Some`, pack the winning `U12` phrases into
/// `scratch.next_*` if `U12` wins, and return the winning [`SymbolWidth`].
fn select_winning_candidate_in_scratch(
    scratch: &mut SymbolTrainScratch,
    context: &TrainContext<'_>,
    wide_capacity: usize,
    u8_total_estimate: Option<usize>,
) -> SymbolWidth {
    let Some(u8_total_estimate) = u8_total_estimate else {
        return SymbolWidth::U8;
    };
    let wide_single = run_generation_rounds(scratch, context, wide_capacity);
    let (active_wide_symbols, u12_total_estimate) =
        measure_wide_candidate(scratch, context, &wide_single);
    if active_wide_symbols.len() > 256
        && (u8_total_estimate as f64) > (u12_total_estimate as f64) * 1.03
    {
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
    } else {
        SymbolWidth::U8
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

/// Lazy allocation slot holding a [`SymbolTrainScratch`] workspace (allocated only on first
/// `Symbol` use).
pub(crate) type SymbolScratchSlot = Option<Box<SymbolTrainScratch>>;

/// Run `callback` with either an explicit caller-owned [`SymbolScratchSlot`] (touching zero TLS and
/// allocating lazily on first use) or the lazily allocated thread-local scratch.
pub(crate) fn with_symbol_scratch<R>(
    explicit: Option<&mut SymbolScratchSlot>,
    callback: impl FnOnce(&mut SymbolTrainScratch) -> R,
) -> R {
    crate::util::scratch::with_lazy_scratch(
        explicit,
        &SYM_SCRATCH,
        || Box::new(SymbolTrainScratch::new()),
        |boxed| callback(boxed),
    )
}

/// Release the current thread's lazily allocated symbol training/encoding scratch buffer.
pub(super) fn release_symbol_train_thread_scratch() {
    crate::util::scratch::release_lazy_scratch(&SYM_SCRATCH);
}

#[cfg(test)]
pub(crate) fn has_symbol_train_thread_scratch() -> bool {
    SYM_SCRATCH.with(|cell| {
        let slot = cell.take();
        let present = slot.is_some();
        cell.set(slot);
        present
    })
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
            "round_capacity <= SYMBOLS_MAX keeps the phrase set under half full"
        );
        let mut slot_index = u64_to_usize(hash & u64::from(self.mask));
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
                return true;
            }
            if existing_hash == hash {
                let span = symbol_slices[usize::from(self.ids[slot_index])];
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
                        return false;
                    }
                }
            }
            slot_index = (slot_index + 1) & self.mask as usize;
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
    index_scratch: IndexScratch,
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

    /// Allocate the workspace. Most sizes only presize buffers that grow on demand; the fixed
    /// ones are the phrase index (2048 4-way buckets hold twice `SYMBOLS_MAX` phrases before
    /// overflowing, and overflow stays lossless), the dedup set (`4 * SYMBOLS_MAX` slots, so at
    /// most a quarter fill), and the pair table ([`PAIR_TABLE_SIZE`]). The phrase-byte buffers
    /// start at about 12 bytes per `SYMBOLS_MAX` phrase and the heap at two candidates per phrase.
    pub(crate) fn new() -> Self {
        Self {
            index: PhraseIndex::with_buckets(2048),
            index_scratch: IndexScratch::new(),
            pair_keys: vec![u32::MAX; PAIR_TABLE_SIZE],
            pair_counts: vec![0u32; PAIR_TABLE_SIZE],
            pair_touched: Vec::with_capacity(SYMBOLS_MAX),
            dedup: FlatPhraseSet::new(4 * SYMBOLS_MAX),
            table_bytes: Vec::with_capacity(48_000),
            symbol_slices: Vec::with_capacity(SYMBOLS_MAX),
            next_bytes: Vec::with_capacity(48_000),
            next_slices: Vec::with_capacity(SYMBOLS_MAX),
            u8_bytes: Vec::with_capacity(256 * usize::from(PHRASE_LEN_MAX)),
            u8_slices: Vec::with_capacity(256),
            u8_usage: Vec::with_capacity(256),
            token_buffer: Vec::with_capacity(TRAINING_SAMPLE_CHUNK_BYTES_MAX),
            symbol_counts: Vec::with_capacity(SYMBOLS_MAX),
            usage: Vec::with_capacity(SYMBOLS_MAX),
            heap: BinaryHeap::with_capacity(2 * SYMBOLS_MAX),
        }
    }

    fn reset_counts(&mut self, symbol_count: usize) {
        assert!(
            symbol_count <= SYMBOLS_MAX,
            "a generation holds at most SYMBOLS_MAX phrases"
        );
        self.symbol_counts.clear();
        self.symbol_counts.resize(symbol_count, 0);
        for &slot in &self.pair_touched {
            self.pair_keys[slot as usize] = u32::MAX;
            self.pair_counts[slot as usize] = 0;
        }
        self.pair_touched.clear();
    }

    #[inline(always)]
    fn tokenize(&mut self, source: &[u8], single: &[u16; 256]) {
        let table_bytes = self.table_bytes.as_slice();
        let short2 = self.index_scratch.short2_lut();
        self.token_buffer.clear();
        let mut position = 0usize;
        while position + 8 <= source.len() {
            let (len, code) =
                self.index
                    .match_fast8_lut(source, position, table_bytes, single, short2);
            self.token_buffer.push(code);
            position += len;
        }
        while position < source.len() {
            let (len, code) = self.index.match_tail_lut(source, position, single, short2);
            self.token_buffer.push(code);
            position += len;
        }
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
    let short2 = index_scratch.short2_lut();
    let mut tokens = 0usize;
    let mut position = 0usize;
    while position + 8 <= source.len() {
        let (len, code) = index.match_fast8_lut(source, position, table_bytes, single, short2);
        assert_ne!(
            code,
            u16::MAX,
            "every byte in probed input has a single-byte fallback"
        );
        tokens += 1;
        position += len;
    }
    while position < source.len() {
        let (len, code) = index.match_tail_lut(source, position, single, short2);
        assert_ne!(
            code,
            u16::MAX,
            "every byte in probed input has a single-byte fallback"
        );
        tokens += 1;
        position += len;
    }
    tokens
}

/// Train the clean `U8`-native candidate into `symbol_scratch.u8_*`.
/// Returns `Some(u8_total_estimate)` when Stage 2 (`U12`) should compete against it, or `None` when
/// `symbol_scratch.u8_*` should be emitted immediately.
fn train_u8_stage(
    symbol_scratch: &mut SymbolTrainScratch,
    context: &TrainContext<'_>,
    u8_pool_capacity: usize,
    allow_u12: bool,
) -> Option<usize> {
    if context.distinct_bytes == 256 {
        // All 256 byte values are present: `U8` has zero slots for multi-byte phrases.
        seed_single_byte_symbols(symbol_scratch, context.present);
        assert_eq!(
            symbol_scratch.symbol_slices.len(),
            256,
            "all 256 bytes present seed exactly 256 single-byte phrases"
        );
        symbol_scratch.u8_bytes.clear();
        symbol_scratch.u8_slices.clear();
        symbol_scratch.u8_usage.clear();
        symbol_scratch
            .u8_bytes
            .extend_from_slice(&symbol_scratch.table_bytes);
        symbol_scratch
            .u8_slices
            .extend_from_slice(&symbol_scratch.symbol_slices);
        symbol_scratch.u8_usage.resize(256, 1);
        if !allow_u12 || context.total_raw < U12_PAYLOAD_BYTES_MIN as u64 {
            return None;
        }
        // The all-singles table plus one code byte per raw byte.
        return Some(U8_ALL_SINGLES_TABLE_WIRE_BYTES + u64_to_usize(context.total_raw));
    }

    let u8_single = run_generation_rounds(symbol_scratch, context, u8_pool_capacity);
    count_train_usage(symbol_scratch, context.train_samples, &u8_single);
    let u8_selected = select_top_u8_symbols(
        &symbol_scratch.symbol_slices,
        &symbol_scratch.usage,
        usize::from(context.distinct_bytes),
        context.train_scale,
    );
    if !allow_u12 || u8_selected.len() < 256 {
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
        return None;
    }
    let (payload_estimate, total_estimate) =
        stash_and_evaluate_u8_candidate(symbol_scratch, &u8_selected, context);
    if payload_estimate < U12_PAYLOAD_BYTES_MIN {
        return None;
    }
    Some(total_estimate)
}

fn run_generation_rounds(
    symbol_scratch: &mut SymbolTrainScratch,
    context: &TrainContext<'_>,
    symbol_table_entries_max: usize,
) -> [u16; 256] {
    let (mut single_code, present_bytes, present_count) =
        init_single_byte_generation(symbol_scratch, context.present);
    let distinct_bytes = usize::from(context.distinct_bytes);
    assert!(
        symbol_table_entries_max <= SYMBOLS_MAX,
        "round_capacity <= SYMBOLS_MAX keeps the dedup set under half full"
    );
    assert!(
        symbol_table_entries_max >= distinct_bytes,
        "the mandatory single-byte phrases fit the table"
    );
    for round in 0..context.rounds {
        let round_capacity = if round == 0 {
            symbol_table_entries_max.min(distinct_bytes + 1280)
        } else if round == 1 && context.rounds >= 3 {
            symbol_table_entries_max.min(distinct_bytes + 2560)
        } else {
            symbol_table_entries_max
        };
        let is_final_round = round + 1 == context.rounds;

        let new_merges = run_generation_round(
            symbol_scratch,
            context.train_samples,
            &mut single_code,
            &present_bytes[..present_count],
            TrainingRoundParams {
                round_capacity: narrow(round_capacity),
                is_final_round,
                total_raw: context.total_raw,
                scale: context.train_scale,
            },
        );
        if new_merges == 0 {
            break;
        }
    }
    assert!(
        symbol_scratch.symbol_slices.len() <= symbol_table_entries_max,
        "each round fills at most its capacity"
    );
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
        scratch.tokenize(row, single_code);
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

impl ByteScan {
    /// 256-bit bitmap of byte values observed during the scan.
    #[inline]
    #[must_use]
    pub(crate) const fn present(&self) -> [u64; 4] {
        self.present
    }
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

/// Accumulator building the disjoint train/validation tile split while tracking long rows for
/// round-robin top-up.
struct SampleCollector<'a> {
    split: TrainingSplit<'a>,
    /// Rows longer than one tile, each with the tile index it was first sampled at.
    long_rows: Vec<(&'a [u8], u32)>,
    /// Tiles taken so far (bounded by the sampling budget, as each tile holds a byte or more).
    taken: u32,
    want_value: bool,
}

impl<'a> SampleCollector<'a> {
    #[inline]
    fn total_bytes(&self) -> usize {
        self.split.total_bytes()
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
    /// remembering long rows for optional round-robin tiling.
    #[inline]
    fn take_initial_row_tile(&mut self, row: &'a [u8]) {
        let current_taken = self.taken as usize;
        self.taken += 1;
        let to_value = self.want_value && (current_taken % 4 == 3);
        if row.len() <= TRAINING_SAMPLE_CHUNK_BYTES_MAX {
            self.split.push_slice(row, to_value);
            return;
        }
        let tile_count = row.len() / TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        let init_tile = if tile_count <= 1 {
            0
        } else {
            current_taken.wrapping_mul(7) % tile_count
        };
        self.long_rows.push((row, narrow(init_tile)));
        let start = init_tile * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        self.split.push_slice(
            &row[start..start + TRAINING_SAMPLE_CHUNK_BYTES_MAX],
            to_value,
        );
    }

    fn top_up_long_row_tiles(&mut self, combined_budget: usize) {
        let mut offset_step = 1usize;
        while self.split.total_bytes() < combined_budget {
            let mut added_any = false;
            for &(row, init_tile) in &self.long_rows {
                let tile_count = row.len() / TRAINING_SAMPLE_CHUNK_BYTES_MAX;
                if offset_step >= tile_count {
                    continue;
                }
                let tile_index = (init_tile as usize + offset_step) % tile_count;
                let start = tile_index * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
                let to_value = self.want_value && (self.taken % 4 == 3);
                self.taken += 1;
                self.split.push_slice(
                    &row[start..start + TRAINING_SAMPLE_CHUNK_BYTES_MAX],
                    to_value,
                );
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

/// Training sample byte budget for `rounds` training rounds over a `total_raw`-byte block.
fn training_sample_budget(rounds: u8, total_raw: usize) -> usize {
    match rounds {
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
    }
}

/// Collect a chunk-aware coprime-strided training sample plus a strictly disjoint out-of-sample
/// validation split whenever `allow_u12` is active and training subsamples the target block.
fn collect_training_and_validation_samples<'a, R: RowSource<'a>, E: RowSource<'a>>(
    rows: &R,
    extra: &E,
    scan: &ByteScan,
    total_raw: usize,
    rounds: u8,
    allow_u12: bool,
) -> TrainingSplit<'a> {
    let scanned_raw = u64_to_usize(scan.scanned_raw);
    let valid_nonempty = u64_to_usize(scan.valid_nonempty);
    let train_budget = training_sample_budget(rounds, total_raw);
    let needs_generalization = total_raw > scanned_raw || scanned_raw > train_budget;
    let want_value =
        allow_u12 && needs_generalization && (valid_nonempty >= 6 || scanned_raw >= 4 * 1024);
    let validation_budget = if want_value {
        (train_budget / 3).clamp(4 * 1024, 12 * 1024)
    } else {
        0
    };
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
            validation: Vec::with_capacity(if want_value {
                (target_items / 2).min(SYMBOLS_MAX) + 16
            } else {
                0
            }),
            validation_bytes: 0,
        },
        long_rows: Vec::new(),
        taken: 0,
        want_value,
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
fn accumulate_sample_pair_counts_round0(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
) {
    assert_eq!(
        scratch.symbol_counts.len(),
        scratch.symbol_slices.len(),
        "reset_counts sizes symbol_counts to the generation"
    );
    for &row in samples {
        let len = row.len();
        if len == 0 {
            continue;
        }
        let mut first = single_code[usize::from(row[0])];
        scratch.symbol_counts[usize::from(first)] += 1;
        for &next_byte in &row[1..] {
            let second = single_code[usize::from(next_byte)];
            scratch.symbol_counts[usize::from(second)] += 1;
            let pair_key = (u32::from(first) << 16) | u32::from(second);
            let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
                >> PAIR_TABLE_HASH_SHIFT) as usize
                & PAIR_TABLE_MASK;
            for _ in 0..PAIR_TABLE_PROBES_MAX {
                let existing_key = scratch.pair_keys[slot_index];
                if existing_key == pair_key {
                    scratch.pair_counts[slot_index] += 1;
                    break;
                }
                if existing_key == u32::MAX {
                    scratch.pair_keys[slot_index] = pair_key;
                    scratch.pair_counts[slot_index] = 1;
                    scratch.pair_touched.push(narrow(slot_index));
                    break;
                }
                slot_index = (slot_index + 1) & PAIR_TABLE_MASK;
            }
            first = second;
        }
    }
}

fn accumulate_sample_pair_counts(
    scratch: &mut SymbolTrainScratch,
    samples: &[&[u8]],
    single_code: &[u16; 256],
) {
    assert_eq!(
        scratch.symbol_counts.len(),
        scratch.symbol_slices.len(),
        "reset_counts sizes symbol_counts to the generation"
    );
    let phrase_len_max = usize::from(PHRASE_LEN_MAX);
    for &row in samples {
        scratch.tokenize(row, single_code);
        let token_len = scratch.token_buffer.len();
        for token_index in 0..token_len {
            let first = scratch.token_buffer[token_index];
            scratch.symbol_counts[usize::from(first)] += 1;
            if token_index + 1 < token_len {
                let second = scratch.token_buffer[token_index + 1];
                let merged_len = scratch.symbol_slices[usize::from(first)].len()
                    + scratch.symbol_slices[usize::from(second)].len();
                if merged_len <= phrase_len_max {
                    let pair_key = (u32::from(first) << 16) | u32::from(second);
                    let mut slot_index = (pair_key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER)
                        >> PAIR_TABLE_HASH_SHIFT) as usize
                        & PAIR_TABLE_MASK;
                    for _ in 0..PAIR_TABLE_PROBES_MAX {
                        let existing_key = scratch.pair_keys[slot_index];
                        if existing_key == pair_key {
                            scratch.pair_counts[slot_index] += 1;
                            break;
                        }
                        if existing_key == u32::MAX {
                            scratch.pair_keys[slot_index] = pair_key;
                            scratch.pair_counts[slot_index] = 1;
                            scratch.pair_touched.push(narrow(slot_index));
                            break;
                        }
                        slot_index = (slot_index + 1) & PAIR_TABLE_MASK;
                    }
                }
            }
        }
    }
}

/// Populate `scratch.heap` with single-symbol and pair-merge candidates for conflict-aware pruning.
fn push_round_candidates(
    scratch: &mut SymbolTrainScratch,
    keep_count_min: u32,
    merge_count_min: u32,
) {
    assert!(
        keep_count_min >= 1,
        "a phrase the samples never used earns no slot"
    );
    assert!(
        merge_count_min >= 2,
        "run_generation_round_keep_pair computes live_count - 1"
    );
    scratch.heap.clear();
    for (id, &count) in scratch.symbol_counts.iter().enumerate() {
        let phrase_len = scratch.symbol_slices[id].len();
        if phrase_len >= 2 && count >= keep_count_min {
            scratch.heap.push(HeapCandidate {
                gain: u64::from(count) * (phrase_len as u64 - 1),
                kind: CandidateKind::Single(narrow(id)),
            });
        }
    }
    for &slot in &scratch.pair_touched {
        let count = scratch.pair_counts[slot as usize];
        if count < merge_count_min {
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
    let round_capacity = params.round_capacity as usize;
    assert!(
        round_capacity <= SYMBOLS_MAX,
        "round_capacity <= SYMBOLS_MAX keeps the dedup set under half full"
    );
    assert!(
        present_bytes.len() <= round_capacity,
        "the mandatory single-byte phrases fit the round"
    );
    scratch.reset_counts(scratch.symbol_slices.len());
    if scratch.symbol_slices.len() == present_bytes.len() {
        // Round 0 contains only 1-byte phrases (`hash3` and `short2` are empty): skip
        // `rebuild_sparse`, `tokenize`, and `token_buffer` and count bytes/adjacent pairs directly.
        accumulate_sample_pair_counts_round0(scratch, samples, single_code);
    } else {
        scratch.index.rebuild_sparse(
            &mut scratch.index_scratch,
            &scratch.table_bytes,
            &scratch.symbol_slices,
        );
        accumulate_sample_pair_counts(scratch, samples, single_code);
    }

    let merge_count_min: u32 = 2;
    let keep_count_min: u32 = if params.is_final_round && params.total_raw <= 128 * 1024 {
        2
    } else {
        1
    };
    push_round_candidates(scratch, keep_count_min, merge_count_min);

    // Build next generation starting with mandatory single bytes.
    run_generation_round_seed_singles(scratch, single_code, present_bytes);

    let mut new_merges = 0usize;
    while scratch.next_slices.len() < round_capacity {
        let Some(top) = scratch.heap.pop() else {
            break;
        };
        match top.kind {
            CandidateKind::Single(first) => {
                scratch.run_generation_round_keep_single(first, top.gain, &params, keep_count_min);
            }
            CandidateKind::Pair(first, second, slot) => {
                let pair = PairCandidate {
                    first,
                    second,
                    slot,
                    gain: top.gain,
                };
                if scratch.run_generation_round_keep_pair(pair, &params, merge_count_min) {
                    new_merges += 1;
                }
            }
        }
    }

    std::mem::swap(&mut scratch.table_bytes, &mut scratch.next_bytes);
    std::mem::swap(&mut scratch.symbol_slices, &mut scratch.next_slices);
    assert!(
        scratch.symbol_slices.len() <= round_capacity,
        "the loop stops adding phrases at round_capacity"
    );
    assert!(
        new_merges <= scratch.symbol_slices.len() - present_bytes.len(),
        "each merge adds one phrase beyond the single-byte seeds"
    );
    new_merges
}

/// Seeds the next generation with one single-byte phrase per present byte, recording each
/// byte's new id in `single_code`.
fn run_generation_round_seed_singles(
    scratch: &mut SymbolTrainScratch,
    single_code: &mut [u16; 256],
    present_bytes: &[u8],
) {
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
    assert_eq!(
        scratch.next_slices.len(),
        present_bytes.len(),
        "the next generation starts with exactly the single-byte phrases"
    );
}

/// A popped pair-merge heap candidate: the two symbols, their pair-count slot, and the gain it
/// was pushed with.
#[derive(Clone, Copy)]
struct PairCandidate {
    first: u16,
    second: u16,
    slot: u32,
    gain: u64,
}

impl SymbolTrainScratch {
    /// Keeps single symbol `first` in the next generation if its live count still earns its
    /// `gain` (else re-queues it at its live gain) and, in the final round, pays for its wire
    /// cost.
    fn run_generation_round_keep_single(
        &mut self,
        first: u16,
        gain: u64,
        params: &TrainingRoundParams,
        keep_count_min: u32,
    ) {
        let Self {
            table_bytes,
            symbol_slices,
            next_bytes,
            next_slices,
            symbol_counts,
            dedup,
            heap,
            ..
        } = self;
        let live_count = symbol_counts[usize::from(first)];
        if live_count < keep_count_min {
            return;
        }
        let first_span = symbol_slices[usize::from(first)];
        let first_len = first_span.len();
        let live_gain = u64::from(live_count) * (first_len as u64 - 1);
        if live_gain < gain {
            heap.push(HeapCandidate {
                gain: live_gain,
                kind: CandidateKind::Single(first),
            });
            return;
        }
        if params.is_final_round
            && ((live_count as f64) * params.scale * ((first_len as f64) - CODE_BYTES_ESTIMATE)
                <= ((1 + first_len) as f64) * PHRASE_WIRE_COST_MARGIN)
        {
            return;
        }
        let first_slice = first_span.bytes(table_bytes);
        let hash = fnv64_parts(&[first_slice]);
        // A phrase already kept this round (e.g. produced by an earlier merge) is not
        // added twice, so a `false` (duplicate) result is intentionally ignored.
        let _ = dedup.insert_if_new(hash, &[first_slice], first_len, next_bytes, next_slices);
    }

    /// Merges `pair` into the next generation if its live count still earns its gain (else
    /// re-queues it at its live gain) and, in the final round, pays for its wire cost. Returns
    /// whether a new phrase was added.
    fn run_generation_round_keep_pair(
        &mut self,
        pair: PairCandidate,
        params: &TrainingRoundParams,
        merge_count_min: u32,
    ) -> bool {
        let Self {
            table_bytes,
            symbol_slices,
            next_bytes,
            next_slices,
            symbol_counts,
            pair_counts,
            dedup,
            heap,
            ..
        } = self;
        let PairCandidate {
            first,
            second,
            slot,
            gain,
        } = pair;
        let live_count = pair_counts[slot as usize];
        if live_count < merge_count_min {
            return false;
        }
        let first_span = symbol_slices[usize::from(first)];
        let second_span = symbol_slices[usize::from(second)];
        let merged_len = first_span.len() + second_span.len();
        let live_gain = u64::from(live_count) * (merged_len as u64 - 1);
        if live_gain < gain {
            heap.push(HeapCandidate {
                gain: live_gain,
                kind: CandidateKind::Pair(first, second, slot),
            });
            return false;
        }
        // `live_count >= merge_count_min` (2) here, so `live_count - 1` cannot underflow.
        if params.is_final_round
            && (((live_count - 1) as f64) * params.scale * MERGE_SAVING_BYTES_PER_HIT
                <= (1 + merged_len) as f64)
        {
            return false;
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
            return true;
        }
        false
    }
}

/// The wide candidate's symbols worth keeping, judged on training usage only (zero validation
/// leakage).
fn measure_wide_candidate_active(
    scratch: &SymbolTrainScratch,
    train_scale: f64,
    has_holdout: bool,
) -> Vec<usize> {
    // Prune the wide symbols strictly on training usage (`scratch.usage`, zero validation leakage):
    // when subsampling (`has_holdout`), apply Good-Turing shrinkage for pair-merge selection bias
    // and require each kept phrase's expected incremental savings to exceed its `1 + phrase_len`
    // dictionary wire cost.
    (0..scratch.symbol_slices.len())
        .filter(|&symbol_index| {
            let phrase_len = scratch.symbol_slices[symbol_index].len();
            if phrase_len == 1 {
                return true;
            }
            let hits = scratch.usage[symbol_index];
            if hits == 0 {
                return false;
            }
            let expected_hits = if has_holdout {
                (hits as f64) + ((hits as f64) - TRAIN_HIT_DISCOUNT).max(0.0) * (train_scale - 1.0)
            } else {
                hits as f64
            };
            let hits_min = if has_holdout && train_scale >= WIDE_PRUNE_SCALE_MIN {
                1
            } else {
                2
            };
            let gain_per_hit = if train_scale < WIDE_PRUNE_SCALE_MIN {
                WIDE_SAVING_BYTES_PER_HIT_FLAT
            } else {
                ((phrase_len as f64) - U12_CODE_BYTES).max(U12_SAVING_BYTES_PER_HIT_MIN)
            };
            hits >= hits_min && expected_hits * gain_per_hit > (1 + phrase_len) as f64
        })
        .collect()
}

fn measure_wide_candidate(
    scratch: &mut SymbolTrainScratch,
    context: &TrainContext<'_>,
    single_code: &[u16; 256],
) -> (Vec<usize>, usize) {
    let TrainContext {
        train_samples,
        train_scale,
        eval_samples,
        eval_scale,
        has_holdout,
        ..
    } = *context;
    let train_tokens_wide = count_train_usage(scratch, train_samples, single_code);

    let active_wide_symbols = measure_wide_candidate_active(scratch, train_scale, has_holdout);

    let wide_symbol_table_bytes: usize = 4 + active_wide_symbols
        .iter()
        .map(|&symbol_index| 1 + scratch.symbol_slices[symbol_index].len())
        .sum::<usize>();

    // Without a holdout, an unpruned table scores the same rows it trained on.
    let reuse_train_tokens =
        !has_holdout && active_wide_symbols.len() == scratch.symbol_slices.len();
    let eval_tokens_wide = if reuse_train_tokens {
        train_tokens_wide
    } else {
        // Measure the exact pruned `active_wide_symbols` table on `eval_samples` (disjoint
        // holdout when subsampling) so `U12` vs `U8` gating is strictly out-of-sample.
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
        let mut tokens = 0usize;
        for &row in eval_samples {
            tokens += count_tokens_with(
                &scratch.index,
                &scratch.index_scratch,
                row,
                &scratch.next_bytes,
                &wide_single,
            );
        }
        tokens
    };

    let u12_eval_bytes = (eval_tokens_wide * 3).div_ceil(2);
    let u12_total_estimate =
        wide_symbol_table_bytes + f64_to_usize((u12_eval_bytes as f64) * eval_scale);
    (active_wide_symbols, u12_total_estimate)
}

/// Select the top `<= 256` `U8` symbols, pruning multi-byte phrases whose expected payload savings
/// do not pay for their `1 + phrase_len` dictionary wire cost.
fn select_top_u8_symbols(
    symbol_slices: &[PhraseSpan],
    usage: &[u64],
    distinct_bytes: usize,
    train_scale: f64,
) -> Vec<usize> {
    assert_eq!(
        usage.len(),
        symbol_slices.len(),
        "count_train_usage stores one usage count per phrase"
    );
    let subsampled = train_scale > 1.05;
    let mut singles = Vec::with_capacity(distinct_bytes);
    let mut multis: Vec<(u64, usize)> = Vec::with_capacity(symbol_slices.len());
    for (symbol_index, span) in symbol_slices.iter().enumerate() {
        let phrase_len = span.len();
        if phrase_len == 1 {
            singles.push(symbol_index);
            continue;
        }
        let hits = usage[symbol_index];
        if hits == 0 {
            continue;
        }
        let expected_hits = if subsampled {
            (hits as f64) + ((hits as f64) - 0.75).max(0.0) * (train_scale - 1.0)
        } else {
            (hits as f64) * train_scale
        };
        let hits_min = if subsampled { 1 } else { 2 };
        if hits >= hits_min && expected_hits * ((phrase_len - 1) as f64) > (1 + phrase_len) as f64 {
            multis.push((hits * (phrase_len as u64 - 1), symbol_index));
        }
    }
    multis.sort_unstable_by_key(|entry| Reverse(entry.0));
    assert_eq!(
        singles.len(),
        distinct_bytes,
        "every generation seeds one single-byte phrase per present byte"
    );

    let mut u8_selected = Vec::with_capacity(256);
    u8_selected.extend_from_slice(&singles);
    assert!(
        singles.len() <= 256,
        "a table holds each single-byte symbol at most once"
    );
    let slots = 256 - singles.len();
    for &(_, symbol_index) in multis.iter().take(slots) {
        u8_selected.push(symbol_index);
    }
    assert!(u8_selected.len() <= 256, "U8 symbol codes are one byte");
    u8_selected
}

/// Pack the clean `U8` candidate into `scratch.u8_*`, evaluate its exact out-of-sample wire cost
/// on `eval_samples`, and return `(payload_bytes_estimate, total_bytes_estimate)`.
fn stash_and_evaluate_u8_candidate(
    scratch: &mut SymbolTrainScratch,
    u8_selected: &[usize],
    context: &TrainContext<'_>,
) -> (usize, usize) {
    let TrainContext {
        eval_samples,
        eval_scale,
        ..
    } = *context;
    assert!(u8_selected.len() <= 256, "U8 symbol codes are one byte");
    scratch.next_bytes.clear();
    scratch.next_slices.clear();
    scratch.u8_usage.clear();
    let mut u8_single = [u16::MAX; 256];
    for (new_id, &old_index) in u8_selected.iter().enumerate() {
        let span = scratch.symbol_slices[old_index];
        let phrase = span.bytes(&scratch.table_bytes);
        let next_offset = scratch.next_bytes.len();
        scratch.next_bytes.extend_from_slice(phrase);
        scratch
            .next_slices
            .push(PhraseSpan::new(next_offset, span.len()));
        scratch.u8_usage.push(scratch.usage[old_index]);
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
        u8_tokens += count_tokens_with(
            &scratch.index,
            &scratch.index_scratch,
            row,
            &scratch.next_bytes,
            &u8_single,
        );
    }
    let u8_symbol_table_wire = 4 + scratch.next_slices.len() + scratch.next_bytes.len();
    let u8_payload_estimate = f64_to_usize((u8_tokens as f64) * eval_scale);
    std::mem::swap(&mut scratch.u8_bytes, &mut scratch.next_bytes);
    std::mem::swap(&mut scratch.u8_slices, &mut scratch.next_slices);
    assert_eq!(
        scratch.u8_slices.len(),
        u8_selected.len(),
        "the stashed U8 table holds exactly the selected phrases"
    );
    (
        u8_payload_estimate,
        u8_symbol_table_wire + u8_payload_estimate,
    )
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
    fn valid_nonempty_sampling_single_pass_determinism_and_skewed_fallback() {
        // 1. Uniform nullable block: single pass, deterministic, disjoint train/val, spans block.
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
        let a = collect_training_and_validation_samples(&src, &empty, &scan, raw, 4, true);
        assert!(src.2.get() <= src.len());
        let b = collect_training_and_validation_samples(&src, &empty, &scan, raw, 4, true);
        assert_eq!((&a.train, &a.validation), (&b.train, &b.validation));
        assert!(a.train_bytes > 0 && a.validation_bytes > 0);
        let bud = training_sample_budget(4, raw)
            + (training_sample_budget(4, raw) / 3).clamp(4096, 12 * 1024);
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

        // 2. 60% empty + skewed lengths: at most 2 passes, no duplicates, trained encoder covers all bytes.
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
        let sp = collect_training_and_validation_samples(&src2, &empty, &scan2, raw2, 3, true);
        assert!(src2.2.get() <= src2.len() * 2);
        let mut seen = HashSet::new();
        assert!(
            sp.train
                .iter()
                .chain(&sp.validation)
                .all(|&r| seen.insert(r))
        );
        let (tbl, enc) = SymbolTable::train_scaled(&src2, raw2, &CodecConfig::default(), None);
        assert!(tbl.symbol_count() > 0 && s2.iter().all(|row| enc.covers_all_bytes(row)));
    }

    fn assert_probe_matches(rows: &[&[u8]], extra: &[&[u8]], target: usize, want_w: SymbolWidth) {
        let cfg = CodecConfig::default();
        let (tbl, enc) =
            SymbolTable::train_scaled_with_extra(&rows, &extra, target, &cfg, None, None);
        let (mut ref_off, mut ref_pay, mut ref_anc) = (Vec::new(), Vec::new(), Vec::new());
        enc.encode_rows_uniform(&rows, &mut ref_off, &mut ref_pay, None);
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
            None,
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
                None
            )
            .is_none()
        );
    }
}
