//! Deterministic symbol dictionary trainer (`U8` `TokBPE` + `U12` `Geo-LPM-BPE`) and caller-owned
//! [`EncodeScratch`] workspace.
//!
//! Submodules:
//! - [`sample`]: Single-pass byte scanning, proportional `extra` budgeting, evenly-strided
//!   long-row tiling, and unbiased sub-striding.
//! - [`bpe`]: Shared [`BpeWorkspace`] / [`CandidateTable`] / [`PairTable`] and `U8` flat in-place
//!   token-stream BPE (`TokBPE`).
//! - [`lpm_bpe`]: `U12` geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`).

mod bpe;
mod lpm_bpe;
mod sample;

use std::cmp::Reverse;
use std::sync::Arc;

use bpe::{
    BYTES_PER_SLOT, BpeStageParams, BpeWorkspace, CandidateKind, CandidateTable, run_token_bpe,
};
use lpm_bpe::{LpmBpeStage, run_lpm_bpe_u12};
use sample::{ByteScan, VALIDATION_BUDGET_MAX, scan_present_bytes};
use sample::{TrainingSplit, collect_training_and_validation_samples};

use super::encode::SymbolEncoder;
use super::index::{PhraseIndex, Short2Scratch};
use super::{PHRASE_LEN_MAX, SymbolTable, SymbolWidth, symbol_table_capacity};
use crate::config::CodecConfig;
use crate::util::input::RowSource;
use crate::util::sample::golden_coprime_step;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Minimum training sample budget (capped by available scanned raw bytes).
const MIN_SAMPLE_BUDGET: usize = 4096;
/// Exact bigram sample size for the 8 KiB L1d incompressible-binary fast-reject.
///
/// Over `16_384` bigrams drawn from uniform 256-byte binary, `E[distinct] = 65536 * (1 - (1 - 1/65536)^16384) ≈ 14_496 ± 38`.
/// Even a 3,000-token random 16-byte binary vocabulary yields `≈ 12_850` distinct bigrams (`43σ`
/// lower), so `14_100` separates incompressible binary from structured binary vocabularies with
/// negligible false-reject probability.
const INCOMPRESSIBLE_BIGRAMS_TARGET: usize = 16_384;
/// Minimum byte unigram Shannon entropy (bits/byte) required for incompressible fast-reject.
const INCOMPRESSIBLE_H0_MIN: f64 = 7.85;
/// Minimum distinct bigrams out of `INCOMPRESSIBLE_BIGRAMS_TARGET` required for fast-reject.
const INCOMPRESSIBLE_DISTINCT_BIGRAMS_MIN: usize = 14_100;

/// Validation headroom added on top of the full training sample budget in
/// [`SymbolTable::estimate_sample_budget`] so `scanned_raw > train_budget` always triggers the
/// full disjoint holdout (strictly exceeding [`VALIDATION_BUDGET_MAX`]).
const ESTIMATE_VALIDATION_HEADROOM: usize = 2 * VALIDATION_BUDGET_MAX;

// `P_12_min` below divides `total_raw_bytes` by 16 because no phrase exceeds `PHRASE_LEN_MAX`.
const _: () = assert!(PHRASE_LEN_MAX as u64 == 16);
const _: () = assert!(ESTIMATE_VALIDATION_HEADROOM > VALIDATION_BUDGET_MAX);

/// Caller-owned reusable encoder scratch holding [`BpeWorkspace`] and [`Short2Scratch`].
///
/// Sub-workspaces allocate lazily on first use so stateless [`FrseCodec::encode`](crate::FrseCodec::encode)
/// calls on `WholeDictionary` / `Radix` / `Empty` blocks pay zero scratch allocation, while a
/// reusable [`FrseEncoder`](crate::FrseEncoder) keeps them warm across pages with zero hidden
/// thread-local storage.
#[derive(Debug, Default)]
pub(crate) struct EncodeScratch {
    bpe: Option<Box<BpeWorkspace>>,
    short2: Option<Box<Short2Scratch>>,
}

impl EncodeScratch {
    /// Lazily initialize and borrow the 64K 2-byte lookup table scratch.
    #[inline]
    pub(crate) fn short2_mut(&mut self) -> &mut Short2Scratch {
        self.short2
            .get_or_insert_with(|| Box::new(Short2Scratch::new()))
    }

    /// Lazily initialize and borrow both [`BpeWorkspace`] and [`Short2Scratch`] mutably.
    #[inline]
    fn bpe_and_short2_mut(&mut self) -> (&mut BpeWorkspace, &mut Short2Scratch) {
        let bpe = self
            .bpe
            .get_or_insert_with(|| Box::new(BpeWorkspace::new()));
        let short2 = self
            .short2
            .get_or_insert_with(|| Box::new(Short2Scratch::new()));
        (bpe, short2)
    }
}

/// Map `CodecConfig::train_rounds` (`1..=5`, default `4`) to the number of fast in-place token-BPE
/// rounds (`default 4 -> 10` rounds, `small-block 2 -> 5` rounds, `probe 3 -> 8` rounds).
#[inline]
const fn bpe_rounds_for(train_rounds: u8) -> u8 {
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

/// Exact theoretical lower bound `P_12_min + W_12_min` on any `U12` table + payload wire bytes.
///
/// Every valid non-empty row emits at least 1 token, and no phrase exceeds `PHRASE_LEN_MAX = 16`
/// bytes, so `P_12_min = ceil(1.5 * max(valid_nonempty, ceil(total_raw_bytes / 16)))`.
/// Any `U12` table has at least 257 symbols (`D` single-byte + `257 - D` multi-byte of length
/// `>= 2`), costing at least `W_12_min = 4 + 2*D + 3*(257 - D)` bytes on the wire.
#[inline]
const fn u12_wire_floor(total_raw_bytes: u64, valid_nonempty: u64, distinct_bytes: usize) -> u64 {
    let min_from_bytes = total_raw_bytes.div_ceil(PHRASE_LEN_MAX as u64);
    let min_tokens = if valid_nonempty > min_from_bytes {
        valid_nonempty
    } else {
        min_from_bytes
    };
    let p12_min = SymbolWidth::U12.payload_byte_len(min_tokens);
    let d = distinct_bytes as u64;
    let w12_min = 4 + 2 * d + 3 * (257 - d);
    p12_min + w12_min
}

/// True iff `u8_total` exceeds `u12_total` by strictly more than `margin_percent`%.
#[inline]
const fn u12_beats_margin(u8_total: u64, u12_total: u64, margin_percent: usize) -> bool {
    (u8_total as u128) * 100 > (u12_total as u128) * (100 + margin_percent as u128)
}

/// How [`SymbolTable::probe_wire_sizes`] and [`SymbolTable::probe_and_materialize_if`] measure
/// payload bytes after training on `(rows, extra)`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SymbolProbeKind {
    /// Measure per-row token offsets and total payload bytes over `rows`, plus independent
    /// per-slice anchor payload bytes over `extra`.
    ResidualsAndExtra {
        /// Measure payload bytes strictly on the row-disjoint validation holdout and scale back to
        /// scanned raw bytes, preventing in-sample memorization bias during block-size estimation.
        out_of_sample: bool,
        /// Whether `extra` is itself a subsample of a larger anchor stream (`Stride8Prefix`),
        /// versus a fixed dictionary written verbatim.
        anchors_subsampled: bool,
        /// Optional `(active_slots, nonempty_rows)` describing active-group row slots (including
        /// NULLs and capped empty rows) represented by `rows` so `residual_token_offsets` reflects
        /// true zero-token density.
        active_slot_counts: Option<(usize, usize)>,
    },
    /// Measure independent per-slice anchor payload bytes directly over `rows` (with `extra`
    /// empty, used by standalone `WholeDictionary` and radix-residual anchor probes).
    AnchorsOnly {
        /// Measure payload bytes strictly on `rows`' disjoint validation holdout and scale back to
        /// scanned raw bytes.
        out_of_sample: bool,
    },
}

impl SymbolProbeKind {
    /// In-sample per-row probe over `rows` with no `extra` slices (e.g. exact `WholeDictionary`
    /// and `Stride8Prefix` anchor compaction).
    #[inline]
    pub(crate) const fn in_sample_rows() -> Self {
        Self::ResidualsAndExtra {
            out_of_sample: false,
            anchors_subsampled: false,
            active_slot_counts: None,
        }
    }

    #[inline]
    const fn keep_validation(self) -> bool {
        match self {
            Self::ResidualsAndExtra { out_of_sample, .. } | Self::AnchorsOnly { out_of_sample } => {
                out_of_sample
            }
        }
    }
}

/// Result of a scratch-resident symbol wire-size probe (no `SymbolTable` / `SymbolEncoder`
/// allocation unless explicitly materialized).
pub(crate) struct SymbolProbeResult {
    /// Exact `SymbolTable::wire_len()` of the trained table.
    pub(crate) table_wire_len: u32,
    /// True iff the trained table contains at least one multi-byte phrase (`len_max > 1`).
    pub(crate) has_multi_byte_phrases: bool,
    /// Packed payload byte length of `rows` (`SymbolWidth::payload_byte_len(total_tokens)`).
    pub(crate) residual_payload_bytes: u64,
    /// Cumulative per-row token offsets over `rows` (`rows.len() + 1` entries, or empty for
    /// [`SymbolProbeKind::AnchorsOnly`]).
    pub(crate) residual_token_offsets: Vec<u32>,
    /// Packed payload byte length of independently encoded anchor slices (matching
    /// `SymbolEncoder::encode_rows_uniform`), or `0` when no anchors are probed.
    pub(crate) anchor_payload_bytes: u64,
}

impl SymbolTable {
    /// Byte budget for an unbiased block-wide sample feeding [`FrseEncoder::estimate`]: the full
    /// stage training budget (`BYTES_PER_SLOT * symbols_max`) plus
    /// [`ESTIMATE_VALIDATION_HEADROOM`] (`2 * VALIDATION_BUDGET_MAX`) so `scanned_raw >
    /// train_budget` always triggers the full disjoint holdout.
    #[inline]
    pub(crate) fn estimate_sample_budget(config: &CodecConfig) -> usize {
        BYTES_PER_SLOT * usize::from(config.symbols_max()) + ESTIMATE_VALIDATION_HEADROOM
    }

    /// Train a zero-escape dictionary on `rows`, scaling symbol capacity and `U8` vs `U12` wire
    /// amortization to `target_raw_bytes` when `rows` is a subsample of a larger block.
    #[must_use]
    #[cfg(test)]
    pub(crate) fn train_scaled<'a, R: RowSource<'a>>(
        rows: &R,
        target_raw_bytes: usize,
        config: &CodecConfig,
        scratch: &mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder) {
        let empty: &[&'a [u8]] = &[];
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            keep_validation: false,
        };
        Self::train_impl(rows, &empty, options, scratch)
    }

    /// Train a zero-escape dictionary covering both `rows` and `extra` without allocating a
    /// combined `Vec<&[u8]>`.
    #[must_use]
    pub(crate) fn train_scaled_with_extra<'a, R: RowSource<'a>, E: RowSource<'a>>(
        rows: &R,
        extra: &E,
        target_raw_bytes: usize,
        config: &CodecConfig,
        scratch: &mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder) {
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            keep_validation: false,
        };
        Self::train_impl(rows, extra, options, scratch)
    }

    /// Train a zero-escape dictionary directly inside `scratch` and measure wire sizes per `kind`
    /// without constructing `Arc<SymbolTable>`, `SymbolEncoder`, or an owned `PhraseIndex`.
    ///
    /// Returns `None` when the training input contains zero bytes (matching an empty
    /// [`SymbolTable`]).
    #[must_use]
    pub(crate) fn probe_wire_sizes<'a, R: RowSource<'a>>(
        rows: &R,
        extra: &[&'a [u8]],
        target_raw_bytes: usize,
        config: &CodecConfig,
        kind: SymbolProbeKind,
        scratch: &mut EncodeScratch,
    ) -> Option<SymbolProbeResult> {
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            keep_validation: kind.keep_validation(),
        };
        run_training_and_select(
            rows,
            &extra,
            options,
            scratch,
            |bpe, short2, scan, _distinct, winner, split| {
                measure_probe_targets(bpe, short2, winner, rows, extra, kind, scan, split.as_ref())
            },
        )
    }

    /// Train a zero-escape dictionary directly inside `scratch`, measure in-sample wire sizes over
    /// `rows`, and materialize `(Arc<SymbolTable>, SymbolEncoder)` directly from `scratch` iff
    /// `should_materialize(&probe)` returns `true` (eliminating redundant re-training).
    #[must_use]
    pub(crate) fn probe_and_materialize_if<'a, R: RowSource<'a>>(
        rows: &R,
        target_raw_bytes: usize,
        config: &CodecConfig,
        scratch: &mut EncodeScratch,
        should_materialize: impl FnOnce(&SymbolProbeResult) -> bool,
    ) -> Option<(Arc<Self>, SymbolEncoder)> {
        let empty: &[&'a [u8]] = &[];
        let kind = SymbolProbeKind::in_sample_rows();
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            keep_validation: false,
        };
        run_training_and_select(
            rows,
            &empty,
            options,
            scratch,
            |bpe, short2, scan, distinct_bytes, winner, split| {
                let probe = measure_probe_targets(
                    bpe,
                    short2,
                    winner,
                    rows,
                    empty,
                    kind,
                    scan,
                    split.as_ref(),
                );
                should_materialize(&probe).then(|| {
                    let (symbol_table, encoder) = materialize_winner(bpe, winner);
                    assert!(
                        usize::from(symbol_table.symbol_count()) >= distinct_bytes,
                        "every present byte keeps its single-byte fallback, so encoding needs no escapes"
                    );
                    (symbol_table, encoder)
                })
            },
        )
        .flatten()
    }

    fn train_impl<'a, R: RowSource<'a>, E: RowSource<'a>>(
        rows: &R,
        extra: &E,
        options: TrainOptions<'_>,
        scratch: &mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder) {
        run_training_and_select(
            rows,
            extra,
            options,
            scratch,
            |bpe, _short2, _scan, distinct_bytes, winner, _split| {
                let (symbol_table, encoder) = materialize_winner(bpe, winner);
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

/// Training policy parameters passed to [`run_training_and_select`].
struct TrainOptions<'a> {
    target_raw_bytes: u64,
    config: &'a CodecConfig,
    /// Collect a disjoint validation holdout even when `U12` is ruled out, so out-of-sample probe
    /// scoring never measures `U8` payloads in-sample either.
    keep_validation: bool,
}

/// Immutable schedule derived from [`ByteScan`] and [`CodecConfig`].
#[derive(Clone, Copy)]
struct StageSchedule {
    scanned_raw: u64,
    projected_raw: u64,
    u12_floor: u64,
    distinct_bytes: u16,
    symbols_max: u16,
    bpe_rounds: u8,
    margin_percent: u8,
    allow_u12: bool,
    keep_validation: bool,
}

/// RAII guard restoring `short2` to all `u16::MAX` and `bpe.loaded = None` when training ends,
/// even on unwind.
struct TrainGuard<'a> {
    bpe: &'a mut BpeWorkspace,
    short2: &'a mut Short2Scratch,
}

impl Drop for TrainGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.short2.clear();
        self.bpe.loaded = None;
    }
}

fn build_schedule(scan: &ByteScan, options: &TrainOptions<'_>) -> StageSchedule {
    let scanned_raw = scan.scanned_raw();
    let projected_raw = options.target_raw_bytes.max(scanned_raw);
    let projected_valid_nonempty: u64 = if projected_raw == scanned_raw {
        scan.valid_nonempty()
    } else {
        narrow(
            (u128::from(scan.valid_nonempty()) * u128::from(projected_raw))
                / u128::from(scanned_raw),
        )
    };
    let distinct_bytes: usize = scan
        .present
        .iter()
        .map(|word| word.count_ones() as usize)
        .sum();
    let symbols_max = usize::from(options.config.symbols_max());
    let margin_percent = options.config.u12_margin_percent();
    let u12_floor = u12_wire_floor(projected_raw, projected_valid_nonempty, distinct_bytes);
    let u8_singles_wire = 4 + 2 * (distinct_bytes as u64) + projected_raw;
    let allow_u12 =
        symbols_max > 256 && u12_beats_margin(u8_singles_wire, u12_floor, margin_percent);
    StageSchedule {
        scanned_raw,
        projected_raw,
        u12_floor,
        distinct_bytes: narrow(distinct_bytes),
        symbols_max: narrow(symbols_max),
        bpe_rounds: bpe_rounds_for(options.config.train_rounds()),
        margin_percent: narrow(margin_percent),
        allow_u12,
        keep_validation: options.keep_validation,
    }
}

/// Shared training pipeline for [`SymbolTable::probe_wire_sizes`] and [`SymbolTable::train_impl`].
fn run_training_and_select<'a, R: RowSource<'a>, E: RowSource<'a>, T>(
    rows: &R,
    extra: &E,
    options: TrainOptions<'_>,
    scratch: &mut EncodeScratch,
    finish: impl FnOnce(
        &mut BpeWorkspace,
        &mut Short2Scratch,
        &ByteScan,
        usize,
        CandidateKind,
        Option<TrainingSplit<'a>>,
    ) -> T,
) -> Option<T> {
    let scan = scan_present_bytes(rows, extra);
    if scan.scanned_raw() == 0 {
        return None;
    }
    let schedule = build_schedule(&scan, &options);
    let (bpe, short2) = scratch.bpe_and_short2_mut();
    bpe.loaded = None;
    let guard = TrainGuard { bpe, short2 };
    let (winner, split) =
        train_and_select_winner(guard.bpe, guard.short2, rows, extra, &scan, schedule);
    Some(finish(
        guard.bpe,
        guard.short2,
        &scan,
        usize::from(schedule.distinct_bytes),
        winner,
        split,
    ))
}

/// 8 KiB L1d-resident exact bigram + unigram entropy check that fast-rejects incompressible
/// 256-byte binary (random/encrypted/compressed) before running `U12` `Geo-LPM-BPE`.
///
/// Steps across `samples` with [`golden_coprime_step`] so start, middle, end, and `extra` slices
/// are all represented (immune to distribution-shift blocks with a random prefix).
fn is_incompressible_binary(samples: &[&[u8]]) -> bool {
    if samples.is_empty() {
        return false;
    }
    let n = samples.len();
    let step = golden_coprime_step(n);

    let mut bigram_bits = [0u64; 1024];
    let mut byte_counts = [0u32; 256];
    let mut bigrams_seen = 0usize;
    let mut bytes_seen = 0usize;
    let mut distinct_bigrams = 0usize;
    let mut idx = 0usize;
    'outer: for _ in 0..n {
        let row = samples[idx];
        idx += step;
        if idx >= n {
            idx -= n;
        }
        if row.len() < 2 {
            continue;
        }
        let mut prev = row[0];
        byte_counts[usize::from(prev)] += 1;
        bytes_seen += 1;
        for &next in &row[1..] {
            byte_counts[usize::from(next)] += 1;
            bytes_seen += 1;
            let pair = (usize::from(prev) << 8) | usize::from(next);
            let bit = 1u64 << (pair & 63);
            let word = &mut bigram_bits[pair >> 6];
            if (*word & bit) == 0 {
                *word |= bit;
                distinct_bigrams += 1;
            }
            prev = next;
            bigrams_seen += 1;
            if bigrams_seen == INCOMPRESSIBLE_BIGRAMS_TARGET {
                break 'outer;
            }
        }
    }
    if bigrams_seen < INCOMPRESSIBLE_BIGRAMS_TARGET
        || distinct_bigrams <= INCOMPRESSIBLE_DISTINCT_BIGRAMS_MIN
    {
        return false;
    }
    let inv_total = 1.0 / (bytes_seen as f64);
    let mut h0 = 0.0f64;
    for &count in &byte_counts {
        if count > 0 {
            let p = f64::from(count) * inv_total;
            h0 -= p * p.log2();
        }
    }
    h0 > INCOMPRESSIBLE_H0_MIN
}

fn train_and_select_winner<'a, R: RowSource<'a>, E: RowSource<'a>>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    rows: &R,
    extra: &E,
    scan: &ByteScan,
    schedule: StageSchedule,
) -> (CandidateKind, Option<TrainingSplit<'a>>) {
    let scanned_raw = u64_to_usize(schedule.scanned_raw);
    let projected_raw = u64_to_usize(schedule.projected_raw);
    let u8_budget = stage_sample_budget(256, scanned_raw);

    if schedule.distinct_bytes == 256 {
        // All 256 byte values are present: U8 has 0 multi-byte slots, so seed singles directly.
        bpe.seed_single_byte_symbols(scan.present);
        bpe.u8_stash
            .copy_selected_from(&bpe.active, &(0..256).collect::<Vec<_>>());
        if !schedule.allow_u12 {
            return (CandidateKind::U8, None);
        }
        let u12_budget = stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw);
        let split = collect_training_and_validation_samples(
            rows,
            extra,
            scan,
            projected_raw,
            u12_budget,
            true,
        );
        if is_incompressible_binary(&split.train) {
            return (CandidateKind::U8, Some(split));
        }
        let winner = run_u12_and_select(bpe, short2, &split, scan.present, schedule);
        return (winner, Some(split));
    }

    if !schedule.allow_u12 {
        let split = collect_training_and_validation_samples(
            rows,
            extra,
            scan,
            projected_raw,
            u8_budget,
            schedule.keep_validation,
        );
        let _ = run_u8_stage(bpe, &split.train, split.train_bytes, scan.present, schedule);
        return (CandidateKind::U8, Some(split));
    }

    // Single-pass sampling at the U12 budget; independently sub-stride `rows` and `extra` from
    // `split.train` (never `split.validation`) to build the U8 training slice.
    let u12_budget =
        stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw).max(u8_budget);
    let split =
        collect_training_and_validation_samples(rows, extra, scan, projected_raw, u12_budget, true);
    let (u8_train, u8_train_bytes) = split.sub_stride_train(u8_budget);
    let u8_total_est = run_u8_stage(bpe, &u8_train, u8_train_bytes, scan.present, schedule);
    if !u12_beats_margin(
        u8_total_est,
        schedule.u12_floor,
        usize::from(schedule.margin_percent),
    ) {
        return (CandidateKind::U8, Some(split));
    }
    let winner = run_u12_and_select(bpe, short2, &split, scan.present, schedule);
    (winner, Some(split))
}

/// Train the clean `U8`-native candidate into `bpe.u8_stash`, returning estimated full-block `U8`
/// total wire bytes (`table + projected payload`).
fn run_u8_stage(
    bpe: &mut BpeWorkspace,
    u8_train: &[&[u8]],
    u8_train_bytes: u32,
    present: [u64; 4],
    schedule: StageSchedule,
) -> u64 {
    let train_scale = (schedule.projected_raw as f64) / f64::from(u8_train_bytes);
    let stage = BpeStageParams {
        train_samples: u8_train,
        present,
        distinct_bytes: schedule.distinct_bytes,
        final_cap: 256,
        rounds: schedule.bpe_rounds,
        train_scale,
    };
    let (u8_selected, u8_train_tokens) = run_token_bpe(bpe, &stage);
    assert!(u8_selected.len() <= 256, "U8 symbol codes are one byte");
    bpe.u8_stash.copy_selected_from(&bpe.active, &u8_selected);
    let u8_table_wire = bpe.u8_stash.wire_len() as u64;
    let u8_payload_est = f64_to_usize((u8_train_tokens as f64) * train_scale) as u64;
    u8_table_wire + u8_payload_est
}

/// Train a dedicated `U12` table on `split.train`, compact it into `bpe.active`, and accept it
/// iff it beats `bpe.u8_stash` by strictly more than `schedule.margin_percent`% on `eval_samples`.
fn run_u12_and_select(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    split: &TrainingSplit<'_>,
    present: [u64; 4],
    schedule: StageSchedule,
) -> CandidateKind {
    let projected_raw = u64_to_usize(schedule.projected_raw);
    let stage = LpmBpeStage {
        split,
        present,
        distinct_bytes: schedule.distinct_bytes,
        final_cap: schedule.symbols_max,
        rounds: schedule.bpe_rounds,
        projected_raw: schedule.projected_raw,
    };
    let mut active_wide_symbols = run_lpm_bpe_u12(bpe, short2, &stage);
    active_wide_symbols.sort_unstable();
    bpe.active.compact_sorted(&active_wide_symbols);
    bpe.loaded = None;

    let (eval_samples, eval_scale, _has_holdout) = split.eval_samples(projected_raw);
    let u8_total_est = if schedule.distinct_bytes == 256 {
        let eval_bytes: usize = eval_samples.iter().map(|row| row.len()).sum();
        (bpe.u8_stash.wire_len() as u64) + f64_to_usize((eval_bytes as f64) * eval_scale) as u64
    } else {
        evaluate_candidate(bpe, short2, CandidateKind::U8, eval_samples, eval_scale)
    };
    if bpe.active.spans.len() <= 256 {
        // U12's larger sample and stepping-stone headroom can coalesce into `<= 256` long phrases
        // that fit a `U8` table and beat `bpe.u8_stash`. Evaluate as `U8` and promote if better.
        let wide_as_u8_est = evaluate_candidate_with_width(
            bpe,
            short2,
            CandidateKind::U12,
            SymbolWidth::U8,
            eval_samples,
            eval_scale,
        );
        if wide_as_u8_est < u8_total_est {
            bpe.u8_stash.copy_all_from(&bpe.active);
            bpe.loaded = None;
        }
        return CandidateKind::U8;
    }

    let u12_total_est =
        evaluate_candidate(bpe, short2, CandidateKind::U12, eval_samples, eval_scale);
    if u12_beats_margin(
        u8_total_est,
        u12_total_est,
        usize::from(schedule.margin_percent),
    ) {
        CandidateKind::U12
    } else {
        CandidateKind::U8
    }
}

fn evaluate_candidate(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    candidate: CandidateKind,
    eval_samples: &[&[u8]],
    eval_scale: f64,
) -> u64 {
    evaluate_candidate_with_width(
        bpe,
        short2,
        candidate,
        candidate.width(),
        eval_samples,
        eval_scale,
    )
}

fn evaluate_candidate_with_width(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    candidate: CandidateKind,
    width: SymbolWidth,
    eval_samples: &[&[u8]],
    eval_scale: f64,
) -> u64 {
    bpe.ensure_loaded(candidate, short2);
    let mut eval_tokens = 0usize;
    match candidate {
        CandidateKind::U8 => {
            for &row in eval_samples {
                eval_tokens += count_tokens_with(
                    &bpe.index,
                    short2,
                    row,
                    &bpe.u8_stash.bytes,
                    &bpe.loaded_single,
                );
            }
        }
        CandidateKind::U12 => {
            if !eval_samples.is_empty() {
                // Record greedy hit counts during evaluation for free so `build_final_table`
                // packs hot greedy phrases into the first cache lines of `table16`/`lens_pad`.
                bpe.active.usage.fill(0);
                for &row in eval_samples {
                    bpe.index.for_each_match(
                        row,
                        bpe.active.bytes.as_slice(),
                        &bpe.loaded_single,
                        short2.lut(),
                        |code| {
                            assert_ne!(
                                code,
                                u16::MAX,
                                "every byte in probed input has a single-byte fallback"
                            );
                            bpe.active.usage[usize::from(code)] += 1;
                            eval_tokens += 1;
                        },
                    );
                }
            }
        }
    }
    let table_wire = bpe.candidate_table(candidate).wire_len() as u64;
    let payload_eval_bytes = width.payload_byte_len(eval_tokens as u64);
    table_wire + f64_to_usize((payload_eval_bytes as f64) * eval_scale) as u64
}

/// Count greedy longest-match tokens for `source` directly against `index` and `short2`.
#[inline(always)]
fn count_tokens_with(
    index: &PhraseIndex,
    short2: &Short2Scratch,
    source: &[u8],
    table_bytes: &[u8],
    single: &[u16; 256],
) -> usize {
    let mut tokens = 0usize;
    index.for_each_match(source, table_bytes, single, short2.lut(), |code| {
        assert_ne!(
            code,
            u16::MAX,
            "every byte in probed input has a single-byte fallback"
        );
        tokens += 1;
    });
    tokens
}

/// Exact wire-size probe for a single-byte-only `U8` table (1 token == 1 raw byte), avoiding
/// `PhraseIndex` / `short2` setup entirely.
fn measure_single_byte_probe_targets<'a, R: RowSource<'a>>(
    table_wire_len: usize,
    rows: &R,
    kind: SymbolProbeKind,
    scan: &ByteScan,
) -> SymbolProbeResult {
    match kind {
        SymbolProbeKind::AnchorsOnly { .. } => SymbolProbeResult {
            table_wire_len: narrow(table_wire_len),
            has_multi_byte_phrases: false,
            residual_payload_bytes: 0,
            residual_token_offsets: Vec::new(),
            anchor_payload_bytes: scan.rows_raw,
        },
        SymbolProbeKind::ResidualsAndExtra { .. } => {
            let (residual_token_offsets, residual_payload_bytes) = if rows.len() == 0 {
                (Vec::new(), 0u64)
            } else {
                let mut token_offsets = Vec::with_capacity(rows.len() + 1);
                let mut total_bytes = 0usize;
                for idx in 0..rows.len() {
                    token_offsets.push(narrow(total_bytes));
                    if let Some(row) = rows.row_opt(idx) {
                        total_bytes += row.len();
                    }
                }
                token_offsets.push(narrow(total_bytes));
                (token_offsets, total_bytes as u64)
            };
            SymbolProbeResult {
                table_wire_len: narrow(table_wire_len),
                has_multi_byte_phrases: false,
                residual_payload_bytes,
                residual_token_offsets,
                anchor_payload_bytes: scan.extra_raw,
            }
        }
    }
}

/// Maximum synthesized length of `residual_token_offsets` when interleaving zero-token entries
/// (64 full 64-row FoR groups = `16 KiB` `Vec<u32>` cap). Prevents `O(N)` allocations when a few
/// tiled long rows sit inside millions of empty or NULL rows while preserving exact zero density.
const INTERLEAVED_TOKEN_OFFSETS_MAX: usize = 64 * 64;

/// Count tokens across `slices`, encoding each slice independently (matching
/// `SymbolEncoder::encode_rows_uniform` on the wire) with zero intermediate allocation.
fn count_anchor_slices_tokens(
    index: &PhraseIndex,
    short2: &Short2Scratch,
    slices: &[&[u8]],
    table_bytes: &[u8],
    single: &[u16; 256],
) -> usize {
    let mut tokens = 0usize;
    for &slice in slices {
        if !slice.is_empty() {
            tokens += count_tokens_with(index, short2, slice, table_bytes, single);
        }
    }
    tokens
}

/// Build bounded cumulative token offsets from per-row `nonzero_tokens`, interleaving proportional
/// zero-token entries when `total_slots > nonempty_slots` (for NULL rows and empty residuals) so
/// `IndexedPackedU32` sees the true `0` minimum and zero-row density without unbounded allocations.
fn build_interleaved_token_offsets(
    nonzero_tokens: &[u32],
    total_slots: usize,
    nonempty_slots: usize,
) -> Vec<u32> {
    let empty_slots = total_slots.saturating_sub(nonempty_slots);
    if empty_slots == 0 || nonempty_slots == 0 || nonzero_tokens.is_empty() {
        let mut token_offsets = Vec::with_capacity(nonzero_tokens.len() + 1);
        let mut acc = 0usize;
        for &toks in nonzero_tokens {
            token_offsets.push(narrow(acc));
            acc += toks as usize;
        }
        token_offsets.push(narrow(acc));
        return token_offsets;
    }

    let n = nonzero_tokens.len() as u128;
    let raw_empty =
        (n * (empty_slots as u128) + (nonempty_slots as u128) / 2) / (nonempty_slots as u128);
    let raw_out_len = n + raw_empty;
    let (out_len, keep_nonempty) = if raw_out_len <= INTERLEAVED_TOKEN_OFFSETS_MAX as u128 {
        (raw_out_len as usize, nonzero_tokens.len())
    } else {
        let capped = INTERLEAVED_TOKEN_OFFSETS_MAX;
        let keep = (((capped as u128) * n + raw_out_len / 2) / raw_out_len)
            .clamp(1, nonzero_tokens.len().min(capped) as u128) as usize;
        (capped, keep)
    };

    // Bresenham interleave of `keep_nonempty` evenly-strided entries from `nonzero_tokens` and
    // `out_len - keep_nonempty` zero-token entries.
    let mut token_offsets = Vec::with_capacity(out_len + 1);
    let mut total = 0usize;
    let mut acc = 0usize;
    let mut emitted_nonempty = 0usize;
    for _ in 0..out_len {
        token_offsets.push(narrow(total));
        acc += keep_nonempty;
        if acc >= out_len && emitted_nonempty < keep_nonempty {
            acc -= out_len;
            let src_idx = (emitted_nonempty * nonzero_tokens.len()) / keep_nonempty;
            total += nonzero_tokens[src_idx] as usize;
            emitted_nonempty += 1;
        }
    }
    while emitted_nonempty < keep_nonempty {
        token_offsets.push(narrow(total));
        let src_idx = (emitted_nonempty * nonzero_tokens.len()) / keep_nonempty;
        total += nonzero_tokens[src_idx] as usize;
        emitted_nonempty += 1;
    }
    token_offsets.push(narrow(total));
    token_offsets
}

/// Build cumulative token offsets over strictly unseen `val_rows` and return `(token_offsets,
/// exact_val_tokens)`. Exact `val_tokens` always sums all `val_rows` for payload scaling, while
/// `token_offsets` interleaves proportional zero-token entries bounded to
/// [`INTERLEAVED_TOKEN_OFFSETS_MAX`].
fn build_validation_token_offsets(
    bpe: &BpeWorkspace,
    short2: &Short2Scratch,
    table_bytes: &[u8],
    val_rows: &[&[u8]],
    total_slots: usize,
    nonempty_slots: usize,
) -> (Vec<u32>, usize) {
    let empty_slots = total_slots.saturating_sub(nonempty_slots);
    if empty_slots == 0 || nonempty_slots == 0 {
        let mut token_offsets = Vec::with_capacity(val_rows.len() + 1);
        let mut total_tokens = 0usize;
        for &row in val_rows {
            token_offsets.push(narrow(total_tokens));
            total_tokens +=
                count_tokens_with(&bpe.index, short2, row, table_bytes, &bpe.loaded_single);
        }
        token_offsets.push(narrow(total_tokens));
        return (token_offsets, total_tokens);
    }
    let mut row_tokens = Vec::with_capacity(val_rows.len());
    let mut total_tokens = 0usize;
    for &row in val_rows {
        let toks = count_tokens_with(&bpe.index, short2, row, table_bytes, &bpe.loaded_single);
        total_tokens += toks;
        row_tokens.push(narrow(toks));
    }
    let token_offsets = build_interleaved_token_offsets(&row_tokens, total_slots, nonempty_slots);
    (token_offsets, total_tokens)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal probe helper measuring residual token offsets and payload bytes directly on RowSource"
)]
fn measure_probe_residuals<'a, R: RowSource<'a>>(
    bpe: &BpeWorkspace,
    short2: &Short2Scratch,
    winner: CandidateKind,
    rows: &R,
    out_of_sample: bool,
    active_slot_counts: Option<(usize, usize)>,
    scan: &ByteScan,
    split: Option<&TrainingSplit<'_>>,
) -> (Vec<u32>, u64) {
    let row_count = rows.len();
    if row_count == 0 {
        return (Vec::new(), 0u64);
    }
    let table_bytes = &bpe.candidate_table(winner).bytes;
    let width = winner.width();
    let scanned_nonempty = u64_to_usize(scan.rows_valid_nonempty);
    let (total_slots, nonempty_slots) = active_slot_counts.unwrap_or((row_count, scanned_nonempty));
    if out_of_sample && let Some(s) = split {
        let (val_rows, val_bytes) = s.validation_rows();
        if val_bytes > 0 {
            assert!(
                val_bytes <= u64_to_usize(scan.rows_raw),
                "validation rows are a strict subset of scanned rows"
            );
            let (token_offsets, val_tokens) = build_validation_token_offsets(
                bpe,
                short2,
                table_bytes,
                val_rows,
                total_slots,
                nonempty_slots,
            );
            let val_payload = width.payload_byte_len(val_tokens as u64);
            let scaled_payload = f64_to_usize(
                ((val_payload as f64) * (scan.rows_raw as f64) / (val_bytes as f64)).round(),
            ) as u64;
            return (token_offsets, scaled_payload);
        }
    }
    let needs_zero_interleave = total_slots > row_count || nonempty_slots != scanned_nonempty;
    if needs_zero_interleave {
        let mut nonzero_tokens = Vec::with_capacity(scanned_nonempty);
        let mut total_tokens = 0usize;
        for idx in 0..row_count {
            if let Some(row) = rows.row_opt(idx)
                && !row.is_empty()
            {
                let toks =
                    count_tokens_with(&bpe.index, short2, row, table_bytes, &bpe.loaded_single);
                total_tokens += toks;
                nonzero_tokens.push(narrow(toks));
            }
        }
        let token_offsets =
            build_interleaved_token_offsets(&nonzero_tokens, total_slots, nonempty_slots);
        return (token_offsets, width.payload_byte_len(total_tokens as u64));
    }
    let mut token_offsets = Vec::with_capacity(row_count + 1);
    let mut total_tokens = 0usize;
    for idx in 0..row_count {
        token_offsets.push(narrow(total_tokens));
        if let Some(row) = rows.row_opt(idx) {
            total_tokens +=
                count_tokens_with(&bpe.index, short2, row, table_bytes, &bpe.loaded_single);
        }
    }
    token_offsets.push(narrow(total_tokens));
    (token_offsets, width.payload_byte_len(total_tokens as u64))
}

fn scale_validation_anchor_payload(
    bpe: &BpeWorkspace,
    short2: &Short2Scratch,
    winner: CandidateKind,
    val_anc: &[&[u8]],
    val_bytes: usize,
    raw_bytes: u64,
) -> u64 {
    let table_bytes = &bpe.candidate_table(winner).bytes;
    let anc_tokens =
        count_anchor_slices_tokens(&bpe.index, short2, val_anc, table_bytes, &bpe.loaded_single);
    let val_payload = winner.width().payload_byte_len(anc_tokens as u64);
    f64_to_usize(((val_payload as f64) * (raw_bytes as f64) / (val_bytes as f64)).round()) as u64
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal probe helper measuring independent anchor slice payload bytes"
)]
fn measure_probe_anchors<'a, R: RowSource<'a>>(
    bpe: &BpeWorkspace,
    short2: &Short2Scratch,
    winner: CandidateKind,
    rows: &R,
    extra: &[&[u8]],
    kind: SymbolProbeKind,
    scan: &ByteScan,
    split: Option<&TrainingSplit<'_>>,
) -> u64 {
    let table_bytes = &bpe.candidate_table(winner).bytes;
    let width = winner.width();
    match kind {
        SymbolProbeKind::AnchorsOnly { out_of_sample } => {
            if out_of_sample && let Some(s) = split {
                let (val_anc, val_bytes) = s.validation_rows();
                if val_bytes > 0 && scan.rows_raw > 0 {
                    return scale_validation_anchor_payload(
                        bpe,
                        short2,
                        winner,
                        val_anc,
                        val_bytes,
                        scan.rows_raw,
                    );
                }
            }
            let mut anc_tokens = 0usize;
            for idx in 0..rows.len() {
                if let Some(slice) = rows.row_opt(idx)
                    && !slice.is_empty()
                {
                    anc_tokens += count_tokens_with(
                        &bpe.index,
                        short2,
                        slice,
                        table_bytes,
                        &bpe.loaded_single,
                    );
                }
            }
            width.payload_byte_len(anc_tokens as u64)
        }
        SymbolProbeKind::ResidualsAndExtra {
            out_of_sample,
            anchors_subsampled,
            ..
        } => {
            if extra.is_empty() {
                return 0u64;
            }
            if out_of_sample
                && anchors_subsampled
                && let Some(s) = split
            {
                let (val_anc, val_bytes) = s.validation_extra();
                if val_bytes > 0 && scan.extra_raw > 0 {
                    return scale_validation_anchor_payload(
                        bpe,
                        short2,
                        winner,
                        val_anc,
                        val_bytes,
                        scan.extra_raw,
                    );
                }
            }
            let anc_tokens = count_anchor_slices_tokens(
                &bpe.index,
                short2,
                extra,
                table_bytes,
                &bpe.loaded_single,
            );
            width.payload_byte_len(anc_tokens as u64)
        }
    }
}

/// Measure wire sizes directly in `bpe` + `short2` over `(rows, extra)`, skipping `PhraseIndex`
/// rebuild when the winning candidate is already loaded or has only single-byte phrases.
#[expect(
    clippy::too_many_arguments,
    reason = "internal scratch probe dispatcher over RowSource and extra slices"
)]
fn measure_probe_targets<'a, R: RowSource<'a>>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    winner: CandidateKind,
    rows: &R,
    extra: &[&[u8]],
    kind: SymbolProbeKind,
    scan: &ByteScan,
    split: Option<&TrainingSplit<'_>>,
) -> SymbolProbeResult {
    if winner == CandidateKind::U8 && bpe.u8_stash.all_single_byte() {
        return measure_single_byte_probe_targets(bpe.u8_stash.wire_len(), rows, kind, scan);
    }
    bpe.ensure_loaded(winner, short2);
    let candidate = bpe.candidate_table(winner);
    let table_wire_len = candidate.wire_len();
    let has_multi_byte_phrases = !candidate.all_single_byte();
    let (residual_token_offsets, residual_payload_bytes) = match kind {
        SymbolProbeKind::ResidualsAndExtra {
            out_of_sample,
            active_slot_counts,
            ..
        } => measure_probe_residuals(
            bpe,
            short2,
            winner,
            rows,
            out_of_sample,
            active_slot_counts,
            scan,
            split,
        ),
        SymbolProbeKind::AnchorsOnly { .. } => (Vec::new(), 0u64),
    };
    let anchor_payload_bytes =
        measure_probe_anchors(bpe, short2, winner, rows, extra, kind, scan, split);
    SymbolProbeResult {
        table_wire_len: narrow(table_wire_len),
        has_multi_byte_phrases,
        residual_payload_bytes,
        residual_token_offsets,
        anchor_payload_bytes,
    }
}

/// Materialize the winning `U8` or `U12` candidate as `(Arc<SymbolTable>, SymbolEncoder)`.
fn materialize_winner(
    bpe: &BpeWorkspace,
    winner: CandidateKind,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    let table = bpe.candidate_table(winner);
    if winner == CandidateKind::U8 {
        assert!(table.spans.len() <= 256, "U8 symbol codes are one byte");
    }
    build_final_table(table, winner.width())
}

/// Build the final `SymbolTable` and `SymbolEncoder` from `table`, ordering symbols by descending
/// training usage (deterministic tie-break by index) so hot phrases pack into the first cache
/// lines of `table16` / `lens_pad`.
fn build_final_table(
    table: &CandidateTable,
    width: SymbolWidth,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    let symbol_count = table.spans.len();
    assert_eq!(
        table.usage.len(),
        symbol_count,
        "usage holds one count per phrase, so ordering by it ranks the right phrases"
    );
    let mut ordered: Vec<usize> = (0..symbol_count).collect();
    ordered.sort_unstable_by_key(|&index| (Reverse(table.usage[index]), index));

    let table_capacity = symbol_table_capacity(width, symbol_count);
    let mut lens_pad = vec![0u8; table_capacity];
    let mut table16 = vec![[0u8; 16]; table_capacity];
    let mut len_max = 0u8;

    for (target_id, &old_index) in ordered.iter().enumerate() {
        let span = table.spans[old_index];
        let phrase_len = span.len();
        lens_pad[target_id] = narrow(phrase_len);
        table16[target_id][..phrase_len].copy_from_slice(span.bytes(&table.bytes));
        len_max = len_max.max(lens_pad[target_id]);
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

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashSet;

    use super::super::SYMBOLS_MAX;
    use super::bpe::multi_byte_net_gain;
    use super::sample::ROW_DISJOINT_MIN_ROWS;
    use super::*;
    use crate::config::{CompressionLevel, TRAINING_SAMPLE_CHUNK_BYTES_MAX};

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
    fn valid_nonempty_sampling_single_pass_determinism() {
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
        let raw = u64_to_usize(scan.scanned_raw());
        let train_budget = 32 * 1024;
        let a =
            collect_training_and_validation_samples(&src, &empty, &scan, raw, train_budget, true);
        // With 75% valid rows, coprime striding visits O(sample) rows, far below `src.len()`.
        assert!(src.2.get() < src.len());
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
        let raw2 = u64_to_usize(scan2.scanned_raw());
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
        let mut scratch = EncodeScratch::default();
        let (tbl, enc) =
            SymbolTable::train_scaled(&src2, raw2, &CodecConfig::default(), &mut scratch);
        assert!(tbl.symbol_count() > 0 && s2.iter().all(|row| enc.covers_all_bytes(row)));
    }

    fn assert_probe_matches(rows: &[&[u8]], extra: &[&[u8]], target: usize, want_w: SymbolWidth) {
        let cfg = CodecConfig::default();
        let mut scratch = EncodeScratch::default();
        let (tbl, enc) =
            SymbolTable::train_scaled_with_extra(&rows, &extra, target, &cfg, &mut scratch);
        let (mut ref_off, mut ref_pay, mut ref_anc_off, mut ref_anc) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        enc.encode_rows_uniform(&rows, scratch.short2_mut(), &mut ref_off, &mut ref_pay);
        if !extra.is_empty() {
            enc.encode_rows_uniform(&extra, scratch.short2_mut(), &mut ref_anc_off, &mut ref_anc);
        }
        let p = SymbolTable::probe_wire_sizes(
            &rows,
            extra,
            target,
            &cfg,
            SymbolProbeKind::in_sample_rows(),
            &mut scratch,
        )
        .expect("probe");
        assert_eq!(
            (
                p.table_wire_len as usize,
                &p.residual_token_offsets,
                u64_to_usize(p.residual_payload_bytes),
                u64_to_usize(p.anchor_payload_bytes),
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
        let mut scratch = EncodeScratch::default();
        assert!(
            SymbolTable::probe_wire_sizes(
                &empty,
                &[],
                0,
                &CodecConfig::default(),
                SymbolProbeKind::in_sample_rows(),
                &mut scratch,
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

        let long_owned = make_tagged_long_rows(64, 12);
        let long_vec: Vec<&[u8]> = long_owned.iter().map(Vec::as_slice).collect();
        let long_rows = long_vec.as_slice();
        let scan = scan_present_bytes(&long_rows, &empty);
        let raw = u64_to_usize(scan.scanned_raw());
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

        let ten_owned = make_tagged_long_rows(10, 128);
        let ten_vec: Vec<&[u8]> = ten_owned.iter().map(Vec::as_slice).collect();
        let ten_rows = ten_vec.as_slice();
        let scan10 = scan_present_bytes(&ten_rows, &empty);
        let raw10 = u64_to_usize(scan10.scanned_raw());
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
        let empty: &[&[u8]] = &[];
        let four_owned = make_tagged_long_rows(4, 160);
        let four_vec: Vec<&[u8]> = four_owned.iter().map(Vec::as_slice).collect();
        let four_rows = four_vec.as_slice();
        let scan4 = scan_present_bytes(&four_rows, &empty);
        let raw4 = u64_to_usize(scan4.scanned_raw());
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
        let raw_small = u64_to_usize(scan_small.scanned_raw());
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
        let mut scratch = EncodeScratch::default();
        let (tbl, _enc) =
            SymbolTable::train_scaled(&rows, total_raw * 4, &CodecConfig::default(), &mut scratch);
        assert_eq!(tbl.width(), SymbolWidth::U12);
        assert!(
            usize::from(tbl.symbol_count()) >= 3900,
            "expected U12 TokBPE to fill close to {SYMBOLS_MAX} slots, got {}",
            tbl.symbol_count()
        );
    }

    #[test]
    fn multi_byte_net_gain_continuity_and_exact_u12_break_even() {
        // 1. At `train_scale == 1.0`, `hits == 1` is always rejected (even for L=16 in U12).
        for len in 2..=16 {
            assert!(multi_byte_net_gain(1, len, 1.0, false).is_none());
            assert!(multi_byte_net_gain(1, len, 1.0, true).is_none());
        }

        // 2. Continuity at `train_scale == 1.0` for hits >= 2 (no jump at 1.05).
        let at_1 = multi_byte_net_gain(4, 3, 1.0, true).expect("profitable");
        let just_above_1 = multi_byte_net_gain(4, 3, 1.0 + 1e-9, true).expect("profitable");
        assert!((just_above_1 - at_1).abs() < 1e-6);

        // 3. Net gain over raw bytes `(L - code_bytes)` vs wire cost `1 + L`:
        //    - U12 L = 2: saving = 0.5 B/hit, wire_cost = 3 B -> hits=6 breaks even (0.0), hits=7 passes (+0.5).
        assert!(multi_byte_net_gain(6, 2, 1.0, true).is_none());
        let l2_h7 = multi_byte_net_gain(7, 2, 1.0, true).expect("L=2, hits=7 profitable");
        assert!((l2_h7 - 0.5).abs() < 1e-9);
        //    - U12 L = 3: saving = 1.5 B/hit, wire_cost = 4 B -> hits=2 fails (-1.0), hits=3 passes (+0.5).
        assert!(multi_byte_net_gain(2, 3, 1.0, true).is_none());
        let l3_h3 = multi_byte_net_gain(3, 3, 1.0, true).expect("L=3, hits=3 profitable");
        assert!((l3_h3 - 0.5).abs() < 1e-9);
        //    - U8 L = 2: saving = 1.0 B/hit, wire_cost = 3 B -> hits=3 breaks even (0.0), hits=4 passes (+1.0).
        assert!(multi_byte_net_gain(3, 2, 1.0, false).is_none());
        let u8_l2_h4 = multi_byte_net_gain(4, 2, 1.0, false).expect("U8 L=2, hits=4 profitable");
        assert!((u8_l2_h4 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn u12_break_even_gate_skips_short_rows_and_high_compression_blocks() {
        // 1. Short-row 1M x 2B block: P_12_min = ceil(1.5 * 1M) = 1.5M, so U8 at ~1.0M skips U12.
        let floor_short = u12_wire_floor(2_000_000, 1_000_000, 64);
        assert_eq!(floor_short, 1_500_000 + (4 + 128 + 3 * 193));
        assert!(!u12_beats_margin(1_050_000, floor_short, 3));
        assert!(!u12_beats_margin(1_500_000, floor_short, 0));

        // 2. High-compression 1 MiB block: P_12_min = ceil(1.5 * ceil(1 MiB / 16)) = 98,304 B.
        //    When U8 already achieves <= 100 KiB total, U12 cannot clear even 0% or 3% margin.
        let raw_1mib = 1024 * 1024u64;
        let floor_1mib = u12_wire_floor(raw_1mib, 8_192, 64);
        assert_eq!(floor_1mib, 98_304 + (4 + 128 + 3 * 193));
        assert!(!u12_beats_margin(100_000, floor_1mib, 3));
        //    When U8 is 300 KiB, U12 is allowed to compete.
        assert!(u12_beats_margin(300_000, floor_1mib, 3));

        // 3. Respects CompressionLevel::Best (0% margin) vs Balanced (3% margin).
        let balanced = CodecConfig::default();
        let best = CodecConfig::default().with_compression_level(CompressionLevel::Best);
        assert!(!u12_beats_margin(102, 100, balanced.u12_margin_percent()));
        assert!(u12_beats_margin(102, 100, best.u12_margin_percent()));
    }

    #[test]
    fn proportional_extra_budget_never_starves_anchors_and_sub_strides_independently() {
        let rows_owned: Vec<Vec<u8>> = (0..4000usize)
            .map(|i| format!("residual-payload-row-{i:05}-0123456789abcdef").into_bytes())
            .collect();
        let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let extra_owned: Vec<Vec<u8>> = (0..500usize)
            .map(|i| format!("ANCHOR_PREFIX_{i:04}_https://example.org/v2/").into_bytes())
            .collect();
        let extra_vec: Vec<&[u8]> = extra_owned.iter().map(Vec::as_slice).collect();

        let rows = rows_vec.as_slice();
        let extra = extra_vec.as_slice();
        let scan = scan_present_bytes(&rows, &extra);
        let raw = u64_to_usize(scan.scanned_raw());
        let split =
            collect_training_and_validation_samples(&rows, &extra, &scan, raw, 64 * 1024, true);

        let extra_in_train = split
            .train
            .iter()
            .filter(|s| s.starts_with(b"ANCHOR_PREFIX_"))
            .count();
        assert!(
            extra_in_train > 0,
            "proportional extra budget must never starve extra anchors in U12 train"
        );

        let (u8_train, u8_bytes) = split.sub_stride_train(16 * 1024);
        assert!(u8_bytes > 0);
        let extra_in_u8 = u8_train
            .iter()
            .filter(|s| s.starts_with(b"ANCHOR_PREFIX_"))
            .count();
        assert!(
            extra_in_u8 > 0,
            "independent U8 sub-striding must preserve extra anchors"
        );
        // U8 train must remain strictly disjoint from U12 validation.
        let val_set: HashSet<&[u8]> = split.validation.iter().copied().collect();
        assert!(u8_train.iter().all(|s| !val_set.contains(s)));
    }

    #[test]
    fn evenly_strided_long_row_tiling_covers_full_blob_and_trailing_tail() {
        // Single 2 MiB + 123 B blob with distinct 512 B tiles including a 123 B tail tile.
        let tile_size = TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        let full_tiles = 4096usize;
        let tail_len = 123usize;
        let mut blob = Vec::with_capacity(full_tiles * tile_size + tail_len);
        for t in 0..full_tiles {
            let tag = format!("T{t:05}:");
            blob.extend_from_slice(tag.as_bytes());
            blob.resize((t + 1) * tile_size, b'x');
        }
        blob.extend_from_slice(b"TAIL_MARKER_END");
        blob.resize(full_tiles * tile_size + tail_len, b'z');

        let rows: &[&[u8]] = &[blob.as_slice()];
        let empty: &[&[u8]] = &[];
        let scan = scan_present_bytes(&rows, &empty);
        let raw = u64_to_usize(scan.scanned_raw());
        let split =
            collect_training_and_validation_samples(&rows, &empty, &scan, raw, 64 * 1024, true);

        let mut max_tile_id = 0usize;
        let mut saw_late_quarter = false;
        for &slice in split.train.iter().chain(&split.validation) {
            if slice.starts_with(b"TAIL_MARKER_END") {
                saw_late_quarter = true;
            } else if slice.starts_with(b"T") {
                let id: usize = std::str::from_utf8(&slice[1..6])
                    .expect("ascii tile id")
                    .parse()
                    .expect("tile id");
                max_tile_id = max_tile_id.max(id);
                if id >= (full_tiles * 3) / 4 {
                    saw_late_quarter = true;
                }
            }
        }
        assert!(
            saw_late_quarter && max_tile_id >= (full_tiles * 3) / 4,
            "expected evenly-strided tiling to reach final quarter of 2 MiB blob, max_tile_id={max_tile_id}"
        );

        // Also verify a smaller blob (4 KiB + 123 B) includes the exact trailing partial tail tile.
        let mut small_blob = vec![b'a'; 8 * tile_size];
        small_blob.extend_from_slice(b"TAIL_MARKER_123");
        small_blob.resize(8 * tile_size + tail_len, b'z');
        let small_rows: &[&[u8]] = &[small_blob.as_slice()];
        let small_scan = scan_present_bytes(&small_rows, &empty);
        let small_raw = u64_to_usize(small_scan.scanned_raw());
        let small_split = collect_training_and_validation_samples(
            &small_rows,
            &empty,
            &small_scan,
            small_raw,
            16 * 1024,
            false,
        );
        assert!(
            small_split
                .train
                .iter()
                .any(|s| s.starts_with(b"TAIL_MARKER_123") && s.len() == tail_len),
            "trailing partial tail tile must be sampled"
        );
    }

    #[test]
    fn single_null_in_large_block_stays_o_sample() {
        let owned: Vec<Vec<u8>> = (0..10_000usize)
            .map(|i| format!("item-{i:06}-payload-data-for-sampling").into_bytes())
            .collect();
        let mut opts: Vec<Option<&[u8]>> = owned.iter().map(|v| Some(v.as_slice())).collect();
        opts[5_000] = None;
        let src = CountingRows::new(&opts);
        let empty: &[&[u8]] = &[];
        let scan = scan_present_bytes(&src, &empty);
        src.2.set(0);
        let raw = u64_to_usize(scan.scanned_raw());
        let split =
            collect_training_and_validation_samples(&src, &empty, &scan, raw, 16 * 1024, false);
        assert!(split.train_bytes >= 16 * 1024);
        assert!(
            src.2.get() < 1500,
            "1 NULL in 10,000 rows must stay O(sample), but touched {} rows",
            src.2.get()
        );
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn make_random_binary_vocab_rows(vocab_size: usize, seed: u64, skewed: bool) -> Vec<Vec<u8>> {
        let mut vrng = seed;
        let vocab: Vec<[u8; 16]> = (0..vocab_size)
            .map(|_| {
                let mut tok = [0u8; 16];
                for b in &mut tok {
                    *b = (splitmix64(&mut vrng) >> 56) as u8;
                }
                tok
            })
            .collect();
        (0..8_192usize)
            .map(|_| {
                let mut row = Vec::with_capacity(64);
                for _ in 0..4usize {
                    let u = u64_to_usize(splitmix64(&mut vrng)) % vocab_size;
                    let tok_idx = if skewed { (u * u) / vocab_size } else { u };
                    row.extend_from_slice(&vocab[tok_idx]);
                }
                row
            })
            .collect()
    }

    #[test]
    fn incompressible_fast_reject_skips_u12_on_random_binary_but_keeps_3k_vocab() {
        // 1. Pure random 256-byte binary must fast-reject U12 and encode as Raw.
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let random_owned: Vec<Vec<u8>> = (0..1024usize)
            .map(|_| {
                (0..64)
                    .map(|_| (splitmix64(&mut rng) >> 56) as u8)
                    .collect()
            })
            .collect();
        let random_refs: Vec<&[u8]> = random_owned.iter().map(Vec::as_slice).collect();
        assert!(is_incompressible_binary(&random_refs));
        let mut scratch = EncodeScratch::default();
        let random_raw: usize = random_refs.iter().map(|r| r.len()).sum();
        let (random_tbl, _) = SymbolTable::train_scaled(
            &random_refs.as_slice(),
            random_raw,
            &CodecConfig::default(),
            &mut scratch,
        );
        assert_eq!(random_tbl.width(), SymbolWidth::U8);
        assert!(!random_tbl.has_multi_byte_phrases());
        let buf = crate::FrseCodec::default()
            .encode(&random_refs)
            .expect("encode random binary");
        assert_eq!(buf.as_page().residual_mode(), crate::ResidualMode::Raw);

        // 2. 1,000- and 3,000-token uniform random 16-byte binary vocabularies must pass the
        //    8 KiB bigram gate (`distinct_bigrams <= 14_100`), and 1,000-token trains U12.
        for vocab_size in [1_000usize, 3_000usize] {
            let owned = make_random_binary_vocab_rows(
                vocab_size,
                0x1357_9BDF_2468_ACE0u64 ^ (vocab_size as u64),
                false,
            );
            let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            assert!(!is_incompressible_binary(&refs));
            if vocab_size == 1_000 {
                let raw: usize = refs.iter().map(|r| r.len()).sum();
                let (tbl, _) = SymbolTable::train_scaled(
                    &refs.as_slice(),
                    raw,
                    &CodecConfig::default(),
                    &mut scratch,
                );
                assert_eq!(tbl.width(), SymbolWidth::U12);
                assert!(tbl.has_multi_byte_phrases());
            }
        }

        // 3. A 3,000-token skewed random 16-byte binary vocabulary (all 256 bytes present) must
        //    both pass the bigram gate and train U12.
        let skewed_owned = make_random_binary_vocab_rows(3_000, 0x2468_ACE0_1357_9BDFu64, true);
        let skewed_refs: Vec<&[u8]> = skewed_owned.iter().map(Vec::as_slice).collect();
        assert!(!is_incompressible_binary(&skewed_refs));
        let skewed_raw: usize = skewed_refs.iter().map(|r| r.len()).sum();
        let (skewed_tbl, _) = SymbolTable::train_scaled(
            &skewed_refs.as_slice(),
            skewed_raw * 4,
            &CodecConfig::default(),
            &mut scratch,
        );
        assert_eq!(skewed_tbl.width(), SymbolWidth::U12);
        assert!(skewed_tbl.has_multi_byte_phrases());
    }

    #[test]
    fn progressive_train_budget_covers_rows_and_extra_uniformly() {
        let rows_owned: Vec<Vec<u8>> = (0..2000usize)
            .map(|i| format!("row-{i:04}-payload-0123456789abcdef0123456789abcdef").into_bytes())
            .collect();
        let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let extra_owned: Vec<Vec<u8>> = (0..300usize)
            .map(|i| format!("EXTRA-{i:04}-anchor-prefix-value-xyz").into_bytes())
            .collect();
        let extra_vec: Vec<&[u8]> = extra_owned.iter().map(Vec::as_slice).collect();

        let rows = rows_vec.as_slice();
        let extra = extra_vec.as_slice();
        let scan = scan_present_bytes(&rows, &extra);
        let raw = u64_to_usize(scan.scanned_raw());
        let split =
            collect_training_and_validation_samples(&rows, &extra, &scan, raw, 64 * 1024, true);

        let mut seen_start = false;
        let mut seen_end = false;
        let mut seen_extra = false;
        let (visited, all) = split.for_each_train_budget(16 * 1024, |slice| {
            if slice.starts_with(b"row-0") {
                seen_start = true;
            } else if slice.starts_with(b"row-1") {
                seen_end = true;
            } else if slice.starts_with(b"EXTRA-") {
                seen_extra = true;
            }
        });
        assert!(!all && visited >= 16 * 1024 && visited < split.train_bytes as usize);
        assert!(
            seen_start && seen_end && seen_extra,
            "progressive traversal must cover start, end, and extra slices"
        );

        let mut full_bytes = 0usize;
        let (visited_full, all_full) =
            split.for_each_train_budget(split.train_bytes as usize, |s| {
                full_bytes += s.len();
            });
        assert!(all_full);
        assert_eq!(visited_full, split.train_bytes as usize);
        assert_eq!(full_bytes, split.train_bytes as usize);
    }

    #[test]
    fn u12_coalesced_vocab_promotes_to_u8_when_under_256_symbols() {
        // 100 random 16-byte hex tokens concatenated in pairs (256 KiB raw, 16-char alphabet):
        // U8 alone chokes on 256 competing hex bigrams, while U12's stepping-stone headroom
        // coalesces them into <= 256 long phrases and promotes the superior table as U8.
        let hex = b"0123456789abcdef";
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let pool: Vec<Vec<u8>> = (0..100usize)
            .map(|_| {
                (0..16)
                    .map(|_| hex[u64_to_usize(splitmix64(&mut rng)) & 15])
                    .collect()
            })
            .collect();
        let rows_owned: Vec<Vec<u8>> = (0..8_192usize)
            .map(|i| {
                let mut row = pool[i % 100].clone();
                row.extend_from_slice(&pool[(i / 100) % 100]);
                row
            })
            .collect();
        let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let rows = rows_vec.as_slice();
        let total_raw: usize = rows.iter().map(|r| r.len()).sum();

        let mut scratch = EncodeScratch::default();
        let (tbl, enc) =
            SymbolTable::train_scaled(&rows, total_raw, &CodecConfig::default(), &mut scratch);
        assert_eq!(tbl.width(), SymbolWidth::U8);
        assert!(usize::from(tbl.symbol_count()) <= 256);
        let mut payload = Vec::new();
        let mut offsets = Vec::new();
        enc.encode_rows_uniform(&rows, scratch.short2_mut(), &mut offsets, &mut payload);
        assert!(
            tbl.wire_len() + payload.len() < total_raw / 6,
            "promoted U8 table should compress 100-token hex pairs by >6x, got {} B",
            tbl.wire_len() + payload.len()
        );
    }

    #[test]
    fn interleaved_token_offsets_stay_bounded_and_anchors_match_independently() {
        // 1. Mostly-empty tiled long-row ratio (`32` tiles from `1` non-empty row in `1_000_000`
        //    total slots): previously allocated ~57.6 MiB (`14.4M` u32s). Must stay bounded to
        //    `<= INTERLEAVED_TOKEN_OFFSETS_MAX + 1` while preserving both 0 and nonzero deltas.
        let tile_tokens = vec![128u32; 32];
        let offsets = build_interleaved_token_offsets(&tile_tokens, 1_000_000, 1);
        assert!(
            offsets.len() <= INTERLEAVED_TOKEN_OFFSETS_MAX + 1,
            "interleaved token offsets must stay bounded, got {}",
            offsets.len()
        );
        let zero_deltas = offsets.windows(2).filter(|w| w[1] == w[0]).count();
        let nonzero_deltas = offsets.windows(2).filter(|w| w[1] > w[0]).count();
        assert!(zero_deltas > 0 && nonzero_deltas > 0);

        // 2. Anchor slicing parity: `probe_wire_sizes` must encode each anchor independently (no
        //    cross-anchor boundary phrase matching), matching `encode_rows_uniform`.
        let rows_owned: Vec<Vec<u8>> = (0..256usize)
            .map(|i| format!("aaabbb-common-phrase-aaabbb-row-{i:04}").into_bytes())
            .collect();
        let rows: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        // Adjacent anchors `b"aaa"` and `b"bbb"` would form the trained phrase `"aaabbb"` if
        // concatenated, producing fewer tokens than `encode_rows_uniform` emits on the wire.
        let boundary_anchors: &[&[u8]] = &[b"aaa", b"bbb", b"aaa", b"bbb"];
        assert_probe_matches(&rows, boundary_anchors, 16 * 1024, SymbolWidth::U8);
    }
}
