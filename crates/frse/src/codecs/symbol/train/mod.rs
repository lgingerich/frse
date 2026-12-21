//! Deterministic symbol dictionary trainer (unified `U8`/`U12` `Geo-LPM-BPE` + Token-0
//! `LongPrefix`) and caller-owned [`EncodeScratch`] workspace.
//!
//! Submodules:
//! - [`sample`]: Single-pass byte scanning, evenly-strided long-row tiling, and unbiased
//!   sub-striding.
//! - [`workspace`]: Reusable [`BpeWorkspace`] / [`CandidateTable`] / [`PairTable`] and symbol
//!   pruning.
//! - [`lpm_bpe`]: Unified `U8`/`U12` geometric Longest-Prefix-Match BPE (`Geo-LPM-BPE`).
//! - [`long_prefix`]: Row-head `LongPrefix` (`17..=272 B`) miner and validation pruner.

mod long_prefix;
mod lpm_bpe;
mod sample;
mod workspace;

use std::cmp::Reverse;
use std::sync::Arc;

pub(crate) use long_prefix::{
    LONG_PREFIX_CAP_U8, LONG_PREFIX_CAP_U12, LongPrefixSavingsEstimate, estimate_sample_savings,
};
use long_prefix::{
    LONG_PREFIX_NET_SAVINGS_MIN_BYTES, LONG_PREFIX_NET_SAVINGS_MIN_RATIO, MinedCandidates,
    long_prefix_min_hits, strip_train_samples, validation_prune,
};
use lpm_bpe::{LpmBpeStage, run_lpm_bpe};
use sample::{ByteScan, VALIDATION_BUDGET_MAX, scan_present_bytes};
use sample::{TrainingSplit, collect_training_and_validation_samples};
use workspace::{BYTES_PER_SLOT, BpeWorkspace, LoadedCandidate, SelectedTable, TableSlot};

use super::encode::SymbolEncoder;
use super::index::Short2Scratch;
use super::{
    BODY_PHRASE_LEN_MAX, LONG_PREFIX_LEN_MAX, PHRASE_LEN_MAX, SymbolTable, SymbolWidth,
    U12_META_LEN_SHIFT, symbol_table_capacity, u12_bytes_capacity,
};
use crate::config::CodecConfig;
use crate::util::bytes::PrefixHashMatcher;
use crate::util::input::{RowSource, for_each_row_batch};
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

// `P_12_min` below divides `total_raw_bytes` by `BODY_PHRASE_LEN_MAX` (128).
const _: () = assert!(PHRASE_LEN_MAX as u64 == 16);
const _: () = assert!(BODY_PHRASE_LEN_MAX as u64 == 128);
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

    /// Borrow the reusable [`Short2Scratch`] for external/shared dictionary encoding.
    #[inline]
    pub(crate) fn short2_mut(&mut self) -> &mut Short2Scratch {
        self.short2
            .get_or_insert_with(|| Box::new(Short2Scratch::new()))
    }

    /// Borrow the prepared [`PhraseIndex`] and clean [`Short2Scratch`] for [`SymbolEncoder`].
    #[inline]
    fn index_and_short2(&mut self) -> (&super::index::PhraseIndex, &mut Short2Scratch) {
        let bpe = self
            .bpe
            .get_or_insert_with(|| Box::new(BpeWorkspace::new()));
        let short2 = self
            .short2
            .get_or_insert_with(|| Box::new(Short2Scratch::new()));
        (&bpe.index, short2)
    }
}

/// Map `CodecConfig::train_rounds` (`1..=5`, default `4`) to the number of geometric `Geo-LPM-BPE`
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
/// Every valid non-empty row emits at least 1 token. Without `LongPrefix` mining, no phrase
/// exceeds `PHRASE_LEN_MAX = 16` bytes, so `min_tokens = max(valid_nonempty, ceil(raw / 16))`.
/// With `LongPrefix` mining enabled, token 0 of each row may cover up to `LONG_PREFIX_LEN_MAX`
/// (272) bytes and each subsequent token up to 16 bytes, so
/// `min_tokens = valid_nonempty + ceil(max(0, raw - valid_nonempty * 272) / 16)`.
/// Any `U12` table has at least 257 symbols (`D` single-byte + `257 - D` multi-byte of length
/// `>= 2`), costing at least `W_12_min = 4 + 2*D + 3*(257 - D)` bytes on the wire.
#[inline]
const fn u12_wire_floor(
    total_raw_bytes: u64,
    valid_nonempty: u64,
    distinct_bytes: usize,
    mine_long_prefixes: bool,
) -> u64 {
    let min_tokens = if mine_long_prefixes {
        let lp_covered = valid_nonempty.saturating_mul(LONG_PREFIX_LEN_MAX as u64);
        let remainder = total_raw_bytes.saturating_sub(lp_covered);
        valid_nonempty + remainder.div_ceil(BODY_PHRASE_LEN_MAX as u64)
    } else {
        let min_from_bytes = total_raw_bytes.div_ceil(BODY_PHRASE_LEN_MAX as u64);
        if valid_nonempty > min_from_bytes {
            valid_nonempty
        } else {
            min_from_bytes
        }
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

/// Options controlling [`SymbolTable::probe_wire_sizes`].
#[derive(Clone, Copy)]
pub(crate) struct SymbolProbeOptions {
    pub(crate) target_raw_bytes: u64,
    pub(crate) mine_long_prefixes: bool,
    pub(crate) out_of_sample: bool,
    pub(crate) active_slot_counts: Option<(u32, u32)>,
}

/// Result of a scratch-resident symbol wire-size probe (no `SymbolTable` / `SymbolEncoder`
/// allocation).
pub(crate) struct SymbolProbeResult {
    /// Exact `SymbolTable::wire_len()` of the trained table.
    pub(crate) table_wire_len: u32,
    /// True iff the trained table contains at least one multi-byte phrase (`len_max > 1`).
    pub(crate) has_multi_byte_phrases: bool,
    /// Packed payload byte length of `rows` (`SymbolWidth::payload_byte_len(total_tokens)`).
    pub(crate) residual_payload_bytes: u64,
    /// Cumulative per-row token offsets over `rows` (`rows.len() + 1` entries, or bounded
    /// interleaved offsets when `active_slot_counts` specifies sparse non-empty rows).
    pub(crate) residual_token_offsets: Vec<u32>,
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

    /// Train a zero-escape dictionary on full-block `rows` (called at most once per framed page).
    ///
    /// Set `mine_long_prefixes` to `true` on `Direct` blocks when prefix framing is enabled, and
    /// `false` on `Delta16` residuals or when prefix framing is disabled.
    #[must_use]
    pub(crate) fn train<'a, 's>(
        rows: &dyn RowSource<'a>,
        config: &CodecConfig,
        mine_long_prefixes: bool,
        scratch: &'s mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder<'s>) {
        let options = TrainOptions {
            target_raw_bytes: 0,
            config,
            keep_validation: false,
            mine_long_prefixes,
        };
        Self::train_impl(rows, options, scratch)
    }

    /// Test-only helper scaling symbol capacity and `U8` vs `U12` wire amortization to an explicit
    /// `target_raw_bytes`.
    #[cfg(test)]
    #[must_use]
    fn train_scaled<'a, 's>(
        rows: &dyn RowSource<'a>,
        target_raw_bytes: usize,
        config: &CodecConfig,
        mine_long_prefixes: bool,
        scratch: &'s mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder<'s>) {
        let options = TrainOptions {
            target_raw_bytes: target_raw_bytes as u64,
            config,
            keep_validation: false,
            mine_long_prefixes,
        };
        Self::train_impl(rows, options, scratch)
    }

    /// Train a zero-escape dictionary directly inside `scratch` and measure per-row token offsets
    /// and total payload bytes over `rows` without constructing `Arc<SymbolTable>`,
    /// `SymbolEncoder`, or an owned `PhraseIndex`.
    ///
    /// Returns `None` when the training input contains zero bytes (matching an empty
    /// [`SymbolTable`]).
    #[must_use]
    pub(crate) fn probe_wire_sizes<'a>(
        rows: &dyn RowSource<'a>,
        config: &CodecConfig,
        opts: SymbolProbeOptions,
        scratch: &mut EncodeScratch,
    ) -> Option<SymbolProbeResult> {
        let options = TrainOptions {
            target_raw_bytes: opts.target_raw_bytes,
            config,
            keep_validation: opts.out_of_sample,
            mine_long_prefixes: opts.mine_long_prefixes,
        };
        run_training_and_select(
            rows,
            options,
            scratch,
            |bpe, short2, scan, _distinct, winner, split| {
                let ctx = ProbeContext {
                    scan,
                    split: split.as_ref(),
                    opts,
                };
                measure_probe_targets(bpe, short2, winner, rows, &ctx)
            },
        )
    }

    fn train_impl<'a, 's>(
        rows: &dyn RowSource<'a>,
        options: TrainOptions<'_>,
        scratch: &'s mut EncodeScratch,
    ) -> (Arc<Self>, SymbolEncoder<'s>) {
        let symbol_table = run_training_and_select(
            rows,
            options,
            scratch,
            |bpe, _short2, _scan, distinct_bytes, winner, _split| {
                let symbol_table = materialize_winner(bpe, winner);
                assert!(
                    usize::from(symbol_table.body_count()) >= distinct_bytes,
                    "every present byte keeps its single-byte fallback, so encoding needs no escapes"
                );
                symbol_table
            },
        )
        .unwrap_or_else(|| {
            if let Some(bpe) = scratch.bpe.as_deref_mut() {
                bpe.clear_index();
            }
            Arc::new(Self::empty())
        });
        let (index, short2) = scratch.index_and_short2();
        let encoder = SymbolEncoder::from_prepared(Arc::clone(&symbol_table), index, short2);
        (symbol_table, encoder)
    }
}

/// Training policy parameters passed to [`run_training_and_select`].
struct TrainOptions<'a> {
    target_raw_bytes: u64,
    config: &'a CodecConfig,
    /// Collect a disjoint validation holdout even when `U12` is ruled out, so out-of-sample probe
    /// scoring never measures `U8` payloads in-sample either.
    keep_validation: bool,
    /// Enable single-turn row-head `LongPrefix` (`17..=272 B`) mining and validation pruning.
    mine_long_prefixes: bool,
}

/// Immutable schedule derived from [`ByteScan`] and [`CodecConfig`].
#[derive(Clone, Copy)]
struct StageSchedule {
    scanned_raw: u64,
    projected_raw: u64,
    /// Extrapolated count of true non-empty row heads (`row_is_head == true`) in the target block.
    projected_valid_nonempty: u64,
    u12_floor: u64,
    distinct_bytes: u16,
    symbols_max: u16,
    bpe_rounds: u8,
    margin_percent: u8,
    allow_u12: bool,
    keep_validation: bool,
    mine_long_prefixes: bool,
}

/// RAII guard restoring `short2` to all `u16::MAX` and invalidating `bpe`'s cached loaded slot
/// when training ends, even on unwind.
struct TrainGuard<'a> {
    bpe: &'a mut BpeWorkspace,
    short2: &'a mut Short2Scratch,
}

impl Drop for TrainGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.short2.clear();
        self.bpe.invalidate_loaded();
    }
}

fn build_schedule(scan: &ByteScan, options: &TrainOptions<'_>) -> StageSchedule {
    let scanned_raw = scan.scanned_raw();
    let projected_raw = options.target_raw_bytes.max(scanned_raw);
    // Extrapolate from true row heads (`valid_nonempty_heads`), not total slices, so tiled
    // long-row probes (`512 B` tiles with `row_is_head == true` only on tile 0) do not inflate
    // `heads_scale` or `u12_wire_floor`'s `LongPrefix` coverage by `L / 512`.
    let projected_valid_nonempty: u64 = if projected_raw == scanned_raw {
        scan.valid_nonempty_heads()
    } else {
        narrow(
            (u128::from(scan.valid_nonempty_heads()) * u128::from(projected_raw))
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
    let u12_floor = u12_wire_floor(
        projected_raw,
        projected_valid_nonempty,
        distinct_bytes,
        options.mine_long_prefixes,
    );
    let u8_singles_wire = 4 + 2 * (distinct_bytes as u64) + projected_raw;
    let allow_u12 =
        symbols_max > 256 && u12_beats_margin(u8_singles_wire, u12_floor, margin_percent);
    StageSchedule {
        scanned_raw,
        projected_raw,
        projected_valid_nonempty,
        u12_floor,
        distinct_bytes: narrow(distinct_bytes),
        symbols_max: narrow(symbols_max),
        bpe_rounds: bpe_rounds_for(options.config.train_rounds()),
        margin_percent: narrow(margin_percent),
        allow_u12,
        keep_validation: options.keep_validation,
        mine_long_prefixes: options.mine_long_prefixes,
    }
}

/// Shared training pipeline for [`SymbolTable::probe_wire_sizes`] and [`SymbolTable::train_impl`].
fn run_training_and_select<'a, T>(
    rows: &dyn RowSource<'a>,
    options: TrainOptions<'_>,
    scratch: &mut EncodeScratch,
    finish: impl FnOnce(
        &mut BpeWorkspace,
        &mut Short2Scratch,
        &ByteScan,
        usize,
        SelectedTable,
        Option<TrainingSplit<'a>>,
    ) -> T,
) -> Option<T> {
    let scan = scan_present_bytes(rows);
    if scan.scanned_raw() == 0 {
        return None;
    }
    let schedule = build_schedule(&scan, &options);
    let (bpe, short2) = scratch.bpe_and_short2_mut();
    bpe.invalidate_loaded();
    let guard = TrainGuard { bpe, short2 };
    let (winner, split) = train_and_select_winner(guard.bpe, guard.short2, rows, &scan, schedule);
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
/// Steps across `samples` with [`golden_coprime_step`] so start, middle, and end slices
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

fn train_all_256_bytes<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    rows: &dyn RowSource<'a>,
    scan: &ByteScan,
    schedule: StageSchedule,
) -> (SelectedTable, Option<TrainingSplit<'a>>) {
    // All 256 byte values are present: U8 has 0 multi-byte slots, so seed singles directly.
    bpe.seed_u8_stash_singles(scan.present);
    if !schedule.allow_u12 {
        return (SelectedTable::U8_STASH, None);
    }
    let scanned_raw = u64_to_usize(schedule.scanned_raw);
    let projected_raw = u64_to_usize(schedule.projected_raw);
    let u12_budget = stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw);
    let split =
        collect_training_and_validation_samples(rows, scan, projected_raw, u12_budget, true);
    if is_incompressible_binary(&split.train) {
        return (SelectedTable::U8_STASH, Some(split));
    }
    let mined = maybe_mine_long_prefixes(&split, schedule);
    let ctx = StageCtx {
        split: &split,
        present: scan.present,
        schedule,
        mined: mined.as_ref(),
    };
    (run_u12_and_select(bpe, short2, &ctx, None), Some(split))
}

fn train_and_select_winner<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    rows: &dyn RowSource<'a>,
    scan: &ByteScan,
    schedule: StageSchedule,
) -> (SelectedTable, Option<TrainingSplit<'a>>) {
    if schedule.distinct_bytes == 256 {
        return train_all_256_bytes(bpe, short2, rows, scan, schedule);
    }
    let scanned_raw = u64_to_usize(schedule.scanned_raw);
    let projected_raw = u64_to_usize(schedule.projected_raw);
    let u8_budget = stage_sample_budget(256, scanned_raw);

    // When U12 is allowed, sample once at the U12 budget and sub-stride from `split.train`
    // (never `split.validation`) for U8.
    let budget = if schedule.allow_u12 {
        stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw).max(u8_budget)
    } else {
        u8_budget
    };
    let split = collect_training_and_validation_samples(
        rows,
        scan,
        projected_raw,
        budget,
        schedule.allow_u12 || schedule.keep_validation || schedule.mine_long_prefixes,
    );
    let mined = maybe_mine_long_prefixes(&split, schedule);
    let ctx = StageCtx {
        split: &split,
        present: scan.present,
        schedule,
        mined: mined.as_ref(),
    };
    let sub;
    let u8_slice = if schedule.allow_u12 {
        sub = split.sub_stride_train(u8_budget);
        TrainSlice {
            samples: &sub.0,
            is_head: &sub.1,
            bytes: sub.2,
        }
    } else {
        TrainSlice {
            samples: &split.train,
            is_head: &split.train_is_head,
            bytes: split.train_bytes,
        }
    };
    let (u8_total_est, u8_eval_est) = run_u8_stage(bpe, short2, u8_slice, &ctx);
    if !schedule.allow_u12
        || !u12_beats_margin(
            u8_total_est,
            schedule.u12_floor,
            usize::from(schedule.margin_percent),
        )
    {
        return (SelectedTable::U8_STASH, Some(split));
    }
    (
        run_u12_and_select(bpe, short2, &ctx, u8_eval_est),
        Some(split),
    )
}

fn maybe_mine_long_prefixes<'a>(
    split: &TrainingSplit<'a>,
    schedule: StageSchedule,
) -> Option<MinedCandidates<'a>> {
    if !schedule.mine_long_prefixes || split.train_heads.is_empty() {
        return None;
    }
    let min_hits = long_prefix_min_hits(split.train_heads.len());
    let mined = MinedCandidates::mine(&split.train_heads, split.source_row_count, min_hits);
    (!mined.is_empty()).then_some(mined)
}

#[inline]
fn heads_scale(head_count: usize, schedule: StageSchedule) -> f64 {
    if head_count == 0 {
        1.0
    } else {
        ((schedule.projected_valid_nonempty as f64) / (head_count as f64)).max(1.0)
    }
}

#[inline]
fn eval_heads_and_scale<'a>(
    split: &'a TrainingSplit<'a>,
    schedule: StageSchedule,
) -> (&'a [(&'a [u8], u32)], f64) {
    let heads = if !split.val_heads.is_empty() {
        split.val_heads.as_slice()
    } else {
        split.train_heads.as_slice()
    };
    (heads, heads_scale(heads.len(), schedule))
}

#[inline]
fn wire_estimate(table_wire: usize, width: SymbolWidth, tokens: usize, scale: f64) -> u64 {
    let payload_bytes = width.payload_byte_len(tokens as u64);
    (table_wire as u64) + f64_to_usize((payload_bytes as f64) * scale) as u64
}

/// Prune `candidates` against `slot`'s loaded body table on `split`'s validation/training heads,
/// verify the surviving set clears the whole-tier `>= 2.0%` (and `>= 64 B`) net wire savings gate
/// against estimated `Symbol` wire bytes, and store the surviving `LongPrefix`es onto `slot`.
///
/// When `LongPrefix`es are kept, returns `Some(eval_tokens)` (the exact `eval_samples` token count
/// already computed for the 2% gate) so callers skip a redundant `eval_samples` pass.
fn prune_and_attach_long_prefixes<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    slot: TableSlot,
    candidates: &[&'a [u8]],
    split: &TrainingSplit<'a>,
    schedule: StageSchedule,
) -> Option<usize> {
    let width = match slot {
        TableSlot::U8Stash => SymbolWidth::U8,
        TableSlot::Active => SymbolWidth::U12,
    };
    let (eval_heads, eval_row_scale) = eval_heads_and_scale(split, schedule);
    let (surviving, kept_eval_tokens) = {
        let loaded = bpe.load(slot, short2);
        let (surviving, net_savings) = validation_prune(
            candidates,
            eval_heads,
            eval_row_scale,
            width.code_bytes(),
            |p| loaded.count_body_tokens(p),
        );
        let mut kept_eval_tokens = None;
        if !surviving.is_empty() && net_savings >= LONG_PREFIX_NET_SAVINGS_MIN_BYTES {
            let (eval_samples, eval_is_head, eval_scale, _) =
                split.eval_samples(u64_to_usize(schedule.projected_raw));
            let lp_matcher = PrefixHashMatcher::from_slices(&surviving);
            let eval_tokens: usize = eval_samples
                .iter()
                .zip(eval_is_head)
                .map(|(&row, &is_head)| {
                    let (lp_tok, body) = match is_head
                        .then(|| lp_matcher.match_slices(row, &surviving))
                        .flatten()
                    {
                        Some((plen, _)) => (1usize, &row[plen..]),
                        None => (0usize, row),
                    };
                    lp_tok + loaded.count_body_tokens(body)
                })
                .sum();
            let lp_table_bytes =
                size_of::<u16>() + surviving.iter().map(|p| 1 + p.len()).sum::<usize>();
            let est_sym_wire = (loaded.table().wire_len() + lp_table_bytes) as f64
                + (width.payload_byte_len(eval_tokens as u64) as f64) * eval_scale;
            if net_savings >= est_sym_wire * LONG_PREFIX_NET_SAVINGS_MIN_RATIO {
                kept_eval_tokens = Some(eval_tokens);
            }
        }
        (surviving, kept_eval_tokens)
    };
    let final_prefixes: &[&[u8]] = if kept_eval_tokens.is_some() {
        &surviving
    } else {
        &[]
    };
    match slot {
        TableSlot::U8Stash => bpe.u8_stash.set_long_prefixes(final_prefixes),
        TableSlot::Active => bpe.active.set_long_prefixes(final_prefixes),
    }
    kept_eval_tokens
}

/// Shared stage context passed through `U8` / `U12` training and `LongPrefix` pruning.
struct StageCtx<'a> {
    split: &'a TrainingSplit<'a>,
    present: [u64; 4],
    schedule: StageSchedule,
    mined: Option<&'a MinedCandidates<'a>>,
}

/// Borrowed training slice (sub-strided for `U8` or full `split.train` for `U12`).
#[derive(Clone, Copy)]
struct TrainSlice<'a> {
    samples: &'a [&'a [u8]],
    is_head: &'a [bool],
    bytes: u32,
}

/// Exact token-counting outcome of [`train_slot_stage`].
enum StageTokens {
    /// Surviving `LongPrefix`es were attached and `eval_samples` was already scored.
    Eval(usize),
    /// No `LongPrefix` candidates were stripped and pruning dropped zero hit phrases, so BPE's
    /// pre-prune token count is exact for the finalized table on `train`.
    UnstrippedTrain(usize),
    /// Either `LongPrefix` candidates were stripped and rejected or `prune_selected_symbols`
    /// dropped hit phrases; caller must score the finalized table before comparing wire estimates.
    NeedsRecount,
}

fn select_long_prefix_candidates<'a>(
    ctx: &StageCtx<'a>,
    slot_cap: usize,
    lp_cap: usize,
    width: SymbolWidth,
) -> Vec<&'a [u8]> {
    let max_lp = lp_cap.min(slot_cap.saturating_sub(usize::from(ctx.schedule.distinct_bytes)));
    if let Some(m) = ctx.mined
        && max_lp > 0
        && !ctx.split.train_heads.is_empty()
    {
        let train_row_scale = heads_scale(ctx.split.train_heads.len(), ctx.schedule);
        let is_subsampled_probe = ctx.schedule.projected_raw > ctx.schedule.scanned_raw;
        m.select(
            max_lp,
            train_row_scale,
            is_subsampled_probe,
            width.code_bytes(),
        )
    } else {
        Vec::new()
    }
}

/// Unified `LongPrefix` select -> strip -> `Geo-LPM-BPE` (or seed singles) -> finalize slot ->
/// validation-prune driver shared by `U8` (`TableSlot::U8Stash`) and `U12` (`TableSlot::Active`).
fn train_slot_stage<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    slot: TableSlot,
    train: TrainSlice<'a>,
    ctx: &StageCtx<'a>,
) -> StageTokens {
    let (width, slot_cap, lp_cap) = match slot {
        TableSlot::U8Stash => (SymbolWidth::U8, 256usize, LONG_PREFIX_CAP_U8),
        TableSlot::Active => (
            SymbolWidth::U12,
            usize::from(ctx.schedule.symbols_max),
            LONG_PREFIX_CAP_U12,
        ),
    };
    let cands = select_long_prefix_candidates(ctx, slot_cap, lp_cap, width);
    let stripped =
        (!cands.is_empty()).then(|| strip_train_samples(train.samples, train.is_head, &cands));
    let body_cap: u16 = narrow(slot_cap - cands.len());

    let train_tokens = if matches!(stripped, Some((_, 0))) {
        match slot {
            TableSlot::U8Stash => bpe.seed_u8_stash_singles(ctx.present),
            TableSlot::Active => {
                bpe.seed_active_singles(ctx.present, usize::from(ctx.schedule.distinct_bytes))
            }
        }
        None
    } else {
        // Train body BPE on the unstripped samples whenever non-empty tails remain: with `128 B`
        // interior body phrases, shared prefix segments compress into 1–2 body tokens without
        // starving slots, and any `LongPrefix` later dropped by `validation_prune` never degrades
        // to single-byte literals (or overfits `eval_samples`).
        let stage = LpmBpeStage {
            train_samples: train.samples,
            train_bytes: train.bytes,
            present: ctx.present,
            distinct_bytes: ctx.schedule.distinct_bytes,
            final_cap: body_cap,
            rounds: ctx.schedule.bpe_rounds,
            projected_raw: ctx.schedule.projected_raw,
            width,
        };
        let (mut selected, exact_train_tokens) = run_lpm_bpe(bpe, short2, &stage);
        match slot {
            TableSlot::Active => {
                selected.sort_unstable();
                bpe.compact_active_sorted(&selected);
            }
            TableSlot::U8Stash => {
                assert!(
                    selected.len() <= usize::from(body_cap),
                    "U8 body symbols + reserved LongPrefixes must fit 256 codes"
                );
                bpe.stash_u8_selected(&selected);
            }
        }
        exact_train_tokens
    };

    if cands.is_empty() {
        return match train_tokens {
            Some(toks) => StageTokens::UnstrippedTrain(toks),
            None => StageTokens::NeedsRecount,
        };
    }
    match prune_and_attach_long_prefixes(bpe, short2, slot, &cands, ctx.split, ctx.schedule) {
        Some(eval_tokens) => StageTokens::Eval(eval_tokens),
        None => StageTokens::NeedsRecount,
    }
}

/// Train the clean `U8`-native candidate into `bpe.u8_stash`, returning
/// `(u8_gate_est, u8_eval_est)`.
///
/// `u8_eval_est` is `Some(est)` when `eval_samples` was already scored (either during `LongPrefix`
/// validation or when pruning/rejected `LongPrefix`es triggered a recount with `allow_u12`),
/// letting `run_u12_and_select` skip rebuilding `PhraseIndex` for `U8Stash`. When
/// `!ctx.schedule.allow_u12` and recounting would be needed, returns `(0, None)` since `U12`
/// cannot run.
fn run_u8_stage<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    train: TrainSlice<'a>,
    ctx: &StageCtx<'a>,
) -> (u64, Option<u64>) {
    let outcome = train_slot_stage(bpe, short2, TableSlot::U8Stash, train, ctx);
    assert!(
        bpe.u8_stash.total_symbol_count() <= 256,
        "U8 body + surviving LongPrefix count must fit in 256"
    );
    match outcome {
        StageTokens::Eval(eval_tokens) => {
            let (_, _, eval_scale, _) = ctx
                .split
                .eval_samples(u64_to_usize(ctx.schedule.projected_raw));
            let eval_est = wire_estimate(
                bpe.u8_stash.wire_len(),
                SymbolWidth::U8,
                eval_tokens,
                eval_scale,
            );
            (eval_est, Some(eval_est))
        }
        StageTokens::UnstrippedTrain(toks) => {
            let train_scale = (ctx.schedule.projected_raw as f64) / f64::from(train.bytes);
            (
                wire_estimate(bpe.u8_stash.wire_len(), SymbolWidth::U8, toks, train_scale),
                None,
            )
        }
        StageTokens::NeedsRecount => {
            if !ctx.schedule.allow_u12 {
                return (0, None);
            }
            let (eval_samples, eval_is_head, eval_scale, _) = ctx
                .split
                .eval_samples(u64_to_usize(ctx.schedule.projected_raw));
            let eval_est = evaluate_candidate(
                bpe,
                short2,
                SelectedTable::U8_STASH,
                eval_samples,
                eval_is_head,
                eval_scale,
            );
            (eval_est, Some(eval_est))
        }
    }
}

/// Train a dedicated `U12` table on `ctx.split.train`, compact it into `bpe.active`, and accept it
/// iff it beats `bpe.u8_stash` by strictly more than `schedule.margin_percent`% on `eval_samples`.
fn run_u12_and_select<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    ctx: &StageCtx<'a>,
    u8_eval_est: Option<u64>,
) -> SelectedTable {
    let (eval_samples, eval_is_head, eval_scale, _) = ctx
        .split
        .eval_samples(u64_to_usize(ctx.schedule.projected_raw));
    let u8_total_est = if let Some(est) = u8_eval_est {
        est
    } else if ctx.schedule.distinct_bytes == 256 {
        let eval_bytes: usize = eval_samples.iter().map(|row| row.len()).sum();
        wire_estimate(
            bpe.u8_stash.wire_len(),
            SymbolWidth::U8,
            eval_bytes,
            eval_scale,
        )
    } else {
        evaluate_candidate(
            bpe,
            short2,
            SelectedTable::U8_STASH,
            eval_samples,
            eval_is_head,
            eval_scale,
        )
    };

    let train = TrainSlice {
        samples: &ctx.split.train,
        is_head: &ctx.split.train_is_head,
        bytes: ctx.split.train_bytes,
    };
    let u12_outcome = train_slot_stage(bpe, short2, TableSlot::Active, train, ctx);

    let active_fits_u8 = bpe.active.total_symbol_count() <= 256;
    let active_cand = if active_fits_u8 {
        SelectedTable::ACTIVE_U8
    } else {
        SelectedTable::ACTIVE_U12
    };
    let active_total_est = match u12_outcome {
        StageTokens::Eval(eval_tokens) => wire_estimate(
            bpe.active.wire_len(),
            active_cand.width,
            eval_tokens,
            eval_scale,
        ),
        StageTokens::UnstrippedTrain(_) | StageTokens::NeedsRecount => evaluate_candidate(
            bpe,
            short2,
            active_cand,
            eval_samples,
            eval_is_head,
            eval_scale,
        ),
    };
    if active_fits_u8 {
        if active_total_est < u8_total_est {
            SelectedTable::ACTIVE_U8
        } else {
            SelectedTable::U8_STASH
        }
    } else if u12_beats_margin(
        u8_total_est,
        active_total_est,
        usize::from(ctx.schedule.margin_percent),
    ) {
        SelectedTable::ACTIVE_U12
    } else {
        SelectedTable::U8_STASH
    }
}

fn evaluate_candidate(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    candidate: SelectedTable,
    eval_samples: &[&[u8]],
    eval_is_head: &[bool],
    eval_scale: f64,
) -> u64 {
    let mut loaded = bpe.load(candidate.slot, short2);
    let eval_tokens = loaded.count_samples(
        eval_samples,
        eval_is_head,
        matches!(candidate.slot, TableSlot::Active),
    );
    wire_estimate(
        loaded.table().wire_len(),
        candidate.width,
        eval_tokens,
        eval_scale,
    )
}

/// Exact wire-size probe for a single-byte-only `U8` table (1 token == 1 raw byte), avoiding
/// `PhraseIndex` / `short2` setup entirely.
fn measure_single_byte_probe_targets<'a>(
    table_wire_len: usize,
    rows: &dyn RowSource<'a>,
) -> SymbolProbeResult {
    let (residual_token_offsets, residual_payload_bytes) = if rows.len() == 0 {
        (Vec::new(), 0u64)
    } else {
        let mut token_offsets = Vec::with_capacity(rows.len() + 1);
        let mut total_bytes = 0usize;
        for_each_row_batch(rows, |_, batch| {
            for &row_opt in batch {
                token_offsets.push(narrow(total_bytes));
                if let Some(row) = row_opt {
                    total_bytes += row.len();
                }
            }
        });
        token_offsets.push(narrow(total_bytes));
        (token_offsets, total_bytes as u64)
    };
    SymbolProbeResult {
        table_wire_len: narrow(table_wire_len),
        has_multi_byte_phrases: false,
        residual_payload_bytes,
        residual_token_offsets,
    }
}

/// Maximum synthesized length of `residual_token_offsets` when interleaving zero-token entries
/// (64 full 64-row FoR groups = `16 KiB` `Vec<u32>` cap). Prevents `O(N)` allocations when a few
/// tiled long rows sit inside millions of empty or NULL rows while preserving exact zero density.
const INTERLEAVED_TOKEN_OFFSETS_MAX: usize = 64 * 64;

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
    assert_eq!(
        emitted_nonempty, keep_nonempty,
        "Bresenham loop emits every kept non-empty entry across out_len steps"
    );
    token_offsets.push(narrow(total));
    token_offsets
}

struct ProbeContext<'a, 'b> {
    scan: &'b ByteScan,
    split: Option<&'b TrainingSplit<'a>>,
    opts: SymbolProbeOptions,
}

#[derive(Clone, Copy)]
struct ProbeSlotSpec {
    total_slots: u32,
    nonempty_slots: u32,
    interleave: bool,
}

/// Shared token-offset collector for both out-of-sample validation rows and in-sample `RowSource`
/// probes, interleaving proportional zero-token entries bounded to
/// [`INTERLEAVED_TOKEN_OFFSETS_MAX`] when `spec.interleave` is true.
fn collect_probe_token_offsets<'a>(
    loaded: &LoadedCandidate<'_>,
    lp_matcher: &PrefixHashMatcher,
    rows: impl ExactSizeIterator<Item = (Option<&'a [u8]>, bool)>,
    spec: ProbeSlotSpec,
) -> (Vec<u32>, usize) {
    let mut total_tokens = 0usize;
    if spec.interleave {
        let mut nonzero_tokens = Vec::with_capacity(rows.len());
        for (row_opt, is_head) in rows {
            if let Some(row) = row_opt
                && !row.is_empty()
            {
                let toks = loaded.count_row_tokens(row, is_head, lp_matcher);
                total_tokens += toks;
                nonzero_tokens.push(narrow(toks));
            }
        }
        let offsets = build_interleaved_token_offsets(
            &nonzero_tokens,
            spec.total_slots as usize,
            spec.nonempty_slots as usize,
        );
        (offsets, total_tokens)
    } else {
        let mut token_offsets = Vec::with_capacity(rows.len() + 1);
        for (row_opt, is_head) in rows {
            token_offsets.push(narrow(total_tokens));
            if let Some(row) = row_opt {
                total_tokens += loaded.count_row_tokens(row, is_head, lp_matcher);
            }
        }
        token_offsets.push(narrow(total_tokens));
        (token_offsets, total_tokens)
    }
}

fn measure_probe_residuals<'a>(
    loaded: &LoadedCandidate<'_>,
    width: SymbolWidth,
    rows: &dyn RowSource<'a>,
    ctx: &ProbeContext<'_, '_>,
) -> (Vec<u32>, u64) {
    let row_count = rows.len();
    if row_count == 0 {
        return (Vec::new(), 0u64);
    }
    let candidate = loaded.table();
    let lp_matcher = PrefixHashMatcher::from_table(&candidate.lp_offsets, &candidate.lp_bytes);
    let scanned_nonempty = u64_to_usize(ctx.scan.rows_valid_nonempty);
    let (total_slots, nonempty_slots) = ctx
        .opts
        .active_slot_counts
        .map_or((row_count, scanned_nonempty), |(t, n)| {
            (t as usize, n as usize)
        });
    if ctx.opts.out_of_sample
        && let Some(s) = ctx.split
        && let (val_rows, val_is_head, val_bytes) = s.validation_rows()
        && val_bytes > 0
    {
        assert!(
            val_bytes <= u64_to_usize(ctx.scan.rows_raw),
            "validation rows are a strict subset of scanned rows"
        );
        let interleave = total_slots > nonempty_slots && nonempty_slots > 0;
        let (token_offsets, val_tokens) = collect_probe_token_offsets(
            loaded,
            &lp_matcher,
            val_rows
                .iter()
                .zip(val_is_head)
                .map(|(&r, &h)| (Some(r), h)),
            ProbeSlotSpec {
                total_slots: narrow(total_slots),
                nonempty_slots: narrow(nonempty_slots),
                interleave,
            },
        );
        let val_payload = width.payload_byte_len(val_tokens as u64);
        let scaled_payload = f64_to_usize(
            ((val_payload as f64) * (ctx.scan.rows_raw as f64) / (val_bytes as f64)).round(),
        ) as u64;
        return (token_offsets, scaled_payload);
    }
    let interleave = total_slots > row_count || nonempty_slots != scanned_nonempty;
    let (token_offsets, total_tokens) = collect_probe_token_offsets(
        loaded,
        &lp_matcher,
        (0..row_count).map(|idx| (rows.row_opt(idx), rows.row_is_head(idx))),
        ProbeSlotSpec {
            total_slots: narrow(total_slots),
            nonempty_slots: narrow(nonempty_slots),
            interleave,
        },
    );
    (token_offsets, width.payload_byte_len(total_tokens as u64))
}

/// Measure wire sizes directly in `bpe` + `short2` over `rows`, skipping `PhraseIndex`
/// rebuild when the winning candidate is already loaded or has only single-byte phrases.
fn measure_probe_targets<'a>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    winner: SelectedTable,
    rows: &dyn RowSource<'a>,
    ctx: &ProbeContext<'_, '_>,
) -> SymbolProbeResult {
    let candidate_table = bpe.candidate_table(winner.slot);
    if winner.width == SymbolWidth::U8 && candidate_table.all_single_byte() {
        return measure_single_byte_probe_targets(candidate_table.wire_len(), rows);
    }
    let loaded = bpe.load(winner.slot, short2);
    let table_wire_len = loaded.table().wire_len();
    let has_multi_byte_phrases = !loaded.table().all_single_byte();
    let (residual_token_offsets, residual_payload_bytes) =
        measure_probe_residuals(&loaded, winner.width, rows, ctx);
    SymbolProbeResult {
        table_wire_len: narrow(table_wire_len),
        has_multi_byte_phrases,
        residual_payload_bytes,
        residual_token_offsets,
    }
}

/// Build a `U8` (`table16` + `lens_pad`) or packed `U12` (`u12_meta` + `u12_bytes`) `SymbolTable`
/// from `table` ordered by `ordered` (with all `<= 16 B` short body phrases preceding any
/// `17..=128 B` long interior body phrases), returning `(symbol_table, len_max)`.
fn pack_ordered_long_phrases(
    table: &workspace::CandidateTable,
    ordered_long: &[usize],
    len_max: &mut u8,
) -> (Vec<u32>, Vec<u8>) {
    if ordered_long.is_empty() {
        return (table.lp_offsets.clone(), table.lp_bytes.clone());
    }
    let prefix_count = table.prefix_count();
    let mut offsets = Vec::with_capacity(ordered_long.len() + prefix_count + 1);
    let mut bytes = Vec::with_capacity(ordered_long.len() * 32 + table.lp_bytes.len());
    offsets.push(0u32);
    for &old_index in ordered_long {
        let phrase = table.spans[old_index].bytes(&table.bytes);
        *len_max = (*len_max).max(narrow::<u8, _>(phrase.len()));
        bytes.extend_from_slice(phrase);
        offsets.push(narrow(bytes.len()));
    }
    if prefix_count > 0 {
        let base = narrow::<u32, _>(bytes.len());
        for &lp_end in &table.lp_offsets[1..] {
            offsets.push(base + lp_end);
        }
        bytes.extend_from_slice(&table.lp_bytes);
    }
    (offsets, bytes)
}

fn build_symbol_table_from_ordered(
    width: SymbolWidth,
    table: &workspace::CandidateTable,
    ordered: &[usize],
) -> (Arc<SymbolTable>, u8) {
    let body_count = table.spans.len();
    let short_body_count = ordered
        .iter()
        .take_while(|&&old_index| table.spans[old_index].len() <= usize::from(PHRASE_LEN_MAX))
        .count();
    let table_capacity = symbol_table_capacity(width, table.total_symbol_count());
    let mut len_max = 0u8;
    let (long_offsets, long_bytes) =
        pack_ordered_long_phrases(table, &ordered[short_body_count..], &mut len_max);

    let symbol_table = match width {
        SymbolWidth::U8 => {
            let mut lens_pad = vec![0u8; table_capacity];
            let mut table16 = vec![[0u8; 16]; table_capacity];
            for (target_id, &old_index) in ordered[..short_body_count].iter().enumerate() {
                let span = table.spans[old_index];
                let phrase_len = span.len();
                lens_pad[target_id] = narrow(phrase_len);
                table16[target_id][..phrase_len].copy_from_slice(span.bytes(&table.bytes));
                len_max = len_max.max(lens_pad[target_id]);
            }
            Arc::new(SymbolTable::new_u8(
                lens_pad,
                table16,
                narrow(short_body_count),
                narrow(body_count),
                len_max,
                (long_offsets, long_bytes),
            ))
        }
        SymbolWidth::U12 => {
            let mut u12_meta = vec![0u32; table_capacity];
            let mut u12_bytes = if table_capacity == 0 {
                Vec::new()
            } else {
                vec![0u8; u12_bytes_capacity(table_capacity)]
            };
            let mut off = 0usize;
            for (target_id, &old_index) in ordered[..short_body_count].iter().enumerate() {
                let span = table.spans[old_index];
                let phrase_len = span.len();
                let len_u8: u8 = narrow(phrase_len);
                u12_meta[target_id] =
                    (u32::from(len_u8) << U12_META_LEN_SHIFT) | narrow::<u32, _>(off);
                u12_bytes[off..off + phrase_len].copy_from_slice(span.bytes(&table.bytes));
                off += phrase_len;
                len_max = len_max.max(len_u8);
            }
            Arc::new(SymbolTable::new_u12(
                u12_meta,
                u12_bytes,
                narrow(off),
                (narrow(short_body_count), narrow(body_count)),
                len_max,
                (long_offsets, long_bytes),
            ))
        }
        SymbolWidth::Huff12 => {
            unreachable!("trainer builds U8 or U12; Huff12 upgrades post-tokenization")
        }
    };
    (symbol_table, len_max)
}

/// Materialize the winning `U8` or `U12` candidate as `Arc<SymbolTable>` and prepare `bpe.index`
/// in place for [`SymbolEncoder::from_prepared`], ordering `<= 16 B` short body phrases before
/// `17..=128 B` long interior body phrases (each group by descending training usage, deterministic
/// tie-break by index) so hot short phrases pack into the first cache lines of `table16`/`lens_pad`,
/// and preserving any surviving token-0 `LongPrefix` tier.
fn materialize_winner(bpe: &mut BpeWorkspace, winner: SelectedTable) -> Arc<SymbolTable> {
    let was_loaded = bpe.is_loaded(winner.slot);
    let table = bpe.candidate_table(winner.slot);
    let body_count = table.spans.len();
    let total_count = table.total_symbol_count();
    if winner.width == SymbolWidth::U8 {
        assert!(total_count <= 256, "U8 symbol codes are one byte");
    }
    assert_eq!(
        table.usage.len(),
        body_count,
        "usage holds one count per phrase, so ordering by it ranks the right phrases"
    );
    let mut ordered: Vec<usize> = (0..body_count).collect();
    ordered.sort_unstable_by_key(|&index| {
        (
            table.spans[index].len() > usize::from(PHRASE_LEN_MAX),
            Reverse(table.usage[index]),
            index,
        )
    });

    let (symbol_table, len_max) = build_symbol_table_from_ordered(winner.width, table, &ordered);
    symbol_table.assert_wire_rules();

    if len_max <= 2 {
        bpe.clear_index();
    } else if was_loaded {
        let mut old_to_new = vec![0u16; body_count];
        for (target_id, &old_index) in ordered.iter().enumerate() {
            old_to_new[old_index] = narrow(target_id);
        }
        bpe.remap_loaded_index(&old_to_new);
    } else {
        bpe.rebuild_index_for_table(&symbol_table);
    }
    symbol_table
}

#[cfg(test)]
mod tests;
