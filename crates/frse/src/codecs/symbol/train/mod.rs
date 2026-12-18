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
    LONG_PREFIX_LEN_MAX, PHRASE_LEN_MAX, SymbolTable, SymbolWidth, U12_META_LEN_SHIFT,
    symbol_table_capacity, u12_bytes_capacity,
};
use crate::config::CodecConfig;
use crate::util::bytes::PrefixHashMatcher;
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
        valid_nonempty + remainder.div_ceil(PHRASE_LEN_MAX as u64)
    } else {
        let min_from_bytes = total_raw_bytes.div_ceil(PHRASE_LEN_MAX as u64);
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
    pub(crate) fn train<'a, 's, R: RowSource<'a>>(
        rows: &R,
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
    fn train_scaled<'a, 's, R: RowSource<'a>>(
        rows: &R,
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
    pub(crate) fn probe_wire_sizes<'a, R: RowSource<'a>>(
        rows: &R,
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

    fn train_impl<'a, 's, R: RowSource<'a>>(
        rows: &R,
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
fn run_training_and_select<'a, R: RowSource<'a>, T>(
    rows: &R,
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

fn train_all_256_bytes<'a, R: RowSource<'a>>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    rows: &R,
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

fn train_and_select_winner<'a, R: RowSource<'a>>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    rows: &R,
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

/// Scale `projected_raw` down proportionally to `stripped_bytes / original_bytes` when
/// `LongPrefix` stripping removes prefix bytes from the training sample, keeping body BPE
/// break-even thresholds unbiased.
#[inline]
fn scaled_stripped_projected(projected_raw: u64, orig_bytes: u32, stripped_bytes: usize) -> u64 {
    narrow(
        ((u128::from(projected_raw) * (stripped_bytes as u128)) / u128::from(orig_bytes))
            .max(stripped_bytes as u128),
    )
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
        let (samples, train_bytes, projected_raw) = match stripped.as_ref() {
            None => (train.samples, train.bytes, ctx.schedule.projected_raw),
            Some((rows, bytes)) => (
                rows.as_slice(),
                narrow(*bytes),
                scaled_stripped_projected(ctx.schedule.projected_raw, train.bytes, *bytes),
            ),
        };
        let stage = LpmBpeStage {
            train_samples: samples,
            train_bytes,
            present: ctx.present,
            distinct_bytes: ctx.schedule.distinct_bytes,
            final_cap: body_cap,
            rounds: ctx.schedule.bpe_rounds,
            projected_raw,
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
fn measure_single_byte_probe_targets<'a, R: RowSource<'a>>(
    table_wire_len: usize,
    rows: &R,
) -> SymbolProbeResult {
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

fn measure_probe_residuals<'a, R: RowSource<'a>>(
    loaded: &LoadedCandidate<'_>,
    width: SymbolWidth,
    rows: &R,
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
fn measure_probe_targets<'a, R: RowSource<'a>>(
    bpe: &mut BpeWorkspace,
    short2: &mut Short2Scratch,
    winner: SelectedTable,
    rows: &R,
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
/// from `table` ordered by `ordered`, returning `(symbol_table, len_max)`.
fn build_symbol_table_from_ordered(
    width: SymbolWidth,
    table: &workspace::CandidateTable,
    ordered: &[usize],
) -> (Arc<SymbolTable>, u8) {
    let body_count = table.spans.len();
    let table_capacity = symbol_table_capacity(width, table.total_symbol_count());
    let mut len_max = 0u8;
    let symbol_table = match width {
        SymbolWidth::U8 => {
            let mut lens_pad = vec![0u8; table_capacity];
            let mut table16 = vec![[0u8; 16]; table_capacity];
            for (target_id, &old_index) in ordered.iter().enumerate() {
                let span = table.spans[old_index];
                let phrase_len = span.len();
                lens_pad[target_id] = narrow(phrase_len);
                table16[target_id][..phrase_len].copy_from_slice(span.bytes(&table.bytes));
                len_max = len_max.max(lens_pad[target_id]);
            }
            Arc::new(SymbolTable::new_with_long_prefixes(
                SymbolWidth::U8,
                lens_pad,
                table16,
                narrow(body_count),
                len_max,
                (table.lp_offsets.clone(), table.lp_bytes.clone()),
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
            for (target_id, &old_index) in ordered.iter().enumerate() {
                let span = table.spans[old_index];
                let phrase_len = span.len();
                let len_u8: u8 = narrow(phrase_len);
                u12_meta[target_id] =
                    (u32::from(len_u8) << U12_META_LEN_SHIFT) | narrow::<u32, _>(off);
                u12_bytes[off..off + phrase_len].copy_from_slice(span.bytes(&table.bytes));
                off += phrase_len;
                len_max = len_max.max(len_u8);
            }
            Arc::new(SymbolTable::new_u12_packed(
                u12_meta,
                u12_bytes,
                narrow(off),
                narrow(body_count),
                len_max,
                (table.lp_offsets.clone(), table.lp_bytes.clone()),
            ))
        }
    };
    (symbol_table, len_max)
}

/// Materialize the winning `U8` or `U12` candidate as `Arc<SymbolTable>` and prepare `bpe.index`
/// in place for [`SymbolEncoder::from_prepared`], ordering body symbols by descending training
/// usage (deterministic tie-break by index) so hot phrases pack into the first cache lines of
/// `table16` / `lens_pad`, and preserving any surviving token-0 `LongPrefix` tier.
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
    ordered.sort_unstable_by_key(|&index| (Reverse(table.usage[index]), index));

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
mod tests {
    use std::cell::Cell;
    use std::collections::HashSet;

    use super::super::SYMBOLS_MAX;
    use super::sample::ROW_DISJOINT_MIN_ROWS;
    use super::workspace::multi_byte_net_gain;
    use super::*;
    use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;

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
        let scan = scan_present_bytes(&src);
        src.2.set(0);
        let raw = u64_to_usize(scan.scanned_raw());
        let train_budget = 32 * 1024;
        let a = collect_training_and_validation_samples(&src, &scan, raw, train_budget, true);
        // With 75% valid rows, coprime striding visits O(sample) rows, far below `src.len()`.
        assert!(src.2.get() < src.len());
        let b = collect_training_and_validation_samples(&src, &scan, raw, train_budget, true);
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
        let s2: Vec<Vec<u8>> = (0..5000usize)
            .map(|i| match i {
                _ if i % 5 < 3 => Vec::new(),
                _ if i % 50 == 4 => [format!("L{i:04}:").into_bytes(), vec![b'x'; 234]].concat(),
                _ => format!("s{i:04}").into_bytes(),
            })
            .collect();
        let o2: Vec<Option<&[u8]>> = s2.iter().map(|row| Some(row.as_slice())).collect();
        let src2 = CountingRows::new(&o2);
        let scan2 = scan_present_bytes(&src2);
        src2.2.set(0);
        let raw2 = u64_to_usize(scan2.scanned_raw());
        let sp = collect_training_and_validation_samples(&src2, &scan2, raw2, 16 * 1024, true);
        assert!(src2.2.get() <= src2.len() * 2);
        let mut seen = HashSet::new();
        assert!(
            sp.train
                .iter()
                .chain(&sp.validation)
                .all(|&r| seen.insert(r))
        );
        let mut scratch = EncodeScratch::default();
        let (tbl, _enc) =
            SymbolTable::train_scaled(&src2, raw2, &CodecConfig::default(), false, &mut scratch);
        assert!(tbl.symbol_count() > 0 && s2.iter().all(|row| tbl.might_contain_bytes(row)));
    }

    fn assert_probe_matches(
        rows: &[&[u8]],
        target: usize,
        mine_long_prefixes: bool,
        want_w: SymbolWidth,
    ) {
        let cfg = CodecConfig::default();
        let mut scratch = EncodeScratch::default();
        let (tbl, mut enc) =
            SymbolTable::train_scaled(&rows, target, &cfg, mine_long_prefixes, &mut scratch);
        let (mut ref_off, mut ref_pay) = (Vec::new(), Vec::new());
        enc.encode_rows_uniform(&rows, &mut ref_off, &mut ref_pay);
        let p = SymbolTable::probe_wire_sizes(
            &rows,
            &cfg,
            SymbolProbeOptions {
                target_raw_bytes: target as u64,
                mine_long_prefixes,
                out_of_sample: false,
                active_slot_counts: None,
            },
            &mut scratch,
        )
        .expect("probe");
        assert_eq!(
            (
                p.table_wire_len as usize,
                &p.residual_token_offsets,
                u64_to_usize(p.residual_payload_bytes),
                tbl.width()
            ),
            (tbl.wire_len(), &ref_off, ref_pay.len(), want_w)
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
        assert_probe_matches(&u8_r, 8 * 1024, false, SymbolWidth::U8);
        assert_probe_matches(&u8_r, 8 * 1024, true, SymbolWidth::U8);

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
        assert_probe_matches(&u12_r, 512 * 1024, false, SymbolWidth::U12);

        let empty: &[&[u8]] = &[b"", b""];
        let mut scratch = EncodeScratch::default();
        assert!(
            SymbolTable::probe_wire_sizes(
                &empty,
                &CodecConfig::default(),
                SymbolProbeOptions {
                    target_raw_bytes: 0,
                    mine_long_prefixes: true,
                    out_of_sample: false,
                    active_slot_counts: None,
                },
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
        let long_owned = make_tagged_long_rows(64, 12);
        let long_vec: Vec<&[u8]> = long_owned.iter().map(Vec::as_slice).collect();
        let long_rows = long_vec.as_slice();
        let scan = scan_present_bytes(&long_rows);
        let raw = u64_to_usize(scan.scanned_raw());
        let split =
            collect_training_and_validation_samples(&long_rows, &scan, raw * 16, 128 * 1024, true);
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
        let scan10 = scan_present_bytes(&ten_rows);
        let raw10 = u64_to_usize(scan10.scanned_raw());
        let split10 =
            collect_training_and_validation_samples(&ten_rows, &scan10, raw10, 256 * 1024, true);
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
        let four_owned = make_tagged_long_rows(4, 160);
        let four_vec: Vec<&[u8]> = four_owned.iter().map(Vec::as_slice).collect();
        let four_rows = four_vec.as_slice();
        let scan4 = scan_present_bytes(&four_rows);
        let raw4 = u64_to_usize(scan4.scanned_raw());
        let split4 =
            collect_training_and_validation_samples(&four_rows, &scan4, raw4, 96 * 1024, true);
        assert!(split4.train_bytes > 0 && split4.validation_bytes > 0);
        let train_tiles: HashSet<&[u8]> = split4.train.iter().copied().collect();
        let val_tiles: HashSet<&[u8]> = split4.validation.iter().copied().collect();
        assert!(train_tiles.is_disjoint(&val_tiles));
    }

    #[test]
    fn small_subsample_keeps_compact_row_disjoint_validation() {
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
        let scan_small = scan_present_bytes(&small_rows);
        let raw_small = u64_to_usize(scan_small.scanned_raw());
        let split_small = collect_training_and_validation_samples(
            &small_rows,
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
    fn lpm_bpe_u12_fills_close_to_final_cap_on_high_vocabulary_text() {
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
        let (tbl, _enc) = SymbolTable::train_scaled(
            &rows,
            total_raw * 4,
            &CodecConfig::default(),
            false,
            &mut scratch,
        );
        assert_eq!(tbl.width(), SymbolWidth::U12);
        assert!(
            usize::from(tbl.symbol_count()) >= 3900,
            "expected U12 Geo-LPM-BPE to fill close to {SYMBOLS_MAX} slots, got {}",
            tbl.symbol_count()
        );
    }

    #[test]
    fn multi_byte_net_gain_continuity_and_exact_u12_break_even() {
        // 1. At `train_scale == 1.0`, `hits == 1` is always rejected (even for L=16 in U12).
        for len in 2..=16 {
            assert!(multi_byte_net_gain(1, len, 1.0, SymbolWidth::U8).is_none());
            assert!(multi_byte_net_gain(1, len, 1.0, SymbolWidth::U12).is_none());
        }

        // 2. Continuity at `train_scale == 1.0` for hits >= 2 (no jump at 1.05).
        let at_1 = multi_byte_net_gain(4, 3, 1.0, SymbolWidth::U12).expect("profitable");
        let just_above_1 =
            multi_byte_net_gain(4, 3, 1.0 + 1e-9, SymbolWidth::U12).expect("profitable");
        assert!((just_above_1 - at_1).abs() < 1e-6);

        // 3. Net gain over raw bytes `(L - code_bytes)` vs wire cost `1 + L`:
        //    - U12 L = 2: saving = 0.5 B/hit, wire_cost = 3 B -> hits=6 breaks even (0.0), hits=7 passes (+0.5).
        assert!(multi_byte_net_gain(6, 2, 1.0, SymbolWidth::U12).is_none());
        let l2_h7 =
            multi_byte_net_gain(7, 2, 1.0, SymbolWidth::U12).expect("L=2, hits=7 profitable");
        assert!((l2_h7 - 0.5).abs() < 1e-9);
        //    - U12 L = 3: saving = 1.5 B/hit, wire_cost = 4 B -> hits=2 fails (-1.0), hits=3 passes (+0.5).
        assert!(multi_byte_net_gain(2, 3, 1.0, SymbolWidth::U12).is_none());
        let l3_h3 =
            multi_byte_net_gain(3, 3, 1.0, SymbolWidth::U12).expect("L=3, hits=3 profitable");
        assert!((l3_h3 - 0.5).abs() < 1e-9);
        //    - U8 L = 2: saving = 1.0 B/hit, wire_cost = 3 B -> hits=3 breaks even (0.0), hits=4 passes (+1.0).
        assert!(multi_byte_net_gain(3, 2, 1.0, SymbolWidth::U8).is_none());
        let u8_l2_h4 =
            multi_byte_net_gain(4, 2, 1.0, SymbolWidth::U8).expect("U8 L=2, hits=4 profitable");
        assert!((u8_l2_h4 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn u12_break_even_gate_skips_short_rows_and_high_compression_blocks() {
        // 1. Short-row 1M x 2B block: P_12_min = ceil(1.5 * 1M) = 1.5M, so U8 at ~1.0M skips U12.
        let floor_short = u12_wire_floor(2_000_000, 1_000_000, 64, false);
        assert_eq!(floor_short, 1_500_000 + (4 + 128 + 3 * 193));
        assert!(!u12_beats_margin(1_050_000, floor_short, 3));
        assert!(!u12_beats_margin(1_500_000, floor_short, 0));

        // 2. High-compression 1 MiB block: P_12_min = ceil(1.5 * ceil(1 MiB / 16)) = 98,304 B.
        //    When U8 already achieves <= 100 KiB total, U12 cannot clear even 0% or 3% margin.
        let raw_1mib = 1024 * 1024u64;
        let floor_1mib = u12_wire_floor(raw_1mib, 8_192, 64, false);
        assert_eq!(floor_1mib, 98_304 + (4 + 128 + 3 * 193));
        assert!(!u12_beats_margin(100_000, floor_1mib, 3));
        //    When U8 is 300 KiB, U12 is allowed to compete.
        assert!(u12_beats_margin(300_000, floor_1mib, 3));

        // 3. Respects default 3% U12 margin vs 0% margin.
        let cfg = CodecConfig::default();
        assert!(!u12_beats_margin(102, 100, cfg.u12_margin_percent()));
        assert!(u12_beats_margin(102, 100, 0));
    }

    #[test]
    fn u8_sub_striding_remains_disjoint_from_validation() {
        let rows_owned: Vec<Vec<u8>> = (0..4000usize)
            .map(|i| format!("residual-payload-row-{i:05}-0123456789abcdef").into_bytes())
            .collect();
        let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let rows = rows_vec.as_slice();
        let scan = scan_present_bytes(&rows);
        let raw = u64_to_usize(scan.scanned_raw());
        let split = collect_training_and_validation_samples(&rows, &scan, raw, 64 * 1024, true);

        let (u8_train, _u8_heads, u8_bytes) = split.sub_stride_train(16 * 1024);
        assert!(u8_bytes > 0);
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
        let scan = scan_present_bytes(&rows);
        let raw = u64_to_usize(scan.scanned_raw());
        let split = collect_training_and_validation_samples(&rows, &scan, raw, 64 * 1024, true);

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
        let small_scan = scan_present_bytes(&small_rows);
        let small_raw = u64_to_usize(small_scan.scanned_raw());
        let small_split = collect_training_and_validation_samples(
            &small_rows,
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
        let scan = scan_present_bytes(&src);
        src.2.set(0);
        let raw = u64_to_usize(scan.scanned_raw());
        let split = collect_training_and_validation_samples(&src, &scan, raw, 16 * 1024, false);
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
            true,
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
                    false,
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
            false,
            &mut scratch,
        );
        assert_eq!(skewed_tbl.width(), SymbolWidth::U12);
        assert!(skewed_tbl.has_multi_byte_phrases());
    }

    #[test]
    fn progressive_train_budget_covers_rows_uniformly() {
        let rows_owned: Vec<Vec<u8>> = (0..2000usize)
            .map(|i| format!("row-{i:04}-payload-0123456789abcdef0123456789abcdef").into_bytes())
            .collect();
        let rows_vec: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();

        let rows = rows_vec.as_slice();
        let scan = scan_present_bytes(&rows);
        let raw = u64_to_usize(scan.scanned_raw());
        let split = collect_training_and_validation_samples(&rows, &scan, raw, 64 * 1024, true);

        let mut seen_start = false;
        let mut seen_end = false;
        let (visited, all) = sample::for_each_strided_budget(
            &split.train,
            split.train_bytes as usize,
            16 * 1024,
            |slice| {
                if slice.starts_with(b"row-0") {
                    seen_start = true;
                } else if slice.starts_with(b"row-1") {
                    seen_end = true;
                }
            },
        );
        assert!(!all && visited >= 16 * 1024 && visited < split.train_bytes as usize);
        assert!(
            seen_start && seen_end,
            "progressive traversal must cover start and end slices"
        );

        let mut full_bytes = 0usize;
        let (visited_full, all_full) = sample::for_each_strided_budget(
            &split.train,
            split.train_bytes as usize,
            split.train_bytes as usize,
            |s| {
                full_bytes += s.len();
            },
        );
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
        let (tbl, mut enc) = SymbolTable::train_scaled(
            &rows,
            total_raw,
            &CodecConfig::default(),
            false,
            &mut scratch,
        );
        assert_eq!(tbl.width(), SymbolWidth::U8);
        assert!(usize::from(tbl.symbol_count()) <= 256);
        let mut payload = Vec::new();
        let mut offsets = Vec::new();
        enc.encode_rows_uniform(&rows, &mut offsets, &mut payload);
        assert!(
            tbl.wire_len() + payload.len() < total_raw / 6,
            "promoted U8 table should compress 100-token hex pairs by >6x, got {} B",
            tbl.wire_len() + payload.len()
        );
    }

    #[test]
    fn interleaved_token_offsets_stay_bounded() {
        // Mostly-empty tiled long-row ratio (`32` tiles from `1` non-empty row in `1_000_000`
        // total slots): previously allocated ~57.6 MiB (`14.4M` u32s). Must stay bounded to
        // `<= INTERLEAVED_TOKEN_OFFSETS_MAX + 1` while preserving both 0 and nonzero deltas.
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
    }

    #[test]
    fn long_prefix_guards_block_hex_token_pairs() {
        // `hex_token_pairs_32B`: 100 random 16B hex tokens concatenated in pairs (8,192 rows).
        // With `mine_long_prefixes = true`, per-prefix min_hits + 16B parent-branch guard must
        // prevent 17B `pool[k] + next_char` noise from shattering `table16` (>10x ratio).
        let hex = b"0123456789abcdef";
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let pool: Vec<Vec<u8>> = (0..100usize)
            .map(|_| {
                (0..16)
                    .map(|_| hex[u64_to_usize(splitmix64(&mut rng)) & 15])
                    .collect()
            })
            .collect();
        let hex_owned: Vec<Vec<u8>> = (0..8_192usize)
            .map(|i| {
                let mut row = pool[i % 100].clone();
                row.extend_from_slice(&pool[(i / 100) % 100]);
                row
            })
            .collect();
        let hex_refs: Vec<&[u8]> = hex_owned.iter().map(Vec::as_slice).collect();
        let hex_raw: usize = hex_refs.iter().map(|r| r.len()).sum();
        let mut scratch = EncodeScratch::default();
        let (hex_tbl, _) = SymbolTable::train(
            &hex_refs.as_slice(),
            &CodecConfig::default(),
            true,
            &mut scratch,
        );
        assert_eq!(
            hex_tbl.prefix_count(),
            0,
            "16B hex token pairs must not mine 17B+ LongPrefixes"
        );
        assert_eq!(hex_tbl.width(), SymbolWidth::U8);
        let hex_buf = crate::FrseCodec::default()
            .encode(&hex_refs)
            .expect("encode hex_token_pairs");
        assert!(
            hex_buf.compressed_bytes() * 10 < hex_raw,
            "hex_token_pairs_32B must exceed 10x compression, got {} / {} ({:.2}x)",
            hex_raw,
            hex_buf.compressed_bytes(),
            (hex_raw as f64) / (hex_buf.compressed_bytes() as f64)
        );
    }

    #[test]
    fn long_prefix_guards_block_sparse_prose() {
        // Sparse prose where only 4% of rows share a 28-byte opening must not activate
        // `LongPrefix` (blocked by the >= 15% row-coverage gate).
        let words = [
            "analytics",
            "warehouse",
            "columnar",
            "storage",
            "query",
            "vectorized",
            "pipeline",
            "latency",
            "throughput",
            "compression",
            "encoding",
            "partition",
            "scheduler",
            "execution",
            "predicate",
            "projection",
            "parquet",
            "catalog",
            "snapshot",
            "streaming",
        ];
        let mut rng = 0x1234_ABCD_9876_5432u64;
        let prose_owned: Vec<Vec<u8>> = (0..2_048usize)
            .map(|i| {
                let w0 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
                let w1 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
                let w2 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
                let w3 = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
                if i % 25 == 0 {
                    format!("In accordance with section 4: {w0} {w1} {i}").into_bytes()
                } else {
                    format!("{w0} {w1} {w2} {w3} {i}").into_bytes()
                }
            })
            .collect();
        let prose_refs: Vec<&[u8]> = prose_owned.iter().map(Vec::as_slice).collect();
        let mut scratch = EncodeScratch::default();
        let (prose_tbl, _) = SymbolTable::train(
            &prose_refs.as_slice(),
            &CodecConfig::default(),
            true,
            &mut scratch,
        );
        assert_eq!(
            prose_tbl.prefix_count(),
            0,
            "4% opening overlap in prose must stay below 15% LongPrefix coverage gate"
        );
    }

    #[test]
    fn u12_full_long_prefix_strip_preserves_usage_and_roundtrips() {
        // Regression test: 8 distinct 32-byte strings whose union covers all 256 byte values
        // (`distinct_bytes == 256`), repeated 500x each. `U12` mines all 8 as `LongPrefix`es,
        // strips 100% of training bytes (`stripped_bytes == 0`), seeds active singles without
        // running `run_lpm_bpe`, and must keep `active.usage.len() == active.spans.len()`.
        let patterns: Vec<Vec<u8>> = (0..8usize)
            .map(|p| (0..32usize).map(|j| narrow::<u8, _>(p * 32 + j)).collect())
            .collect();
        let rows_owned: Vec<Vec<u8>> = (0..4_000usize)
            .map(|i| patterns[i % patterns.len()].clone())
            .collect();
        let rows_refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let mut scratch = EncodeScratch::default();
        let (tbl, mut enc) = SymbolTable::train(
            &rows_refs.as_slice(),
            &CodecConfig::default(),
            true,
            &mut scratch,
        );
        assert_eq!(tbl.width(), SymbolWidth::U12);
        assert_eq!(tbl.prefix_count(), 8);
        assert_eq!(tbl.body_count(), 256);
        let (mut offsets, mut payload) = (Vec::new(), Vec::new());
        enc.encode_rows_uniform(&rows_refs.as_slice(), &mut offsets, &mut payload);
        assert_eq!(offsets.len(), rows_refs.len() + 1);
        assert_eq!(
            *offsets.last().expect("offsets non-empty") as usize,
            rows_refs.len()
        );
    }

    struct TiledRowsWithHeads<'a> {
        rows: &'a [&'a [u8]],
        is_head: &'a [bool],
    }

    impl<'a> RowSource<'a> for TiledRowsWithHeads<'a> {
        fn len(&self) -> usize {
            self.rows.len()
        }
        fn has_nulls(&self) -> bool {
            false
        }
        fn null_count(&self) -> usize {
            0
        }
        fn row(&self, index: usize) -> &'a [u8] {
            self.rows[index]
        }
        fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
            Some(self.rows[index])
        }
        fn row_is_head(&self, index: usize) -> bool {
            self.is_head[index]
        }
    }

    fn make_tiled_long_row_probe_data(
        tiles_per_row: usize,
        sampled_heads: usize,
    ) -> (Vec<Vec<u8>>, Vec<bool>) {
        let tile_len = TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        let total_tiles = sampled_heads * tiles_per_row;
        let shared_head = b"https://example.internal/v2/catalog/item-prefix/";
        let words = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
            "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
        ];
        let mut rng = 0x9182_7364_5566_7788u64;
        let mut owned = Vec::with_capacity(total_tiles);
        let mut is_head = Vec::with_capacity(total_tiles);
        for idx in 0..total_tiles {
            let head = idx % tiles_per_row == 0;
            let mut tile = Vec::with_capacity(tile_len);
            if head {
                tile.extend_from_slice(shared_head);
            }
            while tile.len() < tile_len {
                let w = words[u64_to_usize(splitmix64(&mut rng)) % words.len()];
                let num = u64_to_usize(splitmix64(&mut rng)) % 997;
                tile.extend_from_slice(format!("{w}_{num:03},").as_bytes());
            }
            tile.truncate(tile_len);
            owned.push(tile);
            is_head.push(head);
        }
        (owned, is_head)
    }

    #[test]
    fn tiled_long_row_probe_extrapolates_true_row_heads_without_bogus_long_prefixes() {
        // 2,000 x 16 KiB rows (32 MiB total) tiled into 512 B slices where only 1 in 32 slices
        // has `row_is_head == true`. Real savings of a 48 B head prefix are < 0.5%, so fixing
        // `projected_valid_nonempty` and `heads_scale` must keep it below the 2.0% LongPrefix gate.
        let (tiles_per_row, sampled_heads) = (32usize, 20usize);
        let target_rows = 2_000u64;
        let target_raw =
            target_rows * (tiles_per_row as u64) * (TRAINING_SAMPLE_CHUNK_BYTES_MAX as u64);
        let (owned, is_head) = make_tiled_long_row_probe_data(tiles_per_row, sampled_heads);
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let tiled = TiledRowsWithHeads {
            rows: &refs,
            is_head: &is_head,
        };

        let scan = scan_present_bytes(&tiled);
        assert_eq!(
            scan.valid_nonempty(),
            (sampled_heads * tiles_per_row) as u64
        );
        assert_eq!(scan.valid_nonempty_heads(), sampled_heads as u64);

        let cfg = CodecConfig::default();
        let schedule = build_schedule(
            &scan,
            &TrainOptions {
                target_raw_bytes: target_raw,
                config: &cfg,
                keep_validation: true,
                mine_long_prefixes: true,
            },
        );
        assert_eq!(schedule.projected_valid_nonempty, target_rows);
        assert_eq!(
            schedule.u12_floor,
            u12_wire_floor(
                target_raw,
                target_rows,
                usize::from(schedule.distinct_bytes),
                true,
            )
        );
        assert!((heads_scale(sampled_heads, schedule) - 100.0).abs() < 1e-6);

        let mut scratch = EncodeScratch::default();
        let (tbl, _) =
            SymbolTable::train_scaled(&tiled, u64_to_usize(target_raw), &cfg, true, &mut scratch);
        assert_eq!(tbl.prefix_count(), 0);
        let probe = SymbolTable::probe_wire_sizes(
            &tiled,
            &cfg,
            SymbolProbeOptions {
                target_raw_bytes: target_raw,
                mine_long_prefixes: true,
                out_of_sample: true,
                active_slot_counts: None,
            },
            &mut scratch,
        )
        .expect("probe succeeds on non-empty tiled input");
        assert!(probe.has_multi_byte_phrases);
    }

    fn make_compressible_json_blob(size: usize) -> Vec<u8> {
        let regions = ["us-east-1", "us-west-2", "eu-west-1", "ap-south-1"];
        let mut blob = Vec::with_capacity(size + 128);
        let mut i = 0usize;
        while blob.len() < size {
            let line = format!(
                "{{\"event\":\"checkout_completed\",\"region\":\"{}\",\"tier\":\"pro\",\"seq\":{:04}}}\n",
                regions[i % regions.len()],
                i % 256
            );
            blob.extend_from_slice(line.as_bytes());
            i += 1;
        }
        blob.truncate(size);
        blob
    }

    fn assert_bimodal_split_balanced(
        short_rows: &[Vec<u8>],
        blob: &[u8],
        blob_idx: usize,
        expect_head_in_val: bool,
    ) {
        let mut refs: Vec<&[u8]> = short_rows.iter().map(Vec::as_slice).collect();
        refs.insert(blob_idx, blob);
        let rows = refs.as_slice();
        let scan = scan_present_bytes(&rows);
        let raw = u64_to_usize(scan.scanned_raw());
        let split = collect_training_and_validation_samples(&rows, &scan, raw, 256 * 1024, true);

        assert_eq!(
            split
                .val_heads
                .iter()
                .any(|(head, _)| head.starts_with(b"{\"event\"")),
            expect_head_in_val
        );
        let train_blob_bytes: usize = split
            .train
            .iter()
            .filter(|s| s.len() > 8)
            .map(|s| s.len())
            .sum();
        let val_blob_bytes: usize = split
            .validation
            .iter()
            .filter(|s| s.len() > 8)
            .map(|s| s.len())
            .sum();
        assert!(train_blob_bytes >= 128 * 1024);
        assert!(val_blob_bytes >= 8 * 1024);

        let train_ptrs: HashSet<(usize, usize)> = split
            .train
            .iter()
            .map(|s| (s.as_ptr() as usize, s.len()))
            .collect();
        let val_ptrs: HashSet<(usize, usize)> = split
            .validation
            .iter()
            .map(|s| (s.as_ptr() as usize, s.len()))
            .collect();
        assert!(train_ptrs.is_disjoint(&val_ptrs));

        let mut scratch = EncodeScratch::default();
        let (tbl, mut enc) =
            SymbolTable::train(&rows, &CodecConfig::default(), false, &mut scratch);
        let (mut offsets, mut payload) = (Vec::new(), Vec::new());
        enc.encode_rows_uniform(&rows, &mut offsets, &mut payload);
        assert!(tbl.wire_len() + payload.len() < raw / 6);
    }

    #[test]
    fn bimodal_outlier_blob_populates_both_train_and_validation_and_compresses_well() {
        let blob = make_compressible_json_blob(512 * 1024);
        let short_rows: Vec<Vec<u8>> = (0..999usize)
            .map(|i| format!("s{i:07}").into_bytes())
            .collect();

        // Test BOTH `row_to_val == false` (idx 0) and `row_to_val == true` (idx 16, `16 % 17 == 16`).
        assert_bimodal_split_balanced(&short_rows, &blob, 0, false);
        assert_bimodal_split_balanced(&short_rows, &blob, 16, true);

        // Also test the top-up rebalancing path where `initial_tiles < val_stride` (`5 < 9`).
        let small_blob = &blob[..16 * 1024];
        for blob_idx in [0usize, 8usize] {
            let mut refs: Vec<&[u8]> = short_rows.iter().map(Vec::as_slice).collect();
            refs.insert(blob_idx, small_blob);
            let rows = refs.as_slice();
            let scan = scan_present_bytes(&rows);
            let split =
                collect_training_and_validation_samples(&rows, &scan, 160 * 1024, 16 * 1024, true);
            let train_blob: usize = split
                .train
                .iter()
                .filter(|s| s.len() > 8)
                .map(|s| s.len())
                .sum();
            let val_blob: usize = split
                .validation
                .iter()
                .filter(|s| s.len() > 8)
                .map(|s| s.len())
                .sum();
            assert!(train_blob >= 4 * 1024 && val_blob >= 1024);
        }
    }

    #[test]
    fn prune_selected_symbols_reports_pruned_hits_accurately() {
        let mut scratch = EncodeScratch::default();
        let (bpe, _) = scratch.bpe_and_short2_mut();
        let mut present = [0u64; 4];
        for b in b'a'..=b'z' {
            present[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        bpe.seed_active_singles(present, 26);
        let (p1, _, _) = bpe.materialize_pair(1u32); // ("a", "b") -> "ab"
        let (p2, _, _) = bpe.materialize_pair((2u32 << 16) | 3u32); // ("c", "d") -> "cd"
        bpe.active.usage.resize(bpe.active.spans.len(), 0);

        // Dropping a 0-hit phrase does not invalidate pre-prune token counts.
        bpe.active.usage[usize::from(p1)] = 10;
        bpe.active.usage[usize::from(p2)] = 0;
        let (sel_clean, pruned_clean) =
            workspace::prune_selected_symbols(&bpe.active, 26, 256, 1.0, SymbolWidth::U8);
        assert!(!pruned_clean && sel_clean.len() == 27);

        // Dropping an unprofitable hit phrase (L=2, hits=2 at scale 1.0) sets `pruned_hits`.
        bpe.active.usage[usize::from(p2)] = 2;
        let (sel_unprof, pruned_unprof) =
            workspace::prune_selected_symbols(&bpe.active, 26, 256, 1.0, SymbolWidth::U8);
        assert!(pruned_unprof && sel_unprof.len() == 27);

        // Truncating profitable hit phrases to `final_cap` also sets `pruned_hits`.
        bpe.active.usage[usize::from(p2)] = 10;
        let (sel_trunc, pruned_trunc) =
            workspace::prune_selected_symbols(&bpe.active, 26, 27, 1.0, SymbolWidth::U8);
        assert!(pruned_trunc && sel_trunc.len() == 27);
    }

    fn make_structured_log_rows(count: usize) -> Vec<Vec<u8>> {
        let services = [
            "checkout",
            "billing",
            "catalog",
            "shipping",
            "inventory",
            "payments",
        ];
        let actions = [
            "order_created",
            "payment_settled",
            "item_reserved",
            "shipment_dispatched",
        ];
        let mut rng = 0xDEAD_BEEF_CAFE_1234u64;
        (0..count)
            .map(|i| {
                let id = splitmix64(&mut rng);
                let svc = services[i % services.len()];
                let act = actions[(i / 3) % actions.len()];
                format!("svc={svc} act={act} req={id:016x} user={i:05} ok=true").into_bytes()
            })
            .collect()
    }

    #[test]
    fn u8_stage_recounts_pruned_table_when_prune_selected_symbols_drops_hit_phrases() {
        let rows_owned = make_structured_log_rows(512);
        let rows_refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let rows = rows_refs.as_slice();
        let scan = scan_present_bytes(&rows);
        let cfg = CodecConfig::default();
        let schedule = build_schedule(
            &scan,
            &TrainOptions {
                target_raw_bytes: scan.scanned_raw(),
                config: &cfg,
                keep_validation: true,
                mine_long_prefixes: false,
            },
        );
        assert!(schedule.allow_u12);
        let scanned_raw = u64_to_usize(schedule.scanned_raw);
        let u8_budget = stage_sample_budget(256, scanned_raw);
        let budget =
            stage_sample_budget(usize::from(schedule.symbols_max), scanned_raw).max(u8_budget);
        let split =
            collect_training_and_validation_samples(&rows, &scan, scanned_raw, budget, true);
        let (sub_rows, sub_heads, sub_bytes) = split.sub_stride_train(u8_budget);
        let u8_slice = TrainSlice {
            samples: &sub_rows,
            is_head: &sub_heads,
            bytes: sub_bytes,
        };
        let mut scratch = EncodeScratch::default();
        let (bpe, short2) = scratch.bpe_and_short2_mut();

        let stage = LpmBpeStage {
            train_samples: u8_slice.samples,
            train_bytes: u8_slice.bytes,
            present: scan.present,
            distinct_bytes: schedule.distinct_bytes,
            final_cap: 256,
            rounds: schedule.bpe_rounds,
            projected_raw: schedule.projected_raw,
            width: SymbolWidth::U8,
        };
        let (_sel, exact_toks) = run_lpm_bpe(bpe, short2, &stage);
        assert!(exact_toks.is_none());
        let unpruned_train_tokens: usize = bpe.symbol_counts.iter().map(|&c| c as usize).sum();

        let ctx = StageCtx {
            split: &split,
            present: scan.present,
            schedule,
            mined: None,
        };
        let (u8_gate_est, u8_eval_est) = run_u8_stage(bpe, short2, u8_slice, &ctx);
        assert_eq!(Some(u8_gate_est), u8_eval_est);

        let (eval_samples, eval_is_head, eval_scale, _) = split.eval_samples(scanned_raw);
        let expected_eval = evaluate_candidate(
            bpe,
            short2,
            SelectedTable::U8_STASH,
            eval_samples,
            eval_is_head,
            eval_scale,
        );
        assert_eq!(u8_gate_est, expected_eval);
        let train_scale = (schedule.projected_raw as f64) / f64::from(u8_slice.bytes);
        let stale_est = wire_estimate(
            bpe.u8_stash.wire_len(),
            SymbolWidth::U8,
            unpruned_train_tokens,
            train_scale,
        );
        assert!(u8_gate_est > stale_est);
    }
}
