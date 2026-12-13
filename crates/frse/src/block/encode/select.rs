//! Unified 64-row stratified chunk sampling (`Inspect`), Chao2 cardinality extrapolation,
//! LCP-interval prefix mining, and holdout sample-based MDL anchor selection.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::anchor::{encode_prefix_dictionary_match, prefix_first_byte_buckets};
use super::residual::{
    RadixWireCount, count_radix4_wire, count_radix64_wire, select_symbol_table_scaled,
};
use super::{
    COMPACT_ANCHOR_MIN_BYTES, COMPACT_WHOLE_DICT_MIN_ENTRIES, FRONT_CODING_SAVING_RATIO_MIN,
};
use crate::block::wire_cost;
use crate::block::{AnchorMode, PREFIX_DICTIONARY_PREFIXES_MAX, ResidualMode, STRIDE8_ROWS};
use crate::codecs::mini_block::MINI_BLOCK_ROWS;
use crate::codecs::radix::{RADIX64_DISTINCT_BYTES_MAX, RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{
    EncodeScratch, SymbolEncoder, SymbolProbeMode, SymbolProbeResult, SymbolProbeTargets,
    SymbolTable,
};
use crate::config::{
    CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX,
};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, coprime_stride, lcp_len};
use crate::util::input::RowSource;
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Owned `(SymbolTable, SymbolEncoder)` trained during full-block MDL probing that can be reused
/// directly by the final block encoder without re-training.
pub(in crate::block) type TrainedSymbol = (Arc<SymbolTable>, Box<SymbolEncoder>);

/// Selected framed (non-`WholeDictionary`) anchor mode for a block.
pub(in crate::block) enum FramedChoice<'a> {
    Stride8Prefix(Option<TrainedSymbol>),
    PrefixDictionary {
        prefixes: Vec<&'a [u8]>,
        trained_symbol: Option<TrainedSymbol>,
    },
    Direct(Option<TrainedSymbol>),
}

/// Selected anchor framing mode for a block.
pub(in crate::block) enum AnchorChoice<'a> {
    WholeDictionary {
        /// Best framed mode from the MDL tournament when `WholeDictionary` won the tournament,
        /// or `None` when `WholeDictionary` took the prefilter fast-path.
        fallback: Option<FramedChoice<'a>>,
    },
    Framed(FramedChoice<'a>),
}

/// Whether [`select_anchor_mode`] may pick `WholeDictionary`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::block) enum WholeDictionaryCandidate {
    Included,
    /// `WholeDictionary` already aborted mid-encode (cardinality or byte budget exceeded).
    Excluded,
}

/// Estimated compressed body wire size and winning modes produced by `Inspect + Plan` (without
/// emitting payloads), powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
#[derive(Debug, Clone, Copy)]
pub(in crate::block) struct ModeEstimate {
    /// Estimated section payload bytes excluding the 80-byte header/dir, validity bitmap, and
    /// optional 4-byte CRC32C checksum.
    pub(in crate::block) body_wire_bytes: u64,
    pub(in crate::block) anchor_mode: AnchorMode,
    pub(in crate::block) residual_mode: ResidualMode,
}

/// One sampled row slot `(is_valid, bytes)` (NULL slots carry `&[]`).
type SampleSlot<'a> = (bool, &'a [u8]);

/// Borrowed evaluation window pairing NULL-aligned slots with their extracted valid rows.
#[derive(Clone, Copy)]
struct EvalWindow<'a> {
    slots: &'a [SampleSlot<'a>],
    valid: &'a [&'a [u8]],
}

/// Fused 64-row stratified block sample feeding anchor-frame MDL selection and `Direct` radix
/// discovery in a single pass, preserving NULL-aligned `(bool, &[u8])` chunks end-to-end.
pub(in crate::block) struct AnchorSample<'a> {
    pub(in crate::block) radix: RadixSample<'a>,
    /// NULL-aligned sampled slots (`(is_valid, bytes)`) in 64-row chunk order.
    sample_slots: Vec<SampleSlot<'a>>,
    /// Rows in the sampled block, including NULL rows.
    block_row_count: u32,
    /// Valid (non-null) rows in the sampled block.
    block_valid_count: u32,
    /// Exact total uncompressed byte volume of the block when known in `O(1)`.
    exact_total_raw_bytes: Option<u32>,
    /// Number of sampled rows (including NULL slots).
    sampled_slots: u32,
    /// Number of valid (non-null) rows inside `sample_slots` (before any `radix` backfill); the
    /// row count `unique_rows` is drawn from. Not `radix.rows.len()`, which the backfill changes.
    sampled_valid_count: u32,
    /// Per-slot byte lengths (0 for NULL slots) for accurate `row_out_offsets` MDL estimation.
    slot_lens: Vec<u32>,
    sampled_bytes: u32,
    chunk_count: u32,
    /// Total 64-row groups in the population `sample_slots` was drawn from (`nonzero_groups` when
    /// bitmap-guided on sparse-NULL blocks, else `row_count.div_ceil(CHUNK_ROWS)`).
    population_chunks: u32,
    constant_chunks: u32,
    /// Per-non-constant sampled chunk exception rate (fraction of rows differing from chunk mode)
    /// used to estimate `MiniBlockIds::Sparse` wire savings in MDL pre-filtering.
    chunk_exception_rates: Vec<f32>,
    /// Distinct non-null sample rows in deterministic first-seen order (never iterated from
    /// `HashMap`).
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    /// Incidence counts across sampled chunks (Chao2 / Shen-Chao-Lin species accumulation).
    singleton_count: u32,
    doubleton_count: u32,
    singleton_bytes: u32,
    /// Exact `Stride8Prefix` telemetry over all aligned 8-row groups in the sample.
    stride8_groups: u32,
    stride8_non_anchor_lcp: u32,
    stride8_prefix_len_max: u16,
}

impl AnchorSample<'_> {
    /// Rows in the sampled block, including NULL rows.
    fn row_count(&self) -> usize {
        self.block_row_count as usize
    }

    /// Valid (non-null) rows in the sampled block.
    fn valid_count(&self) -> usize {
        self.block_valid_count as usize
    }

    fn has_nulls(&self) -> bool {
        self.block_valid_count < self.block_row_count
    }

    /// Number of 64-row groups in the sampled population (`nonzero_groups` when bitmap-guided on
    /// sparse-NULL blocks, else `row_count.div_ceil(CHUNK_ROWS)`).
    fn active_group_count(&self) -> usize {
        (self.population_chunks as usize).min(self.row_count().div_ceil(CHUNK_ROWS))
    }

    /// Total row slots covered by active (valid-bearing) 64-row groups.
    fn active_slot_count(&self) -> usize {
        self.active_group_count()
            .saturating_mul(CHUNK_ROWS)
            .min(self.row_count())
    }

    /// Estimated total uncompressed byte volume of the sampled block (exact when `RowSource`
    /// reports `total_raw_bytes` or the full block was inspected).
    pub(in crate::block) fn estimated_total_raw_bytes(&self) -> usize {
        if let Some(exact) = self.exact_total_raw_bytes {
            return exact as usize;
        }
        if self.sampled_valid_count == 0 {
            return 0;
        }
        let scale_valid = (self.block_valid_count as f64) / (self.sampled_valid_count as f64);
        scale_bytes(self.sampled_bytes as usize, scale_valid)
    }
}

/// Unified `Inspect` pass: collects full-block exact samples for small blocks
/// (`N <= 512 && raw <= 128 KiB`), byte-capped tiled samples for small long-row blocks, or smooth
/// `sqrt(N)` jittered 64-row stratified chunks (with bitmap-guided sparse-NULL discovery when
/// `valid_count * 2 < N`).
pub(in crate::block) fn collect_anchor_sample<'a, R: RowSource<'a>>(rows: &R) -> AnchorSample<'a> {
    let SampledChunks {
        slots: sample_slots,
        radix_rows,
        population_chunks,
        exact_total_raw_bytes,
    } = collect_aligned_chunks(rows);

    let sampled_valid_count = radix_rows.len();
    let slot_lens: Vec<u32> = sample_slots
        .iter()
        .map(|&(valid, row)| if valid { narrow(row.len()) } else { 0 })
        .collect();
    let chunk_count = sample_slots.len().div_ceil(CHUNK_ROWS);
    let mut tally = AnchorSampleTally::new(radix_rows.len(), chunk_count);
    for (chunk_index, chunk) in sample_slots.chunks(CHUNK_ROWS).enumerate() {
        tally.add_chunk(chunk, narrow(chunk_index));
    }
    let incidence = tally.incidence();
    assert!(
        tally.unique_rows.len() <= sampled_valid_count,
        "distinct rows are drawn from the valid sample rows"
    );

    // On very sparse-valid blocks (>90% NULLs), backfill `radix` from `RadixSample::from_source`
    // if the chunk sample still found too few valid rows.
    let valid_count = rows.len() - rows.null_count();
    let sample_short_of_valid_rows = radix_rows.len() < valid_count.min(64);
    let radix = if rows.has_nulls() && sample_short_of_valid_rows {
        RadixSample::from_source(rows)
    } else {
        RadixSample::from_telemetry(radix_rows, tally.byte_mask, tally.length_histogram)
    };

    AnchorSample {
        radix,
        sampled_slots: narrow(sample_slots.len()),
        sample_slots,
        block_row_count: narrow(rows.len()),
        block_valid_count: narrow(valid_count),
        exact_total_raw_bytes,
        sampled_valid_count: narrow(sampled_valid_count),
        slot_lens,
        sampled_bytes: tally.sampled_bytes,
        chunk_count: narrow(chunk_count),
        population_chunks,
        constant_chunks: tally.constant_chunks,
        chunk_exception_rates: tally.chunk_exception_rates,
        unique_rows: tally.unique_rows,
        unique_bytes: tally.unique_bytes,
        singleton_count: incidence.singleton_count,
        doubleton_count: incidence.doubleton_count,
        singleton_bytes: incidence.singleton_bytes,
        stride8_groups: tally.stride8_groups,
        stride8_non_anchor_lcp: tally.stride8_non_anchor_lcp,
        stride8_prefix_len_max: tally.stride8_prefix_len_max,
    }
}

/// Pick the anchor framing mode for a block from its sample: exact pre-filters first, then a
/// holdout MDL tournament between `Direct` and every viable prefix or dictionary mode.
pub(in crate::block) fn select_anchor_mode<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
    scratch: &mut EncodeScratch,
) -> AnchorChoice<'a> {
    let allow_whole_dictionary =
        whole_dictionary == WholeDictionaryCandidate::Included && config.allow_whole_dictionary();
    let sample_valid_len = sample.radix.rows.len();
    if sample_valid_len == 0 || sample.sampled_bytes == 0 || sample.estimated_total_raw_bytes() == 0
    {
        return AnchorChoice::Framed(FramedChoice::Direct(None));
    }

    let whole_dictionary_candidate =
        match prefilter_whole_dictionary(sample, allow_whole_dictionary) {
            Ok(candidate) => candidate,
            Err(()) => return AnchorChoice::WholeDictionary { fallback: None },
        };

    let holdout = (sample.chunk_count >= HOLDOUT_CHUNKS_MIN
        && sample_valid_len >= HOLDOUT_ROWS_MIN)
        .then(|| split_holdout_chunks(&sample.sample_slots))
        .filter(|h| !h.eval_valid.is_empty());
    let fallback_eval;
    let (mine_slice, eval_window) = if let Some(h) = &holdout {
        (
            h.mine_rows.as_slice(),
            EvalWindow {
                slots: &h.eval_slots,
                valid: &h.eval_valid,
            },
        )
    } else {
        fallback_eval = cap_eval_slots(&sample.sample_slots);
        (
            sample.radix.rows.as_slice(),
            EvalWindow {
                slots: fallback_eval.0,
                valid: &fallback_eval.1,
            },
        )
    };
    let candidates =
        build_anchor_candidates(sample, config, whole_dictionary_candidate, mine_slice);
    if !candidates.any() {
        return AnchorChoice::Framed(FramedChoice::Direct(None));
    }
    select_anchor_mode_evaluate(
        sample,
        config,
        eval_window,
        holdout.is_some(),
        candidates,
        scratch,
    )
    .0
}

/// Run the exact same `Inspect + Plan` anchor selection as [`select_anchor_mode`], then estimate
/// the winning mode's compressed body wire size using a block-wide strided sample (`O(budget)`
/// across all rows) with strictly out-of-sample symbol evaluation and exact raw-byte scaling.
pub(in crate::block) fn estimate_block_mode<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let exact_total_raw = sample.estimated_total_raw_bytes();
    if sample.valid_count() == 0 || exact_total_raw == 0 {
        return empty_mode_estimate(row_count);
    }

    let choice = select_anchor_mode(sample, config, WholeDictionaryCandidate::Included, scratch);
    let row_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &sample.slot_lens,
        row_count,
        sample.has_nulls(),
        sample.active_group_count(),
    ) as u64;
    let budget = SymbolTable::estimate_sample_budget(config);

    match choice {
        AnchorChoice::WholeDictionary { .. } => {
            let prefilter = estimate_whole_dictionary_prefilter(sample);
            estimate_whole_dictionary_fast_path(sample, config, &prefilter, scratch)
        }
        AnchorChoice::Framed(FramedChoice::Direct(Some(trained))) => {
            estimate_direct_trained(sample, config, row_lens_wire, &trained, scratch)
        }
        AnchorChoice::Framed(FramedChoice::Direct(None)) => {
            estimate_direct_strided(rows, sample, config, row_lens_wire, budget, scratch)
        }
        AnchorChoice::Framed(FramedChoice::PrefixDictionary { prefixes, .. }) => {
            estimate_prefix_dict_strided(
                rows,
                sample,
                &prefixes,
                config,
                row_lens_wire,
                budget,
                scratch,
            )
        }
        AnchorChoice::Framed(FramedChoice::Stride8Prefix(_)) => {
            estimate_stride8_strided(rows, sample, config, row_lens_wire, budget, scratch)
        }
    }
}

fn estimate_direct_trained(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    row_lens_wire: u64,
    trained: &TrainedSymbol,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let exact_total_raw = sample.estimated_total_raw_bytes();
    let eval_scale = (sample.valid_count() as f64) / (sample.radix.rows.len().max(1) as f64);
    let context = MdlProbeContext {
        sample,
        eval_slots: &sample.sample_slots,
        eval_slice: &sample.radix.rows,
        active_slot_counts: None,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire,
        full_block_eval: false,
        small_block: false,
        want_estimate: false,
        config,
    };
    let mut best_wire =
        wire_cost::raw_residual_wire_len(AnchorMode::Direct, row_count, exact_total_raw);
    let mut best_mode = ResidualMode::Raw;
    if config.allow_radix()
        && let Some((radix_wire, radix_mode)) = estimate_framed_radix_best(
            &sample.radix.rows,
            &sample.radix,
            None,
            sample.sampled_bytes as usize,
            row_count,
            eval_scale,
            &mut best_wire,
            &mut best_mode,
        )
    {
        return ModeEstimate::new(row_lens_wire + radix_wire, AnchorMode::Direct, radix_mode);
    }
    if let Some(sym_wire) =
        estimate_framed_residuals_wire_symbol(&sample.radix.rows, trained, &context, scratch)
        && sym_wire < best_wire
    {
        best_wire = sym_wire;
        best_mode = ResidualMode::Symbol;
    }
    ModeEstimate::new(
        row_lens_wire + best_wire as u64,
        AnchorMode::Direct,
        best_mode,
    )
}

/// Active-group slot count corresponding to `visited_valid` sampled valid rows.
fn represented_active_slot_counts(
    sample: &AnchorSample<'_>,
    visited_valid: usize,
    visited_nonempty: usize,
) -> (usize, usize) {
    let active_slots = sample.active_slot_count();
    let valid_count = sample.valid_count().max(1);
    let represented_slots = f64_to_usize(
        ((visited_valid as f64) * (active_slots as f64) / (valid_count as f64)).round(),
    )
    .max(visited_valid)
    .max(visited_nonempty);
    (represented_slots, visited_nonempty)
}

fn estimate_direct_strided<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    row_lens_wire: u64,
    budget: usize,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let exact_total_raw = sample.estimated_total_raw_bytes();
    let sampled =
        collect_strided_estimate_rows(rows, sample.valid_count(), exact_total_raw, budget);
    if sampled.sampled_raw == 0 {
        if exact_total_raw == 0 {
            return empty_mode_estimate(row_count);
        }
        let raw_wire =
            wire_cost::raw_residual_wire_len(AnchorMode::Direct, row_count, exact_total_raw);
        return ModeEstimate::new(
            row_lens_wire + raw_wire as u64,
            AnchorMode::Direct,
            ResidualMode::Raw,
        );
    }
    let eval_scale = if sampled.is_full {
        1.0
    } else {
        (exact_total_raw as f64) / (sampled.sampled_raw as f64)
    };
    let active_slot_counts = Some(represented_active_slot_counts(
        sample,
        sampled.visited_valid,
        sampled.visited_nonempty,
    ));
    let context = MdlProbeContext {
        sample,
        eval_slots: &sample.sample_slots,
        eval_slice: &sampled.rows,
        active_slot_counts,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire,
        full_block_eval: false,
        small_block: false,
        want_estimate: !sampled.is_full,
        config,
    };
    let res = estimate_framed_residuals_wire(
        &sampled.rows,
        &[],
        Some(&sample.radix),
        None,
        AnchorMode::Direct,
        &context,
        scratch,
    );
    ModeEstimate::new(row_lens_wire + res.wire_len, AnchorMode::Direct, res.mode)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper sizing PrefixDictionary residuals over a block-wide strided sample"
)]
fn estimate_prefix_dict_strided<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    prefixes: &[&[u8]],
    config: &CodecConfig,
    row_lens_wire: u64,
    budget: usize,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let exact_total_raw = sample.estimated_total_raw_bytes();
    let sampled = collect_strided_prefix_residuals(
        rows,
        prefixes,
        sample.valid_count(),
        exact_total_raw,
        budget,
    );
    let prefix_raw_bytes: usize = prefixes.iter().map(|p| p.len()).sum();
    let anchor_table_wire = wire_cost::flat_anchors_wire_len(prefixes.len() + 1, prefix_raw_bytes);
    if sampled.sampled_raw == 0 && exact_total_raw > 0 {
        let raw_wire = wire_cost::raw_residual_wire_len(
            AnchorMode::PrefixDictionary,
            row_count,
            exact_total_raw,
        );
        let body = row_lens_wire + row_count as u64 + anchor_table_wire as u64 + raw_wire as u64;
        return ModeEstimate::new(body, AnchorMode::PrefixDictionary, ResidualMode::Raw);
    }
    let eval_scale = if sampled.is_full || sampled.sampled_raw == 0 {
        1.0
    } else {
        (exact_total_raw as f64) / (sampled.sampled_raw as f64)
    };
    let active_slot_counts = Some(represented_active_slot_counts(
        sample,
        sampled.visited_valid,
        sampled.visited_nonempty,
    ));
    let context = MdlProbeContext {
        sample,
        eval_slots: &sample.sample_slots,
        eval_slice: &sampled.rows,
        active_slot_counts,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire,
        full_block_eval: false,
        small_block: false,
        want_estimate: !sampled.is_full,
        config,
    };
    let res = estimate_framed_residuals_wire(
        &sampled.rows,
        &[],
        None,
        None,
        AnchorMode::PrefixDictionary,
        &context,
        scratch,
    );
    let body = row_lens_wire + row_count as u64 + anchor_table_wire as u64 + res.wire_len;
    ModeEstimate::new(body, AnchorMode::PrefixDictionary, res.mode)
}

fn estimate_stride8_strided<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    row_lens_wire: u64,
    budget: usize,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let exact_total_raw = sample.estimated_total_raw_bytes();
    let collected =
        collect_strided_stride8_sample(rows, sample.valid_count(), exact_total_raw, budget);
    if collected.true_visited_raw == 0 {
        if exact_total_raw == 0 {
            return empty_mode_estimate(row_count);
        }
        let raw_wire =
            wire_cost::raw_residual_wire_len(AnchorMode::Direct, row_count, exact_total_raw);
        return ModeEstimate::new(
            row_lens_wire + raw_wire as u64,
            AnchorMode::Direct,
            ResidualMode::Raw,
        );
    }
    let active_slot_counts = Some(represented_active_slot_counts(
        sample,
        collected.visited_valid,
        collected.visited_nonempty_residuals,
    ));
    let context = MdlProbeContext {
        sample,
        eval_slots: &sample.sample_slots,
        eval_slice: &[],
        active_slot_counts,
        row_count: narrow(row_count),
        eval_scale: collected.residual_scale,
        row_lens_wire,
        full_block_eval: false,
        small_block: false,
        want_estimate: !collected.is_full,
        config,
    };
    let (wire, res_mode, _) = estimate_stride8_wire_from_sample(
        &context,
        collected.eval,
        Some(collected.anchor_scale),
        scratch,
    );
    ModeEstimate::new(wire as u64, AnchorMode::Stride8Prefix, res_mode)
}

/// Push one bounded `512 B` tile of a long row into `out`, recording `(row, init_tile)` in
/// `long_rows` for round-robin top-up if the block has too few rows to fill `budget`.
#[inline]
fn push_initial_estimate_row<'a>(
    row: &'a [u8],
    row_index: usize,
    tile_long: bool,
    out: &mut Vec<&'a [u8]>,
    long_rows: &mut Vec<(&'a [u8], u32)>,
) -> usize {
    if !tile_long || row.len() <= TRAINING_SAMPLE_CHUNK_BYTES_MAX {
        out.push(row);
        return row.len();
    }
    let tile_count = row.len().div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let init_tile = row_index.wrapping_mul(7) % tile_count;
    let start = init_tile * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
    let end = (start + TRAINING_SAMPLE_CHUNK_BYTES_MAX).min(row.len());
    out.push(&row[start..end]);
    long_rows.push((row, narrow(init_tile)));
    end - start
}

/// Top up long rows with evenly-strided `512 B` tiles until `bytes >= budget` or every tile of
/// every recorded long row is exhausted (e.g. a 1-row `10 MiB` blob).
fn top_up_estimate_long_rows<'a>(
    long_rows: &[(&'a [u8], u32)],
    budget: usize,
    bytes: &mut usize,
    out: &mut Vec<&'a [u8]>,
) {
    if *bytes >= budget || long_rows.is_empty() {
        return;
    }
    let tiles_needed = (budget - *bytes)
        .div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
        .max(1);
    let tiles_per_row = tiles_needed.div_ceil(long_rows.len()).max(1);
    let steps: Vec<(usize, usize)> = long_rows
        .iter()
        .map(|&(row, _)| {
            let tile_count = row.len().div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
            let step = if tile_count <= 1 {
                1
            } else {
                let mut s = coprime_stride((tile_count / tiles_per_row).max(1)) % tile_count;
                while s == 0 || gcd_usize(s, tile_count) != 1 {
                    s += 1;
                    if s >= tile_count {
                        s = 1;
                    }
                }
                s
            };
            (tile_count, step)
        })
        .collect();

    let mut offset_step = 1usize;
    while *bytes < budget {
        let mut added_any = false;
        for (&(row, init_tile), &(tile_count, step)) in long_rows.iter().zip(&steps) {
            if offset_step >= tile_count {
                continue;
            }
            let tile_idx = (init_tile as usize + offset_step * step) % tile_count;
            let start = tile_idx * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
            let end = (start + TRAINING_SAMPLE_CHUNK_BYTES_MAX).min(row.len());
            out.push(&row[start..end]);
            *bytes += end - start;
            added_any = true;
            if *bytes >= budget {
                break;
            }
        }
        if !added_any {
            break;
        }
        offset_step += 1;
    }
}

#[inline]
const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Maximum strided bitmap passes before falling back to one final sweep over unvisited valid bits.
const MAX_SPARSE_BITMAP_PASSES: usize = 8;
/// Cap on empty `b""` rows visited during block-wide strided estimation so blocks made of millions
/// of empty strings plus a rare blob stay `O(budget)` instead of scanning `O(N)`.
const ESTIMATE_EMPTY_VISIT_CAP: usize = 65_536;
/// Cap on empty `&[]` slices materialized into strided estimate vectors (`64 KiB` max `Vec<&[u8]>`).
const ESTIMATE_EMPTY_ROWS_CAP: usize = 4_096;

/// Result of block-wide strided estimation sampling (`Direct` or `PrefixDictionary`).
struct StridedRowSample<'a> {
    rows: Vec<&'a [u8]>,
    visited_valid: usize,
    visited_nonempty: usize,
    sampled_raw: usize,
    is_full: bool,
}

/// Result of block-wide strided `Stride8Prefix` estimation sampling.
struct StridedStride8Sample<'a> {
    eval: Stride8EvalSample<'a>,
    visited_valid: usize,
    visited_nonempty_residuals: usize,
    true_visited_raw: usize,
    residual_scale: f64,
    anchor_scale: f64,
    is_full: bool,
}

/// Visit valid rows of `rows` in block-wide `coprime_stride` order (or bitmap-guided multi-pass
/// order when `< 50%` valid) until `visit(row_index, row)` returns `true` (stop) or every valid
/// row has been visited. Returns `true` iff every valid row was visited without early stop.
fn visit_strided_valid_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    target_rows: usize,
    mut visit: impl FnMut(usize, &'a [u8]) -> bool,
) -> bool {
    let row_count = rows.len();
    if valid_count == 0 || row_count == 0 {
        return true;
    }
    if valid_count * 2 >= row_count {
        let stride = if valid_count <= target_rows {
            1
        } else {
            coprime_stride((row_count / target_rows).max(1))
        };
        let phase_step = (stride / 2).max(1);
        for pass in 0..stride {
            let phase = (pass * phase_step) % stride;
            let mut idx = phase;
            while idx < row_count {
                if let Some(row) = rows.row_opt(idx)
                    && visit(idx, row)
                {
                    return false;
                }
                idx += stride;
            }
        }
        return true;
    }
    if let Some(bm) = rows.validity_bitmap() {
        visit_sparse_bitmap_valid_rows(rows, bm, valid_count, target_rows, visit)
    } else {
        visit_sparse_scan_valid_rows(rows, valid_count, target_rows, visit)
    }
}

/// Sparse-NULL bitmap-guided visitor: runs up to [`MAX_SPARSE_BITMAP_PASSES`] evenly-strided
/// coprime phases across set bits using `count_ones()` whole-word skipping, then one fallback
/// sweep over any unvisited phases so rare non-empty blobs are never missed.
fn visit_sparse_bitmap_valid_rows<'a, R: RowSource<'a>>(
    rows: &R,
    bm: &[u8],
    valid_count: usize,
    target_rows: usize,
    mut visit: impl FnMut(usize, &'a [u8]) -> bool,
) -> bool {
    let row_count = rows.len();
    let stride = if valid_count <= target_rows {
        1
    } else {
        coprime_stride((valid_count / target_rows).max(1))
    };
    let phase_step = (stride / 2).max(1);
    let groups = row_count.div_ceil(CHUNK_ROWS);
    let strided_passes = stride.min(MAX_SPARSE_BITMAP_PASSES);
    let mut visited_phases = [0usize; MAX_SPARSE_BITMAP_PASSES];
    for (pass, phase_slot) in visited_phases.iter_mut().enumerate().take(strided_passes) {
        let phase = (pass * phase_step) % stride;
        *phase_slot = phase;
        let mut next_pick = phase;
        let mut valid_idx = 0usize;
        for g in 0..groups {
            let mut word = crate::util::bitmap::validity_word(Some(bm), g, row_count);
            let pop = word.count_ones() as usize;
            if valid_idx + pop <= next_pick {
                valid_idx += pop;
                continue;
            }
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                if valid_idx == next_pick {
                    next_pick += stride;
                    let idx = g * CHUNK_ROWS + bit;
                    if let Some(row) = rows.row_opt(idx)
                        && visit(idx, row)
                    {
                        return false;
                    }
                }
                valid_idx += 1;
            }
        }
    }
    if stride <= MAX_SPARSE_BITMAP_PASSES {
        return true;
    }
    let used_phases = &visited_phases[..strided_passes];
    let mut valid_idx = 0usize;
    for g in 0..groups {
        let mut word = crate::util::bitmap::validity_word(Some(bm), g, row_count);
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            if !used_phases.contains(&(valid_idx % stride)) {
                let idx = g * CHUNK_ROWS + bit;
                if let Some(row) = rows.row_opt(idx)
                    && visit(idx, row)
                {
                    return false;
                }
            }
            valid_idx += 1;
        }
    }
    true
}

/// Sparse-NULL fallback visitor for custom `RowSource`s without a packed validity bitmap:
/// deterministic Bresenham pass plus one fallback pass over skipped valid rows.
fn visit_sparse_scan_valid_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    target_rows: usize,
    mut visit: impl FnMut(usize, &'a [u8]) -> bool,
) -> bool {
    let row_count = rows.len();
    let step = target_rows.clamp(1, valid_count);
    let mut acc = valid_count - step;
    let mut skipped_any = false;
    for idx in 0..row_count {
        let Some(row) = rows.row_opt(idx) else {
            continue;
        };
        acc += step;
        if acc >= valid_count {
            acc -= valid_count;
            if visit(idx, row) {
                return false;
            }
        } else {
            skipped_any = true;
        }
    }
    if !skipped_any {
        return true;
    }
    acc = valid_count - step;
    for idx in 0..row_count {
        let Some(row) = rows.row_opt(idx) else {
            continue;
        };
        acc += step;
        if acc >= valid_count {
            acc -= valid_count;
        } else if visit(idx, row) {
            return false;
        }
    }
    true
}

/// Collect a block-wide `coprime_stride` sample of valid rows from `rows` up to `budget` bytes
/// (or every valid row verbatim when both `exact_total_raw` and `valid_count` fit within `budget`).
fn collect_strided_estimate_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    exact_total_raw: usize,
    budget: usize,
) -> StridedRowSample<'a> {
    let row_count = rows.len();
    if valid_count == 0 || exact_total_raw == 0 {
        return StridedRowSample {
            rows: Vec::new(),
            visited_valid: 0,
            visited_nonempty: 0,
            sampled_raw: 0,
            is_full: true,
        };
    }
    if exact_total_raw <= budget && valid_count <= budget {
        let mut out = Vec::with_capacity(valid_count);
        let mut bytes = 0usize;
        let mut nonempty = 0usize;
        for idx in 0..row_count {
            if let Some(row) = rows.row_opt(idx) {
                if !row.is_empty() {
                    nonempty += 1;
                }
                out.push(row);
                bytes += row.len();
            }
        }
        return StridedRowSample {
            rows: out,
            visited_valid: valid_count,
            visited_nonempty: nonempty,
            sampled_raw: bytes,
            is_full: true,
        };
    }

    let avg_len = exact_total_raw
        .div_ceil(valid_count)
        .clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let target_rows = budget.div_ceil(avg_len).clamp(1, valid_count);
    let mut out = Vec::with_capacity(target_rows.min(16_384) + 16);
    let mut long_rows: Vec<(&'a [u8], u32)> = Vec::new();
    let mut bytes = 0usize;
    let mut visited_valid = 0usize;
    let mut visited_nonempty = 0usize;
    let mut visited_empty = 0usize;
    let mut pushed_empty = 0usize;
    let visited_all_valid = visit_strided_valid_rows(rows, valid_count, target_rows, |idx, row| {
        visited_valid += 1;
        if row.is_empty() {
            visited_empty += 1;
            if pushed_empty < ESTIMATE_EMPTY_ROWS_CAP {
                out.push(row);
                pushed_empty += 1;
            }
            return visited_empty >= ESTIMATE_EMPTY_VISIT_CAP;
        }
        visited_nonempty += 1;
        bytes += push_initial_estimate_row(row, idx, true, &mut out, &mut long_rows);
        bytes >= budget
    });

    if bytes < budget && !long_rows.is_empty() {
        top_up_estimate_long_rows(&long_rows, budget, &mut bytes, &mut out);
    }
    StridedRowSample {
        rows: out,
        visited_valid,
        visited_nonempty,
        sampled_raw: bytes,
        is_full: visited_all_valid && bytes == exact_total_raw && visited_empty == pushed_empty,
    }
}

fn collect_prefix_residuals_full<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    strip: impl Fn(&'a [u8]) -> &'a [u8],
) -> StridedRowSample<'a> {
    let mut residuals = Vec::with_capacity(valid_count);
    let mut raw_bytes = 0usize;
    let mut nonempty = 0usize;
    for idx in 0..rows.len() {
        if let Some(row) = rows.row_opt(idx) {
            raw_bytes += row.len();
            let res = strip(row);
            if !res.is_empty() {
                nonempty += 1;
            }
            residuals.push(res);
        }
    }
    StridedRowSample {
        rows: residuals,
        visited_valid: valid_count,
        visited_nonempty: nonempty,
        sampled_raw: raw_bytes,
        is_full: true,
    }
}

/// Collect a block-wide `coprime_stride` sample of `PrefixDictionary`-stripped residuals from
/// `rows` until residual bytes reach `budget` (or scanned raw bytes reach `4 * budget`, keeping
/// heavily prefix-stripped blocks strictly `O(budget)`).
fn collect_strided_prefix_residuals<'a, R: RowSource<'a>>(
    rows: &R,
    sorted_prefixes: &[&[u8]],
    valid_count: usize,
    exact_total_raw: usize,
    budget: usize,
) -> StridedRowSample<'a> {
    if valid_count == 0 || exact_total_raw == 0 {
        return StridedRowSample {
            rows: Vec::new(),
            visited_valid: 0,
            visited_nonempty: 0,
            sampled_raw: 0,
            is_full: true,
        };
    }
    let buckets = prefix_first_byte_buckets(sorted_prefixes);
    let strip = |row: &'a [u8]| -> &'a [u8] {
        match encode_prefix_dictionary_match(row, sorted_prefixes, &buckets) {
            Some(prefix_idx) => &row[sorted_prefixes[prefix_idx].len()..],
            None => row,
        }
    };
    if exact_total_raw <= budget && valid_count <= budget {
        return collect_prefix_residuals_full(rows, valid_count, strip);
    }

    let raw_cap = budget * 4;
    let avg_len = exact_total_raw
        .div_ceil(valid_count)
        .clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    // Prefix stripping shrinks rows, so aim for 2x target_rows per pass to fill residual budget in
    // one coprime pass.
    let target_rows = (budget * 2).div_ceil(avg_len).clamp(1, valid_count);
    let mut residuals = Vec::with_capacity(target_rows.min(16_384) + 16);
    let mut long_res: Vec<(&'a [u8], u32)> = Vec::new();
    let mut raw_bytes = 0usize;
    let mut res_bytes = 0usize;
    let mut visited_valid = 0usize;
    let mut visited_nonempty = 0usize;
    let mut visited_empty = 0usize;
    let mut pushed_empty = 0usize;
    let visited_all = visit_strided_valid_rows(rows, valid_count, target_rows, |idx, row| {
        visited_valid += 1;
        let res = strip(row);
        if res.is_empty() {
            visited_empty += 1;
            raw_bytes += row.len();
            if pushed_empty < ESTIMATE_EMPTY_ROWS_CAP {
                residuals.push(res);
                pushed_empty += 1;
            }
            return raw_bytes >= raw_cap || visited_empty >= ESTIMATE_EMPTY_VISIT_CAP;
        }
        visited_nonempty += 1;
        let prefix_len = row.len() - res.len();
        let added = push_initial_estimate_row(res, idx, true, &mut residuals, &mut long_res);
        // Charge the prefix proportionally to the sampled fraction of `res` so long tiled
        // residuals preserve the exact `res_bytes / raw_bytes` ratio.
        raw_bytes += if res.len() == added {
            row.len()
        } else {
            added + (prefix_len * added) / res.len().max(1)
        };
        res_bytes += added;
        res_bytes >= budget || raw_bytes >= raw_cap
    });

    if res_bytes < budget && !long_res.is_empty() {
        let before = res_bytes;
        top_up_estimate_long_rows(&long_res, budget, &mut res_bytes, &mut residuals);
        raw_bytes += res_bytes - before;
    }
    StridedRowSample {
        rows: residuals,
        visited_valid,
        visited_nonempty,
        sampled_raw: raw_bytes,
        is_full: visited_all && raw_bytes == exact_total_raw && visited_empty == pushed_empty,
    }
}

/// Track a giant slice (`len > max_row_bytes`) partially tiled during `Stride8Prefix` estimation
/// so 1-group multi-MiB blocks can top up evenly-strided `512 B` tiles without duplicates.
struct GiantStride8Slice<'a> {
    slice: &'a [u8],
    init_tile: u32,
    tile_count: u32,
    step: u32,
    next_k: u32,
}

fn push_capped_stride8_slice<'a>(
    slice: &'a [u8],
    row_index: usize,
    max_row_bytes: usize,
    out: &mut Vec<&'a [u8]>,
    giants: &mut Vec<GiantStride8Slice<'a>>,
) -> usize {
    if slice.len() <= max_row_bytes {
        out.push(slice);
        return slice.len();
    }
    let tile_count = slice.len().div_ceil(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let tiles_to_take = (max_row_bytes / TRAINING_SAMPLE_CHUNK_BYTES_MAX).clamp(1, tile_count);
    let init_tile = row_index.wrapping_mul(7) % tile_count;
    let step = if tile_count <= 1 {
        1
    } else {
        let mut s = coprime_stride((tile_count / tiles_to_take).max(1)) % tile_count;
        while s == 0 || gcd_usize(s, tile_count) != 1 {
            s += 1;
            if s >= tile_count {
                s = 1;
            }
        }
        s
    };
    let mut added = 0usize;
    for k in 0..tiles_to_take {
        let tile_idx = (init_tile + k * step) % tile_count;
        let start = tile_idx * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        let end = (start + TRAINING_SAMPLE_CHUNK_BYTES_MAX).min(slice.len());
        out.push(&slice[start..end]);
        added += end - start;
    }
    if tiles_to_take < tile_count {
        giants.push(GiantStride8Slice {
            slice,
            init_tile: narrow(init_tile),
            tile_count: narrow(tile_count),
            step: narrow(step),
            next_k: narrow(tiles_to_take),
        });
    }
    added
}

fn top_up_giant_stride8_slices<'a>(
    giants: &mut [GiantStride8Slice<'a>],
    target_bytes: usize,
    bytes: &mut usize,
    out: &mut Vec<&'a [u8]>,
) {
    while *bytes < target_bytes {
        let mut added_any = false;
        for giant in giants.iter_mut() {
            if giant.next_k >= giant.tile_count {
                continue;
            }
            let tile_idx = ((giant.init_tile as usize)
                + (giant.next_k as usize) * (giant.step as usize))
                % (giant.tile_count as usize);
            giant.next_k += 1;
            let start = tile_idx * TRAINING_SAMPLE_CHUNK_BYTES_MAX;
            let end = (start + TRAINING_SAMPLE_CHUNK_BYTES_MAX).min(giant.slice.len());
            out.push(&giant.slice[start..end]);
            *bytes += end - start;
            added_any = true;
            if *bytes >= target_bytes {
                break;
            }
        }
        if !added_any {
            break;
        }
    }
}

/// Incremental builder for block-wide strided `Stride8Prefix` estimation with giant-row tiling.
struct Stride8SampleBuilder<'a> {
    anchors: Vec<&'a [u8]>,
    anchor_lens: Vec<u32>,
    prefix_lens: Vec<u32>,
    residuals: Vec<&'a [u8]>,
    giant_anchors: Vec<GiantStride8Slice<'a>>,
    giant_residuals: Vec<GiantStride8Slice<'a>>,
    true_visited_raw: u64,
    true_anchor_bytes: u64,
    true_res_bytes: u64,
    sampled_anchor_bytes: u64,
    sampled_res_bytes: u64,
    sampled_effective_raw: u64,
    visited_valid: u32,
    visited_nonempty_residuals: u32,
    empty_groups_visited: u32,
    max_row_bytes: u32,
}

impl<'a> Stride8SampleBuilder<'a> {
    fn new(cap: usize, max_row_bytes: usize) -> Self {
        Self {
            anchors: Vec::with_capacity(cap.div_ceil(STRIDE8_ROWS)),
            anchor_lens: Vec::with_capacity(cap.div_ceil(STRIDE8_ROWS)),
            prefix_lens: Vec::with_capacity(cap),
            residuals: Vec::with_capacity(cap),
            giant_anchors: Vec::new(),
            giant_residuals: Vec::new(),
            true_visited_raw: 0,
            true_anchor_bytes: 0,
            true_res_bytes: 0,
            sampled_anchor_bytes: 0,
            sampled_res_bytes: 0,
            sampled_effective_raw: 0,
            visited_valid: 0,
            visited_nonempty_residuals: 0,
            empty_groups_visited: 0,
            max_row_bytes: narrow(max_row_bytes),
        }
    }

    fn push_group<R: RowSource<'a>>(&mut self, rows: &R, start: usize, end: usize) {
        let max_row_bytes = self.max_row_bytes as usize;
        let mut group_rows: [Option<&'a [u8]>; STRIDE8_ROWS] = [None; STRIDE8_ROWS];
        let group_len = end - start;
        let mut anchor_slot: Option<(usize, &'a [u8])> = None;
        let mut group_raw = 0usize;
        for (i, slot) in group_rows.iter_mut().enumerate().take(group_len) {
            if let Some(row) = rows.row_opt(start + i) {
                *slot = Some(row);
                group_raw += row.len();
                self.visited_valid += 1;
                if anchor_slot.is_none() {
                    anchor_slot = Some((i, row));
                }
            }
        }
        self.true_visited_raw += group_raw as u64;
        let (anchor_idx, anchor) = match anchor_slot {
            Some((i, row)) => (Some(i), row),
            None => (None, &b""[..]),
        };
        self.anchor_lens.push(narrow(anchor.len()));
        self.true_anchor_bytes += anchor.len() as u64;
        let added_anchor = push_capped_stride8_slice(
            anchor,
            start,
            max_row_bytes,
            &mut self.anchors,
            &mut self.giant_anchors,
        );
        self.sampled_anchor_bytes += added_anchor as u64;

        let anchor_prefix_len = anchor.len().min(usize::from(u16::MAX));
        let anchor_cap = &anchor[..anchor_prefix_len];
        let mut group_sampled_raw = added_anchor;
        for (i, slot) in group_rows.iter().enumerate().take(group_len) {
            let Some(row) = *slot else {
                self.prefix_lens.push(0);
                continue;
            };
            let prefix_len = if anchor_idx == Some(i) {
                anchor_prefix_len
            } else {
                let row_cap = &row[..row.len().min(usize::from(u16::MAX))];
                lcp_len(anchor_cap, row_cap)
            };
            self.prefix_lens.push(narrow(prefix_len));
            let res = &row[prefix_len..];
            self.true_res_bytes += res.len() as u64;
            if !res.is_empty() {
                self.visited_nonempty_residuals += 1;
                let added_res = push_capped_stride8_slice(
                    res,
                    start + i,
                    max_row_bytes,
                    &mut self.residuals,
                    &mut self.giant_residuals,
                );
                self.sampled_res_bytes += added_res as u64;
                group_sampled_raw += added_res;
            } else if self.residuals.len() < ESTIMATE_EMPTY_ROWS_CAP {
                self.residuals.push(res);
            }
            group_sampled_raw += prefix_len.min(max_row_bytes);
        }
        self.sampled_effective_raw += group_sampled_raw as u64;
        if group_raw == 0 {
            self.empty_groups_visited += 1;
        }
    }

    fn budget_reached(&self, target_raw: usize, raw_cap: usize, empty_groups_cap: usize) -> bool {
        u64_to_usize(self.sampled_anchor_bytes + self.sampled_res_bytes) >= target_raw
            || u64_to_usize(self.sampled_effective_raw) >= raw_cap
            || (self.empty_groups_visited as usize) >= empty_groups_cap
    }

    fn top_up_giants(&mut self, target_raw: usize) {
        let mut sampled_anchor = u64_to_usize(self.sampled_anchor_bytes);
        let mut sampled_res = u64_to_usize(self.sampled_res_bytes);
        if sampled_anchor + sampled_res >= target_raw
            || (self.giant_anchors.is_empty() && self.giant_residuals.is_empty())
        {
            return;
        }
        let total_true_payload = self.true_anchor_bytes + self.true_res_bytes;
        let anchor_budget = if total_true_payload > 0 && !self.giant_anchors.is_empty() {
            f64_to_usize(
                ((target_raw as f64) * (self.true_anchor_bytes as f64)
                    / (total_true_payload as f64))
                    .round(),
            )
            .max(sampled_anchor)
        } else {
            sampled_anchor
        };
        if !self.giant_anchors.is_empty() {
            top_up_giant_stride8_slices(
                &mut self.giant_anchors,
                anchor_budget,
                &mut sampled_anchor,
                &mut self.anchors,
            );
        }
        let res_budget = target_raw.saturating_sub(sampled_anchor);
        if !self.giant_residuals.is_empty() && sampled_res < res_budget {
            top_up_giant_stride8_slices(
                &mut self.giant_residuals,
                res_budget,
                &mut sampled_res,
                &mut self.residuals,
            );
        }
        self.sampled_anchor_bytes = sampled_anchor as u64;
        self.sampled_res_bytes = sampled_res as u64;
    }

    fn finish(self, exact_total_raw: usize, visited_all: bool) -> StridedStride8Sample<'a> {
        let true_visited_raw = u64_to_usize(self.true_visited_raw);
        let untiled = self.sampled_anchor_bytes == self.true_anchor_bytes
            && self.sampled_res_bytes == self.true_res_bytes;
        let is_full = visited_all && true_visited_raw == exact_total_raw && untiled;
        let group_scale = if is_full || true_visited_raw == 0 {
            1.0
        } else {
            (exact_total_raw as f64) / (true_visited_raw as f64)
        };
        let residual_scale = if self.sampled_res_bytes > 0 {
            group_scale * (self.true_res_bytes as f64) / (self.sampled_res_bytes as f64)
        } else {
            1.0
        };
        let anchor_scale = if self.sampled_anchor_bytes > 0 {
            group_scale * (self.true_anchor_bytes as f64) / (self.sampled_anchor_bytes as f64)
        } else {
            1.0
        };
        StridedStride8Sample {
            eval: Stride8EvalSample {
                anchors: self.anchors,
                anchor_lens: self.anchor_lens,
                prefix_lens: self.prefix_lens,
                residuals: self.residuals,
                anchor_bytes: self.sampled_anchor_bytes,
            },
            visited_valid: self.visited_valid as usize,
            visited_nonempty_residuals: self.visited_nonempty_residuals as usize,
            true_visited_raw,
            residual_scale,
            anchor_scale,
            is_full,
        }
    }
}

fn collect_stride8_sample_full<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
) -> StridedStride8Sample<'a> {
    let row_count = rows.len();
    let mut slots = Vec::with_capacity(row_count);
    let mut raw_bytes = 0usize;
    for idx in 0..row_count {
        if let Some(row) = rows.row_opt(idx) {
            slots.push((true, row));
            raw_bytes += row.len();
        } else {
            slots.push((false, &[]));
        }
    }
    let eval = build_stride8_eval_sample(&slots, valid_count);
    let visited_nonempty_residuals = eval.residuals.iter().filter(|r| !r.is_empty()).count();
    StridedStride8Sample {
        eval,
        visited_valid: valid_count,
        visited_nonempty_residuals,
        true_visited_raw: raw_bytes,
        residual_scale: 1.0,
        anchor_scale: 1.0,
        is_full: true,
    }
}

/// Collect block-wide `coprime_stride` aligned 8-row groups from `rows` for `Stride8Prefix`
/// estimation until sampled anchor + residual bytes reach `1.5 * budget`. Giant rows are tiled to
/// keep `estimate()` strictly `O(budget)` while preserving exact `lcp_len`, `anchor_lens`, and
/// `prefix_lens`.
fn collect_strided_stride8_sample<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    exact_total_raw: usize,
    budget: usize,
) -> StridedStride8Sample<'a> {
    let row_count = rows.len();
    let total_groups = row_count.div_ceil(STRIDE8_ROWS);
    if total_groups == 0 || valid_count == 0 || exact_total_raw == 0 {
        return StridedStride8Sample {
            eval: Stride8EvalSample {
                anchors: Vec::new(),
                anchor_lens: Vec::new(),
                prefix_lens: Vec::new(),
                residuals: Vec::new(),
                anchor_bytes: 0,
            },
            visited_valid: 0,
            visited_nonempty_residuals: 0,
            true_visited_raw: 0,
            residual_scale: 1.0,
            anchor_scale: 1.0,
            is_full: true,
        };
    }
    if exact_total_raw <= budget && row_count <= budget {
        return collect_stride8_sample_full(rows, valid_count);
    }

    // Stride8 strips shared prefixes, so target ~1.5x raw budget to give residuals+anchors full
    // training volume, capping each row's sampled tiles so >= 8 groups fit in `target_raw`.
    let target_raw = budget + budget / 2;
    let raw_cap = target_raw * 4;
    let max_row_bytes = (target_raw / (8 * STRIDE8_ROWS)).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let avg_group_bytes = exact_total_raw
        .div_ceil(total_groups)
        .clamp(1, max_row_bytes * STRIDE8_ROWS);
    let target_groups = target_raw.div_ceil(avg_group_bytes).clamp(1, total_groups);
    let stride = if total_groups <= target_groups {
        1
    } else {
        coprime_stride((total_groups / target_groups).max(1))
    };
    let phase_step = (stride / 2).max(1);
    let bitmap = rows.validity_bitmap();
    let cap = (target_groups * STRIDE8_ROWS).min(32_768) + STRIDE8_ROWS;
    let empty_groups_cap = ESTIMATE_EMPTY_VISIT_CAP / STRIDE8_ROWS;
    let mut builder = Stride8SampleBuilder::new(cap, max_row_bytes);
    let mut visited_all = true;

    'passes: for pass in 0..stride {
        let phase = (pass * phase_step) % stride;
        let mut g = phase;
        while g < total_groups {
            // Skip all-null 8-row groups in O(1) when sparse NULLs are present.
            if let Some(bm) = bitmap
                && valid_count * 2 < row_count
                && bm.get(g).copied().unwrap_or(0) == 0
            {
                g += stride;
                continue;
            }
            let start = g * STRIDE8_ROWS;
            let end = (start + STRIDE8_ROWS).min(row_count);
            builder.push_group(rows, start, end);
            if builder.budget_reached(target_raw, raw_cap, empty_groups_cap) {
                visited_all = false;
                break 'passes;
            }
            g += stride;
        }
    }

    builder.top_up_giants(target_raw);
    builder.finish(exact_total_raw, visited_all)
}

impl ModeEstimate {
    const fn new(
        body_wire_bytes: u64,
        anchor_mode: AnchorMode,
        residual_mode: ResidualMode,
    ) -> Self {
        Self {
            body_wire_bytes,
            anchor_mode,
            residual_mode,
        }
    }
}

fn empty_mode_estimate(row_count: usize) -> ModeEstimate {
    let body = if row_count > 0 {
        wire_cost::estimate_indexed_packed_u32_range(row_count, 0..=0) as u64
    } else {
        0
    };
    ModeEstimate::new(body, AnchorMode::Direct, ResidualMode::Empty)
}

fn prefilter_whole_dictionary(
    sample: &AnchorSample<'_>,
    allow_whole_dictionary: bool,
) -> Result<Option<WholeDictionaryPrefilter>, ()> {
    if !allow_whole_dictionary {
        return Ok(None);
    }
    let total_raw_estimate = sample.estimated_total_raw_bytes();
    let prefilter = estimate_whole_dictionary_prefilter(sample);
    // Reject dictionaries predicted to exceed the emitter's `16 MiB` anchor-bytes abort cap before
    // paying for an `O(N)` HashMap build or underestimating via fast-path.
    if u64_to_usize(prefilter.unique_bytes_estimate) > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX {
        return Ok(None);
    }
    // Fast-path WholeDictionary only when the observed sample itself shows strong repetition
    // (`<= 50%` distinct valid rows) and the extrapolated dictionary is at most a quarter of
    // the raw bytes.
    let sample_repeats_strongly = sample.sampled_valid_count > 0
        && sample.unique_rows.len() * 2 <= sample.sampled_valid_count as usize;
    let dictionary_ram = u64_to_usize(prefilter.whole_dictionary_ram);
    if sample_repeats_strongly && dictionary_ram * 4 <= total_raw_estimate {
        return Err(());
    }
    Ok(
        select_anchor_mode_whole_dictionary_viable(sample, &prefilter, total_raw_estimate)
            .then_some(prefilter),
    )
}

fn build_anchor_candidates<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    whole_dictionary: Option<WholeDictionaryPrefilter>,
    mine_slice: &[&'a [u8]],
) -> AnchorCandidates<'a> {
    let allow_prefix = config.allow_prefix_framing();
    AnchorCandidates {
        whole_dictionary,
        stride8: allow_prefix && select_anchor_mode_stride8_viable(sample),
        prefix_dictionary: allow_prefix
            .then(|| mine_frequent_prefixes(mine_slice, sample.valid_count(), sample.row_count()))
            .flatten(),
    }
}

fn estimate_whole_dictionary_fast_path(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    prefilter: &WholeDictionaryPrefilter,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let eval_slots = &sample.sample_slots;
    let eval_valid = &sample.radix.rows;
    let eval_scale = (sample.valid_count() as f64) / (eval_valid.len().max(1) as f64);
    let context = MdlProbeContext {
        sample,
        eval_slots,
        eval_slice: eval_valid,
        active_slot_counts: None,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: 0,
        full_block_eval: false,
        small_block: false,
        want_estimate: true,
        config,
    };
    let wd_wire = estimate_whole_dictionary_wire(&context, prefilter, usize::MAX, false, scratch);
    ModeEstimate {
        body_wire_bytes: wd_wire as u64,
        anchor_mode: AnchorMode::WholeDictionary,
        residual_mode: ResidualMode::Empty,
    }
}

/// Keep WholeDictionary in the MDL tournament whenever deduplication OR front-coding could beat
/// Direct/Symbol (including high-NULL columns where WholeDictionary avoids dual `PackedU32`
/// arrays).
fn select_anchor_mode_whole_dictionary_viable(
    sample: &AnchorSample<'_>,
    prefilter: &WholeDictionaryPrefilter,
    total_raw_estimate: usize,
) -> bool {
    let row_count = sample.row_count();
    let distinct_estimate = u64_to_usize(prefilter.distinct_estimate);
    if u64_to_usize(prefilter.unique_bytes_estimate) > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX {
        return false;
    }
    // Deduplication needs repeats, both in the sample and in the extrapolated block.
    if sample.unique_rows.len() >= sample.sampled_slots as usize {
        return false;
    }
    if distinct_estimate >= row_count {
        return false;
    }
    // Then the dictionary must shrink the raw bytes to <= 65%, or each distinct value must
    // cover two rows on average.
    let dictionary_compact =
        u64_to_usize(prefilter.whole_dictionary_ram) * 100 <= total_raw_estimate * 65;
    dictionary_compact || distinct_estimate * 2 <= row_count
}

/// `Stride8Prefix` is viable when the sample's shared 8-row prefixes outweigh their prefix-length
/// and anchor-offset metadata.
fn select_anchor_mode_stride8_viable(sample: &AnchorSample<'_>) -> bool {
    let stride8_prefix_len_max = u32::from(sample.stride8_prefix_len_max);
    let stride8_sample_meta = wire_cost::estimate_indexed_packed_u32_range(
        sample.sampled_slots as usize,
        0..=stride8_prefix_len_max,
    ) + sample.stride8_groups as usize * 4;
    sample.stride8_non_anchor_lcp as usize > stride8_sample_meta
}

/// The anchor modes that passed [`select_anchor_mode`]'s pre-filters.
struct AnchorCandidates<'a> {
    /// `WholeDictionary` estimates, when it is viable.
    whole_dictionary: Option<WholeDictionaryPrefilter>,
    stride8: bool,
    /// Mined `PrefixDictionary` prefixes, when there are any worth framing.
    prefix_dictionary: Option<Vec<&'a [u8]>>,
}

impl AnchorCandidates<'_> {
    const fn any(&self) -> bool {
        self.whole_dictionary.is_some() || self.stride8 || self.prefix_dictionary.is_some()
    }
}

/// Build the MDL probe context over `eval_slice` and run the candidate tournament. A sample that
/// covers the whole non-null block probes with the block's own config, so the `Direct` symbol
/// table it trains can be reused by the encoder.
fn select_anchor_mode_evaluate<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    eval: EvalWindow<'_>,
    use_holdout: bool,
    candidates: AnchorCandidates<'a>,
    scratch: &mut EncodeScratch,
) -> (AnchorChoice<'a>, ModeEstimate) {
    let row_count = sample.row_count();
    let small_block = sample.estimated_total_raw_bytes() < SMALL_BLOCK_BYTES_MAX;
    assert!(
        !eval.valid.is_empty(),
        "the eval rows are the non-empty sample, or odd chunks of a >= 128-row holdout split"
    );
    let eval_scale = (sample.valid_count() as f64) / (eval.valid.len() as f64);
    let full_block_eval =
        !small_block && !use_holdout && !sample.has_nulls() && eval.valid.len() == row_count;
    let probe_config = if full_block_eval {
        *config
    } else {
        config.with_probe_limits(1024, 3)
    };
    let row_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &sample.slot_lens,
        row_count,
        sample.has_nulls(),
        sample.active_group_count(),
    );
    let context = MdlProbeContext {
        sample,
        eval_slots: eval.slots,
        eval_slice: eval.valid,
        active_slot_counts: None,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: row_lens_wire as u64,
        full_block_eval,
        small_block,
        want_estimate: false,
        config: &probe_config,
    };
    // Holdout split is strictly for `PrefixDictionary`; `Direct` always reuses the full
    // `sample.radix` (avoiding redundant re-sampling and small-sample bigram bias).
    select_anchor_mode_tournament(&context, candidates, Some(&sample.radix), scratch)
}

/// The smallest estimated wire size among `Direct` and the viable `candidates`. Prefix modes
/// must also clear [`CodecConfig::indirection_margin_percent`] over `Direct`.
fn select_anchor_mode_tournament<'a>(
    context: &MdlProbeContext<'_>,
    candidates: AnchorCandidates<'a>,
    direct_sample: Option<&RadixSample<'_>>,
    scratch: &mut EncodeScratch,
) -> (AnchorChoice<'a>, ModeEstimate) {
    let direct_estimate = estimate_framed_residuals_wire(
        context.eval_slice,
        &[],
        direct_sample,
        None,
        AnchorMode::Direct,
        context,
        scratch,
    );
    let direct_wire = u64_to_usize(context.row_lens_wire) + u64_to_usize(direct_estimate.wire_len);
    let direct_residual_mode = direct_estimate.mode;
    let direct_is_high_entropy_radix = direct_estimate.is_high_entropy_radix();
    let direct_trained = context
        .full_block_eval
        .then(|| direct_estimate.into_trained_symbol())
        .flatten();

    let mut best_framed = FramedChoice::Direct(direct_trained);
    let mut best_est =
        ModeEstimate::new(direct_wire as u64, AnchorMode::Direct, direct_residual_mode);
    let prefix_percent_max = if context.small_block {
        SMALL_BLOCK_PREFIX_FRAME_WIRE_PERCENT_MAX
    } else {
        100 - context.config.indirection_margin_percent()
    };
    let prefix_ceiling = (direct_wire * prefix_percent_max) / 100;

    let whole_dictionary_wire = candidates.whole_dictionary.map(|prefilter| {
        estimate_whole_dictionary_wire(
            context,
            &prefilter,
            direct_wire,
            direct_is_high_entropy_radix,
            scratch,
        )
    });

    if candidates.stride8 {
        let (wire, res_mode, trained) = estimate_stride8_wire(context, scratch);
        if wire <= prefix_ceiling && (wire as u64) < best_est.body_wire_bytes {
            best_est = ModeEstimate::new(wire as u64, AnchorMode::Stride8Prefix, res_mode);
            best_framed = FramedChoice::Stride8Prefix(trained);
        }
    }

    if let Some(prefixes) = candidates.prefix_dictionary {
        let (wire, res_mode, trained) =
            estimate_prefix_dictionary_wire(context, &prefixes, scratch);
        if wire <= prefix_ceiling && (wire as u64) < best_est.body_wire_bytes {
            best_est = ModeEstimate::new(wire as u64, AnchorMode::PrefixDictionary, res_mode);
            best_framed = FramedChoice::PrefixDictionary {
                prefixes,
                trained_symbol: trained,
            };
        }
    }

    if let Some(wd_wire) = whole_dictionary_wire
        && wd_wire < direct_wire
        && (wd_wire as u64) <= best_est.body_wire_bytes
    {
        let fallback = Some(best_framed);
        let est = ModeEstimate::new(
            wd_wire as u64,
            AnchorMode::WholeDictionary,
            ResidualMode::Empty,
        );
        return (AnchorChoice::WholeDictionary { fallback }, est);
    }

    (AnchorChoice::Framed(best_framed), best_est)
}

/// Rows sampled by [`collect_aligned_chunks`].
struct SampledChunks<'a> {
    /// Every sampled row as `(is_valid, bytes)`; NULL rows carry empty bytes. The sampled chunks
    /// are `slots.chunks(CHUNK_ROWS)`: every chunk but the last holds exactly `CHUNK_ROWS` rows.
    slots: Vec<(bool, &'a [u8])>,
    /// The valid rows of `slots`, in order.
    radix_rows: Vec<&'a [u8]>,
    /// Total 64-row groups in the population `slots` was drawn from (`nonzero_groups` when
    /// bitmap-guided on sparse-NULL blocks, else `row_count.div_ceil(CHUNK_ROWS)`).
    population_chunks: u32,
    /// Exact total raw bytes of the block when known in `O(1)`.
    exact_total_raw_bytes: Option<u32>,
}

/// Rows per contiguous sample chunk: matches `MINI_BLOCK_ROWS`, `PACKED_GROUP_SIZE`, and
/// `8 * STRIDE8_ROWS` 1:1 on the wire.
const CHUNK_ROWS: usize = 64;
/// Minimum stratified chunk count for `row_count > EXACT_SMALL_BLOCK_ROWS_MAX` (always even).
const CHUNKS_MIN: usize = 2;
/// Maximum stratified chunk count (`128 * 64 = 8192` rows, always even).
const CHUNKS_MAX: usize = 128;
/// Row-count threshold below which small blocks inspect every row (exact when `<= SAMPLE_BYTES_MAX`,
/// byte-capped tiled otherwise).
const EXACT_SMALL_BLOCK_ROWS_MAX: usize = 512;
/// Per-row byte cap for byte-mask scanning and tiled long-row inspection (`512 B`).
const TILE_BYTES: usize = 512;
/// Row length above which `Inspect` hashes/compares `(len, head, mid, tail)` instead of scanning
/// the full payload (e.g. `10 MiB` blobs).
const LONG_ROW_HASH_THRESHOLD: usize = 1024;
/// Slice length read from each of `(head, mid, tail)` for long-row hashing (`3 * 128 = 384 B <= TILE_BYTES`).
const LONG_ROW_HASH_SLICE: usize = 128;
/// Golden-ratio 64-bit multiplier for deterministic within-stratum jitter.
const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;

const _: () = assert!(
    CHUNK_ROWS == MINI_BLOCK_ROWS
        && CHUNK_ROWS == PACKED_GROUP_SIZE
        && CHUNK_ROWS.is_multiple_of(STRIDE8_ROWS)
);
const _: () = assert!(CHUNKS_MIN.is_multiple_of(2) && CHUNKS_MAX.is_multiple_of(2));
// Chunk ids, per-row chunk incidence counts, and length histograms are `u16`.
const _: () = assert!(CHUNKS_MAX <= u16::MAX as usize);
const _: () = assert!(CHUNK_ROWS * CHUNKS_MAX <= u16::MAX as usize);
const _: () = assert!(LONG_ROW_HASH_SLICE * 3 <= TILE_BYTES);
const _: () = assert!(LONG_ROW_HASH_SLICE * 3 <= LONG_ROW_HASH_THRESHOLD);

/// Fewest sample chunks for a holdout split (half mine prefixes, half score them).
const HOLDOUT_CHUNKS_MIN: u32 = 4;
/// Fewest valid sample rows for a holdout split, so each half is big enough to mine and score.
const HOLDOUT_ROWS_MIN: usize = 128;
/// Maximum number of odd chunks contributing to `eval_slots` (`<= 8 * 16 = 128` rows), keeping
/// MDL tournament probing `O(1)` even when large blocks sample up to `128` chunks for Chao2.
const HOLDOUT_EVAL_CHUNKS_MAX: usize = 8;
/// Rows each evaluation chunk adds to the holdout set while it holds fewer than
/// [`HOLDOUT_EVAL_BYTES_SOFT_MAX`] bytes, and [`HOLDOUT_EVAL_CHUNK_ROWS_LATE`] after that.
const HOLDOUT_EVAL_CHUNK_ROWS: usize = 32;
const HOLDOUT_EVAL_CHUNK_ROWS_LATE: usize = 16;
/// Evaluation bytes after which each later chunk adds fewer rows: every candidate mode trial-
/// encodes the evaluation rows, so long rows would make selection cost grow with row length.
const HOLDOUT_EVAL_BYTES_SOFT_MAX: usize = 6 * 1024;
/// Hard byte cap on `eval_slots` during holdout and non-holdout MDL probing (always keeping at
/// least one `STRIDE8_ROWS`-row group so alignment and estimates stay valid).
const HOLDOUT_EVAL_BYTES_MAX: usize = 32 * 1024;
/// Hard byte budget on `Inspect` (`128 KiB`, L2-resident).
const SAMPLE_BYTES_MAX: usize = 128 * 1024;
/// Blocks below this estimated uncompressed byte volume take the small-block budget tier: skip
/// multi-candidate MDL probing and cap symbol training rounds to 2.
pub(super) const SMALL_BLOCK_BYTES_MAX: usize = 16 * 1024;
const _: () = assert!(HOLDOUT_EVAL_CHUNK_ROWS.is_multiple_of(STRIDE8_ROWS));
const _: () = assert!(HOLDOUT_EVAL_CHUNK_ROWS_LATE.is_multiple_of(STRIDE8_ROWS));
/// Stricter prefix-frame threshold used in the small-block budget tier (where trial symbol
/// training is skipped, so raw prefix savings must clear 20% to outweigh symbol phrase folding).
const SMALL_BLOCK_PREFIX_FRAME_WIRE_PERCENT_MAX: usize = 80;

/// Integer `ceil(sqrt(n))`.
#[inline]
fn isqrt_ceil(n: usize) -> usize {
    let root = n.isqrt();
    if root * root < n { root + 1 } else { root }
}

/// Clamp `value` into `[lo, hi]` and round down to an even integer (preserving `>= lo`).
#[inline]
fn even_clamp(value: usize, lo: usize, hi: usize) -> usize {
    let hi_even = (hi & !1).max(lo);
    value.clamp(lo, hi_even) & !1
}

/// Smooth `sqrt(N)` chunk count capped to keep full 64-row chunks within [`SAMPLE_BYTES_MAX`].
pub(super) fn smooth_chunk_count(
    row_count: usize,
    valid_count: usize,
    total_raw_bytes: usize,
) -> usize {
    let avg_len = total_raw_bytes
        .div_ceil(valid_count.max(1))
        .clamp(1, TILE_BYTES);
    // When bitmap-guided (`valid_count * 2 < row_count`), sampling draws from valid-bearing
    // 64-row groups rather than all `row_count / 64` groups, so scale `sqrt` by `valid_count`
    // to avoid over-sampling sparse-NULL blocks while keeping `total_groups` as the block cap.
    let effective_rows = if valid_count * 2 < row_count {
        valid_count
    } else {
        row_count
    };
    // Floor at `8` chunks (512 rows) before applying `budget_chunks` so sampling is continuous
    // across `EXACT_SMALL_BLOCK_ROWS_MAX = 512` (no 4x drop at 512 -> 513), while `budget_chunks`
    // still scales smoothly down to `CHUNKS_MIN = 2` on long rows.
    let sqrt_chunks = isqrt_ceil(effective_rows)
        .div_ceil(16)
        .max(EXACT_SMALL_BLOCK_ROWS_MAX / CHUNK_ROWS);
    let budget_chunks = SAMPLE_BYTES_MAX / (CHUNK_ROWS * avg_len);
    let total_groups = row_count / CHUNK_ROWS;
    even_clamp(
        sqrt_chunks.min(budget_chunks),
        CHUNKS_MIN,
        CHUNKS_MAX.min(total_groups),
    )
}

/// Deterministic starting row of stratified chunk `k` (`0..c_eff`) in a block of `row_count` rows.
#[inline]
pub(super) fn stratified_chunk_start(row_count: usize, c_eff: usize, k: usize) -> usize {
    let total_groups = row_count / CHUNK_ROWS;
    let lo = (k * total_groups) / c_eff;
    let hi = ((k + 1) * total_groups) / c_eff;
    let width = hi - lo;
    let jitter = (((k as u64).wrapping_mul(GOLDEN_RATIO_64) >> 32) as usize) % width;
    (lo + jitter) * CHUNK_ROWS
}

/// Exact or `O(1)`-probed total uncompressed byte length of `rows`.
fn resolve_total_raw_bytes<'a, R: RowSource<'a>>(rows: &R) -> (usize, Option<u32>) {
    if let Some(exact) = rows.total_raw_bytes() {
        return (exact as usize, Some(exact));
    }
    let n = rows.len();
    if n <= EXACT_SMALL_BLOCK_ROWS_MAX {
        let mut sum = 0usize;
        for idx in 0..n {
            if let Some(row) = rows.row_opt(idx) {
                sum += row.len();
            }
        }
        return (sum, Some(narrow(sum)));
    }
    let probes = 16usize;
    let mut valid = 0usize;
    let mut bytes = 0usize;
    for k in 0..probes {
        let idx = (k * (n - 1)) / (probes - 1);
        if let Some(row) = rows.row_opt(idx) {
            valid += 1;
            bytes += row.len();
        }
    }
    let valid_count = n - rows.null_count();
    let avg = bytes.checked_div(valid).unwrap_or(0);
    (avg.saturating_mul(valid_count), None)
}

#[inline]
fn push_chunk_range<'a, R: RowSource<'a>>(
    rows: &R,
    start: usize,
    end: usize,
    slots: &mut Vec<(bool, &'a [u8])>,
    radix_rows: &mut Vec<&'a [u8]>,
) -> bool {
    let mut has_valid = false;
    for row_index in start..end {
        if let Some(row) = rows.row_opt(row_index) {
            has_valid = true;
            slots.push((true, row));
            radix_rows.push(row);
        } else {
            slots.push((false, &[]));
        }
    }
    has_valid
}

#[inline]
fn group_has_valid<'a, R: RowSource<'a>>(
    rows: &R,
    bitmap: Option<&[u8]>,
    group_idx: usize,
) -> bool {
    if bitmap.is_some() {
        return crate::util::bitmap::validity_word(bitmap, group_idx, rows.len()) != 0;
    }
    let start = group_idx * CHUNK_ROWS;
    (start..start + CHUNK_ROWS).any(|i| rows.row_opt(i).is_some())
}

/// Bitmap-guided sparse-NULL discovery: selects `min(c_eff, nonzero_groups)` uniformly across
/// valid-bearing 64-row mini-blocks so 99.9% clustered NULLs still hit 100% valid-bearing strata.
fn collect_bitmap_guided_chunks<'a, R: RowSource<'a>>(
    rows: &R,
    c_eff: usize,
    exact_total_raw_bytes: Option<u32>,
) -> SampledChunks<'a> {
    let row_count = rows.len();
    let total_groups = row_count / CHUNK_ROWS;
    let bitmap = rows.validity_bitmap();
    let mut nonzero_groups = 0usize;
    for g in 0..total_groups {
        if group_has_valid(rows, bitmap, g) {
            nonzero_groups += 1;
        }
    }
    if nonzero_groups == 0 {
        // Every valid row lies in the final partial `< 64`-row tail.
        let tail_start = total_groups * CHUNK_ROWS;
        let mut slots = Vec::with_capacity(row_count - tail_start);
        let mut radix_rows = Vec::with_capacity(row_count - tail_start);
        push_chunk_range(rows, tail_start, row_count, &mut slots, &mut radix_rows);
        return SampledChunks {
            slots,
            radix_rows,
            population_chunks: 1,
            exact_total_raw_bytes,
        };
    }
    let k_target = c_eff.min(nonzero_groups);
    let mut slots = Vec::with_capacity(k_target * CHUNK_ROWS);
    let mut radix_rows = Vec::with_capacity(k_target * CHUNK_ROWS);
    let mut seen_nonzero = 0usize;
    let mut picked = 0usize;
    let mut next_pick = 0usize;
    for g in 0..total_groups {
        if !group_has_valid(rows, bitmap, g) {
            continue;
        }
        if seen_nonzero == next_pick {
            let start = g * CHUNK_ROWS;
            push_chunk_range(rows, start, start + CHUNK_ROWS, &mut slots, &mut radix_rows);
            picked += 1;
            if picked >= k_target {
                break;
            }
            next_pick = (picked * nonzero_groups) / k_target;
        }
        seen_nonzero += 1;
    }
    SampledChunks {
        slots,
        radix_rows,
        population_chunks: narrow(nonzero_groups),
        exact_total_raw_bytes,
    }
}

/// Small-block inspect (`row_count <= 512`): full-block exact when `total_raw_bytes <= 128 KiB`,
/// or byte-capped tiled inspect (`<= 256` rows × `512 B` tile = `<= 128 KiB`) when long blobs
/// exceed `128 KiB`.
fn collect_small_block_chunks<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    exact_total_raw_bytes: Option<u32>,
) -> SampledChunks<'a> {
    let row_count = rows.len();
    let max_tiled_rows = SAMPLE_BYTES_MAX / TILE_BYTES;
    if total_raw_bytes <= SAMPLE_BYTES_MAX || row_count <= max_tiled_rows {
        let mut slots = Vec::with_capacity(row_count);
        let mut radix_rows = Vec::with_capacity(row_count);
        push_chunk_range(rows, 0, row_count, &mut slots, &mut radix_rows);
        return SampledChunks {
            slots,
            radix_rows,
            population_chunks: narrow(row_count.div_ceil(CHUNK_ROWS)),
            exact_total_raw_bytes,
        };
    }
    let chunks_to_take = max_tiled_rows / CHUNK_ROWS;
    if rows.has_nulls() {
        return collect_bitmap_guided_chunks(rows, chunks_to_take, exact_total_raw_bytes);
    }
    let total_groups = row_count / CHUNK_ROWS;
    let mut slots = Vec::with_capacity(chunks_to_take * CHUNK_ROWS);
    let mut radix_rows = Vec::with_capacity(chunks_to_take * CHUNK_ROWS);
    for k in 0..chunks_to_take {
        let g = (k * total_groups) / chunks_to_take;
        let start = g * CHUNK_ROWS;
        push_chunk_range(rows, start, start + CHUNK_ROWS, &mut slots, &mut radix_rows);
    }
    SampledChunks {
        slots,
        radix_rows,
        population_chunks: narrow(row_count.div_ceil(CHUNK_ROWS)),
        exact_total_raw_bytes,
    }
}

/// Collect unified `Inspect` chunks aligned to `CHUNK_ROWS = 64`:
/// - `N <= 512 && raw <= 128 KiB`: full-block exact.
/// - `N <= 512 && raw > 128 KiB`: byte-capped small-block tiled inspect.
/// - `N > 512`: smooth `sqrt(N)` jittered 64-row strata, switching to bitmap-guided sparse-NULL
///   discovery when `valid_count * 2 < N` or the blind pass hits `< c_eff / 2` valid-bearing strata.
fn collect_aligned_chunks<'a, R: RowSource<'a>>(rows: &R) -> SampledChunks<'a> {
    let row_count = rows.len();
    let valid_count = row_count - rows.null_count();
    let (total_raw_bytes, exact_total_raw_bytes) = resolve_total_raw_bytes(rows);

    if row_count <= EXACT_SMALL_BLOCK_ROWS_MAX {
        return collect_small_block_chunks(rows, total_raw_bytes, exact_total_raw_bytes);
    }
    if valid_count == 0 {
        let mut slots = Vec::with_capacity(CHUNK_ROWS);
        let mut radix_rows = Vec::new();
        push_chunk_range(rows, 0, CHUNK_ROWS, &mut slots, &mut radix_rows);
        return SampledChunks {
            slots,
            radix_rows,
            population_chunks: narrow(row_count.div_ceil(CHUNK_ROWS)),
            exact_total_raw_bytes,
        };
    }

    let c_eff = smooth_chunk_count(row_count, valid_count, total_raw_bytes);
    if valid_count * 2 < row_count {
        return collect_bitmap_guided_chunks(rows, c_eff, exact_total_raw_bytes);
    }

    let total_groups = row_count / CHUNK_ROWS;
    let mut slots = Vec::with_capacity(c_eff * CHUNK_ROWS);
    let mut radix_rows = Vec::with_capacity(c_eff * CHUNK_ROWS);
    let mut valid_bearing_chunks = 0usize;
    for k in 0..c_eff {
        let start = stratified_chunk_start(row_count, c_eff, k);
        if push_chunk_range(rows, start, start + CHUNK_ROWS, &mut slots, &mut radix_rows) {
            valid_bearing_chunks += 1;
        }
    }
    if rows.has_nulls() && valid_bearing_chunks * 2 < c_eff {
        return collect_bitmap_guided_chunks(rows, c_eff, exact_total_raw_bytes);
    }
    assert!(
        !slots.is_empty(),
        "encode_source encodes empty blocks before sampling, so there is at least one row"
    );
    SampledChunks {
        slots,
        radix_rows,
        population_chunks: narrow(total_groups),
        exact_total_raw_bytes,
    }
}

/// Cap non-holdout evaluation slots at [`HOLDOUT_EVAL_BYTES_MAX`] while keeping whole
/// `STRIDE8_ROWS`-slot groups (with NULL alignment preserved) and at least one valid row.
fn cap_eval_slots<'a, 'b>(slots: &'b [SampleSlot<'a>]) -> (&'b [SampleSlot<'a>], Vec<&'a [u8]>) {
    let mut bytes = 0usize;
    let mut kept = 0usize;
    let mut valid_rows = Vec::new();
    for group in slots.chunks(STRIDE8_ROWS) {
        if kept >= STRIDE8_ROWS && !valid_rows.is_empty() && bytes >= HOLDOUT_EVAL_BYTES_MAX {
            break;
        }
        for &(valid, row) in group {
            if valid {
                bytes += row.len();
                valid_rows.push(row);
            }
        }
        kept += group.len();
    }
    (&slots[..kept], valid_rows)
}

/// Hash/equality key for `Inspect` cardinality estimation: exact for rows `<= 1 KiB`, and
/// `O(1)` `(len, head, mid, tail)` (`<= 384 B`) for multi-KiB/MiB blobs so `Inspect` never hashes
/// 10 MiB payloads.
#[derive(Clone, Copy)]
struct SampleRowKey<'a>(&'a [u8]);

impl SampleRowKey<'_> {
    #[inline]
    fn long_slices(&self) -> (usize, &[u8], &[u8], &[u8]) {
        let len = self.0.len();
        let mid = (len - LONG_ROW_HASH_SLICE) / 2;
        (
            len,
            &self.0[..LONG_ROW_HASH_SLICE],
            &self.0[mid..mid + LONG_ROW_HASH_SLICE],
            &self.0[len - LONG_ROW_HASH_SLICE..],
        )
    }
}

impl PartialEq for SampleRowKey<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.0.len() != other.0.len() {
            return false;
        }
        if self.0.len() <= LONG_ROW_HASH_THRESHOLD {
            self.0 == other.0
        } else {
            self.long_slices() == other.long_slices()
        }
    }
}

impl Eq for SampleRowKey<'_> {}

impl Hash for SampleRowKey<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.0.len() <= LONG_ROW_HASH_THRESHOLD {
            self.0.hash(state);
        } else {
            let (len, head, mid, tail) = self.long_slices();
            len.hash(state);
            head.hash(state);
            mid.hash(state);
            tail.hash(state);
        }
    }
}

/// Running statistics [`collect_anchor_sample`] accumulates chunk by chunk.
///
/// Byte totals fit `u32`: they sum distinct rows of one block, which holds at most
/// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX) bytes.
struct AnchorSampleTally<'a> {
    byte_mask: [u64; 4],
    byte_mask_saturated: bool,
    length_histogram: [u16; 65],
    sampled_bytes: u32,
    /// Distinct row -> (last chunk id, chunk incidence count). Uses randomized SipHash and
    /// bounded `(len, head, mid, tail)` keys for rows `> 1 KiB`.
    unique_map: HashMap<SampleRowKey<'a>, (u16, u16)>,
    /// Distinct rows in first-seen order (never iterated from `unique_map`).
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    constant_chunks: u32,
    chunk_exception_rates: Vec<f32>,
    stride8_groups: u32,
    stride8_non_anchor_lcp: u32,
    stride8_prefix_len_max: u16,
}

/// Chunk-incidence counts of the distinct sample rows (Chao2 inputs).
struct ChunkIncidence {
    /// Rows seen in exactly one chunk.
    singleton_count: u32,
    /// Rows seen in exactly two chunks.
    doubleton_count: u32,
    /// Byte volume of the singleton rows.
    singleton_bytes: u32,
}

impl<'a> AnchorSampleTally<'a> {
    fn new(valid_capacity: usize, chunk_capacity: usize) -> Self {
        Self {
            byte_mask: [0; 4],
            byte_mask_saturated: false,
            length_histogram: [0; 65],
            sampled_bytes: 0,
            unique_map: HashMap::with_capacity(valid_capacity),
            unique_rows: Vec::with_capacity(valid_capacity),
            unique_bytes: 0,
            constant_chunks: 0,
            chunk_exception_rates: Vec::with_capacity(chunk_capacity),
            stride8_groups: 0,
            stride8_non_anchor_lcp: 0,
            stride8_prefix_len_max: 0,
        }
    }

    /// Add one sampled chunk (`chunk_id` is its position among the sampled chunks).
    fn add_chunk(&mut self, chunk: &[(bool, &'a [u8])], chunk_id: u16) {
        assert!(
            !chunk.is_empty(),
            "collect_aligned_chunks never emits an empty chunk"
        );
        let first_key = SampleRowKey(chunk[0].1);
        let mut all_same = true;
        // Boyer-Moore majority vote over all slots (NULL slots vote for `&[]`).
        let mut majority = first_key;
        let mut majority_balance = 0i32;
        for &(valid, row) in chunk {
            let key = SampleRowKey(row);
            if key != first_key {
                all_same = false;
            }
            if majority_balance == 0 {
                majority = key;
                majority_balance = 1;
            } else if key == majority {
                majority_balance += 1;
            } else {
                majority_balance -= 1;
            }
            if valid {
                self.add_valid_row(row, chunk_id);
            }
        }
        if all_same {
            self.constant_chunks += 1;
        } else {
            let exception_count = chunk
                .iter()
                .filter(|&&(_, r)| SampleRowKey(r) != majority)
                .count();
            self.chunk_exception_rates
                .push((exception_count as f32) / (chunk.len() as f32));
        }
        self.add_stride8_chunk(chunk);
    }

    /// Add one valid row of chunk `chunk_id` to the byte, length, and distinct-row tallies.
    fn add_valid_row(&mut self, row: &'a [u8], chunk_id: u16) {
        let row_len: u32 = narrow(row.len());
        self.sampled_bytes += row_len;
        RadixSample::record_row_telemetry(
            row,
            TILE_BYTES,
            RADIX64_DISTINCT_BYTES_MAX,
            &mut self.byte_mask,
            &mut self.byte_mask_saturated,
            &mut self.length_histogram,
        );
        let key = SampleRowKey(row);
        match self.unique_map.get_mut(&key) {
            Some(entry) => {
                if entry.0 != chunk_id {
                    entry.0 = chunk_id;
                    entry.1 += 1; // At most `CHUNKS_MAX` (128): cannot overflow `u16`.
                }
            }
            None => {
                self.unique_map.insert(key, (chunk_id, 1));
                self.unique_rows.push(row);
                self.unique_bytes += row_len;
            }
        }
    }

    /// Accumulate exact 8-row `Stride8Prefix` LCP telemetry for one aligned sample chunk.
    fn add_stride8_chunk(&mut self, chunk: &[(bool, &[u8])]) {
        for group in chunk.chunks(STRIDE8_ROWS) {
            self.stride8_groups += 1;
            let Some((_, anchor)) = group.iter().copied().find(|&(valid, _)| valid) else {
                continue;
            };
            // Stride8 prefix lengths are stored as `u16` (here and below). Clamping is lossless:
            // a shorter shared prefix is still a prefix, and the remaining bytes go to the
            // residual.
            let anchor_len: u16 = narrow(anchor.len().min(usize::from(u16::MAX)));
            self.stride8_prefix_len_max = self.stride8_prefix_len_max.max(anchor_len);
            let mut seen_anchor = false;
            for &(valid, row) in group {
                if !valid {
                    continue;
                }
                if !seen_anchor {
                    seen_anchor = true;
                    continue;
                }
                let anchor_cap = &anchor[..anchor.len().min(usize::from(u16::MAX))];
                let row_cap = &row[..row.len().min(usize::from(u16::MAX))];
                let prefix_len: u16 = narrow(lcp_len(anchor_cap, row_cap));
                self.stride8_non_anchor_lcp += u32::from(prefix_len);
                self.stride8_prefix_len_max = self.stride8_prefix_len_max.max(prefix_len);
            }
        }
    }

    /// Count the distinct rows seen in exactly one and exactly two chunks.
    fn incidence(&self) -> ChunkIncidence {
        let mut incidence = ChunkIncidence {
            singleton_count: 0,
            doubleton_count: 0,
            singleton_bytes: 0,
        };
        for &row in &self.unique_rows {
            let chunk_count = self.unique_map[&SampleRowKey(row)].1;
            assert!(
                chunk_count >= 1,
                "a distinct row was seen in at least one chunk"
            );
            if chunk_count == 1 {
                incidence.singleton_count += 1;
                incidence.singleton_bytes += narrow::<u32, _>(row.len());
            } else if chunk_count == 2 {
                incidence.doubleton_count += 1;
            } else {
                // Seen in three or more chunks: neither a singleton nor a doubleton.
            }
        }
        incidence
    }
}

/// Extrapolate full-block distinct value count and unique byte volume from chunk incidence counts
/// using Chao2 + Shen-Chao-Lin (2004) species accumulation.
///
/// Exact (`observed_unique`, `unique_bytes`) whenever the whole block was sampled
/// (`sampled_slots == row_count`), immune to local sorted-run clustering (tracks cross-chunk
/// incidence rather than raw row multiplicity), and naturally scales linearly when zero
/// cross-chunk repeats exist (`doubleton_count == 0`).
fn extrapolate_whole_dictionary_cardinality(sample: &AnchorSample<'_>) -> (usize, usize) {
    let row_count = sample.row_count();
    let valid_count = sample.valid_count();
    let observed_unique = sample.unique_rows.len();
    if sample.sampled_slots as usize >= row_count
        || sample.singleton_count == 0
        || sample.chunk_count >= sample.population_chunks
    {
        return (observed_unique, sample.unique_bytes as usize);
    }

    let distinct_max = valid_count.max(observed_unique);
    let sampled_chunks = sample.chunk_count as f64;
    let total_chunks = sample.population_chunks as f64;
    let remaining_chunks = (total_chunks - sampled_chunks).max(0.0);
    let singletons = sample.singleton_count as f64;
    let doubletons = sample.doubleton_count as f64;

    let new_estimate = if sample.doubleton_count == 0 {
        // Zero cross-chunk repeats (e.g. sorted or all-unique column): linear growth per chunk.
        (singletons / sampled_chunks) * remaining_chunks
    } else {
        // Do not clamp `unseen_upper_bound` to `distinct_max - observed_unique` before computing
        // `discovery_prob`: doing so forces `(1 - p)^remaining_chunks -> 1/e` on high-cardinality
        // blocks and artificially caps the estimate near `63.2% * N`. The final sum is clamped to
        // `distinct_max` below.
        let unseen_upper_bound = ((sampled_chunks - 1.0) / sampled_chunks)
            * (singletons * (singletons - 1.0))
            / (2.0 * (doubletons + 1.0));
        if unseen_upper_bound <= 0.0 {
            0.0
        } else {
            let discovery_prob =
                (singletons / (sampled_chunks * unseen_upper_bound)).clamp(0.0, 1.0);
            unseen_upper_bound * (1.0 - (1.0 - discovery_prob).powf(remaining_chunks))
        }
    };

    let distinct_estimate = f64_to_usize(
        ((observed_unique as f64) + new_estimate)
            .round()
            .clamp(observed_unique as f64, distinct_max as f64),
    );
    let clamped_new = (distinct_estimate - observed_unique) as f64;
    let singleton_len_average = (sample.singleton_bytes as f64) / singletons;
    let mut unique_bytes_estimate =
        sample.unique_bytes as usize + f64_to_usize((clamped_new * singleton_len_average).round());
    if let Some(exact_raw) = sample.exact_total_raw_bytes {
        unique_bytes_estimate = unique_bytes_estimate.min(exact_raw as usize);
    }
    (distinct_estimate, unique_bytes_estimate)
}

/// Symbol dictionary state carried out of [`estimate_framed_residuals_wire`] for anchor-payload
/// estimation and optional `full_block_eval` reuse.
enum ResidualSymbol {
    /// Residuals short-circuited on a high-entropy radix mode before symbol training.
    ShortCircuitedHighEntropy,
    /// Symbol training was not run (`Empty` residuals or `small_block`), or the trained table was
    /// empty.
    NotTrained,
    /// Materialized `full_block_eval` trained table.
    Trained(TrainedSymbol),
    /// Scratch-resident MDL probe result (no `SymbolTable` / `SymbolEncoder` allocated).
    Probed {
        table_wire_len: u32,
        anchor_payload_bytes: u64,
    },
}

/// Residual sample MDL estimate returned by [`estimate_framed_residuals_wire`].
struct ResidualEstimate {
    /// Estimated full-block residual wire bytes (block wire sizes can exceed 4 GiB).
    wire_len: u64,
    /// Winning Stage 2 residual mode for this estimate.
    mode: ResidualMode,
    symbol: ResidualSymbol,
}

impl ResidualEstimate {
    /// An estimate whose residuals carry no symbol table and did not short-circuit on high-entropy
    /// radix.
    const fn without_symbol(wire_len: u64, mode: ResidualMode) -> Self {
        Self {
            wire_len,
            mode,
            symbol: ResidualSymbol::NotTrained,
        }
    }

    /// An estimate that short-circuited on a high-entropy radix mode without symbol training.
    const fn high_entropy_radix(wire_len: u64, mode: ResidualMode) -> Self {
        Self {
            wire_len,
            mode,
            symbol: ResidualSymbol::ShortCircuitedHighEntropy,
        }
    }

    /// True iff the winning residual representation already pays for `symbol_table` on the wire.
    const fn pays_symbol_table(&self) -> bool {
        matches!(self.mode, ResidualMode::Symbol)
    }

    /// True when the estimate short-circuited on a high-entropy radix mode without symbol training.
    const fn is_high_entropy_radix(&self) -> bool {
        matches!(self.symbol, ResidualSymbol::ShortCircuitedHighEntropy)
    }

    fn into_trained_symbol(self) -> Option<TrainedSymbol> {
        match self.symbol {
            ResidualSymbol::Trained(trained) => Some(trained),
            ResidualSymbol::ShortCircuitedHighEntropy
            | ResidualSymbol::NotTrained
            | ResidualSymbol::Probed { .. } => None,
        }
    }
}

/// Estimate full-block residual wire bytes from a sample (`<= 512` rows) across `Radix4`,
/// `Radix64`, `Symbol`, and `Raw`, matching the serialized wire layout
/// byte-for-byte. Scales by `context.eval_scale` to `context.row_count` rows.
#[expect(
    clippy::too_many_arguments,
    reason = "internal radix probe updating running best wire size and mode"
)]
fn estimate_framed_radix_best(
    residual_rows: &[&[u8]],
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    total_sample_bytes: usize,
    row_count: usize,
    scale: f64,
    best_wire: &mut usize,
    best_mode: &mut ResidualMode,
) -> Option<(u64, ResidualMode)> {
    if let Some((wire_estimate, mode, high_entropy)) = estimate_framed_residuals_wire_radix4(
        residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        total_sample_bytes,
        row_count,
        scale,
    ) && wire_estimate < *best_wire
    {
        if high_entropy {
            return Some((wire_estimate as u64, mode));
        }
        *best_wire = wire_estimate;
        *best_mode = mode;
    }

    if let Some(Radix64Estimate {
        wire_len,
        high_entropy,
    }) = estimate_framed_residuals_wire_radix64(
        residual_rows,
        radix_sample,
        total_sample_bytes,
        row_count,
        scale,
    ) && u64_to_usize(wire_len) < *best_wire
    {
        if high_entropy {
            return Some((wire_len, ResidualMode::Radix64));
        }
        *best_wire = u64_to_usize(wire_len);
        *best_mode = ResidualMode::Radix64;
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal MDL residual wire estimator across radix, symbol, and raw modes"
)]
fn estimate_framed_residuals_wire(
    residual_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    precomputed_sample: Option<&RadixSample<'_>>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    anchor_mode: AnchorMode,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> ResidualEstimate {
    let scale = context.eval_scale;
    let total_sample_bytes: usize = residual_rows.iter().map(|row| row.len()).sum();
    if total_sample_bytes == 0 {
        return ResidualEstimate::without_symbol(0, ResidualMode::Empty);
    }

    let owned_sample;
    let radix_sample = match precomputed_sample {
        Some(sample) => sample,
        None => {
            owned_sample = RadixSample::from_source(&residual_rows);
            &owned_sample
        }
    };

    // 1. Raw baseline (exact `[7] RESIDUALS`: includes `4 * G` offsets for PrefixDictionary).
    let mut best_wire = wire_cost::raw_residual_wire_len(
        anchor_mode,
        context.row_count as usize,
        scale_bytes(total_sample_bytes, scale),
    );
    let mut best_mode = ResidualMode::Raw;

    // 2 & 3. Radix4 (`SkeletonNibble16` / `Nibble16`) and Radix64 (`Alphabet64`).
    if context.config.allow_radix()
        && let Some((fast_radix_wire, fast_radix_mode)) = estimate_framed_radix_best(
            residual_rows,
            radix_sample,
            radix4_entropy_fallback,
            total_sample_bytes,
            context.row_count as usize,
            scale,
            &mut best_wire,
            &mut best_mode,
        )
    {
        return ResidualEstimate::high_entropy_radix(fast_radix_wire, fast_radix_mode);
    }

    // 4. Symbol (`U8` / `U12` zero-escape dictionary + compact token offsets + payload), scaled to
    //    the estimated full-block residual volume so U8/U12 dictionary overhead amortizes fairly.
    //    Small blocks (`< SMALL_BLOCK_BYTES_MAX`) skip trial symbol training during anchor
    //    selection and compare raw/radix wire sizes directly, training once on the winning mode.
    if context.small_block {
        return ResidualEstimate::without_symbol(best_wire as u64, best_mode);
    }
    let (symbol_wire, symbol) = estimate_framed_residuals_wire_symbol_stage(
        residual_rows,
        extra_anchors,
        total_sample_bytes,
        anchor_mode,
        context,
        scratch,
    );
    if let Some(symbol_estimate) = symbol_wire
        && symbol_estimate < best_wire
    {
        best_wire = symbol_estimate;
        best_mode = ResidualMode::Symbol;
    }

    ResidualEstimate {
        wire_len: best_wire as u64,
        mode: best_mode,
        symbol,
    }
}

/// Evaluate the `Symbol` residual candidate via a materialized `full_block_eval`
/// table, or a scratch-resident probe when `!full_block_eval`.
fn estimate_framed_residuals_wire_symbol_stage(
    residual_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    total_sample_bytes: usize,
    anchor_mode: AnchorMode,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> (Option<usize>, ResidualSymbol) {
    let target_residual_bytes = scale_bytes(total_sample_bytes, context.eval_scale);
    if context.full_block_eval {
        let trained = select_symbol_table_scaled(
            &residual_rows,
            &extra_anchors,
            target_residual_bytes,
            context.config,
            scratch,
        );
        let wire = estimate_framed_residuals_wire_symbol(residual_rows, &trained, context, scratch);
        return (wire, ResidualSymbol::Trained(trained));
    }
    let probe_mode = if context.want_estimate && target_residual_bytes > total_sample_bytes {
        SymbolProbeMode::OutOfSample {
            anchors_subsampled: matches!(anchor_mode, AnchorMode::Stride8Prefix),
        }
    } else {
        SymbolProbeMode::InSample
    };
    let active_slot_counts = context.active_slot_counts.or_else(|| {
        (context.eval_slots.len() > residual_rows.len()).then(|| {
            let nonempty = residual_rows.iter().filter(|row| !row.is_empty()).count();
            (context.eval_slots.len(), nonempty)
        })
    });
    let Some(SymbolProbeResult {
        table_wire_len,
        has_multi_byte_phrases,
        residual_payload_bytes,
        residual_token_offsets,
        anchor_payload_bytes,
    }) = SymbolTable::probe_wire_sizes(
        &residual_rows,
        extra_anchors,
        target_residual_bytes,
        context.config,
        SymbolProbeTargets {
            rows: residual_rows,
            anchor_slices: extra_anchors,
            active_slot_counts,
            mode: probe_mode,
        },
        scratch,
    )
    else {
        return (None, ResidualSymbol::NotTrained);
    };
    if !has_multi_byte_phrases {
        return (None, ResidualSymbol::NotTrained);
    }
    let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled_with_nulls(
        &residual_token_offsets,
        context.row_count as usize,
        context.sample.has_nulls(),
        context.sample.active_group_count(),
    );
    let wire = wire_cost::symbol_residual_total_wire_len(
        table_wire_len as usize,
        scale_bytes(u64_to_usize(residual_payload_bytes), context.eval_scale),
        offsets_wire,
    );
    (
        Some(wire),
        ResidualSymbol::Probed {
            table_wire_len,
            anchor_payload_bytes,
        },
    )
}

/// Full-block wire estimate of the sample's `Radix4` residual, or `None` when the sample does
/// not fit `SkeletonNibble16` / `Nibble16`. Returns `(wire_estimate, mode, high_entropy)`.
fn estimate_framed_residuals_wire_radix4(
    residual_rows: &[&[u8]],
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    total_sample_bytes: usize,
    row_count: usize,
    scale: f64,
) -> Option<(usize, ResidualMode, bool)> {
    let (
        RadixWireCount {
            mode,
            meta_bytes,
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    ) = count_radix4_wire(
        &residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        total_sample_bytes,
    )?;
    Some((
        wire_cost::radix_residual_wire_len(
            row_count,
            meta_bytes as usize,
            scale_bytes(u64_to_usize(payload_bytes), scale),
            scale_bytes(u64_to_usize(exception_wire_bytes), scale),
        ),
        mode,
        high_entropy,
    ))
}

/// [`estimate_framed_residuals_wire_radix64`] result.
struct Radix64Estimate {
    /// Estimated full-block residual wire bytes (block wire sizes can exceed 4 GiB).
    wire_len: u64,
    /// The sample looks like high-entropy tokens, where `Radix64` skips `Symbol` training.
    high_entropy: bool,
}

/// Full-block wire estimate of the sample's `Radix64` residual, or `None` when the sample does
/// not fit `Alphabet64`.
fn estimate_framed_residuals_wire_radix64(
    residual_rows: &[&[u8]],
    radix_sample: &RadixSample<'_>,
    total_sample_bytes: usize,
    row_count: usize,
    scale: f64,
) -> Option<Radix64Estimate> {
    let candidate = discover_radix64_sample(radix_sample)?;
    let high_entropy = candidate.high_entropy;
    let RadixWireCount {
        meta_bytes,
        payload_bytes,
        exception_wire_bytes,
        ..
    } = count_radix64_wire(
        &residual_rows,
        total_sample_bytes,
        total_sample_bytes,
        candidate,
    )?;
    Some(Radix64Estimate {
        wire_len: wire_cost::radix_residual_wire_len(
            row_count,
            meta_bytes as usize,
            scale_bytes(u64_to_usize(payload_bytes), scale),
            scale_bytes(u64_to_usize(exception_wire_bytes), scale),
        ) as u64,
        high_entropy,
    })
}

/// Full-block wire estimate of the sample encoded with `trained`'s symbol table, or `None` when
/// the table is empty.
fn estimate_framed_residuals_wire_symbol(
    residual_rows: &[&[u8]],
    trained: &TrainedSymbol,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    let (symbol_table, encoder) = trained;
    if encoder.is_empty() || !symbol_table.has_multi_byte_phrases() {
        return None;
    }
    let mut token_offsets = Vec::with_capacity(residual_rows.len() + 1);
    encoder.count_rows_uniform(&residual_rows, scratch.short2_mut(), &mut token_offsets);
    let sample_payload = symbol_table.payload_byte_len(token_offsets[residual_rows.len()] as usize);
    let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled_with_nulls(
        &token_offsets,
        context.row_count as usize,
        context.sample.has_nulls(),
        context.sample.active_group_count(),
    );
    Some(wire_cost::symbol_residual_total_wire_len(
        symbol_table.wire_len(),
        scale_bytes(sample_payload, context.eval_scale),
        offsets_wire,
    ))
}

/// Estimate symbol-compressed wire bytes of an anchor payload (including any `SymbolTable`
/// overhead not already paid by the residual stream), scaled by `anchor_scale`.
///
/// Returns `None` when symbol compression is skipped or not viable (e.g. `small_block`,
/// `raw_full < COMPACT_ANCHOR_MIN_BYTES`, single-byte-only dictionary, or uncovered byte), so
/// callers never wrap raw bytes in `SymbolFlat` / `FrontCodedSymbol16` headers.
fn estimate_anchor_payload_wire(
    anchor_slices: &[&[u8]],
    raw_sample_bytes: usize,
    anchor_scale: f64,
    residual_estimate: &ResidualEstimate,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    if raw_sample_bytes == 0 || context.small_block {
        return None;
    }
    let raw_full = scale_bytes(raw_sample_bytes, anchor_scale);

    let (trained, symbol_table_extra) = match &residual_estimate.symbol {
        ResidualSymbol::Probed {
            table_wire_len,
            anchor_payload_bytes,
        } => {
            let extra = if residual_estimate.pays_symbol_table() {
                0
            } else {
                *table_wire_len as usize
            };
            return Some(extra + scale_bytes(u64_to_usize(*anchor_payload_bytes), anchor_scale));
        }
        ResidualSymbol::Trained(existing) => {
            let extra = if residual_estimate.pays_symbol_table() {
                0
            } else {
                existing.0.wire_len()
            };
            (existing, extra)
        }
        ResidualSymbol::ShortCircuitedHighEntropy | ResidualSymbol::NotTrained => {
            return estimate_anchor_payload_wire_standalone(
                anchor_slices,
                anchor_scale,
                raw_full,
                context.want_estimate,
                context.config,
                scratch,
            );
        }
    };

    encode_anchor_sample_with_choice(
        anchor_slices,
        anchor_scale,
        trained,
        symbol_table_extra,
        scratch,
    )
}

/// Standalone anchor-payload symbol wire estimate (used by `WholeDictionary` and radix-residual
/// framed modes where no residual symbol table exists). Returns `None` when no multi-byte symbol
/// table is viable.
fn estimate_anchor_payload_wire_standalone(
    anchor_slices: &[&[u8]],
    anchor_scale: f64,
    raw_full: usize,
    want_estimate: bool,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    if raw_full < COMPACT_ANCHOR_MIN_BYTES {
        return None;
    }
    let probe_mode = if want_estimate && anchor_scale > 1.0 {
        SymbolProbeMode::OutOfSample {
            anchors_subsampled: true,
        }
    } else {
        SymbolProbeMode::InSample
    };
    let SymbolProbeResult {
        table_wire_len,
        has_multi_byte_phrases,
        anchor_payload_bytes,
        ..
    } = SymbolTable::probe_wire_sizes(
        &anchor_slices,
        &[],
        raw_full,
        config,
        SymbolProbeTargets {
            rows: &[],
            anchor_slices,
            active_slot_counts: None,
            mode: probe_mode,
        },
        scratch,
    )?;
    if !has_multi_byte_phrases {
        return None;
    }
    Some(table_wire_len as usize + scale_bytes(u64_to_usize(anchor_payload_bytes), anchor_scale))
}

fn encode_anchor_sample_with_choice(
    anchor_slices: &[&[u8]],
    anchor_scale: f64,
    trained: &TrainedSymbol,
    symbol_table_extra: usize,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    let (symbol_table, encoder) = trained;
    if encoder.is_empty() || !symbol_table.has_multi_byte_phrases() {
        return None;
    }
    let mut token_count = 0usize;
    for &anchor in anchor_slices {
        if !encoder.covers_all_bytes(anchor) {
            return None;
        }
        if !anchor.is_empty() {
            token_count += encoder.count_slice_tokens(anchor, scratch.short2_mut());
        }
    }
    let compressed_len = symbol_table.payload_byte_len(token_count);
    Some(symbol_table_extra + scale_bytes(compressed_len, anchor_scale))
}

/// Shared MDL probe context passed to per-mode candidate estimators.
struct MdlProbeContext<'a> {
    sample: &'a AnchorSample<'a>,
    /// NULL-aligned evaluation slots (`(is_valid, bytes)`) preserving 8-row `Stride8` alignment.
    eval_slots: &'a [SampleSlot<'a>],
    /// Valid-only evaluation rows extracted from `eval_slots`.
    eval_slice: &'a [&'a [u8]],
    /// Optional `(active_slots, nonempty_rows)` override for strided estimation where NULLs or
    /// capped empty rows are tracked separately from `eval_slice`.
    active_slot_counts: Option<(usize, usize)>,
    row_count: u32,
    eval_scale: f64,
    /// Estimated full-block row-length wire bytes.
    row_lens_wire: u64,
    full_block_eval: bool,
    /// `true` for blocks below [`SMALL_BLOCK_BYTES_MAX`] that skip trial symbol training during
    /// anchor selection.
    small_block: bool,
    /// `true` when producing an external [`FrseEncoder::estimate`](crate::FrseEncoder::estimate)
    /// prediction rather than internal anchor-mode selection.
    want_estimate: bool,
    config: &'a CodecConfig,
}

/// Holdout split of NULL-aligned `CHUNK_ROWS`-row chunks: even chunks mine prefixes, odd chunks
/// score them while preserving 8-row `Stride8` alignment with NULLs intact.
struct HoldoutSplit<'a> {
    mine_rows: Vec<&'a [u8]>,
    eval_slots: Vec<SampleSlot<'a>>,
    eval_valid: Vec<&'a [u8]>,
}

/// Split the NULL-aligned sample slots into `CHUNK_ROWS`-row chunks: even chunks mine prefixes
/// (valid rows only), and odd chunks score them (preserving 8-row `Stride8` group alignment and
/// NULL slots), capped to [`HOLDOUT_EVAL_CHUNKS_MAX`] / [`HOLDOUT_EVAL_BYTES_MAX`].
fn split_holdout_chunks<'a>(slots: &[SampleSlot<'a>]) -> HoldoutSplit<'a> {
    let total_chunks = slots.len().div_ceil(CHUNK_ROWS);
    let odd_chunks = total_chunks / 2;
    let odd_stride = (odd_chunks / HOLDOUT_EVAL_CHUNKS_MAX).max(1);
    let mut mine_rows = Vec::with_capacity(slots.len() / 2);
    let eval_cap = 6 * HOLDOUT_EVAL_CHUNK_ROWS;
    let mut eval_slots = Vec::with_capacity(eval_cap);
    let mut eval_valid = Vec::with_capacity(eval_cap);
    let mut eval_bytes = 0usize;
    let mut eval_chunks_taken = 0usize;
    for (chunk_index, chunk) in slots.chunks(CHUNK_ROWS).enumerate() {
        if chunk_index % 2 == 0 {
            for &(valid, row) in chunk {
                if valid {
                    mine_rows.push(row);
                }
            }
        } else {
            let odd_index = chunk_index / 2;
            if odd_index % odd_stride != 0 || eval_chunks_taken >= HOLDOUT_EVAL_CHUNKS_MAX {
                continue;
            }
            if eval_chunks_taken > 0 && eval_bytes >= HOLDOUT_EVAL_BYTES_MAX {
                continue;
            }
            let take = if eval_bytes >= HOLDOUT_EVAL_BYTES_SOFT_MAX {
                HOLDOUT_EVAL_CHUNK_ROWS_LATE.min(chunk.len())
            } else {
                HOLDOUT_EVAL_CHUNK_ROWS.min(chunk.len())
            };
            let mut added_in_chunk = 0usize;
            for group in chunk[..take].chunks(STRIDE8_ROWS) {
                if added_in_chunk >= STRIDE8_ROWS && eval_bytes >= HOLDOUT_EVAL_BYTES_MAX {
                    break;
                }
                for &(valid, row) in group {
                    eval_slots.push((valid, row));
                    if valid {
                        eval_bytes += row.len();
                        eval_valid.push(row);
                    }
                }
                added_in_chunk += group.len();
            }
            eval_chunks_taken += 1;
        }
    }
    HoldoutSplit {
        mine_rows,
        eval_slots,
        eval_valid,
    }
}

fn estimate_whole_dictionary_wire(
    context: &MdlProbeContext<'_>,
    prefilter: &WholeDictionaryPrefilter,
    direct_wire: usize,
    direct_is_high_entropy_radix: bool,
    scratch: &mut EncodeScratch,
) -> usize {
    let distinct_estimate = u64_to_usize(prefilter.distinct_estimate);
    let unique_bytes_estimate = u64_to_usize(prefilter.unique_bytes_estimate);
    let mini_ids_wire = u64_to_usize(prefilter.mini_ids_wire);
    if mini_ids_wire >= direct_wire {
        return usize::MAX;
    }

    let flat_wire = wire_cost::flat_anchors_wire_len(distinct_estimate, unique_bytes_estimate);
    if unique_bytes_estimate < COMPACT_ANCHOR_MIN_BYTES
        || distinct_estimate < COMPACT_WHOLE_DICT_MIN_ENTRIES
    {
        return flat_wire + mini_ids_wire;
    }

    // Sort the unique sample (`<= 512` refs) to conservatively estimate front-coding LCP savings
    // (sample LCP is a lower bound on full-dictionary LCP since denser dictionaries share longer
    // adjacent prefixes).
    let mut sorted_unique = context.sample.unique_rows.clone();
    sorted_unique.sort_unstable();
    let sample_distinct = sorted_unique.len();
    assert!(
        distinct_estimate >= sample_distinct,
        "the cardinality estimate is clamped to at least the observed distinct count"
    );
    let sample_lcps: Vec<u32> = sorted_unique
        .windows(2)
        .map(|pair| narrow(lcp_len(pair[0], pair[1])))
        .collect();
    let sample_total_lcp: usize = sample_lcps.iter().map(|&lcp| lcp as usize).sum();
    // Each non-leader delta in FrontCoded16 pays ~2 varint bytes (shared_prefix + suffix_len).
    let sample_fc_varint_overhead = sample_distinct * 2;
    let use_front_coding = sample_distinct >= 2
        && sample_total_lcp > sample_fc_varint_overhead * FRONT_CODING_SAVING_RATIO_MIN;

    // When `Direct` already short-circuited on high-entropy Radix, rows do not front-code, and
    // valid values have negligible deduplication (`>= 95%` distinct), `Symbol` cannot beat
    // `Direct`'s high-entropy Radix on un-deduplicated rows—skip symbol probing.
    if !use_front_coding
        && direct_is_high_entropy_radix
        && context.sample.unique_rows.len() * 100
            >= (context.sample.sampled_valid_count as usize) * 95
    {
        return flat_wire + mini_ids_wire;
    }

    let compact_anchor_wire = estimate_whole_dictionary_compact_anchor_wire(
        context,
        &sorted_unique,
        use_front_coding.then_some((sample_lcps.as_slice(), sample_total_lcp)),
        distinct_estimate,
        unique_bytes_estimate,
        scratch,
    );
    flat_wire.min(compact_anchor_wire) + mini_ids_wire
}

fn estimate_whole_dictionary_compact_anchor_wire(
    context: &MdlProbeContext<'_>,
    sorted_unique: &[&[u8]],
    front_coding: Option<(&[u32], usize)>,
    distinct_estimate: usize,
    unique_bytes_estimate: usize,
    scratch: &mut EncodeScratch,
) -> usize {
    let empty_residual = ResidualEstimate::without_symbol(0, ResidualMode::Empty);
    let (probe_rows, probe_bytes) =
        estimate_whole_dictionary_wire_probe(sorted_unique, front_coding.map(|(lcps, _)| lcps));
    let target_payload_bytes = match front_coding {
        Some((_, sample_total_lcp)) => {
            estimate_whole_dictionary_wire_suffix_bytes(
                context.sample,
                sample_total_lcp,
                unique_bytes_estimate,
            ) + distinct_estimate * 2
        }
        None => unique_bytes_estimate,
    };

    let payload_scale = if probe_bytes > 0 {
        (target_payload_bytes as f64) / (probe_bytes as f64)
    } else {
        1.0
    };
    let anchor_payload_wire = estimate_anchor_payload_wire(
        &probe_rows,
        probe_bytes,
        payload_scale,
        &empty_residual,
        context,
        scratch,
    );
    if front_coding.is_some() {
        let fc = wire_cost::front_coded16_anchors_wire_len(distinct_estimate, target_payload_bytes);
        let fc_sym = if context.config.allow_front_coded_symbol16()
            && let Some(payload_wire) = anchor_payload_wire
        {
            wire_cost::front_coded_symbol16_anchors_wire_len(distinct_estimate, payload_wire)
        } else {
            usize::MAX
        };
        fc.min(fc_sym)
    } else if let Some(payload_wire) = anchor_payload_wire {
        let sample_anchor_lens: Vec<u32> = sorted_unique
            .iter()
            .map(|anchor| narrow(anchor.len()))
            .collect();
        let tok_counts_est = wire_cost::estimate_indexed_packed_u32_slice_scaled(
            &sample_anchor_lens,
            distinct_estimate,
        );
        wire_cost::symbol_flat_anchors_wire_len(tok_counts_est, payload_wire)
    } else {
        usize::MAX
    }
}

/// Probe rows for the anchor payload estimate: about 128 evenly strided rows of `sorted_unique`
/// (stopping at 8 KiB), with their byte total. With `sample_lcps` (front coding), each row after
/// the first is probed as its suffix past the LCP with the previous row.
fn estimate_whole_dictionary_wire_probe<'a>(
    sorted_unique: &[&'a [u8]],
    sample_lcps: Option<&[u32]>,
) -> (Vec<&'a [u8]>, usize) {
    if let Some(lcps) = sample_lcps {
        assert_eq!(
            lcps.len() + 1,
            sorted_unique.len(),
            "one LCP per adjacent pair of sorted rows"
        );
    }
    // Probe about 128 rows; with fewer distinct rows, take every row (stride 1).
    let stride = (sorted_unique.len() / 128).max(1);
    let mut probe_rows = Vec::with_capacity(sorted_unique.len().min(128));
    let mut probe_bytes = 0usize;
    for index in (0..sorted_unique.len()).step_by(stride) {
        let shared = match sample_lcps {
            Some(lcps) if index > 0 => lcps[index - 1] as usize,
            _ => 0,
        };
        let row = &sorted_unique[index][shared..];
        probe_rows.push(row);
        probe_bytes += row.len();
        if probe_rows.len() >= 128 || probe_bytes >= 8 * 1024 {
            break;
        }
    }
    (probe_rows, probe_bytes)
}

/// Full-dictionary front-coded suffix bytes: `unique_bytes_estimate` scaled by the sample's
/// suffix fraction (`1 - sample_total_lcp / unique_bytes`).
fn estimate_whole_dictionary_wire_suffix_bytes(
    sample: &AnchorSample<'_>,
    sample_total_lcp: usize,
    unique_bytes_estimate: usize,
) -> usize {
    assert!(
        sample_total_lcp <= sample.unique_bytes as usize,
        "each adjacent LCP is at most its row's length, and unique_bytes sums those lengths"
    );
    if sample.unique_bytes == 0 {
        return 0;
    }
    let sample_suffix_bytes = sample.unique_bytes as usize - sample_total_lcp;
    f64_to_usize(
        (((unique_bytes_estimate as f64) * (sample_suffix_bytes as f64))
            / (sample.unique_bytes as f64))
            .round(),
    )
}

/// Anchors, prefix lengths, and valid-only residuals extracted from `eval_slots` in 8-row groups.
struct Stride8EvalSample<'a> {
    anchors: Vec<&'a [u8]>,
    anchor_lens: Vec<u32>,
    prefix_lens: Vec<u32>,
    residuals: Vec<&'a [u8]>,
    anchor_bytes: u64,
}

fn build_stride8_eval_sample<'a>(
    eval_slots: &[SampleSlot<'a>],
    valid_capacity: usize,
) -> Stride8EvalSample<'a> {
    let slot_len = eval_slots.len();
    let mut anchors: Vec<&'a [u8]> = Vec::with_capacity(slot_len.div_ceil(STRIDE8_ROWS));
    let mut anchor_lens: Vec<u32> = Vec::with_capacity(slot_len.div_ceil(STRIDE8_ROWS));
    let mut prefix_lens: Vec<u32> = Vec::with_capacity(slot_len);
    let mut residuals: Vec<&'a [u8]> = Vec::with_capacity(valid_capacity);
    let mut anchor_bytes = 0usize;

    for group in eval_slots.chunks(STRIDE8_ROWS) {
        let (anchor_idx, anchor) = match group
            .iter()
            .enumerate()
            .find_map(|(i, &(valid, row))| valid.then_some((i, row)))
        {
            Some((i, row)) => (Some(i), row),
            None => (None, &b""[..]),
        };
        anchors.push(anchor);
        anchor_lens.push(narrow(anchor.len()));
        anchor_bytes += anchor.len();
        let anchor_prefix_len = anchor.len().min(usize::from(u16::MAX));
        let anchor_cap = &anchor[..anchor_prefix_len];
        for (i, &(valid, row)) in group.iter().enumerate() {
            if !valid {
                prefix_lens.push(0);
                continue;
            }
            if anchor_idx == Some(i) {
                prefix_lens.push(narrow(anchor_prefix_len));
                residuals.push(&anchor[anchor_prefix_len..]);
            } else {
                let row_cap = &row[..row.len().min(usize::from(u16::MAX))];
                let prefix_len = lcp_len(anchor_cap, row_cap);
                prefix_lens.push(narrow(prefix_len));
                residuals.push(&row[prefix_len..]);
            }
        }
    }
    Stride8EvalSample {
        anchors,
        anchor_lens,
        prefix_lens,
        residuals,
        anchor_bytes: narrow(anchor_bytes),
    }
}

fn estimate_stride8_wire(
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let eval = build_stride8_eval_sample(context.eval_slots, context.eval_slice.len());
    estimate_stride8_wire_from_sample(context, eval, None, scratch)
}

fn estimate_stride8_wire_from_sample(
    context: &MdlProbeContext<'_>,
    eval: Stride8EvalSample<'_>,
    anchor_scale_override: Option<f64>,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let Stride8EvalSample {
        anchors,
        anchor_lens,
        prefix_lens,
        residuals,
        anchor_bytes,
    } = eval;
    let anchor_bytes = u64_to_usize(anchor_bytes);

    // Discover `Radix4` on the actual stripped `residuals` (matching `page/encode.rs`) so
    // unstripped row lengths never trigger a bogus `SkeletonNibble16` template. Only reuse
    // `sample.radix` as a `Nibble16` bigram-entropy fallback when stripped residuals have too few
    // bigrams.
    let stride8_entropy_fallback =
        (context.sample.radix.distinct_bytes <= 16).then_some(&context.sample.radix);
    let residual_estimate = estimate_framed_residuals_wire(
        &residuals,
        &anchors,
        None,
        stride8_entropy_fallback,
        AnchorMode::Stride8Prefix,
        context,
        scratch,
    );
    let full_anchor_count = (context.row_count as usize).div_ceil(STRIDE8_ROWS);
    let active_anchor_count = context
        .sample
        .active_group_count()
        .saturating_mul(CHUNK_ROWS / STRIDE8_ROWS)
        .min(full_anchor_count);
    let anchor_scale = anchor_scale_override
        .unwrap_or_else(|| (active_anchor_count as f64) / (anchors.len().max(1) as f64));
    let raw_anchor_full = scale_bytes(anchor_bytes, anchor_scale);
    let flat_anchor_wire = wire_cost::flat_anchors_wire_len(full_anchor_count, raw_anchor_full);
    let anchor_table_wire = if raw_anchor_full >= COMPACT_ANCHOR_MIN_BYTES
        && let Some(anchor_payload_wire) = estimate_anchor_payload_wire(
            &anchors,
            anchor_bytes,
            anchor_scale,
            &residual_estimate,
            context,
            scratch,
        ) {
        let active_anchor_groups = active_anchor_count.div_ceil(PACKED_GROUP_SIZE);
        let tok_counts_est = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &anchor_lens,
            full_anchor_count,
            context.sample.has_nulls(),
            active_anchor_groups,
        );
        flat_anchor_wire.min(wire_cost::symbol_flat_anchors_wire_len(
            tok_counts_est,
            anchor_payload_wire,
        ))
    } else {
        flat_anchor_wire
    };
    let prefix_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &prefix_lens,
        context.row_count as usize,
        context.sample.has_nulls(),
        context.sample.active_group_count(),
    );
    let wire = u64_to_usize(context.row_lens_wire)
        + prefix_lens_wire
        + anchor_table_wire
        + u64_to_usize(residual_estimate.wire_len);
    let residual_mode = residual_estimate.mode;
    let trained = if context.full_block_eval {
        residual_estimate.into_trained_symbol()
    } else {
        None
    };
    (wire, residual_mode, trained)
}

fn estimate_prefix_dictionary_wire(
    context: &MdlProbeContext<'_>,
    prefixes: &[&[u8]],
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let mut residuals: Vec<&[u8]> = Vec::with_capacity(context.eval_slice.len());
    for &row in context.eval_slice {
        let index = prefixes.partition_point(|&prefix| prefix <= row);
        if index > 0 && row.starts_with(prefixes[index - 1]) {
            residuals.push(&row[prefixes[index - 1].len()..]);
        } else {
            residuals.push(row);
        }
    }
    let prefix_dictionary_raw_bytes: usize = prefixes.iter().map(|prefix| prefix.len()).sum();

    // `PrefixDictionary` always emits flat anchors (never symbol-compressed), so pass `&[]`
    // rather than `prefixes` to avoid training on phantom anchor bytes.
    let residual_estimate = estimate_framed_residuals_wire(
        &residuals,
        &[],
        None,
        None,
        AnchorMode::PrefixDictionary,
        context,
        scratch,
    );
    let anchor_table_wire =
        wire_cost::flat_anchors_wire_len(prefixes.len() + 1, prefix_dictionary_raw_bytes);
    let wire = u64_to_usize(context.row_lens_wire)
        + context.row_count as usize
        + anchor_table_wire
        + u64_to_usize(residual_estimate.wire_len);
    let residual_mode = residual_estimate.mode;
    let trained = if context.full_block_eval {
        residual_estimate.into_trained_symbol()
    } else {
        None
    };
    (wire, residual_mode, trained)
}

/// Extrapolated `WholeDictionary` size estimates for the encode-time pre-filters.
#[derive(Clone, Copy)]
struct WholeDictionaryPrefilter {
    /// Distinct values, counting the empty anchor NULL rows map to.
    distinct_estimate: u64,
    unique_bytes_estimate: u64,
    mini_ids_wire: u64,
    /// Decoded dictionary bytes plus mini-block id wire bytes.
    whole_dictionary_ram: u64,
}

fn estimate_whole_dictionary_prefilter(sample: &AnchorSample<'_>) -> WholeDictionaryPrefilter {
    let row_count = sample.row_count();
    let (distinct_raw_estimate, unique_bytes_estimate) =
        extrapolate_whole_dictionary_cardinality(sample);
    let distinct_estimate = distinct_raw_estimate + usize::from(sample.has_nulls());
    // When bitmap-guided on sparse-NULL blocks, every inactive all-NULL 64-row group is a
    // constant group (`0` packed payload bytes in `MiniBlockIds`).
    let total_groups = row_count.div_ceil(CHUNK_ROWS);
    let active_groups = sample.active_group_count();
    let inactive_groups = total_groups - active_groups;
    let sampled_const_frac = (sample.constant_chunks as f64) / (sample.chunk_count.max(1) as f64);
    let constant_fraction = if total_groups == 0 {
        1.0
    } else {
        ((inactive_groups as f64) + (active_groups as f64) * sampled_const_frac)
            / (total_groups as f64)
    };
    let bit_width = if distinct_estimate <= 1 {
        0usize
    } else {
        (distinct_estimate - 1).ilog2() as usize + 1
    };
    let mini_ids_wire = wire_cost::estimate_mini_block_ids_wire(
        row_count,
        bit_width,
        constant_fraction,
        &sample.chunk_exception_rates,
    );
    WholeDictionaryPrefilter {
        distinct_estimate: narrow(distinct_estimate),
        unique_bytes_estimate: narrow(unique_bytes_estimate),
        mini_ids_wire: narrow(mini_ids_wire),
        whole_dictionary_ram: narrow(unique_bytes_estimate + mini_ids_wire),
    }
}

/// Shortest prefix [`mine_frequent_prefixes`] keeps.
const MINED_PREFIX_LEN_MIN: usize = 12;
/// Longest prefix the LCP-interval scan mines: deeper shared runs mine their first 256 bytes.
/// Rows that share more than that are mostly repeats, which `WholeDictionary` handles, and the cap
/// keeps a few long rows from filling the prefix table with near-whole-row anchors.
const MINED_PREFIX_LEN_MAX: usize = 256;
/// Row-head bytes hashed by the mining pre-filter, read from every row at least
/// `MINED_PREFIX_LEN_MIN` long.
const MINED_PREFIX_HEAD_BYTES: usize = 4;
// The pre-filter reads `row[..MINED_PREFIX_HEAD_BYTES]`, and the candidate score computes
// `depth - 4`, from rows and depths at least `MINED_PREFIX_LEN_MIN` long.
const _: () = assert!(MINED_PREFIX_LEN_MIN >= MINED_PREFIX_HEAD_BYTES);
const _: () = assert!(MINED_PREFIX_LEN_MIN >= 4);

/// Mine up to [`PREFIX_DICTIONARY_PREFIXES_MAX`] prefix-free frequent prefixes
/// (`len >= MINED_PREFIX_LEN_MIN`) from the sample using exact LCP-interval mining on the sorted
/// sample. Includes an exact 4-byte prefix bucket pre-filter (zero false negatives) so
/// non-prefixed prose/JSON/random columns skip sorting in ~1 us.
pub(super) fn mine_frequent_prefixes<'a>(
    sample: &[&'a [u8]],
    valid_count: usize,
    row_count: usize,
) -> Option<Vec<&'a [u8]>> {
    let sample_len = sample.len();
    if sample_len < 16 {
        return None;
    }
    let support_min = (sample_len / 64).max(4);
    if !mine_frequent_prefixes_any_frequent_head(sample, support_min) {
        return None;
    }

    // Truncate each sampled slice to `MINED_PREFIX_LEN_MAX` before sorting and computing LCPs so
    // long rows sharing multi-MB prefixes stay `O(S log S * MINED_PREFIX_LEN_MAX)` instead of
    // `O(S log S * L)`.
    let mut sorted: Vec<&'a [u8]> = sample
        .iter()
        .map(|&row| &row[..row.len().min(MINED_PREFIX_LEN_MAX)])
        .collect();
    sorted.sort_unstable();
    let candidates = mine_frequent_prefixes_lcp_intervals(&sorted, support_min);
    let selected = mine_frequent_prefixes_select(candidates);
    if selected.is_empty() {
        return None;
    }

    let mut matched_bytes = 0usize;
    for &row in sample {
        let index = selected.partition_point(|&prefix| prefix <= row);
        if index > 0 && row.starts_with(selected[index - 1]) {
            matched_bytes += selected[index - 1].len();
        }
    }
    let prefix_dictionary_bytes: usize = selected.iter().map(|prefix| prefix.len()).sum();
    let matched_full_estimate =
        f64_to_usize((matched_bytes as f64) * (valid_count as f64) / (sample_len as f64));
    if matched_full_estimate > prefix_dictionary_bytes + selected.len() * 4 + row_count {
        Some(selected)
    } else {
        None
    }
}

/// Exact pre-filter: whether any [`MINED_PREFIX_HEAD_BYTES`]-byte row head bucket reaches
/// `support_min` rows. Every frequent prefix puts its rows in one bucket, so `false` proves there
/// is none (zero false negatives).
fn mine_frequent_prefixes_any_frequent_head(sample: &[&[u8]], support_min: usize) -> bool {
    assert!(
        sample.len() <= usize::from(u16::MAX),
        "the mined sample is at most CHUNK_ROWS * CHUNKS_MAX rows, so u16 bucket counts cannot overflow"
    );
    let mut head_buckets = [0u16; 256];
    let mut any_frequent_head = false;
    for &row in sample {
        if row.len() >= MINED_PREFIX_LEN_MIN {
            let mut head = [0u8; MINED_PREFIX_HEAD_BYTES];
            head.copy_from_slice(&row[..MINED_PREFIX_HEAD_BYTES]);
            let key = u32::from_le_bytes(head);
            let slot = (key.wrapping_mul(FIBONACCI_HASH_MULTIPLIER) >> 24) as usize;
            let next = head_buckets[slot] + 1;
            head_buckets[slot] = next;
            if usize::from(next) >= support_min {
                any_frequent_head = true;
            }
        }
    }
    any_frequent_head
}

/// Exact LCP-interval mining over the sorted sample: every shared prefix at least
/// [`MINED_PREFIX_LEN_MIN`] long that starts `support_min` or more rows, scored by
/// `rows * (len - 4)`.
fn mine_frequent_prefixes_lcp_intervals<'a>(
    sorted: &[&'a [u8]],
    support_min: usize,
) -> Vec<(&'a [u8], usize)> {
    let sample_len = sorted.len();
    let mut candidates: Vec<(&'a [u8], usize)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    for index in 0..sample_len {
        let next_lcp = if index + 1 < sample_len {
            lcp_len(sorted[index], sorted[index + 1]).min(MINED_PREFIX_LEN_MAX)
        } else {
            0
        };
        let mut start = index;
        // Bounded: each iteration pops one entry, and at most one entry is pushed per `index`, so
        // this loop runs at most `sample_len` times across the whole scan.
        while let Some(&(interval_start, depth)) = stack.last() {
            if depth <= next_lcp {
                break;
            }
            stack.pop();
            let count = index - interval_start + 1;
            if depth >= MINED_PREFIX_LEN_MIN && count >= support_min {
                // `depth >= MINED_PREFIX_LEN_MIN >= 4`, so the score cannot underflow.
                candidates.push((&sorted[interval_start][..depth], count * (depth - 4)));
            }
            start = interval_start;
        }
        if next_lcp >= MINED_PREFIX_LEN_MIN
            && stack.last().is_none_or(|&(_, depth)| depth < next_lcp)
        {
            stack.push((start, next_lcp));
        }
    }
    candidates
}

/// Greedily pick the highest-scoring prefix-free `(prefix, score)` candidates, up to
/// [`PREFIX_DICTIONARY_PREFIXES_MAX`], returned in sorted order.
fn mine_frequent_prefixes_select<'a>(mut candidates: Vec<(&'a [u8], usize)>) -> Vec<&'a [u8]> {
    candidates
        .sort_unstable_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(right.0)));
    let mut selected: Vec<&'a [u8]> = Vec::new();
    for (prefix, _) in candidates {
        if selected.len() >= PREFIX_DICTIONARY_PREFIXES_MAX {
            break;
        }
        // Maintain `selected` in sorted order: because it is prefix-free, a candidate can only
        // conflict with its immediate predecessor or successor (`O(log P * L)` instead of
        // `O(P * L)`).
        let pos = selected.partition_point(|&existing| existing < prefix);
        if (pos > 0 && prefix.starts_with(selected[pos - 1]))
            || (pos < selected.len() && selected[pos].starts_with(prefix))
        {
            continue;
        }
        selected.insert(pos, prefix);
    }
    assert!(
        selected.len() <= PREFIX_DICTIONARY_PREFIXES_MAX,
        "the selection loop stops at the PrefixDictionary capacity"
    );
    selected
}

/// Extrapolate a sampled byte count to the full block: `bytes * scale`, rounded to the nearest
/// byte.
fn scale_bytes(bytes: usize, scale: f64) -> usize {
    f64_to_usize(((bytes as f64) * scale).round())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CodecConfig;
    use crate::util::input::SliceRows;

    #[test]
    fn chao2_high_cardinality_not_capped_at_one_minus_inv_e() {
        // 65,536-row block with ~88% distinct values (~57.6K distinct out of 65,536).
        // With the old pre-clamp bug, any sample with `doubleton_count > 0` capped at ~63.2%
        // (~41.4K). Without pre-clamping, 32x32=1024 rows estimates accurately above 65%.
        let row_count = 65_536usize;
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        let storage: Vec<[u8; 8]> = (0..row_count)
            .map(|_| {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let id = (h >> 32) % 250_000;
                id.to_le_bytes()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(<[u8; 8]>::as_slice).collect();
        let sample = collect_anchor_sample(&SliceRows::new(&refs, None).expect("rows"));
        assert_eq!(
            sample.chunk_count as usize,
            smooth_chunk_count(row_count, row_count, row_count * 8)
        );
        assert!(
            sample.doubleton_count > 0,
            "64-row stratified sample of 250k pool should observe at least one cross-chunk doubleton"
        );
        let (distinct_est, _) = extrapolate_whole_dictionary_cardinality(&sample);
        assert!(
            distinct_est * 100 > row_count * 65,
            "expected >65% distinct estimate (above old 63.2% pre-clamp cap) for ~88% distinct column, got {distinct_est}/{row_count}"
        );
    }

    #[test]
    fn adaptive_chunk_sampling_and_holdout_eval_cap() {
        let storage: Vec<[u8; 8]> = (0..262_144usize)
            .map(|i| (i as u64).to_le_bytes())
            .collect();
        let all_refs: Vec<&[u8]> = storage.iter().map(<[u8; 8]>::as_slice).collect();

        for row_count in [4_096usize, 16_384, 65_536, 262_144] {
            let expected_chunks = smooth_chunk_count(row_count, row_count, row_count * 8);
            let sample =
                collect_anchor_sample(&SliceRows::new(&all_refs[..row_count], None).expect("rows"));
            assert_eq!(sample.chunk_count as usize, expected_chunks);
            assert_eq!(sample.sampled_slots as usize, expected_chunks * CHUNK_ROWS);

            let holdout = split_holdout_chunks(&sample.sample_slots);
            assert_eq!(holdout.mine_rows.len(), (expected_chunks / 2) * CHUNK_ROWS);
            assert!(
                holdout.eval_slots.len() <= HOLDOUT_EVAL_CHUNKS_MAX * HOLDOUT_EVAL_CHUNK_ROWS,
                "eval_slots ({}) must stay capped at <= 128 rows for {row_count}-row block",
                holdout.eval_slots.len()
            );
            assert_eq!(
                holdout.eval_slots.len() % STRIDE8_ROWS,
                0,
                "eval_slots must preserve STRIDE8_ROWS alignment"
            );
        }
    }

    #[test]
    fn whole_dictionary_fast_path_rejects_mostly_unique_bimodal_sample() {
        // 30% hot (50 keys) + 70% unique across 16K rows: Chao2's lower bound can collapse due to
        // hot keys landing in Q2, but >50% of the sample itself is unique so the prefilter
        // fast-path (`fallback: None`) must not fire.
        let row_count = 16_384usize;
        let mut h = 0xD1B5_4A32_D192_ED03u64;
        let storage: Vec<Vec<u8>> = (0..row_count)
            .map(|i| {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                if (h >> 56) % 10 < 3 {
                    let key = (h >> 32) % 50;
                    format!("hot-key-value-padding-{key:04}").into_bytes()
                } else {
                    format!("unique-row-value-padding-{i:08}").into_bytes()
                }
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let sample = collect_anchor_sample(&SliceRows::new(&refs, None).expect("rows"));
        let config = CodecConfig::default();
        let mut scratch = EncodeScratch::default();
        let choice = select_anchor_mode(
            &sample,
            &config,
            WholeDictionaryCandidate::Included,
            &mut scratch,
        );
        assert!(
            !matches!(choice, AnchorChoice::WholeDictionary { fallback: None }),
            "mostly-unique bimodal sample must never take the fallback-less WholeDictionary fast-path"
        );
    }

    #[test]
    fn byte_budgeted_sampling_caps_long_strings_and_roundtrips_small_and_large_rows() {
        use crate::{DecodeOptions, FrseCodec, FrsePage};

        // 64 rows x 64 KiB = 4 MiB raw: sampling must respect SAMPLE_BYTES_MAX with SAMPLE_ROWS_MIN
        // floor, and cap_eval_slice must stay at a single STRIDE8_ROWS group.
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        let long_storage: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                let mut row = Vec::with_capacity(65_536);
                let header = format!("{{\"doc_id\":{i:04},\"payload\":\"");
                row.extend_from_slice(header.as_bytes());
                while row.len() + 2 < 65_536 {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.push(32 + ((h >> 56) as u8 % 95));
                }
                row.extend_from_slice(b"\"}");
                row
            })
            .collect();
        let long_refs: Vec<&[u8]> = long_storage.iter().map(Vec::as_slice).collect();
        let long_sample = collect_anchor_sample(&SliceRows::new(&long_refs, None).expect("rows"));
        assert_eq!(long_sample.sampled_slots as usize, 64);
        assert_eq!(
            cap_eval_slots(&long_sample.sample_slots).0.len(),
            STRIDE8_ROWS
        );

        let codec = FrseCodec::default();
        let long_buf = codec.encode(&long_refs).expect("long encode");
        let long_decoded =
            FrsePage::open(long_buf.as_bytes(), &DecodeOptions::new()).expect("wire");
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        long_decoded.decode().all(&mut data, &mut offsets);
        for (i, &expected) in long_refs.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected,
                "64 KiB row {i} mismatch"
            );
        }

        // Small 4 KiB block (64 rows x 64 B): exercises the small-block budget tier.
        let small_storage: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                format!("https://api.example.com/v2/items/record-{i:04}-small-block-row")
                    .into_bytes()
            })
            .collect();
        let small_refs: Vec<&[u8]> = small_storage.iter().map(Vec::as_slice).collect();
        let small_buf = codec.encode(&small_refs).expect("small encode");
        let small_decoded =
            FrsePage::open(small_buf.as_bytes(), &DecodeOptions::new()).expect("wire");
        data.clear();
        offsets.clear();
        small_decoded.decode().all(&mut data, &mut offsets);
        for (i, &expected) in small_refs.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected,
                "4 KiB row {i} mismatch"
            );
        }
    }

    #[test]
    fn small_10row_10kib_dup_json_picks_whole_dictionary() {
        use crate::{AnchorMode, DecodeOptions, FrseCodec, FrsePage};

        let make_json = |id: usize| -> Vec<u8> {
            let mut doc = format!("{{\"template_id\":{id},\"items\":[");
            while doc.len() < 10_000 {
                doc.push_str("{\"k\":\"value\",\"n\":12345},");
            }
            doc.push_str("{\"end\":true}]}");
            doc.into_bytes()
        };
        let a = make_json(1);
        let b = make_json(2);
        let rows: Vec<&[u8]> = (0..10)
            .map(|i| {
                if i % 2 == 0 {
                    a.as_slice()
                } else {
                    b.as_slice()
                }
            })
            .collect();

        let buf = FrseCodec::default().encode(&rows).expect("encode");
        assert_eq!(
            buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary,
            "10 x 10 KiB duplicated JSON must pick WholeDictionary"
        );
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("open");
        let (mut data, mut offsets) = (Vec::new(), Vec::new());
        page.decode().all(&mut data, &mut offsets);
        for (i, &expected) in rows.iter().enumerate() {
            assert_eq!(
                &data[offsets[i] as usize..offsets[i + 1] as usize],
                expected
            );
        }
    }

    #[test]
    fn sparse_clustered_nulls_99_5_percent_discovers_valid_strata() {
        // 32,768 rows where only the last 160 rows (~0.5%) are valid (99.5% clustered NULLs).
        let row_count = 32_768usize;
        let valid_start = row_count - 160;
        let storage: Vec<Vec<u8>> = (0..row_count)
            .map(|i| {
                if i >= valid_start {
                    format!("https://sparse.example.com/item-{:04}", i - valid_start).into_bytes()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in valid_start..row_count {
            validity[i / 8] |= 1u8 << (i % 8);
        }
        let src = SliceRows::new(&refs, Some(&validity)).expect("rows");
        let sample = collect_anchor_sample(&src);

        assert!(
            sample.sampled_valid_count >= 128,
            "bitmap-guided inspect must discover valid strata in 99.5% clustered NULLs, got {}",
            sample.sampled_valid_count
        );
        assert!(
            sample
                .sample_slots
                .chunks(CHUNK_ROWS)
                .all(|chunk| chunk.iter().any(|&(valid, _)| valid)),
            "every sampled chunk in bitmap-guided mode must contain valid rows"
        );
    }

    #[test]
    fn ten_by_ten_mib_blobs_inspect_stays_bounded() {
        // 10 x 10 MiB blobs (100 MiB total): small-block tiled inspect caps byte-mask & hashing
        // to <= 512 B/row so Inspect finishes in microseconds without hashing 100 MiB.
        let blob_len = 10 * 1024 * 1024;
        let mut blob_a = vec![b'a'; blob_len];
        blob_a[0] = b'A';
        let mut blob_b = vec![b'a'; blob_len];
        blob_b[0] = b'B';
        let refs: Vec<&[u8]> = (0..10)
            .map(|i| {
                if i % 2 == 0 {
                    blob_a.as_slice()
                } else {
                    blob_b.as_slice()
                }
            })
            .collect();
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = collect_anchor_sample(&src);
        assert_eq!(sample.sampled_slots as usize, 10);
        assert_eq!(sample.unique_rows.len(), 2);
        assert_eq!(sample.estimated_total_raw_bytes(), 10 * blob_len);
    }

    fn make_pseudo_random_bytes(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (seed >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn sparse_null_strided_visit_finds_rare_blob_and_reports_exact_visited_all() {
        use crate::{CompressionLevel, EncodeInput, FrseEncoder, ResidualMode};

        // 100K rows (60K NULL, 40K valid): row 0 = "", row 1 = 1 MiB blob, rows 2..40K = "".
        // Under CompressionLevel::Fast, single-pass Bresenham previously skipped row 1 and
        // returned Empty (~85 B) for a 1 MiB block.
        let row_count = 100_000usize;
        let valid_count = 40_000usize;
        let blob = make_pseudo_random_bytes(1024 * 1024, 0xA11C_E551_DEAD_BEEFu64);
        let mut refs: Vec<&[u8]> = vec![b""; row_count];
        refs[1] = &blob;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in 0..valid_count {
            validity[i / 8] |= 1u8 << (i % 8);
        }

        let input = EncodeInput::slices(&refs).with_validity(&validity);
        let mut enc = FrseEncoder::with_config(
            CodecConfig::default().with_compression_level(CompressionLevel::Fast),
        );
        let est = enc.estimate(input).expect("estimate");
        let buf = enc.encode(input).expect("encode");
        assert_ne!(est.residual_mode(), ResidualMode::Empty);
        assert!(
            est.estimated_bytes() >= 512 * 1024,
            "sparse-NULL 1 MiB blob estimate must not collapse to Empty, got {} B (actual {} B)",
            est.estimated_bytes(),
            buf.compressed_bytes()
        );

        // Direct contract check on `visit_strided_valid_rows`: returns `true` iff every valid row
        // was visited without early stop, and `false` on early stop.
        let src = SliceRows::new(&refs[..1000], Some(&validity[..125])).expect("rows");
        let mut visited = 0usize;
        let all = visit_strided_valid_rows(&src, 1000, 16, |_, _| {
            visited += 1;
            false
        });
        assert!(all && visited == 1000);
        // Sparse-NULL (< 50% valid): 100 valid in 1000 rows.
        let mut sparse_val = vec![0u8; 125];
        for i in 0..100 {
            sparse_val[i / 8] |= 1u8 << (i % 8);
        }
        let sparse_src = SliceRows::new(&refs[..1000], Some(&sparse_val)).expect("rows");
        let mut seen_all = [false; 100];
        let visited_all = visit_strided_valid_rows(&sparse_src, 100, 4, |idx, _| {
            seen_all[idx] = true;
            false
        });
        assert!(visited_all && seen_all.iter().all(|&v| v));
        let mut stopped = 0usize;
        let early = visit_strided_valid_rows(&sparse_src, 100, 4, |_, _| {
            stopped += 1;
            stopped >= 3
        });
        assert!(!early && stopped == 3);
    }

    #[test]
    fn mostly_empty_rows_with_single_blob_keep_strided_estimate_bounded() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

        // 500K empty strings + 1 x 1 MiB blob: `collect_strided_estimate_rows` must cap empty
        // slice materialization and empty-row visits rather than allocating 500K `&[]` entries.
        let row_count = 500_000usize;
        let blob = make_pseudo_random_bytes(1024 * 1024, 0x1234_5678_9ABC_DEF0u64);
        let mut refs: Vec<&[u8]> = vec![b""; row_count];
        refs[123_456] = &blob;
        let src = SliceRows::new(&refs, None).expect("rows");
        let budget = SymbolTable::estimate_sample_budget(&CodecConfig::default());
        let sampled = collect_strided_estimate_rows(&src, row_count, blob.len(), budget);
        assert!(
            sampled.rows.len() <= ESTIMATE_EMPTY_ROWS_CAP + 4096,
            "mostly-empty strided sample must cap empty slices, got {}",
            sampled.rows.len()
        );

        let mut enc = FrseEncoder::new();
        let est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        assert_ne!(est.residual_mode(), ResidualMode::Empty);
        assert!(
            est.estimated_bytes() >= 512 * 1024,
            "mostly-empty block with 1 MiB blob must not estimate Empty, got {} B",
            est.estimated_bytes()
        );
    }

    #[test]
    fn sparse_clustered_nulls_and_single_null_fixed_len_wire_estimates_stay_accurate() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder};

        // 1. 100K rows with 99% clustered NULLs (1,024 active valid rows in 16 active 64-row
        //    groups at start; 1,547 all-NULL groups): both WholeDictionary MiniBlockIds and
        //    Direct ROW_LENS must price inactive all-NULL groups as constant-zero groups.
        let row_count = 100_000usize;
        let active_rows = 1_024usize;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in 0..active_rows {
            validity[i / 8] |= 1u8 << (i % 8);
        }

        // 1a. Low-cardinality WholeDictionary with 99% clustered NULLs.
        let dict_vals: Vec<Vec<u8>> = (0..16)
            .map(|k| format!("category-value-{k:02}-payload").into_bytes())
            .collect();
        let dict_refs: Vec<&[u8]> = (0..row_count)
            .map(|i| {
                if i < active_rows {
                    dict_vals[i % dict_vals.len()].as_slice()
                } else {
                    b""
                }
            })
            .collect();
        let mut enc = FrseEncoder::new();
        let dict_input = EncodeInput::slices(&dict_refs).with_validity(&validity);
        let dict_est = enc.estimate(dict_input).expect("estimate");
        let dict_buf = enc.encode(dict_input).expect("encode");
        assert_eq!(
            dict_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );
        let actual_dict = dict_buf.compressed_bytes() as u64;
        assert!(
            dict_est.estimated_bytes().abs_diff(actual_dict) * 5 <= actual_dict,
            "99% clustered-NULL WholeDictionary estimate {} B drifted >20% from actual {} B",
            dict_est.estimated_bytes(),
            actual_dict
        );

        // 1b. Variable-length Direct with 99% clustered NULLs (would overestimate ROW_LENS by 25x
        //     if active-group bit widths were scaled across all 1,547 all-NULL groups).
        let var_owned: Vec<Vec<u8>> = (0..active_rows)
            .map(|i| {
                let len = 16 + (i * 37) % 120;
                make_pseudo_random_bytes(len, (i as u64 + 1).wrapping_mul(GOLDEN_RATIO_64))
            })
            .collect();
        let var_refs: Vec<&[u8]> = (0..row_count)
            .map(|i| {
                if i < active_rows {
                    var_owned[i].as_slice()
                } else {
                    b""
                }
            })
            .collect();
        let var_input = EncodeInput::slices(&var_refs).with_validity(&validity);
        let var_est = enc.estimate(var_input).expect("estimate");
        let var_buf = enc.encode(var_input).expect("encode");
        let actual_var = var_buf.compressed_bytes() as u64;
        assert!(
            var_est.estimated_bytes().abs_diff(actual_var) * 5 <= actual_var,
            "99% clustered-NULL Direct estimate {} B drifted >20% from actual {} B",
            var_est.estimated_bytes(),
            actual_var
        );

        // 2. Fixed-length 36 B rows with a single NULL missed by sampling: must not collapse
        //    ROW_LENS to MODE_CONSTANT (5 B).
        let fixed_sample = vec![36u32; 1024];
        let row_lens_est = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &fixed_sample,
            65_536,
            true,
            1024,
        );
        assert!(
            row_lens_est >= 8_000,
            "nullable fixed-length ROW_LENS estimate must not collapse to 5 B, got {row_lens_est}"
        );
    }

    #[test]
    fn whole_dictionary_and_stride8_anchor_estimate_match_emitter_contracts() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder};

        // 1. Incompressible anchors: `estimate_anchor_payload_wire_standalone` must return `None`
        //    rather than `raw_full` so callers never apply a phantom SymbolFlat offset discount.
        let rand_anchors: Vec<Vec<u8>> = (0..512usize)
            .map(|i| make_pseudo_random_bytes(16, (i as u64 + 7).wrapping_mul(GOLDEN_RATIO_64)))
            .collect();
        let rand_refs: Vec<&[u8]> = rand_anchors.iter().map(Vec::as_slice).collect();
        let mut scratch = EncodeScratch::default();
        assert!(
            estimate_anchor_payload_wire_standalone(
                &rand_refs,
                1.0,
                512 * 16,
                true,
                &CodecConfig::default(),
                &mut scratch,
            )
            .is_none(),
            "incompressible random anchors must not pretend to produce a SymbolFlat payload"
        );

        // 2. Distinct < COMPACT_WHOLE_DICT_MIN_ENTRIES (8 distinct 4 KiB JSON docs = 32 KiB):
        //    emitter always writes Flat, so estimate must match Flat rather than claiming 5.5x
        //    symbol compression.
        let docs: Vec<Vec<u8>> = (0..8usize)
            .map(|id| {
                let mut doc = format!("{{\"doc_id\":{id},\"items\":[");
                while doc.len() < 4_000 {
                    doc.push_str("{\"field\":\"repeated-json-value\",\"count\":42},");
                }
                doc.push_str("{\"done\":true}]}");
                doc.into_bytes()
            })
            .collect();
        let doc_refs: Vec<&[u8]> = (0..1_000usize)
            .map(|i| docs[i % docs.len()].as_slice())
            .collect();
        let mut enc = FrseEncoder::new();
        let doc_est = enc
            .estimate(EncodeInput::slices(&doc_refs))
            .expect("estimate");
        let doc_buf = enc.encode(EncodeInput::slices(&doc_refs)).expect("encode");
        assert_eq!(doc_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        let doc_actual = doc_buf.compressed_bytes() as u64;
        assert!(
            doc_est.estimated_bytes().abs_diff(doc_actual) * 5 <= doc_actual,
            "distinct<16 WholeDictionary estimate {} B drifted >20% from actual {} B",
            doc_est.estimated_bytes(),
            doc_actual
        );

        // 3. >16 MiB unique dictionary (10K distinct 2 KiB strings = 20 MiB, repeated twice):
        //    prefilter must reject WholeDictionary up front (matching anchor.rs's 16 MiB abort).
        let unique_10k: Vec<Vec<u8>> = (0..10_000usize)
            .map(|i| {
                let mut s = format!("KEY-{i:06}-").into_bytes();
                s.resize(2_048, b'a' + narrow::<u8, _>(i % 26));
                s
            })
            .collect();
        let big_dict_refs: Vec<&[u8]> = (0..20_000usize)
            .map(|i| unique_10k[i % 10_000].as_slice())
            .collect();
        let big_src = SliceRows::new(&big_dict_refs, None).expect("rows");
        let big_sample = collect_anchor_sample(&big_src);
        let choice = select_anchor_mode(
            &big_sample,
            &CodecConfig::default(),
            WholeDictionaryCandidate::Included,
            &mut scratch,
        );
        assert!(
            !matches!(choice, AnchorChoice::WholeDictionary { .. }),
            ">16 MiB unique WholeDictionary must be rejected by prefilter/viability"
        );
    }

    #[test]
    fn sampled_bytes_zero_with_rare_tail_blob_skips_whole_dictionary_and_estimates_blob() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

        // 257 rows: rows[0..256] = "", rows[256] = 200 KiB random blob.
        // `collect_small_block_chunks` samples rows[0..256] (`sampled_bytes == 0`), while
        // `exact_total_raw_bytes == 200 KiB`. Must not fast-path WholeDictionary or return ~128 B.
        let blob = make_pseudo_random_bytes(200 * 1024, 0xFACE_B00C_1122_3344u64);
        let mut refs: Vec<&[u8]> = vec![b""; 257];
        refs[256] = &blob;
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = collect_anchor_sample(&src);
        assert_eq!(sample.sampled_bytes, 0);
        let mut scratch = EncodeScratch::default();
        let choice = select_anchor_mode(
            &sample,
            &CodecConfig::default(),
            WholeDictionaryCandidate::Included,
            &mut scratch,
        );
        assert!(matches!(
            choice,
            AnchorChoice::Framed(FramedChoice::Direct(None))
        ));

        let mut enc = FrseEncoder::new();
        let est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        let buf = enc.encode(EncodeInput::slices(&refs)).expect("encode");
        assert_ne!(est.residual_mode(), ResidualMode::Empty);
        let actual = buf.compressed_bytes() as u64;
        assert!(
            est.estimated_bytes().abs_diff(actual) * 5 <= actual,
            "rare tail blob estimate {} B drifted >20% from actual {} B",
            est.estimated_bytes(),
            actual
        );
    }

    #[test]
    fn stride8_sorted_hex_with_constant_prefix_discovers_nibble16_not_bogus_skeleton() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder, ResidualMode};

        // Sorted 16-byte hex rows sharing a 4-byte constant prefix ("0000" + 12 hex digits):
        // unstripped sample length histogram is 100% length-16, which previously caused
        // `Radix4Candidate::discover` on stripped Stride8 residuals to try a bogus length-16
        // skeleton and miss Nibble16.
        let hex = b"0123456789abcdef";
        let mut h = 0x517C_C1B7_2722_0A95u64;
        let mut rows_owned: Vec<Vec<u8>> = (0..8_192usize)
            .map(|_| {
                let mut row = Vec::with_capacity(16);
                row.extend_from_slice(b"0000");
                for _ in 0..12 {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.push(hex[((h >> 56) & 15) as usize]);
                }
                row
            })
            .collect();
        rows_owned.sort_unstable();
        let refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = collect_anchor_sample(&src);
        let mut scratch = EncodeScratch::default();
        let row_lens_wire =
            wire_cost::estimate_indexed_packed_u32_slice_scaled(&sample.slot_lens, refs.len())
                as u64;
        let budget = SymbolTable::estimate_sample_budget(&CodecConfig::default());
        let est = estimate_stride8_strided(
            &src,
            &sample,
            &CodecConfig::default(),
            row_lens_wire,
            budget,
            &mut scratch,
        );
        assert_eq!(est.anchor_mode, AnchorMode::Stride8Prefix);
        assert_eq!(
            est.residual_mode,
            ResidualMode::Nibble16,
            "Stride8 estimate on stripped hex residuals must discover Nibble16, got {:?}",
            est.residual_mode
        );

        let mut enc = FrseEncoder::new();
        let full_est = enc.estimate(EncodeInput::slices(&refs)).expect("estimate");
        let full_buf = enc.encode(EncodeInput::slices(&refs)).expect("encode");
        let actual = full_buf.compressed_bytes() as u64;
        assert!(
            full_est.estimated_bytes().abs_diff(actual) * 5 <= actual,
            "sorted hex estimate {} B drifted >20% from actual {} B",
            full_est.estimated_bytes(),
            actual
        );
    }

    #[test]
    fn nullable_direct_symbol_estimate_accounts_for_nulls_in_residual_token_offsets() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder, ResidualMode};

        // 32,768 rows with 50% scattered NULLs: valid rows are fixed-length 72-byte structured
        // strings (>64 B and >64 distinct ASCII bytes so Direct+Symbol wins naturally) encoding to
        // constant-width Symbol tokens. Omitting NULLs from `residual_token_offsets` previously
        // caused `SLOT_RESIDUALS` token counts to collapse to 5 B (MODE_CONSTANT).
        let row_count = 32_768usize;
        let alpha = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/!@#$%^&*()_";
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        let owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| {
                if i % 2 == 0 {
                    validity[i / 8] |= 1u8 << (i % 8);
                    let a = alpha[i % alpha.len()] as char;
                    let b = alpha[(i / alpha.len()) % alpha.len()] as char;
                    let c = alpha[(i / (alpha.len() * alpha.len())) % alpha.len()] as char;
                    format!(
                        "[{a}{b}{c}] the quick brown fox jumps over the lazy dog; event payload tag!"
                    )
                    .into_bytes()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let input = EncodeInput::slices(&refs).with_validity(&validity);
        let mut enc = FrseEncoder::new();
        let est = enc.estimate(input).expect("estimate");
        let buf = enc.encode(input).expect("encode");
        assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Symbol);
        let actual = buf.compressed_bytes() as u64;
        assert!(
            est.estimated_bytes().abs_diff(actual) * 10 <= actual,
            "50%-NULL Direct+Symbol estimate {} B drifted >10% from actual {} B",
            est.estimated_bytes(),
            actual
        );
    }

    #[test]
    fn stride8_giant_rows_stay_bounded_in_strided_estimation() {
        // 16 x 1 MiB rows (2 Stride8 groups) sharing a 256-byte prefix: estimation must cap
        // sampled bytes near `1.5 * budget` rather than scanning all 16 MiB verbatim.
        let prefix = vec![b'P'; 256];
        let owned: Vec<Vec<u8>> = (0..16usize)
            .map(|i| {
                let mut row = Vec::with_capacity(1024 * 1024);
                row.extend_from_slice(&prefix);
                let tail = make_pseudo_random_bytes(
                    1024 * 1024 - 256,
                    (i as u64 + 1).wrapping_mul(GOLDEN_RATIO_64),
                );
                row.extend_from_slice(&tail);
                row
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("rows");
        let budget = SymbolTable::estimate_sample_budget(&CodecConfig::default());
        let collected = collect_strided_stride8_sample(&src, refs.len(), 16 * 1024 * 1024, budget);
        let sampled_payload: usize = collected
            .eval
            .anchors
            .iter()
            .map(|s| s.len())
            .sum::<usize>()
            + collected
                .eval
                .residuals
                .iter()
                .map(|s| s.len())
                .sum::<usize>();
        assert!(
            sampled_payload <= budget * 2,
            "giant Stride8 estimation sampled {sampled_payload} B (budget {budget} B)"
        );
        assert!(!collected.is_full);
        assert!(collected.anchor_scale > 1.0 && collected.residual_scale > 1.0);
    }

    #[test]
    fn extrapolate_whole_dictionary_unique_bytes_never_exceeds_exact_total_raw() {
        // Clustered-NULL sample where linear unseen extrapolation exceeds `distinct_max`:
        // `unique_bytes_estimate` must use clamped `(distinct_estimate - observed_unique)` and
        // never exceed `exact_total_raw_bytes`.
        let row_count = 4_096usize;
        let owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| format!("unique-record-identifier-{i:06}-padding-xyz").into_bytes())
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = collect_anchor_sample(&src);
        let (distinct_est, unique_bytes_est) = extrapolate_whole_dictionary_cardinality(&sample);
        assert!(distinct_est <= sample.valid_count());
        assert!(
            unique_bytes_est <= sample.estimated_total_raw_bytes(),
            "unique_bytes_estimate ({unique_bytes_est}) exceeded exact total raw ({})",
            sample.estimated_total_raw_bytes()
        );
    }
}
