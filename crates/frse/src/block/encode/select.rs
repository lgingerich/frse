//! Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, LCP-interval prefix mining,
//! and holdout sample-based MDL anchor selection.

use std::collections::HashMap;
use std::sync::Arc;

use super::residual::{
    RadixWireCount, count_radix4_wire, count_radix64_wire, select_symbol_table_scaled,
};
use super::{COMPACT_ANCHOR_MIN_BYTES, FRONT_CODING_SAVING_RATIO_MIN};
use crate::block::wire_cost;
use crate::block::{AnchorMode, PREFIX_DICTIONARY_PREFIXES_MAX, ResidualMode, STRIDE8_ROWS};
use crate::codecs::radix::{RADIX64_DISTINCT_BYTES_MAX, RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{
    EncodeScratch, SymbolEncoder, SymbolProbeResult, SymbolProbeTargets, SymbolTable,
};
use crate::config::CodecConfig;
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, lcp_len, mask_popcount};
use crate::util::input::RowSource;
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

/// Fused contiguous-block sample (up to `512` / `1024` / `2048` rows depending on block size,
/// aligned to 8-row `Stride8` groups) feeding both anchor-frame MDL selection and `Direct` radix
/// discovery in a single pass.
pub(in crate::block) struct AnchorSample<'a> {
    pub(in crate::block) radix: RadixSample<'a>,
    /// Rows in the sampled block, including NULL rows.
    block_row_count: u32,
    /// Valid (non-null) rows in the sampled block.
    block_valid_count: u32,
    /// Number of sampled rows (including NULL slots) so chunk scaling matches `row_count`.
    sampled_slots: u32,
    /// Number of valid (non-null) rows inside `sample_slots` (before any `radix` backfill); the
    /// row count `unique_rows` is drawn from. Not `radix.rows.len()`, which the backfill changes.
    sampled_valid_count: u32,
    /// Per-slot byte lengths (0 for NULL slots) for accurate `row_out_offsets` MDL estimation.
    slot_lens: Vec<u32>,
    sampled_bytes: u32,
    chunk_count: u32,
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

    /// Estimated total uncompressed byte volume of the sampled block.
    pub(in crate::block) fn estimated_total_raw_bytes(&self) -> usize {
        if self.sampled_slots == 0 {
            return 0;
        }
        let scale_all = (self.block_row_count as f64) / (self.sampled_slots as f64);
        scale_bytes(self.sampled_bytes as usize, scale_all)
    }
}

/// Collect up to `16` / `32` / `64` contiguous 32-row chunks (`512` / `1024` / `2048` rows,
/// scaling with block size; each chunk contains 4 exact aligned 8-row `Stride8` groups), inspired
/// by BtrBlocks/Vortex/DuckDB block-level sampling so both local prefix correlation and constant
/// mini-blocks are observed faithfully.
///
/// `NULL` rows are excluded from `radix` (so sparse-NULL structured columns still discover
/// `SkeletonNibble16`/`Nibble16`/`Radix64` cleanly) while preserving chunk alignment for
/// `Stride8Prefix` and `WholeDictionary` cardinality estimation.
pub(in crate::block) fn collect_anchor_sample<'a, R: RowSource<'a>>(rows: &R) -> AnchorSample<'a> {
    let SampledChunks {
        slots: sample_slots,
        radix_rows,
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
    // so structured radix columns (e.g. sparse UUIDs) are still discovered cleanly.
    // `valid_count == 0` makes the bound 0, so an all-NULL block never backfills.
    let valid_count = rows.len() - rows.null_count();
    let sample_short_of_valid_rows = radix_rows.len() < valid_count.min(64);
    let radix = if rows.has_nulls() && sample_short_of_valid_rows {
        RadixSample::from_source(rows)
    } else {
        RadixSample {
            rows: radix_rows,
            byte_mask: tally.byte_mask,
            distinct_bytes: mask_popcount(tally.byte_mask),
            length_histogram: tally.length_histogram,
        }
    };

    AnchorSample {
        radix,
        block_row_count: narrow(rows.len()),
        block_valid_count: narrow(valid_count),
        sampled_slots: narrow(sample_slots.len()),
        sampled_valid_count: narrow(sampled_valid_count),
        slot_lens,
        sampled_bytes: tally.sampled_bytes,
        chunk_count: narrow(chunk_count),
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
    select_or_estimate_anchor_mode(sample, config, whole_dictionary, false, scratch).0
}

/// Run `Inspect + Plan` on `sample` and return the estimated compressed body size and winning
/// `(AnchorMode, ResidualMode)` without emitting payloads.
pub(in crate::block) fn estimate_anchor_mode<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    select_or_estimate_anchor_mode(
        sample,
        config,
        WholeDictionaryCandidate::Included,
        true,
        scratch,
    )
    .1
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
    config: &CodecConfig,
    allow_whole_dictionary: bool,
    want_estimate: bool,
    scratch: &mut EncodeScratch,
) -> Result<Option<WholeDictionaryPrefilter>, ModeEstimate> {
    if !allow_whole_dictionary {
        return Ok(None);
    }
    let total_raw_estimate = sample.estimated_total_raw_bytes();
    let prefilter = estimate_whole_dictionary_prefilter(sample);
    // Fast-path WholeDictionary only when the observed sample itself shows strong repetition
    // (`<= 50%` distinct valid rows) and the extrapolated dictionary is at most a quarter of
    // the raw bytes.
    let sample_repeats_strongly =
        sample.unique_rows.len() * 2 <= sample.sampled_valid_count as usize;
    let dictionary_ram = u64_to_usize(prefilter.whole_dictionary_ram);
    if sample_repeats_strongly && dictionary_ram * 4 <= total_raw_estimate {
        let est = if want_estimate {
            estimate_whole_dictionary_fast_path(sample, config, &prefilter, scratch)
        } else {
            ModeEstimate {
                body_wire_bytes: prefilter.whole_dictionary_ram,
                anchor_mode: AnchorMode::WholeDictionary,
                residual_mode: ResidualMode::Empty,
            }
        };
        return Err(est);
    }
    Ok(
        select_anchor_mode_whole_dictionary_viable(sample, &prefilter, total_raw_estimate)
            .then_some(prefilter),
    )
}

fn select_or_estimate_anchor_mode<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
    want_estimate: bool,
    scratch: &mut EncodeScratch,
) -> (AnchorChoice<'a>, ModeEstimate) {
    let row_count = sample.row_count();
    let allow_whole_dictionary =
        whole_dictionary == WholeDictionaryCandidate::Included && config.allow_whole_dictionary();
    let sample_valid_len = sample.radix.rows.len();
    let empty_estimate = empty_mode_estimate(row_count);
    if sample_valid_len == 0 || sample.estimated_total_raw_bytes() == 0 {
        return (
            AnchorChoice::Framed(FramedChoice::Direct(None)),
            empty_estimate,
        );
    }
    if row_count < 16 {
        if !want_estimate {
            return (
                AnchorChoice::Framed(FramedChoice::Direct(None)),
                empty_estimate,
            );
        }
        let eval = cap_eval_slice(&sample.radix.rows);
        return select_anchor_mode_evaluate(
            sample,
            config,
            eval,
            EvalMode::new(true, false),
            AnchorCandidates::NONE,
            scratch,
        );
    }

    let whole_dictionary_candidate = match prefilter_whole_dictionary(
        sample,
        config,
        allow_whole_dictionary,
        want_estimate,
        scratch,
    ) {
        Ok(candidate) => candidate,
        Err(fast_est) => {
            return (AnchorChoice::WholeDictionary { fallback: None }, fast_est);
        }
    };

    let allow_prefix = config.allow_prefix_framing();
    let use_holdout =
        sample.chunk_count >= HOLDOUT_CHUNKS_MIN && sample_valid_len >= HOLDOUT_ROWS_MIN;
    let holdout = use_holdout.then(|| split_holdout_chunks(&sample.radix.rows));
    let (mine_slice, eval_slice): (&[&'a [u8]], &[&'a [u8]]) = match &holdout {
        Some((mine, eval)) => (mine, eval),
        None => (&sample.radix.rows, cap_eval_slice(&sample.radix.rows)),
    };

    let candidates = AnchorCandidates {
        whole_dictionary: whole_dictionary_candidate,
        stride8: allow_prefix && select_anchor_mode_stride8_viable(sample),
        prefix_dictionary: allow_prefix
            .then(|| mine_frequent_prefixes(mine_slice, row_count))
            .flatten(),
    };
    if !candidates.any() && !want_estimate {
        return (
            AnchorChoice::Framed(FramedChoice::Direct(None)),
            empty_estimate,
        );
    }
    select_anchor_mode_evaluate(
        sample,
        config,
        eval_slice,
        EvalMode::new(want_estimate, use_holdout),
        candidates,
        scratch,
    )
}

fn estimate_whole_dictionary_fast_path(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    prefilter: &WholeDictionaryPrefilter,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let eval_slice = cap_eval_slice(&sample.radix.rows);
    let eval_scale = (sample.valid_count() as f64) / (eval_slice.len().max(1) as f64);
    let probe_config = config.with_probe_limits(1024, 3);
    let context = MdlProbeContext {
        sample,
        eval_slice,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: 0,
        full_block_eval: false,
        small_block: sample.estimated_total_raw_bytes() < SMALL_BLOCK_BYTES_MAX,
        config: &probe_config,
    };
    let wd_wire = estimate_whole_dictionary_wire(&context, prefilter, scratch);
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
    const NONE: Self = Self {
        whole_dictionary: None,
        stride8: false,
        prefix_dictionary: None,
    };

    const fn any(&self) -> bool {
        self.whole_dictionary.is_some() || self.stride8 || self.prefix_dictionary.is_some()
    }
}

#[derive(Clone, Copy)]
enum EvalMode {
    Select { use_holdout: bool },
    Estimate { use_holdout: bool },
}

impl EvalMode {
    const fn new(want_estimate: bool, use_holdout: bool) -> Self {
        if want_estimate {
            Self::Estimate { use_holdout }
        } else {
            Self::Select { use_holdout }
        }
    }
}

/// Build the MDL probe context over `eval_slice` and run the candidate tournament. A sample that
/// covers the whole non-null block probes with the block's own config, so the `Direct` symbol
/// table it trains can be reused by the encoder.
fn select_anchor_mode_evaluate<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    eval_slice: &[&[u8]],
    eval_mode: EvalMode,
    candidates: AnchorCandidates<'a>,
    scratch: &mut EncodeScratch,
) -> (AnchorChoice<'a>, ModeEstimate) {
    let (use_holdout, want_estimate) = match eval_mode {
        EvalMode::Select { use_holdout } => (use_holdout, false),
        EvalMode::Estimate { use_holdout } => (use_holdout, true),
    };
    let row_count = sample.row_count();
    // During `estimate()`, never skip Symbol probing on small blocks — otherwise `< 16 KiB`
    // compressible blocks report `Raw` (~uncompressed size) instead of their real `Symbol` size.
    let small_block = !want_estimate && sample.estimated_total_raw_bytes() < SMALL_BLOCK_BYTES_MAX;
    assert!(
        !eval_slice.is_empty(),
        "the eval rows are the non-empty sample, or odd chunks of a >= 128-row holdout split"
    );
    let eval_scale = (sample.valid_count() as f64) / (eval_slice.len() as f64);
    let full_block_eval =
        !small_block && !use_holdout && !sample.has_nulls() && eval_slice.len() == row_count;
    let probe_config = if full_block_eval {
        *config
    } else {
        config.with_probe_limits(1024, 3)
    };
    let row_lens_wire =
        wire_cost::estimate_indexed_packed_u32_slice_scaled(&sample.slot_lens, row_count);
    let context = MdlProbeContext {
        sample,
        eval_slice,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: row_lens_wire as u64,
        full_block_eval,
        small_block,
        config: &probe_config,
    };
    let direct_sample = (!use_holdout).then_some(&sample.radix);
    select_anchor_mode_tournament(&context, candidates, direct_sample, scratch)
}

/// The smallest estimated wire size among `Direct` and the viable `candidates`. Prefix modes
/// must also beat `Direct` by 5%.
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
        AnchorMode::Direct,
        context,
        scratch,
    );
    let direct_wire = u64_to_usize(context.row_lens_wire) + u64_to_usize(direct_estimate.wire_len);
    let direct_residual_mode = direct_estimate.mode;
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
        PREFIX_FRAME_WIRE_PERCENT_MAX
    };
    let prefix_ceiling = (direct_wire * prefix_percent_max) / 100;

    let whole_dictionary_wire = candidates
        .whole_dictionary
        .map(|prefilter| estimate_whole_dictionary_wire(context, &prefilter, scratch));

    if candidates.stride8 {
        let (stride8_wire, stride8_res_mode, trained) = estimate_stride8_wire(context, scratch);
        if stride8_wire <= prefix_ceiling && (stride8_wire as u64) < best_est.body_wire_bytes {
            best_est = ModeEstimate::new(
                stride8_wire as u64,
                AnchorMode::Stride8Prefix,
                stride8_res_mode,
            );
            best_framed = FramedChoice::Stride8Prefix(trained);
        }
    }

    if let Some(prefixes) = candidates.prefix_dictionary {
        let (prefix_wire, prefix_res_mode, trained) =
            estimate_prefix_dictionary_wire(context, &prefixes, scratch);
        if prefix_wire <= prefix_ceiling && (prefix_wire as u64) < best_est.body_wire_bytes {
            best_est = ModeEstimate::new(
                prefix_wire as u64,
                AnchorMode::PrefixDictionary,
                prefix_res_mode,
            );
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
        return (
            AnchorChoice::WholeDictionary {
                fallback: Some(best_framed),
            },
            ModeEstimate::new(
                wd_wire as u64,
                AnchorMode::WholeDictionary,
                ResidualMode::Empty,
            ),
        );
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
}

/// Rows per contiguous sample chunk: four aligned 8-row `Stride8Prefix` groups, so a chunk shows
/// local prefix sharing and runs of repeated values the way the full block does.
const CHUNK_ROWS: usize = 32;
/// Base chunk budget for small/medium pages (`< 16K` rows, e.g. 64–256 KiB pages): `512` rows.
const CHUNKS_SMALL_MAX: usize = 16;
/// Chunk budget for standard analytical pages (`16K..256K` rows, e.g. 1–4 MiB Parquet data pages
/// and DuckDB 122K row groups): `1024` rows, cutting Chao2 error ~2x and eliminating the
/// `Q2 = 0 -> 1` cliff across the 65% `WholeDictionary` threshold.
const CHUNKS_MEDIUM_MAX: usize = 32;
/// Chunk budget for large row-group column chunks (`>= 256K` rows, e.g. 256K–1M+ row Parquet /
/// Arrow chunks): `2048` rows (`<= 0.78%` of the block), keeping expected doubletons `n^2 / N`
/// healthy at high row counts.
const CHUNKS_LARGE_MAX: usize = 64;
/// Row-count threshold where sampling steps from [`CHUNKS_SMALL_MAX`] to [`CHUNKS_MEDIUM_MAX`].
const CHUNKS_MEDIUM_ROWS_MIN: usize = 16_384;
/// Row-count threshold where sampling steps from [`CHUNKS_MEDIUM_MAX`] to [`CHUNKS_LARGE_MAX`].
const CHUNKS_LARGE_ROWS_MIN: usize = 262_144;
const _: () = assert!(CHUNK_ROWS.is_multiple_of(STRIDE8_ROWS));
// Chunk ids, per-row chunk incidence counts, and length histograms are `u16`.
const _: () = assert!(CHUNKS_LARGE_MAX <= u16::MAX as usize);
const _: () = assert!(CHUNK_ROWS * CHUNKS_LARGE_MAX <= u16::MAX as usize);

/// Target number of 32-row chunks to sample for a block of `row_count` rows.
const fn sample_chunks_target(row_count: usize) -> usize {
    if row_count >= CHUNKS_LARGE_ROWS_MIN {
        CHUNKS_LARGE_MAX
    } else if row_count >= CHUNKS_MEDIUM_ROWS_MIN {
        CHUNKS_MEDIUM_MAX
    } else {
        CHUNKS_SMALL_MAX
    }
}

/// Fewest sample chunks for a holdout split (half mine prefixes, half score them).
const HOLDOUT_CHUNKS_MIN: u32 = 4;
/// Fewest valid sample rows for a holdout split, so each half is big enough to mine and score.
const HOLDOUT_ROWS_MIN: usize = 128;
/// Maximum number of odd chunks contributing to `eval_rows` (`<= 8 * 16 = 128` rows), keeping
/// MDL tournament probing `O(1)` even when large blocks sample `32` or `64` chunks for Chao2.
const HOLDOUT_EVAL_CHUNKS_MAX: usize = 8;
/// Rows each evaluation chunk adds to the holdout set while it holds fewer than
/// [`HOLDOUT_EVAL_BYTES_SOFT_MAX`] bytes, and [`HOLDOUT_EVAL_CHUNK_ROWS_LATE`] after that.
const HOLDOUT_EVAL_CHUNK_ROWS: usize = 16;
const HOLDOUT_EVAL_CHUNK_ROWS_LATE: usize = 8;
/// Evaluation bytes after which each later chunk adds fewer rows: every candidate mode trial-
/// encodes the evaluation rows, so long rows would make selection cost grow with row length.
const HOLDOUT_EVAL_BYTES_SOFT_MAX: usize = 6 * 1024;
/// Hard byte cap on `eval_rows` during holdout and non-holdout MDL probing (always keeping at
/// least one `STRIDE8_ROWS`-row group so alignment and estimates stay valid).
const HOLDOUT_EVAL_BYTES_MAX: usize = 32 * 1024;
/// Hard byte budget on [`collect_aligned_chunks`] so 16–64 KiB rows do not scan/hash tens of
/// megabytes during anchor sampling.
const SAMPLE_BYTES_MAX: usize = 128 * 1024;
/// Minimum row floor for byte-budgeted sampling (two `Stride8` groups) so stats stay valid.
const SAMPLE_ROWS_MIN: usize = 16;
/// Blocks below this estimated uncompressed byte volume take the small-block budget tier: skip
/// multi-candidate MDL probing and cap symbol training rounds to 2.
pub(super) const SMALL_BLOCK_BYTES_MAX: usize = 16 * 1024;
const _: () = assert!(HOLDOUT_EVAL_CHUNK_ROWS.is_multiple_of(STRIDE8_ROWS));
const _: () = assert!(HOLDOUT_EVAL_CHUNK_ROWS_LATE.is_multiple_of(STRIDE8_ROWS));
const _: () = assert!(SAMPLE_ROWS_MIN.is_multiple_of(STRIDE8_ROWS));

/// A prefix frame must cost at most this percentage of `Direct`'s estimated wire bytes: it adds
/// an anchor table and a per-row anchor lookup, so it must save at least 5% to be chosen.
const PREFIX_FRAME_WIRE_PERCENT_MAX: usize = 95;
/// Stricter prefix-frame threshold used in the small-block budget tier (where trial symbol
/// training is skipped, so raw prefix savings must clear 20% to outweigh symbol phrase folding).
const SMALL_BLOCK_PREFIX_FRAME_WIRE_PERCENT_MAX: usize = 80;

/// Estimate average valid row length from up to 4 evenly spaced rows in `O(1)`.
fn estimate_avg_row_bytes<'a, R: RowSource<'a>>(rows: &R) -> usize {
    let n = rows.len();
    if n == 0 {
        return 0;
    }
    let probes = [0, n / 3, (2 * n) / 3, n - 1];
    let mut valid = 0usize;
    let mut total_bytes = 0usize;
    for &idx in &probes {
        if let Some(row) = rows.row_opt(idx) {
            valid += 1;
            total_bytes += row.len();
        }
    }
    total_bytes.checked_div(valid).unwrap_or(0)
}

/// Spread aligned `STRIDE8_ROWS`-row groups across `rows` for long-row blocks that exceed
/// [`SAMPLE_BYTES_MAX`].
fn collect_long_row_groups<'a, R: RowSource<'a>>(
    rows: &R,
    est_row_bytes: usize,
    sample_slots: &mut Vec<(bool, &'a [u8])>,
    radix_rows: &mut Vec<&'a [u8]>,
) {
    let group_bytes = est_row_bytes.saturating_mul(STRIDE8_ROWS).max(1);
    let max_groups = rows.len() / STRIDE8_ROWS;
    let groups_target = (SAMPLE_BYTES_MAX / group_bytes)
        .max(SAMPLE_ROWS_MIN / STRIDE8_ROWS)
        .min(max_groups)
        .max(1);
    let start_group8_max = max_groups - 1;
    let mut sampled_bytes = 0usize;
    for group_index in 0..groups_target {
        let start = if groups_target == 1 {
            0
        } else {
            ((group_index * start_group8_max) / (groups_target - 1)) * STRIDE8_ROWS
        };
        for row_index in start..start + STRIDE8_ROWS {
            if let Some(row) = rows.row_opt(row_index) {
                sampled_bytes += row.len();
                sample_slots.push((true, row));
                radix_rows.push(row);
            } else {
                sample_slots.push((false, &[]));
            }
        }
        if sampled_bytes >= SAMPLE_BYTES_MAX && sample_slots.len() >= SAMPLE_ROWS_MIN {
            break;
        }
    }
}

/// Collect up to `sample_chunks_target(row_count)` contiguous `CHUNK_ROWS`-row chunks aligned to
/// `Stride8Prefix` groups, enforcing [`SAMPLE_BYTES_MAX`] (with a [`SAMPLE_ROWS_MIN`] row floor).
fn collect_aligned_chunks<'a, R: RowSource<'a>>(rows: &R) -> SampledChunks<'a> {
    const CHUNK_GROUPS: usize = CHUNK_ROWS / STRIDE8_ROWS;

    let row_count = rows.len();
    let chunks_max = sample_chunks_target(row_count);
    let target_rows = row_count.min(CHUNK_ROWS * chunks_max);
    let est_row_bytes = estimate_avg_row_bytes(rows);
    let mut sample_slots: Vec<(bool, &'a [u8])> = Vec::with_capacity(target_rows.min(2048));
    let mut radix_rows: Vec<&'a [u8]> = Vec::with_capacity(target_rows.min(2048));
    let mut sampled_bytes = 0usize;

    if est_row_bytes.saturating_mul(target_rows) > SAMPLE_BYTES_MAX && row_count > SAMPLE_ROWS_MIN {
        collect_long_row_groups(rows, est_row_bytes, &mut sample_slots, &mut radix_rows);
    } else if row_count <= CHUNK_ROWS * chunks_max {
        for row_index in 0..row_count {
            if let Some(row) = rows.row_opt(row_index) {
                sampled_bytes += row.len();
                sample_slots.push((true, row));
                radix_rows.push(row);
            } else {
                sample_slots.push((false, &[]));
            }
            if sample_slots.len() >= SAMPLE_ROWS_MIN
                && sample_slots.len().is_multiple_of(STRIDE8_ROWS)
                && sampled_bytes >= SAMPLE_BYTES_MAX
            {
                break;
            }
        }
    } else {
        let start_group8_max = (row_count / STRIDE8_ROWS) - CHUNK_GROUPS;
        for chunk_index in 0..chunks_max {
            let start = ((chunk_index * start_group8_max) / (chunks_max - 1)) * STRIDE8_ROWS;
            for row_index in start..start + CHUNK_ROWS {
                if let Some(row) = rows.row_opt(row_index) {
                    sampled_bytes += row.len();
                    sample_slots.push((true, row));
                    radix_rows.push(row);
                } else {
                    sample_slots.push((false, &[]));
                }
            }
            if sampled_bytes >= SAMPLE_BYTES_MAX && sample_slots.len() >= SAMPLE_ROWS_MIN {
                break;
            }
        }
    }
    assert!(
        !sample_slots.is_empty(),
        "encode_source encodes empty blocks before sampling, so there is at least one row"
    );
    assert!(
        sample_slots.len() <= CHUNK_ROWS * chunks_max,
        "all branches sample at most chunks_max chunks of CHUNK_ROWS rows"
    );
    SampledChunks {
        slots: sample_slots,
        radix_rows,
    }
}

/// Cap a non-holdout evaluation slice at [`HOLDOUT_EVAL_BYTES_MAX`] while keeping at least one
/// `STRIDE8_ROWS`-row group.
fn cap_eval_slice<'a, 'b>(rows: &'b [&'a [u8]]) -> &'b [&'a [u8]] {
    if rows.len() <= STRIDE8_ROWS {
        return rows;
    }
    let mut bytes = 0usize;
    let mut kept = 0usize;
    for group in rows.chunks(STRIDE8_ROWS) {
        if kept >= STRIDE8_ROWS && bytes >= HOLDOUT_EVAL_BYTES_MAX {
            break;
        }
        for &row in group {
            bytes += row.len();
        }
        kept += group.len();
    }
    &rows[..kept]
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
    /// Distinct row -> (last chunk id, chunk incidence count). Uses randomized SipHash so
    /// adversarial colliding rows cannot degrade sampling to `O(S^2 * L)`.
    unique_map: HashMap<&'a [u8], (u16, u16)>,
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
        let first_bytes = chunk[0].1;
        let mut all_same = true;
        // Boyer-Moore majority vote over all slots (NULL slots vote for `&[]`).
        let mut majority = first_bytes;
        let mut majority_balance = 0i32;
        for &(valid, row) in chunk {
            if row != first_bytes {
                all_same = false;
            }
            if majority_balance == 0 {
                majority = row;
                majority_balance = 1;
            } else if row == majority {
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
            let exception_count = chunk.iter().filter(|&&(_, r)| r != majority).count();
            self.chunk_exception_rates
                .push((exception_count as f32) / (chunk.len() as f32));
        }
        self.add_stride8_chunk(chunk);
    }

    /// Add one valid row of chunk `chunk_id` to the byte, length, and distinct-row tallies.
    fn add_valid_row(&mut self, row: &'a [u8], chunk_id: u16) {
        let row_len: u32 = narrow(row.len());
        self.sampled_bytes += row_len;
        if row.len() <= 64 {
            self.length_histogram[row.len()] += 1;
        }
        if !self.byte_mask_saturated {
            for chunk in row.chunks(64) {
                for &byte in chunk {
                    self.byte_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
                }
                if mask_popcount(self.byte_mask) > RADIX64_DISTINCT_BYTES_MAX {
                    self.byte_mask_saturated = true;
                    break;
                }
            }
        }
        match self.unique_map.get_mut(row) {
            Some(entry) => {
                if entry.0 != chunk_id {
                    entry.0 = chunk_id;
                    entry.1 += 1; // At most `CHUNKS_LARGE_MAX` (64): cannot overflow `u16`.
                }
            }
            None => {
                self.unique_map.insert(row, (chunk_id, 1));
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
            let chunk_count = self.unique_map[row].1;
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
    if sample.sampled_slots as usize >= row_count || sample.singleton_count == 0 {
        return (observed_unique, sample.unique_bytes as usize);
    }

    let distinct_max = valid_count.max(observed_unique);
    let sampled_chunks = sample.chunk_count as f64;
    let rows_per_chunk = (sample.sampled_slots as f64) / sampled_chunks;
    let total_chunks = (row_count as f64) / rows_per_chunk;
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
    let singleton_len_average = (sample.singleton_bytes as f64) / singletons;
    let unique_bytes_estimate =
        sample.unique_bytes as usize + f64_to_usize((new_estimate * singleton_len_average).round());
    (distinct_estimate, unique_bytes_estimate)
}

/// Symbol dictionary state carried out of [`estimate_framed_residuals_wire`] for anchor-payload
/// estimation and optional `full_block_eval` reuse.
enum ResidualSymbol {
    /// Residuals short-circuited before symbol training (`Empty`, `Radix4`, or high-entropy
    /// `Radix64`), or the trained table was empty.
    None,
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
    /// `true` iff the winning residual representation already pays for `symbol_table` on the wire.
    pays_symbol_table: bool,
    symbol: ResidualSymbol,
}

impl ResidualEstimate {
    /// An estimate whose residuals carry no symbol table.
    const fn without_symbol(wire_len: u64, mode: ResidualMode) -> Self {
        Self {
            wire_len,
            mode,
            pays_symbol_table: false,
            symbol: ResidualSymbol::None,
        }
    }

    fn into_trained_symbol(self) -> Option<TrainedSymbol> {
        match self.symbol {
            ResidualSymbol::Trained(trained) => Some(trained),
            ResidualSymbol::None | ResidualSymbol::Probed { .. } => None,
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
    total_sample_bytes: usize,
    row_count: usize,
    scale: f64,
    best_wire: &mut usize,
    best_mode: &mut ResidualMode,
) -> Option<(u64, ResidualMode)> {
    if let Some((wire_estimate, mode, high_entropy)) = estimate_framed_residuals_wire_radix4(
        residual_rows,
        radix_sample,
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

fn estimate_framed_residuals_wire(
    residual_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    precomputed_sample: Option<&RadixSample<'_>>,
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

    // 1. Raw baseline (exact v2 `[7] RESIDUALS`: includes `4 * G` offsets for PrefixDictionary).
    let mut best_wire = wire_cost::raw_residual_wire_len(
        anchor_mode,
        context.row_count as usize,
        scale_bytes(total_sample_bytes, scale),
    );
    let mut best_mode = ResidualMode::Raw;
    let mut best_pays_symbol = false;

    // 2 & 3. Radix4 (`SkeletonNibble16` / `Nibble16`) and Radix64 (`Alphabet64`).
    if context.config.allow_radix()
        && let Some((fast_radix_wire, fast_radix_mode)) = estimate_framed_radix_best(
            residual_rows,
            radix_sample,
            total_sample_bytes,
            context.row_count as usize,
            scale,
            &mut best_wire,
            &mut best_mode,
        )
    {
        return ResidualEstimate::without_symbol(fast_radix_wire, fast_radix_mode);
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
        context,
        scratch,
    );
    if let Some(symbol_estimate) = symbol_wire
        && symbol_estimate < best_wire
    {
        best_wire = symbol_estimate;
        best_mode = ResidualMode::Symbol;
        best_pays_symbol = true;
    }

    ResidualEstimate {
        wire_len: best_wire as u64,
        mode: best_mode,
        pays_symbol_table: best_pays_symbol,
        symbol,
    }
}

/// Evaluate the `Symbol` residual candidate via a materialized `full_block_eval`
/// table, or a scratch-resident probe when `!full_block_eval`.
fn estimate_framed_residuals_wire_symbol_stage(
    residual_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    total_sample_bytes: usize,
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
        let wire = estimate_framed_residuals_wire_symbol(
            residual_rows,
            &trained,
            total_sample_bytes,
            context,
            scratch,
        );
        return (wire, ResidualSymbol::Trained(trained));
    }
    let Some(SymbolProbeResult {
        table_wire_len,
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
        },
        scratch,
    )
    else {
        return (None, ResidualSymbol::None);
    };
    let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled(
        &residual_token_offsets,
        context.row_count as usize,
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
    ) = count_radix4_wire(&residual_rows, radix_sample, total_sample_bytes)?;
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
    total_sample_bytes: usize,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    let (symbol_table, encoder) = trained;
    if encoder.is_empty() || !symbol_table.has_multi_byte_phrases() {
        return None;
    }
    let mut token_offsets = Vec::with_capacity(residual_rows.len() + 1);
    encoder.count_rows_uniform(&residual_rows, scratch.short2_mut(), &mut token_offsets);
    let _ = total_sample_bytes;
    let sample_payload = symbol_table.payload_byte_len(token_offsets[residual_rows.len()] as usize);
    let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled(
        &token_offsets,
        context.row_count as usize,
    );
    Some(wire_cost::symbol_residual_total_wire_len(
        symbol_table.wire_len(),
        scale_bytes(sample_payload, context.eval_scale),
        offsets_wire,
    ))
}

/// Estimate compressed wire bytes of an anchor payload (scaled by `anchor_scale`, `1.0` for
/// fixed dictionaries like `PrefixDictionary` or `scale` for `Stride8Prefix`), accounting for any
/// `SymbolTable` overhead not already paid by the residual stream.
fn estimate_anchor_payload_wire(
    anchor_slices: &[&[u8]],
    raw_sample_bytes: usize,
    anchor_scale: f64,
    residual_estimate: &ResidualEstimate,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> usize {
    if raw_sample_bytes == 0 {
        return 0;
    }
    let raw_full = scale_bytes(raw_sample_bytes, anchor_scale);
    if context.small_block {
        return raw_full;
    }

    let (trained, symbol_table_extra) = match &residual_estimate.symbol {
        ResidualSymbol::Probed {
            table_wire_len,
            anchor_payload_bytes,
        } => {
            let extra = if residual_estimate.pays_symbol_table {
                0
            } else {
                *table_wire_len as usize
            };
            let compressed_full =
                extra + scale_bytes(u64_to_usize(*anchor_payload_bytes), anchor_scale);
            return compressed_full.min(raw_full);
        }
        ResidualSymbol::Trained(existing) => {
            let extra = if residual_estimate.pays_symbol_table {
                0
            } else {
                existing.0.wire_len()
            };
            (existing, extra)
        }
        ResidualSymbol::None => {
            return estimate_anchor_payload_wire_standalone(
                anchor_slices,
                raw_sample_bytes,
                anchor_scale,
                raw_full,
                context.config,
                scratch,
            );
        }
    };

    encode_anchor_sample_with_choice(
        anchor_slices,
        AnchorSampleScale {
            raw_sample_bytes,
            anchor_scale,
            raw_full,
        },
        trained,
        symbol_table_extra,
        scratch,
    )
}

/// Standalone anchor-payload wire estimate (used by `WholeDictionary` and radix-residual framed
/// modes where no residual symbol table exists).
fn estimate_anchor_payload_wire_standalone(
    anchor_slices: &[&[u8]],
    _raw_sample_bytes: usize,
    anchor_scale: f64,
    raw_full: usize,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> usize {
    if raw_full < COMPACT_ANCHOR_MIN_BYTES {
        return raw_full;
    }
    match SymbolTable::probe_wire_sizes(
        &anchor_slices,
        &[],
        raw_full,
        config,
        SymbolProbeTargets {
            rows: &[],
            anchor_slices,
        },
        scratch,
    ) {
        Some(SymbolProbeResult {
            table_wire_len,
            anchor_payload_bytes,
            ..
        }) => {
            let compressed_full = table_wire_len as usize
                + scale_bytes(u64_to_usize(anchor_payload_bytes), anchor_scale);
            compressed_full.min(raw_full)
        }
        None => raw_full,
    }
}

struct AnchorSampleScale {
    raw_sample_bytes: usize,
    anchor_scale: f64,
    raw_full: usize,
}

fn encode_anchor_sample_with_choice(
    anchor_slices: &[&[u8]],
    scale: AnchorSampleScale,
    trained: &TrainedSymbol,
    symbol_table_extra: usize,
    scratch: &mut EncodeScratch,
) -> usize {
    let (symbol_table, encoder) = trained;
    let mut flat = Vec::with_capacity(scale.raw_sample_bytes);
    for &anchor in anchor_slices {
        flat.extend_from_slice(anchor);
    }
    if symbol_table.symbol_count() > 0 && encoder.covers_all_bytes(&flat) {
        let token_count = encoder.count_slice_tokens(&flat, scratch.short2_mut());
        let compressed_len = symbol_table.payload_byte_len(token_count);
        let compressed_full = symbol_table_extra + scale_bytes(compressed_len, scale.anchor_scale);
        compressed_full.min(scale.raw_full)
    } else {
        scale.raw_full
    }
}

/// Shared MDL probe context passed to per-mode candidate estimators.
struct MdlProbeContext<'a> {
    sample: &'a AnchorSample<'a>,
    eval_slice: &'a [&'a [u8]],
    row_count: u32,
    eval_scale: f64,
    /// Estimated full-block row-length wire bytes.
    row_lens_wire: u64,
    full_block_eval: bool,
    /// `true` for blocks below [`SMALL_BLOCK_BYTES_MAX`] that skip trial symbol training during
    /// anchor selection.
    small_block: bool,
    config: &'a CodecConfig,
}

/// Split the valid sample rows into `CHUNK_ROWS`-row chunks: even chunks mine prefixes, and up to
/// [`HOLDOUT_EVAL_CHUNKS_MAX`] evenly spaced odd chunks score them (preserving 8-row `Stride8`
/// group alignment inside each evaluated chunk).
fn split_holdout_chunks<'a>(rows: &[&'a [u8]]) -> (Vec<&'a [u8]>, Vec<&'a [u8]>) {
    let total_chunks = rows.len().div_ceil(CHUNK_ROWS);
    let odd_chunks = total_chunks / 2;
    // Stride across odd chunks when large blocks sample >16 chunks so `eval_rows` stays bounded
    // at `<= HOLDOUT_EVAL_CHUNKS_MAX * HOLDOUT_EVAL_CHUNK_ROWS` (128 rows) while still spanning
    // the full block.
    let odd_stride = (odd_chunks / HOLDOUT_EVAL_CHUNKS_MAX).max(1);
    let mut mine_rows = Vec::with_capacity(rows.len() / 2);
    // A presizing hint (six full evaluation chunks); the vector grows if more rows arrive.
    let mut eval_rows = Vec::with_capacity(6 * HOLDOUT_EVAL_CHUNK_ROWS);
    let mut eval_bytes = 0usize;
    let mut eval_chunks_taken = 0usize;
    for (chunk_index, chunk) in rows.chunks(CHUNK_ROWS).enumerate() {
        if chunk_index % 2 == 0 {
            mine_rows.extend_from_slice(chunk);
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
                for &row in group {
                    eval_bytes += row.len();
                    eval_rows.push(row);
                }
                added_in_chunk += group.len();
            }
            eval_chunks_taken += 1;
        }
    }
    (mine_rows, eval_rows)
}

fn estimate_whole_dictionary_wire(
    context: &MdlProbeContext<'_>,
    prefilter: &WholeDictionaryPrefilter,
    scratch: &mut EncodeScratch,
) -> usize {
    let distinct_estimate = u64_to_usize(prefilter.distinct_estimate);
    let unique_bytes_estimate = u64_to_usize(prefilter.unique_bytes_estimate);
    let mini_ids_wire = u64_to_usize(prefilter.mini_ids_wire);
    let empty_residual = ResidualEstimate::without_symbol(0, ResidualMode::Empty);

    let flat_wire = wire_cost::flat_anchors_wire_len(distinct_estimate, unique_bytes_estimate);
    if unique_bytes_estimate < COMPACT_ANCHOR_MIN_BYTES || distinct_estimate < 2 {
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

    let (probe_rows, probe_bytes) = estimate_whole_dictionary_wire_probe(
        &sorted_unique,
        use_front_coding.then_some(sample_lcps.as_slice()),
    );
    let target_payload_bytes = if use_front_coding {
        estimate_whole_dictionary_wire_suffix_bytes(
            context.sample,
            sample_total_lcp,
            unique_bytes_estimate,
        ) + distinct_estimate * 2
    } else {
        unique_bytes_estimate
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
    let compact_anchor_wire = if use_front_coding {
        let fc = wire_cost::front_coded16_anchors_wire_len(distinct_estimate, target_payload_bytes);
        let fc_sym = if context.config.allow_front_coded_symbol16() {
            wire_cost::front_coded_symbol16_anchors_wire_len(distinct_estimate, anchor_payload_wire)
        } else {
            usize::MAX
        };
        fc.min(fc_sym)
    } else {
        let sample_anchor_lens: Vec<u32> = sorted_unique
            .iter()
            .map(|anchor| narrow(anchor.len()))
            .collect();
        let tok_counts_est = wire_cost::estimate_indexed_packed_u32_slice_scaled(
            &sample_anchor_lens,
            distinct_estimate,
        );
        wire_cost::symbol_flat_anchors_wire_len(tok_counts_est, anchor_payload_wire)
    };
    flat_wire.min(compact_anchor_wire) + mini_ids_wire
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

fn estimate_stride8_wire(
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let eval_len = context.eval_slice.len();
    let mut anchors: Vec<&[u8]> = Vec::with_capacity(eval_len.div_ceil(STRIDE8_ROWS));
    let mut anchor_lens: Vec<u32> = Vec::with_capacity(eval_len.div_ceil(STRIDE8_ROWS));
    let mut prefix_lens: Vec<u32> = Vec::with_capacity(eval_len);
    let mut residuals: Vec<&[u8]> = Vec::with_capacity(eval_len);
    let mut anchor_bytes = 0usize;

    for group in context.eval_slice.chunks(STRIDE8_ROWS) {
        let anchor = group[0];
        anchors.push(anchor);
        anchor_lens.push(narrow(anchor.len()));
        anchor_bytes += anchor.len();
        // Stride8 prefix lengths are stored as `u16` (here and below). Clamping is lossless: a
        // shorter shared prefix is still a prefix, and the remaining bytes go to the residual.
        let anchor_prefix_len = anchor.len().min(usize::from(u16::MAX));
        prefix_lens.push(narrow(anchor_prefix_len));
        residuals.push(&anchor[anchor_prefix_len..]);
        let anchor_cap = &anchor[..anchor_prefix_len];
        for &row in &group[1..] {
            let row_cap = &row[..row.len().min(usize::from(u16::MAX))];
            let prefix_len = lcp_len(anchor_cap, row_cap);
            prefix_lens.push(narrow(prefix_len));
            residuals.push(&row[prefix_len..]);
        }
    }

    let residual_estimate = estimate_framed_residuals_wire(
        &residuals,
        &anchors,
        None,
        AnchorMode::Stride8Prefix,
        context,
        scratch,
    );
    let full_anchor_count = (context.row_count as usize).div_ceil(STRIDE8_ROWS);
    let raw_anchor_full = scale_bytes(anchor_bytes, context.eval_scale);
    let flat_anchor_wire = wire_cost::flat_anchors_wire_len(full_anchor_count, raw_anchor_full);
    let anchor_table_wire = if raw_anchor_full >= COMPACT_ANCHOR_MIN_BYTES {
        let anchor_payload_wire = estimate_anchor_payload_wire(
            &anchors,
            anchor_bytes,
            context.eval_scale,
            &residual_estimate,
            context,
            scratch,
        );
        let tok_counts_est =
            wire_cost::estimate_indexed_packed_u32_slice_scaled(&anchor_lens, full_anchor_count);
        flat_anchor_wire.min(wire_cost::symbol_flat_anchors_wire_len(
            tok_counts_est,
            anchor_payload_wire,
        ))
    } else {
        flat_anchor_wire
    };
    let prefix_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled(
        &prefix_lens,
        context.row_count as usize,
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
    let constant_fraction = (sample.constant_chunks as f64) / (sample.chunk_count as f64);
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
        f64_to_usize((matched_bytes as f64) * (row_count as f64) / (sample_len as f64));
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
        "the mined sample is at most CHUNK_ROWS * CHUNKS_LARGE_MAX rows, so u16 bucket counts cannot overflow"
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
        assert_eq!(sample.chunk_count as usize, CHUNKS_MEDIUM_MAX);
        assert!(
            sample.doubleton_count > 0,
            "1024-row sample of 250k pool should observe at least one cross-chunk doubleton"
        );
        let (distinct_est, _) = extrapolate_whole_dictionary_cardinality(&sample);
        assert!(
            distinct_est * 100 > row_count * 65,
            "expected >65% distinct estimate (above old 63.2% pre-clamp cap) for ~88% distinct column, got {distinct_est}/{row_count}"
        );
    }

    #[test]
    fn adaptive_chunk_sampling_and_holdout_eval_cap() {
        let storage: Vec<[u8; 8]> = (0..CHUNKS_LARGE_ROWS_MIN)
            .map(|i| (i as u64).to_le_bytes())
            .collect();
        let all_refs: Vec<&[u8]> = storage.iter().map(<[u8; 8]>::as_slice).collect();

        for (row_count, expected_chunks) in [
            (4_096usize, CHUNKS_SMALL_MAX),
            (CHUNKS_MEDIUM_ROWS_MIN, CHUNKS_MEDIUM_MAX),
            (CHUNKS_LARGE_ROWS_MIN, CHUNKS_LARGE_MAX),
        ] {
            let sample =
                collect_anchor_sample(&SliceRows::new(&all_refs[..row_count], None).expect("rows"));
            assert_eq!(sample.chunk_count as usize, expected_chunks);
            assert_eq!(sample.sampled_slots as usize, expected_chunks * CHUNK_ROWS);

            let (mine_rows, eval_rows) = split_holdout_chunks(&sample.radix.rows);
            assert_eq!(mine_rows.len(), (expected_chunks / 2) * CHUNK_ROWS);
            assert!(
                eval_rows.len() <= HOLDOUT_EVAL_CHUNKS_MAX * HOLDOUT_EVAL_CHUNK_ROWS,
                "eval_rows ({}) must stay capped at <= 128 rows for {row_count}-row block",
                eval_rows.len()
            );
            assert_eq!(
                eval_rows.len() % STRIDE8_ROWS,
                0,
                "eval_rows must preserve STRIDE8_ROWS alignment"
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
        assert_eq!(long_sample.sampled_slots as usize, SAMPLE_ROWS_MIN);
        assert_eq!(cap_eval_slice(&long_sample.radix.rows).len(), STRIDE8_ROWS);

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
}
