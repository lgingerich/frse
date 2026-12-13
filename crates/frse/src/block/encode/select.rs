//! Holdout sample-based MDL anchor mode selection, LCP-interval prefix mining, and shared wire
//! estimators for Stage 1 anchor framing and Stage 2 residual coding.

use std::sync::Arc;

use super::anchor::{
    encode_prefix_dictionary_match, for_each_stride8_group_row, prefix_first_byte_buckets,
};
use super::inspect::{
    AnchorSample, CHUNK_ROWS, SampleSlot, extrapolate_whole_dictionary_cardinality, scale_bytes,
};
use super::residual::{
    RadixWireCount, count_radix4_wire, count_radix64_wire, select_symbol_table_scaled,
};
use super::{
    COMPACT_ANCHOR_MIN_BYTES, COMPACT_WHOLE_DICT_MIN_ENTRIES, FRONT_CODING_SAVING_RATIO_MIN,
};
use crate::block::wire_cost;
use crate::block::{AnchorMode, PREFIX_DICTIONARY_PREFIXES_MAX, ResidualMode, STRIDE8_ROWS};
use crate::codecs::radix::{RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{
    EncodeScratch, SymbolEncoder, SymbolProbeKind, SymbolProbeResult, SymbolTable,
};
use crate::config::{CodecConfig, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX};
use crate::util::bytes::{FIBONACCI_HASH_MULTIPLIER, lcp_len};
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

/// Execution policy for MDL residual and anchor probing across `select` and `estimate`.
#[derive(Clone, Copy)]
pub(super) enum ProbePolicy {
    /// Small-block tournament (`< SMALL_BLOCK_BYTES_MAX`): skip trial symbol training and compare
    /// raw/radix wire sizes directly.
    SmallBlockSkipSymbol,
    /// Full non-null block tournament: materialize the winning `SymbolTable` + `SymbolEncoder` so
    /// the final block emitter reuses it without re-training.
    FullBlockMaterialize,
    /// Holdout/sampled tournament: probe symbol wire sizes in-sample in scratch without
    /// allocating `SymbolTable` / `SymbolEncoder`.
    TournamentProbe,
    /// External [`FrseEncoder::estimate`](crate::FrseEncoder::estimate) sizing over a block-wide
    /// strided sample.
    BlockEstimate {
        /// When `true`, score symbol payloads on the disjoint validation holdout and scale back.
        out_of_sample: bool,
    },
}

impl ProbePolicy {
    #[inline]
    const fn skip_symbol(self) -> bool {
        matches!(self, Self::SmallBlockSkipSymbol)
    }

    #[inline]
    const fn materialize_symbol(self) -> bool {
        matches!(self, Self::FullBlockMaterialize)
    }

    #[inline]
    const fn out_of_sample(self) -> bool {
        matches!(
            self,
            Self::BlockEstimate {
                out_of_sample: true
            }
        )
    }
}

/// How residual rows map to active 64-row group slots for `IndexedPackedU32` token-count sizing.
#[derive(Clone, Copy)]
pub(super) enum ActiveSlotAccounting {
    /// Tournament window of `slot_count` NULL-aligned slots; non-empty count is measured on the
    /// mode's post-stripping `residual_rows`.
    WindowSlots(u32),
    /// Strided estimate tracking represented active slots and visited non-empty residuals
    /// explicitly (accounting for both NULLs and capped empty rows).
    Explicit {
        total_slots: u32,
        nonempty_slots: u32,
    },
}

impl ActiveSlotAccounting {
    fn resolve(self, residual_rows: &[&[u8]]) -> Option<(usize, usize)> {
        match self {
            Self::Explicit {
                total_slots,
                nonempty_slots,
            } => Some((total_slots as usize, nonempty_slots as usize)),
            Self::WindowSlots(slots) if (slots as usize) > residual_rows.len() => {
                let nonempty = residual_rows.iter().filter(|row| !row.is_empty()).count();
                Some((slots as usize, nonempty))
            }
            Self::WindowSlots(_) => None,
        }
    }
}

/// Shared MDL probe context passed to per-mode candidate estimators in `select` and `estimate`.
pub(super) struct MdlProbeContext<'a> {
    pub(super) sample: &'a AnchorSample<'a>,
    pub(super) slot_accounting: ActiveSlotAccounting,
    pub(super) row_count: u32,
    pub(super) eval_scale: f64,
    /// Estimated full-block row-length wire bytes.
    pub(super) row_lens_wire: u64,
    pub(super) policy: ProbePolicy,
    pub(super) config: &'a CodecConfig,
}

/// Borrowed evaluation window pairing NULL-aligned slots with their extracted valid rows.
#[derive(Clone, Copy)]
struct EvalWindow<'a> {
    slots: &'a [SampleSlot<'a>],
    valid: &'a [&'a [u8]],
}

/// Fewest sample chunks for a holdout split (half mine prefixes, half score them).
const HOLDOUT_CHUNKS_MIN: u32 = 4;
/// Fewest valid sample rows for a holdout split, so each half is big enough to mine and score.
const HOLDOUT_ROWS_MIN: usize = 128;
/// Maximum number of odd chunks contributing to `eval_slots` (`<= 8 * 32 = 256` rows), keeping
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
/// Blocks below this estimated uncompressed byte volume take the small-block budget tier: skip
/// multi-candidate MDL probing and cap symbol training rounds to 2.
pub(super) const SMALL_BLOCK_BYTES_MAX: usize = 16 * 1024;
/// Stricter prefix-frame threshold used in the small-block budget tier (where trial symbol
/// training is skipped, so raw prefix savings must clear 20% to outweigh symbol phrase folding).
const SMALL_BLOCK_PREFIX_FRAME_WIRE_PERCENT_MAX: usize = 80;

/// Probe-only symbol capacity/round caps for sampled MDL tournaments (comparing relative frame
/// wire sizes does not require full 4096-symbol training).
const TOURNAMENT_PROBE_SYMBOLS_MAX: u16 = 1024;
const TOURNAMENT_PROBE_ROUNDS_MAX: u8 = 3;

/// `WholeDictionary` prefilter fast-path ratio: fast-path without running the framed MDL
/// tournament when the sample repeats strongly (`<= 50%` distinct) and extrapolated dictionary
/// RAM is at most `1 / WHOLE_DICT_FAST_PATH_RAW_DIVISOR` (`25%`) of raw bytes.
const WHOLE_DICT_FAST_PATH_RAW_DIVISOR: usize = 4;
/// `WholeDictionary` tournament viability threshold: extrapolated dictionary RAM must be at most
/// `65%` of raw bytes (or each distinct value must cover at least 2 rows on average).
const WHOLE_DICT_VIABLE_RAW_PERCENT_MAX: usize = 65;
/// Skip standalone symbol probing on non-front-coding `WholeDictionary` when `Direct` already
/// chose high-entropy radix and valid rows are `>= 95%` distinct (negligible deduplication).
const WHOLE_DICT_SKIP_HIGH_ENTROPY_UNIQUE_PERCENT_MIN: usize = 95;
/// Row and byte caps for strided `WholeDictionary` anchor-payload probing (`<= 128` rows, `<= 8 KiB`).
const WHOLE_DICT_PROBE_ROWS_MAX: usize = 128;
const WHOLE_DICT_PROBE_BYTES_MAX: usize = 8 * 1024;

/// Shortest prefix [`mine_frequent_prefixes`] keeps.
const MINED_PREFIX_LEN_MIN: usize = 12;
/// Longest prefix the LCP-interval scan mines: deeper shared runs mine their first 256 bytes.
/// Rows that share more than that are mostly repeats, which `WholeDictionary` handles, and the cap
/// keeps a few long rows from filling the prefix table with near-whole-row anchors.
const MINED_PREFIX_LEN_MAX: usize = 256;
/// Row-head bytes hashed by the mining pre-filter, read from every row at least
/// `MINED_PREFIX_LEN_MIN` long.
const MINED_PREFIX_HEAD_BYTES: usize = 4;
/// Minimum sample size and support floor (`max(sample_len / 64, 4)`) for prefix mining.
const PREFIX_MINE_SAMPLE_MIN: usize = 16;
const PREFIX_MINE_SUPPORT_DIVISOR: usize = 64;
const PREFIX_MINE_SUPPORT_MIN: usize = 4;

const _: () = assert!(HOLDOUT_EVAL_CHUNK_ROWS.is_multiple_of(STRIDE8_ROWS));
const _: () = assert!(HOLDOUT_EVAL_CHUNK_ROWS_LATE.is_multiple_of(STRIDE8_ROWS));
const _: () = assert!(MINED_PREFIX_LEN_MIN >= MINED_PREFIX_HEAD_BYTES);
const _: () = assert!(MINED_PREFIX_LEN_MIN >= 4);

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
            WholeDictPrefilterOutcome::Skip => None,
            WholeDictPrefilterOutcome::Compete(candidate) => Some(candidate),
            WholeDictPrefilterOutcome::FastPath => {
                return AnchorChoice::WholeDictionary { fallback: None };
            }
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
}

/// Outcome of Stage 1 `WholeDictionary` pre-filtering before the framed MDL tournament.
enum WholeDictPrefilterOutcome {
    /// Disabled or ruled out before the tournament.
    Skip,
    /// Viable candidate that should compete in the MDL tournament.
    Compete(WholeDictionaryPrefilter),
    /// Strong repetition and small extrapolated dictionary: fast-path directly to
    /// `WholeDictionary` without running the framed MDL tournament.
    FastPath,
}

fn prefilter_whole_dictionary(
    sample: &AnchorSample<'_>,
    allow_whole_dictionary: bool,
) -> WholeDictPrefilterOutcome {
    if !allow_whole_dictionary {
        return WholeDictPrefilterOutcome::Skip;
    }
    let total_raw_estimate = sample.estimated_total_raw_bytes();
    let prefilter = estimate_whole_dictionary_prefilter(sample);
    // Reject dictionaries predicted to exceed the emitter's `16 MiB` anchor-bytes abort cap before
    // paying for an `O(N)` HashMap build or underestimating via fast-path.
    if u64_to_usize(prefilter.unique_bytes_estimate) > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX {
        return WholeDictPrefilterOutcome::Skip;
    }
    // Fast-path WholeDictionary only when the observed sample itself shows strong repetition
    // (`<= 50%` distinct valid rows) and the extrapolated dictionary is at most a quarter of
    // the raw bytes.
    let sample_repeats_strongly = sample.sampled_valid_count > 0
        && sample.unique_rows.len() * 2 <= sample.sampled_valid_count as usize;
    let dictionary_ram = u64_to_usize(prefilter.whole_dictionary_ram);
    if sample_repeats_strongly
        && dictionary_ram * WHOLE_DICT_FAST_PATH_RAW_DIVISOR <= total_raw_estimate
    {
        return WholeDictPrefilterOutcome::FastPath;
    }
    if select_anchor_mode_whole_dictionary_viable(sample, &prefilter, total_raw_estimate) {
        WholeDictPrefilterOutcome::Compete(prefilter)
    } else {
        WholeDictPrefilterOutcome::Skip
    }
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
    let dictionary_compact = u64_to_usize(prefilter.whole_dictionary_ram) * 100
        <= total_raw_estimate * WHOLE_DICT_VIABLE_RAW_PERCENT_MAX;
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

/// Build the MDL probe context over `eval` and run the candidate tournament. A sample that covers
/// the whole non-null block probes with the block's own config, so the `Direct` symbol table it
/// trains can be reused by the encoder.
fn select_anchor_mode_evaluate<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    eval: EvalWindow<'_>,
    use_holdout: bool,
    candidates: AnchorCandidates<'a>,
    scratch: &mut EncodeScratch,
) -> AnchorChoice<'a> {
    let row_count = sample.row_count();
    let small_block = sample.estimated_total_raw_bytes() < SMALL_BLOCK_BYTES_MAX;
    assert!(
        !eval.valid.is_empty(),
        "the eval rows are the non-empty sample, or odd chunks of a >= 128-row holdout split"
    );
    let eval_scale = (sample.valid_count() as f64) / (eval.valid.len() as f64);
    let full_block_eval =
        !small_block && !use_holdout && !sample.has_nulls() && eval.valid.len() == row_count;
    let policy = if small_block {
        ProbePolicy::SmallBlockSkipSymbol
    } else if full_block_eval {
        ProbePolicy::FullBlockMaterialize
    } else {
        ProbePolicy::TournamentProbe
    };
    let probe_config = if full_block_eval {
        *config
    } else {
        config.with_probe_limits(TOURNAMENT_PROBE_SYMBOLS_MAX, TOURNAMENT_PROBE_ROUNDS_MAX)
    };
    let row_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &sample.slot_lens,
        row_count,
        sample.has_nulls(),
        sample.active_group_count(),
    );
    let context = MdlProbeContext {
        sample,
        slot_accounting: ActiveSlotAccounting::WindowSlots(narrow(eval.slots.len())),
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: row_lens_wire as u64,
        policy,
        config: &probe_config,
    };
    // Holdout split is strictly for `PrefixDictionary`; `Direct` always reuses the full
    // `sample.radix` (avoiding redundant re-sampling and small-sample bigram bias).
    select_anchor_mode_tournament(&context, eval, candidates, Some(&sample.radix), scratch)
}

/// The smallest estimated wire size among `Direct` and the viable `candidates`. Prefix modes
/// must also clear [`CodecConfig::indirection_margin_percent`] over `Direct`.
fn select_anchor_mode_tournament<'a>(
    context: &MdlProbeContext<'_>,
    eval: EvalWindow<'_>,
    candidates: AnchorCandidates<'a>,
    direct_sample: Option<&RadixSample<'_>>,
    scratch: &mut EncodeScratch,
) -> AnchorChoice<'a> {
    let direct_estimate = estimate_framed_residuals_wire(
        eval.valid,
        &[],
        direct_sample,
        None,
        AnchorMode::Direct,
        context,
        scratch,
    );
    let direct_wire = u64_to_usize(context.row_lens_wire) + u64_to_usize(direct_estimate.wire_len);
    let direct_is_high_entropy_radix = direct_estimate.is_high_entropy_radix();
    let direct_trained = context
        .policy
        .materialize_symbol()
        .then(|| direct_estimate.into_trained_symbol())
        .flatten();

    let mut best_framed = FramedChoice::Direct(direct_trained);
    let mut best_wire = direct_wire as u64;
    let prefix_percent_max = if context.policy.skip_symbol() {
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
        let (wire, _, trained) = estimate_stride8_wire(context, eval, scratch);
        if wire <= prefix_ceiling && (wire as u64) < best_wire {
            best_wire = wire as u64;
            best_framed = FramedChoice::Stride8Prefix(trained);
        }
    }

    if let Some(prefixes) = candidates.prefix_dictionary {
        let (wire, _, trained) =
            estimate_prefix_dictionary_wire(context, eval.valid, &prefixes, scratch);
        if wire <= prefix_ceiling && (wire as u64) < best_wire {
            best_wire = wire as u64;
            best_framed = FramedChoice::PrefixDictionary {
                prefixes,
                trained_symbol: trained,
            };
        }
    }

    if let Some(wd_wire) = whole_dictionary_wire
        && wd_wire < direct_wire
        && (wd_wire as u64) <= best_wire
    {
        return AnchorChoice::WholeDictionary {
            fallback: Some(best_framed),
        };
    }

    AnchorChoice::Framed(best_framed)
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

/// Symbol dictionary state carried out of [`estimate_framed_residuals_wire`] for anchor-payload
/// estimation and optional `FullBlockMaterialize` reuse.
enum ResidualSymbol {
    /// Residuals short-circuited on a high-entropy radix mode before symbol training.
    ShortCircuitedHighEntropy,
    /// Symbol training was not run (`Empty` residuals or `SmallBlockSkipSymbol`), or the trained
    /// table had no multi-byte phrases.
    NotTrained,
    /// Materialized `FullBlockMaterialize` trained table.
    Trained(TrainedSymbol),
    /// Scratch-resident MDL probe result (no `SymbolTable` / `SymbolEncoder` allocated).
    Probed {
        table_wire_len: u32,
        anchor_payload_bytes: u64,
    },
}

/// Residual sample MDL estimate returned by [`estimate_framed_residuals_wire`].
pub(super) struct ResidualEstimate {
    /// Estimated full-block residual wire bytes (block wire sizes can exceed 4 GiB).
    pub(super) wire_len: u64,
    /// Winning Stage 2 residual mode for this estimate.
    pub(super) mode: ResidualMode,
    symbol: ResidualSymbol,
}

impl ResidualEstimate {
    const fn without_symbol(wire_len: u64, mode: ResidualMode) -> Self {
        Self {
            wire_len,
            mode,
            symbol: ResidualSymbol::NotTrained,
        }
    }

    const fn high_entropy_radix(wire_len: u64, mode: ResidualMode) -> Self {
        Self {
            wire_len,
            mode,
            symbol: ResidualSymbol::ShortCircuitedHighEntropy,
        }
    }

    const fn pays_symbol_table(&self) -> bool {
        matches!(self.mode, ResidualMode::Symbol)
    }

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

/// Estimate best radix candidate wire size (`SkeletonNibble16` / `Nibble16` / `Radix64`),
/// returning `Some` immediately on high-entropy short-circuit or updating `best_wire` /
/// `best_mode` in place for low-entropy deferred candidates.
#[expect(
    clippy::too_many_arguments,
    reason = "internal radix probe updating running best wire size and mode"
)]
pub(super) fn estimate_framed_radix_best(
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

/// Estimate full-block residual wire bytes from a sample across `Radix4`, `Radix64`, `Symbol`,
/// and `Raw`, matching the serialized wire layout byte-for-byte.
#[expect(
    clippy::too_many_arguments,
    reason = "internal MDL residual wire estimator across radix, symbol, and raw modes"
)]
pub(super) fn estimate_framed_residuals_wire(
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
    if context.policy.skip_symbol() {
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

/// Evaluate the `Symbol` residual candidate via a materialized `FullBlockMaterialize` table, or a
/// scratch-resident probe under tournament / block-estimate policies.
fn estimate_framed_residuals_wire_symbol_stage(
    residual_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    total_sample_bytes: usize,
    anchor_mode: AnchorMode,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> (Option<usize>, ResidualSymbol) {
    let target_residual_bytes = scale_bytes(total_sample_bytes, context.eval_scale);
    if context.policy.materialize_symbol() {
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
            context.sample,
            context.eval_scale,
            scratch,
        );
        return (wire, ResidualSymbol::Trained(trained));
    }
    let out_of_sample =
        context.policy.out_of_sample() && target_residual_bytes > total_sample_bytes;
    let active_slot_counts = context.slot_accounting.resolve(residual_rows);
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
        SymbolProbeKind::ResidualsAndExtra {
            out_of_sample,
            anchors_subsampled: matches!(anchor_mode, AnchorMode::Stride8Prefix),
            active_slot_counts,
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

struct Radix64Estimate {
    wire_len: u64,
    high_entropy: bool,
}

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

/// Full-block wire estimate of `residual_rows` encoded with `trained`'s symbol table, or `None`
/// when the table has no multi-byte phrases.
pub(super) fn estimate_framed_residuals_wire_symbol(
    residual_rows: &[&[u8]],
    trained: &TrainedSymbol,
    sample: &AnchorSample<'_>,
    eval_scale: f64,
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
        sample.row_count(),
        sample.has_nulls(),
        sample.active_group_count(),
    );
    Some(wire_cost::symbol_residual_total_wire_len(
        symbol_table.wire_len(),
        scale_bytes(sample_payload, eval_scale),
        offsets_wire,
    ))
}

/// Estimate symbol-compressed wire bytes of an anchor payload (including any `SymbolTable`
/// overhead not already paid by the residual stream), scaled by `anchor_scale`.
///
/// Returns `None` when symbol compression is skipped or not viable (e.g. `SmallBlockSkipSymbol`,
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
    if raw_sample_bytes == 0 || context.policy.skip_symbol() {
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
                context.policy.out_of_sample(),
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
pub(super) fn estimate_anchor_payload_wire_standalone(
    anchor_slices: &[&[u8]],
    anchor_scale: f64,
    raw_full: usize,
    out_of_sample: bool,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    if raw_full < COMPACT_ANCHOR_MIN_BYTES {
        return None;
    }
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
        SymbolProbeKind::AnchorsOnly {
            out_of_sample: out_of_sample && anchor_scale > 1.0,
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

/// Extrapolated `WholeDictionary` size estimates for the encode-time pre-filters.
#[derive(Clone, Copy)]
pub(super) struct WholeDictionaryPrefilter {
    /// Distinct values, counting the empty anchor NULL rows map to.
    pub(super) distinct_estimate: u64,
    pub(super) unique_bytes_estimate: u64,
    pub(super) mini_ids_wire: u64,
    /// Decoded dictionary bytes plus mini-block id wire bytes.
    pub(super) whole_dictionary_ram: u64,
}

pub(super) fn estimate_whole_dictionary_prefilter(
    sample: &AnchorSample<'_>,
) -> WholeDictionaryPrefilter {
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

pub(super) fn estimate_whole_dictionary_wire(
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
            >= (context.sample.sampled_valid_count as usize)
                * WHOLE_DICT_SKIP_HIGH_ENTROPY_UNIQUE_PERCENT_MIN
    {
        return flat_wire + mini_ids_wire;
    }

    let best_anchor_wire = estimate_whole_dictionary_compact_anchor_wire(
        context,
        &sorted_unique,
        use_front_coding.then_some((sample_lcps.as_slice(), sample_total_lcp)),
        distinct_estimate,
        unique_bytes_estimate,
        flat_wire,
        scratch,
    );
    best_anchor_wire + mini_ids_wire
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper pricing FrontCoded16/SymbolFlat/FrontCodedSymbol16 anchor compaction"
)]
fn estimate_whole_dictionary_compact_anchor_wire(
    context: &MdlProbeContext<'_>,
    sorted_unique: &[&[u8]],
    front_coding: Option<(&[u32], usize)>,
    distinct_estimate: usize,
    unique_bytes_estimate: usize,
    flat_wire: usize,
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
    let compact_max_pct = 100 - context.config.anchor_compact_margin_percent();
    let sym_over_fc_max_pct = 100 - context.config.anchor_symbol_over_fc_margin_percent();

    if front_coding.is_some() {
        let fc = wire_cost::front_coded16_anchors_wire_len(distinct_estimate, target_payload_bytes);
        let fc_qualifies = fc * 100 <= flat_wire * compact_max_pct;
        let baseline = if fc_qualifies { fc } else { flat_wire };
        let sym_limit_x100 = if fc_qualifies {
            fc * sym_over_fc_max_pct
        } else {
            flat_wire * compact_max_pct
        };
        if context.config.allow_front_coded_symbol16()
            && let Some(payload_wire) = anchor_payload_wire
        {
            let fc_sym =
                wire_cost::front_coded_symbol16_anchors_wire_len(distinct_estimate, payload_wire);
            if fc_sym * 100 <= sym_limit_x100 {
                return fc_sym;
            }
        }
        baseline
    } else if let Some(payload_wire) = anchor_payload_wire {
        let sample_anchor_lens: Vec<u32> = sorted_unique
            .iter()
            .map(|anchor| narrow(anchor.len()))
            .collect();
        let tok_counts_est = wire_cost::estimate_indexed_packed_u32_slice_scaled(
            &sample_anchor_lens,
            distinct_estimate,
        );
        let sym_flat = wire_cost::symbol_flat_anchors_wire_len(tok_counts_est, payload_wire);
        if sym_flat * 100 <= flat_wire * compact_max_pct {
            sym_flat
        } else {
            flat_wire
        }
    } else {
        flat_wire
    }
}

/// Probe rows for the anchor payload estimate: up to [`WHOLE_DICT_PROBE_ROWS_MAX`] evenly strided
/// rows of `sorted_unique` (stopping at [`WHOLE_DICT_PROBE_BYTES_MAX`]), with their byte total.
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
    let stride = (sorted_unique.len() / WHOLE_DICT_PROBE_ROWS_MAX).max(1);
    let mut probe_rows = Vec::with_capacity(sorted_unique.len().min(WHOLE_DICT_PROBE_ROWS_MAX));
    let mut probe_bytes = 0usize;
    for index in (0..sorted_unique.len()).step_by(stride) {
        let shared = match sample_lcps {
            Some(lcps) if index > 0 => lcps[index - 1] as usize,
            _ => 0,
        };
        let row = &sorted_unique[index][shared..];
        probe_rows.push(row);
        probe_bytes += row.len();
        if probe_rows.len() >= WHOLE_DICT_PROBE_ROWS_MAX
            || probe_bytes >= WHOLE_DICT_PROBE_BYTES_MAX
        {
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

/// Anchors, prefix lengths, and valid-only residuals extracted from aligned 8-row groups.
pub(super) struct Stride8EvalSample<'a> {
    pub(super) anchors: Vec<&'a [u8]>,
    pub(super) anchor_lens: Vec<u32>,
    pub(super) prefix_lens: Vec<u32>,
    pub(super) residuals: Vec<&'a [u8]>,
    pub(super) anchor_bytes: u64,
}

pub(super) fn build_stride8_eval_sample<'a>(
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
        for_each_stride8_group_row(
            group.len(),
            |i| group[i].0.then_some(group[i].1),
            |anchor| {
                anchors.push(anchor);
                anchor_lens.push(narrow(anchor.len()));
                anchor_bytes += anchor.len();
            },
            |_, row_opt, _, prefix_len| {
                if let Some(row) = row_opt {
                    prefix_lens.push(narrow(prefix_len));
                    residuals.push(&row[prefix_len..]);
                } else {
                    prefix_lens.push(0);
                }
            },
        );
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
    eval: EvalWindow<'_>,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let eval_sample = build_stride8_eval_sample(eval.slots, eval.valid.len());
    let full_anchor_count = (context.row_count as usize).div_ceil(STRIDE8_ROWS);
    let active_anchor_count = context
        .sample
        .active_group_count()
        .saturating_mul(CHUNK_ROWS / STRIDE8_ROWS)
        .min(full_anchor_count);
    let anchor_scale = (active_anchor_count as f64) / (eval_sample.anchors.len().max(1) as f64);
    estimate_stride8_wire_from_sample(context, eval_sample, anchor_scale, scratch)
}

fn estimate_stride8_anchor_table_wire(
    context: &MdlProbeContext<'_>,
    eval: &Stride8EvalSample<'_>,
    anchor_scale: f64,
    residual_estimate: &ResidualEstimate,
    scratch: &mut EncodeScratch,
) -> usize {
    let anchor_bytes = u64_to_usize(eval.anchor_bytes);
    let full_anchor_count = (context.row_count as usize).div_ceil(STRIDE8_ROWS);
    let active_anchor_count = context
        .sample
        .active_group_count()
        .saturating_mul(CHUNK_ROWS / STRIDE8_ROWS)
        .min(full_anchor_count);
    let raw_anchor_full = scale_bytes(anchor_bytes, anchor_scale);
    let flat_anchor_wire = wire_cost::flat_anchors_wire_len(full_anchor_count, raw_anchor_full);
    let compact_max_pct = 100 - context.config.anchor_compact_margin_percent();
    if raw_anchor_full >= COMPACT_ANCHOR_MIN_BYTES
        && let Some(anchor_payload_wire) = estimate_anchor_payload_wire(
            &eval.anchors,
            anchor_bytes,
            anchor_scale,
            residual_estimate,
            context,
            scratch,
        )
    {
        let active_anchor_groups = active_anchor_count.div_ceil(PACKED_GROUP_SIZE);
        let tok_counts_est = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &eval.anchor_lens,
            full_anchor_count,
            context.sample.has_nulls(),
            active_anchor_groups,
        );
        let sym_anchor_wire =
            wire_cost::symbol_flat_anchors_wire_len(tok_counts_est, anchor_payload_wire);
        if sym_anchor_wire * 100 <= flat_anchor_wire * compact_max_pct {
            return sym_anchor_wire;
        }
    }
    flat_anchor_wire
}

pub(super) fn estimate_stride8_wire_from_sample(
    context: &MdlProbeContext<'_>,
    eval: Stride8EvalSample<'_>,
    anchor_scale: f64,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    // Discover `Radix4` on the actual stripped `residuals` (matching `page/encode.rs`) so
    // unstripped row lengths never trigger a bogus `SkeletonNibble16` template. Only reuse
    // `sample.radix` as a `Nibble16` bigram-entropy fallback when stripped residuals have too few
    // bigrams.
    let stride8_entropy_fallback =
        (context.sample.radix.distinct_bytes <= 16).then_some(&context.sample.radix);
    let residual_estimate = estimate_framed_residuals_wire(
        &eval.residuals,
        &eval.anchors,
        None,
        stride8_entropy_fallback,
        AnchorMode::Stride8Prefix,
        context,
        scratch,
    );
    let anchor_table_wire = estimate_stride8_anchor_table_wire(
        context,
        &eval,
        anchor_scale,
        &residual_estimate,
        scratch,
    );
    let prefix_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &eval.prefix_lens,
        context.row_count as usize,
        context.sample.has_nulls(),
        context.sample.active_group_count(),
    );
    let wire = u64_to_usize(context.row_lens_wire)
        + prefix_lens_wire
        + anchor_table_wire
        + u64_to_usize(residual_estimate.wire_len);
    let residual_mode = residual_estimate.mode;
    let trained = context
        .policy
        .materialize_symbol()
        .then(|| residual_estimate.into_trained_symbol())
        .flatten();
    (wire, residual_mode, trained)
}

fn estimate_prefix_dictionary_wire(
    context: &MdlProbeContext<'_>,
    eval_slice: &[&[u8]],
    prefixes: &[&[u8]],
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let buckets = prefix_first_byte_buckets(prefixes);
    let mut residuals: Vec<&[u8]> = Vec::with_capacity(eval_slice.len());
    for &row in eval_slice {
        match encode_prefix_dictionary_match(row, prefixes, &buckets) {
            Some(index) => residuals.push(&row[prefixes[index].len()..]),
            None => residuals.push(row),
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
    let trained = context
        .policy
        .materialize_symbol()
        .then(|| residual_estimate.into_trained_symbol())
        .flatten();
    (wire, residual_mode, trained)
}

/// Mine up to [`PREFIX_DICTIONARY_PREFIXES_MAX`] prefix-free frequent prefixes
/// (`len >= MINED_PREFIX_LEN_MIN`) from the sample using exact LCP-interval mining on the sorted
/// sample. Includes an exact 4-byte prefix bucket pre-filter (zero false negatives) so
/// non-prefixed prose/JSON/random columns skip sorting in ~1 us.
fn mine_frequent_prefixes<'a>(
    sample: &[&'a [u8]],
    valid_count: usize,
    row_count: usize,
) -> Option<Vec<&'a [u8]>> {
    let sample_len = sample.len();
    if sample_len < PREFIX_MINE_SAMPLE_MIN {
        return None;
    }
    let support_min = (sample_len / PREFIX_MINE_SUPPORT_DIVISOR).max(PREFIX_MINE_SUPPORT_MIN);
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

    let buckets = prefix_first_byte_buckets(&selected);
    let mut matched_bytes = 0usize;
    for &row in sample {
        if let Some(index) = encode_prefix_dictionary_match(row, &selected, &buckets) {
            matched_bytes += selected[index].len();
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

#[cfg(test)]
mod tests {
    use super::super::inspect::{GOLDEN_RATIO_64, collect_anchor_sample, smooth_chunk_count};
    use super::*;
    use crate::CodecConfig;
    use crate::util::input::SliceRows;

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
                "eval_slots ({}) must stay capped at <= {} rows for {row_count}-row block",
                holdout.eval_slots.len(),
                HOLDOUT_EVAL_CHUNKS_MAX * HOLDOUT_EVAL_CHUNK_ROWS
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

        let mut h = GOLDEN_RATIO_64;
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
}
