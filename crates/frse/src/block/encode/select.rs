//! Sample-based MDL anchor mode selection and shared wire estimators for Stage 1 framing
//! (`WholeDictionary`, `Delta16`, `Direct`) and Stage 2 residual coding.

use std::sync::Arc;

use super::COMPACT_ANCHOR_MIN_BYTES;
use super::anchor::{for_each_delta16_group_row, for_each_delta16_group_row_stripped};
use super::inspect::{
    AnchorSample, CHUNK_ROWS, SampleSlot, extrapolate_whole_dictionary_cardinality, scale_bytes,
};
use super::residual::{
    RadixWireCount, count_radix4_wire, count_radix64_wire, select_symbol_table_scaled,
};
use crate::block::wire_cost;
use crate::block::{AnchorMode, DELTA16_GROUP_SIZE, ResidualMode};
use crate::codecs::radix::{RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{EncodeScratch, SymbolEncoder, SymbolProbeResult, SymbolTable};
use crate::config::{CodecConfig, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX};
use crate::util::input::RowSource;
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Owned `(SymbolTable, SymbolEncoder)` trained during full-block MDL probing that can be reused
/// directly by the final block encoder without re-training.
pub(in crate::block) type TrainedSymbol = (Arc<SymbolTable>, Box<SymbolEncoder>);

/// Pre-trained symbol table tagged with the exact `const_prefix` length it was trained on so the
/// final emitter only reuses it when the full-block verified `const_prefix` matches.
pub(in crate::block) struct TrainedFramedSymbol {
    pub(in crate::block) cp_len: u32,
    pub(in crate::block) trained: TrainedSymbol,
}

/// Selected framed (non-`WholeDictionary`) anchor mode for a block.
pub(in crate::block) enum FramedChoice {
    Delta16(Option<TrainedFramedSymbol>),
    Direct(Option<TrainedFramedSymbol>),
}

/// Selected anchor framing mode for a block.
pub(in crate::block) enum AnchorChoice {
    WholeDictionary {
        /// Best framed mode from the MDL tournament when `WholeDictionary` won the tournament,
        /// or `None` when `WholeDictionary` took the prefilter fast-path.
        fallback: Option<FramedChoice>,
    },
    Framed(FramedChoice),
}

/// Whether [`select_anchor_mode`] may pick `WholeDictionary`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::block) enum WholeDictionaryCandidate {
    Included,
    /// `WholeDictionary` already aborted mid-encode (cardinality or byte budget exceeded).
    Excluded,
}

/// Execution policy for MDL residual probing across `select` and `estimate`.
#[derive(Clone, Copy)]
pub(super) enum ProbePolicy {
    /// Small-block tournament (`< SMALL_BLOCK_BYTES_MAX`): skip trial symbol training and compare
    /// raw/radix wire sizes directly.
    SmallBlockSkipSymbol,
    /// Full non-null block tournament: materialize the winning `SymbolTable` + `SymbolEncoder` so
    /// the final block emitter reuses it without re-training.
    FullBlockMaterialize,
    /// Sampled tournament: probe symbol wire sizes in scratch without allocating
    /// `SymbolTable` / `SymbolEncoder`.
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
    fn resolve_source<'a, R: RowSource<'a>>(self, residual_rows: &R) -> Option<(usize, usize)> {
        match self {
            Self::Explicit {
                total_slots,
                nonempty_slots,
            } => Some((total_slots as usize, nonempty_slots as usize)),
            Self::WindowSlots(slots) if (slots as usize) > residual_rows.len() => {
                let nonempty = (0..residual_rows.len())
                    .filter(|&i| residual_rows.row_opt(i).is_some_and(|r| !r.is_empty()))
                    .count();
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

/// Maximum number of strided chunks contributing to `eval_slots` (`<= 8 * 32 = 256` rows), keeping
/// MDL tournament probing `O(1)` even when large blocks sample up to `128` chunks for Chao2.
const EVAL_CHUNKS_MAX: usize = 8;
/// Rows each evaluation chunk adds while under [`EVAL_BYTES_SOFT_MAX`], and
/// [`EVAL_CHUNK_ROWS_LATE`] after that (both multiples of [`DELTA16_GROUP_SIZE`]).
const EVAL_CHUNK_ROWS: usize = 32;
const EVAL_CHUNK_ROWS_LATE: usize = 16;
const EVAL_BYTES_SOFT_MAX: usize = 6 * 1024;
/// Hard byte cap on `eval_slots` during MDL probing (always keeping at least one
/// [`DELTA16_GROUP_SIZE`]-row group so alignment and estimates stay valid).
const EVAL_BYTES_MAX: usize = 32 * 1024;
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
/// Skip standalone symbol probing on non-Delta16 `WholeDictionary` when `Direct` already chose
/// high-entropy radix and valid rows are `>= 95%` distinct (negligible deduplication).
const WHOLE_DICT_SKIP_HIGH_ENTROPY_UNIQUE_PERCENT_MIN: usize = 95;
/// Row and byte caps for strided `WholeDictionary` dict-page probing (`<= 128` rows, `<= 8 KiB`).
const WHOLE_DICT_PROBE_ROWS_MAX: usize = 128;
const WHOLE_DICT_PROBE_BYTES_MAX: usize = 8 * 1024;

const _: () = assert!(EVAL_CHUNK_ROWS.is_multiple_of(DELTA16_GROUP_SIZE));
const _: () = assert!(EVAL_CHUNK_ROWS_LATE.is_multiple_of(DELTA16_GROUP_SIZE));

/// Pick the anchor framing mode for a block from its sample: exact pre-filters first, then an MDL
/// tournament between `Direct`, `Delta16`, and `WholeDictionary`.
pub(in crate::block) fn select_anchor_mode(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    whole_dictionary: WholeDictionaryCandidate,
    scratch: &mut EncodeScratch,
) -> AnchorChoice {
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

    let candidates = AnchorCandidates {
        whole_dictionary: whole_dictionary_candidate,
        delta16: config.allow_prefix_framing() && select_anchor_mode_delta16_viable(sample),
    };
    if !candidates.any() {
        return AnchorChoice::Framed(FramedChoice::Direct(None));
    }

    let strided_eval;
    let capped_eval;
    let (eval_window, is_subsampled_eval) = if sample.chunk_count > 4 {
        strided_eval = collect_strided_eval_chunks(&sample.sample_slots);
        (
            EvalWindow {
                slots: &strided_eval.0,
                valid: &strided_eval.1,
            },
            true,
        )
    } else {
        capped_eval = cap_eval_slots(&sample.sample_slots);
        let subsampled = capped_eval.0.len() < sample.sample_slots.len();
        (
            EvalWindow {
                slots: capped_eval.0,
                valid: &capped_eval.1,
            },
            subsampled,
        )
    };
    if eval_window.valid.is_empty() {
        return AnchorChoice::Framed(FramedChoice::Direct(None));
    }
    select_anchor_mode_evaluate(
        sample,
        config,
        eval_window,
        is_subsampled_eval,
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
    if u64_to_usize(prefilter.unique_bytes_estimate) > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX {
        return WholeDictPrefilterOutcome::Skip;
    }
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
    if sample.unique_rows.len() >= sample.sampled_slots as usize {
        return false;
    }
    if distinct_estimate >= row_count {
        return false;
    }
    let dictionary_compact = u64_to_usize(prefilter.whole_dictionary_ram) * 100
        <= total_raw_estimate * WHOLE_DICT_VIABLE_RAW_PERCENT_MAX;
    dictionary_compact || distinct_estimate * 2 <= row_count
}

/// `Delta16` is viable when the sample's shared 16-row prefixes outweigh the `SLOT_AUX`
/// (`IndexedPackedU32` + 4-byte directory entry) metadata.
fn select_anchor_mode_delta16_viable(sample: &AnchorSample<'_>) -> bool {
    let delta16_meta = 4 + wire_cost::estimate_indexed_packed_u32_range(
        sample.sampled_slots as usize,
        0..=sample.delta16_prefix_len_max,
    );
    sample.delta16_stripped_bytes as usize > delta16_meta
}

/// The anchor modes that passed [`select_anchor_mode`]'s pre-filters.
struct AnchorCandidates {
    whole_dictionary: Option<WholeDictionaryPrefilter>,
    delta16: bool,
}

impl AnchorCandidates {
    const fn any(&self) -> bool {
        self.whole_dictionary.is_some() || self.delta16
    }
}

fn select_anchor_mode_evaluate(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    eval: EvalWindow<'_>,
    is_subsampled_eval: bool,
    candidates: AnchorCandidates,
    scratch: &mut EncodeScratch,
) -> AnchorChoice {
    let row_count = sample.row_count();
    let exact_total_raw = sample.estimated_total_raw_bytes();
    let eval_raw_bytes: usize = eval.valid.iter().map(|row| row.len()).sum();
    if eval_raw_bytes == 0 {
        return AnchorChoice::Framed(FramedChoice::Direct(None));
    }
    let small_block = exact_total_raw < SMALL_BLOCK_BYTES_MAX;
    // Scale sampled residuals by byte volume (not row count) so bimodal workloads where one rare
    // multi-MiB blob trips `EVAL_BYTES_MAX` after 16 rows do not overestimate `Direct` by >1000x.
    let eval_scale = (exact_total_raw as f64) / (eval_raw_bytes as f64);
    let full_block_eval =
        !small_block && !is_subsampled_eval && !sample.has_nulls() && eval.valid.len() == row_count;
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
    select_anchor_mode_tournament(&context, eval, candidates, Some(&sample.radix), scratch)
}

/// Candidate `const_prefix` classification for the framed MDL tournament.
struct TournamentConstPrefix<'a> {
    /// Non-empty when `cp` clears the standard break-even threshold (`cp.len() >= 2` and
    /// `est_nonempty * cp.len() > 4 + cp.len() + 16`), so both `Direct` and `Delta16` may strip it.
    standard: &'a [u8],
    /// Non-empty when `standard` is empty (`cp.len() == 1` or small block), yet stripping `cp`
    /// might unlock a `Radix` alphabet on `Direct` (never fed to `Symbol` or `Delta16`).
    radix_only: &'a [u8],
}

/// Classify the sample's `const_prefix` so `Direct` and `Delta16` compete on equal footing
/// (matching `encode_direct_appending` and `encode_delta16_appending`).
fn tournament_const_prefix<'a>(
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
) -> TournamentConstPrefix<'a> {
    if !config.allow_prefix_framing() || sample.sample_const_prefix.is_empty() {
        return TournamentConstPrefix {
            standard: &[],
            radix_only: &[],
        };
    }
    let cp = sample.sample_const_prefix;
    let est_nonempty = if sample.sampled_valid_count > 0 {
        f64_to_usize(
            ((sample.sampled_nonempty_count as f64) * (sample.valid_count() as f64)
                / (sample.sampled_valid_count as f64))
                .round(),
        )
    } else {
        0
    };
    let clears_standard =
        cp.len() >= 2 && est_nonempty.saturating_mul(cp.len()) > 4 + cp.len() + 16;
    if clears_standard {
        TournamentConstPrefix {
            standard: cp,
            radix_only: &[],
        }
    } else if config.allow_radix() && sample.radix.tail_admits_radix(sample.valid_count()) {
        TournamentConstPrefix {
            standard: &[],
            radix_only: cp,
        }
    } else {
        TournamentConstPrefix {
            standard: &[],
            radix_only: &[],
        }
    }
}

/// Probe ONLY Radix on rows stripped by a 1-byte (or small-block) `const_prefix` so `"/" + uuid`
/// competes fairly without stripping 1 byte from `Symbol`. Returns `(total_wire, high_entropy)`.
fn probe_radix_only_const_prefix(
    context: &MdlProbeContext<'_>,
    valid_rows: &[&[u8]],
    rcp_len: usize,
) -> Option<(usize, bool)> {
    let rcp_rows: Vec<&[u8]> = valid_rows
        .iter()
        .map(|&row| {
            if row.len() <= rcp_len {
                &b""[..]
            } else {
                &row[rcp_len..]
            }
        })
        .collect();
    let rcp_sample_bytes: usize = rcp_rows.iter().map(|r| r.len()).sum();
    if rcp_sample_bytes == 0 {
        return None;
    }
    let rcp_sample = RadixSample::from_source(&rcp_rows.as_slice());
    let mut rcp_best_wire = usize::MAX;
    let mut rcp_best_mode = ResidualMode::Raw;
    let mut rcp_best_exc = false;
    let fast = estimate_framed_radix_best(
        &rcp_rows.as_slice(),
        &rcp_sample,
        None,
        rcp_sample_bytes,
        context.row_count as usize,
        context.sample.valid_count(),
        context.eval_scale,
        &mut rcp_best_wire,
        &mut rcp_best_mode,
        &mut rcp_best_exc,
    );
    let (cand_res_wire, cand_high_entropy) = match fast {
        Some((wire, _, _)) => (u64_to_usize(wire), true),
        None => (rcp_best_wire, false),
    };
    (cand_res_wire < usize::MAX).then(|| {
        (
            u64_to_usize(context.row_lens_wire) + (4 + rcp_len) + cand_res_wire,
            cand_high_entropy,
        )
    })
}

struct DirectTournamentProbe {
    cp_len: u32,
    cp_overhead: u32,
    wire: u64,
    is_high_entropy_radix: bool,
    trained: Option<TrainedFramedSymbol>,
}

fn probe_direct_tournament(
    context: &MdlProbeContext<'_>,
    eval_valid: &[&[u8]],
    direct_sample: Option<&RadixSample<'_>>,
    scratch: &mut EncodeScratch,
) -> DirectTournamentProbe {
    let tcp = tournament_const_prefix(context.sample, context.config);
    let cp_len = tcp.standard.len();
    let cp_overhead = if cp_len > 0 { 4 + cp_len } else { 0 };
    let stripped_direct: Vec<&[u8]>;
    let (direct_rows, direct_radix_sample): (&[&[u8]], Option<&RadixSample<'_>>) = if cp_len > 0 {
        stripped_direct = eval_valid
            .iter()
            .map(|&row| {
                if row.len() <= cp_len {
                    &b""[..]
                } else {
                    &row[cp_len..]
                }
            })
            .collect();
        (stripped_direct.as_slice(), None)
    } else {
        (eval_valid, direct_sample)
    };
    let direct_estimate = estimate_framed_residuals_wire(
        &direct_rows,
        direct_radix_sample,
        None,
        context.config.allow_prefix_framing(),
        context,
        scratch,
    );
    let mut direct_wire =
        u64_to_usize(context.row_lens_wire) + cp_overhead + u64_to_usize(direct_estimate.wire_len);
    let mut direct_is_high_entropy_radix = direct_estimate.is_high_entropy_radix();
    let mut direct_trained = context
        .policy
        .materialize_symbol()
        .then(|| direct_estimate.into_trained_symbol())
        .flatten()
        .map(|trained| TrainedFramedSymbol {
            cp_len: narrow(cp_len),
            trained,
        });

    if !tcp.radix_only.is_empty()
        && let Some((rcp_wire, high_ent)) =
            probe_radix_only_const_prefix(context, eval_valid, tcp.radix_only.len())
        && rcp_wire < direct_wire
    {
        direct_wire = rcp_wire;
        direct_is_high_entropy_radix = high_ent;
        direct_trained = None;
    }

    DirectTournamentProbe {
        cp_len: narrow(cp_len),
        cp_overhead: narrow(cp_overhead),
        wire: direct_wire as u64,
        is_high_entropy_radix: direct_is_high_entropy_radix,
        trained: direct_trained,
    }
}

fn select_anchor_mode_tournament(
    context: &MdlProbeContext<'_>,
    eval: EvalWindow<'_>,
    candidates: AnchorCandidates,
    direct_sample: Option<&RadixSample<'_>>,
    scratch: &mut EncodeScratch,
) -> AnchorChoice {
    let direct = probe_direct_tournament(context, eval.valid, direct_sample, scratch);
    let direct_wire = u64_to_usize(direct.wire);
    let cp_len = direct.cp_len as usize;
    let cp_overhead = direct.cp_overhead as usize;

    let mut best_framed = FramedChoice::Direct(direct.trained);
    let mut best_wire = direct.wire;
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
            direct.is_high_entropy_radix,
            scratch,
        )
    });

    if candidates.delta16 {
        let (wire, _, trained) = estimate_delta16_wire(context, eval, cp_len, scratch);
        // Charge the extra 4-byte compact directory entry for `SLOT_AUX` vs `Direct`, plus the
        // same `cp_overhead` when `const_prefix` was stripped.
        let delta16_cmp_wire = wire + cp_overhead + 4;
        if delta16_cmp_wire <= prefix_ceiling && (delta16_cmp_wire as u64) < best_wire {
            best_wire = delta16_cmp_wire as u64;
            best_framed = FramedChoice::Delta16(trained.map(|t| TrainedFramedSymbol {
                cp_len: direct.cp_len,
                trained: t,
            }));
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

/// Cap evaluation slots at [`EVAL_BYTES_MAX`] while keeping whole [`DELTA16_GROUP_SIZE`]-slot
/// groups (with NULL alignment preserved) and at least one valid row.
fn cap_eval_slots<'a, 'b>(slots: &'b [SampleSlot<'a>]) -> (&'b [SampleSlot<'a>], Vec<&'a [u8]>) {
    let mut bytes = 0usize;
    let mut kept = 0usize;
    let mut valid_rows = Vec::new();
    for group in slots.chunks(DELTA16_GROUP_SIZE) {
        if kept >= DELTA16_GROUP_SIZE && !valid_rows.is_empty() && bytes >= EVAL_BYTES_MAX {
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

/// Collect up to [`EVAL_CHUNKS_MAX`] evenly strided evaluation chunks preserving
/// [`DELTA16_GROUP_SIZE`] alignment and NULL slots, capped at [`EVAL_BYTES_MAX`].
fn collect_strided_eval_chunks<'a>(
    slots: &[SampleSlot<'a>],
) -> (Vec<SampleSlot<'a>>, Vec<&'a [u8]>) {
    let total_chunks = slots.len().div_ceil(CHUNK_ROWS);
    let stride = (total_chunks / EVAL_CHUNKS_MAX).max(1);
    let eval_cap = EVAL_CHUNKS_MAX * EVAL_CHUNK_ROWS;
    let mut eval_slots = Vec::with_capacity(eval_cap);
    let mut eval_valid = Vec::with_capacity(eval_cap);
    let mut eval_bytes = 0usize;
    let mut chunks_taken = 0usize;
    for (chunk_index, chunk) in slots.chunks(CHUNK_ROWS).enumerate() {
        if chunk_index % stride != 0 || chunks_taken >= EVAL_CHUNKS_MAX {
            continue;
        }
        if chunks_taken > 0 && eval_bytes >= EVAL_BYTES_MAX {
            break;
        }
        let take = if eval_bytes >= EVAL_BYTES_SOFT_MAX {
            EVAL_CHUNK_ROWS_LATE.min(chunk.len())
        } else {
            EVAL_CHUNK_ROWS.min(chunk.len())
        };
        let mut added_in_chunk = 0usize;
        for group in chunk[..take].chunks(DELTA16_GROUP_SIZE) {
            if added_in_chunk >= DELTA16_GROUP_SIZE && eval_bytes >= EVAL_BYTES_MAX {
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
        chunks_taken += 1;
    }
    (eval_slots, eval_valid)
}

/// Symbol dictionary state carried out of [`estimate_framed_residuals_wire`].
enum ResidualSymbol {
    ShortCircuitedHighEntropy,
    NotTrained,
    Trained(TrainedSymbol),
    Probed,
}

/// Residual sample MDL estimate returned by [`estimate_framed_residuals_wire`].
pub(super) struct ResidualEstimate {
    pub(super) wire_len: u64,
    pub(super) mode: ResidualMode,
    pub(super) has_exceptions: bool,
    symbol: ResidualSymbol,
}

impl ResidualEstimate {
    const fn without_symbol(wire_len: u64, mode: ResidualMode, has_exceptions: bool) -> Self {
        Self {
            wire_len,
            mode,
            has_exceptions,
            symbol: ResidualSymbol::NotTrained,
        }
    }

    const fn high_entropy_radix(wire_len: u64, mode: ResidualMode, has_exceptions: bool) -> Self {
        Self {
            wire_len,
            mode,
            has_exceptions,
            symbol: ResidualSymbol::ShortCircuitedHighEntropy,
        }
    }

    const fn is_high_entropy_radix(&self) -> bool {
        matches!(self.symbol, ResidualSymbol::ShortCircuitedHighEntropy)
    }

    fn into_trained_symbol(self) -> Option<TrainedSymbol> {
        match self.symbol {
            ResidualSymbol::Trained(trained) => Some(trained),
            ResidualSymbol::ShortCircuitedHighEntropy
            | ResidualSymbol::NotTrained
            | ResidualSymbol::Probed => None,
        }
    }
}

/// Estimate best radix candidate wire size (`SkeletonNibble16` / `Nibble16` / `Radix64`),
/// returning `Some` immediately on high-entropy short-circuit or updating `best_wire` /
/// `best_mode` / `best_has_exceptions` in place for low-entropy deferred candidates.
#[expect(
    clippy::too_many_arguments,
    reason = "internal radix probe updating running best wire size, mode, and exception flag"
)]
pub(super) fn estimate_framed_radix_best<'a, R: RowSource<'a>>(
    residual_rows: &R,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    total_sample_bytes: usize,
    row_count: usize,
    valid_count: usize,
    scale: f64,
    best_wire: &mut usize,
    best_mode: &mut ResidualMode,
    best_has_exceptions: &mut bool,
) -> Option<(u64, ResidualMode, bool)> {
    if !radix_sample.tail_admits_radix(valid_count) {
        return None;
    }
    if let Some((wire_estimate, mode, has_exc, high_entropy)) =
        estimate_framed_residuals_wire_radix4(
            residual_rows,
            radix_sample,
            radix4_entropy_fallback,
            total_sample_bytes,
            row_count,
            scale,
        )
        && wire_estimate < *best_wire
    {
        if high_entropy {
            return Some((wire_estimate as u64, mode, has_exc));
        }
        *best_wire = wire_estimate;
        *best_mode = mode;
        *best_has_exceptions = has_exc;
    }

    if let Some(Radix64Estimate {
        wire_len,
        has_exceptions,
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
            return Some((wire_len, ResidualMode::Radix64, has_exceptions));
        }
        *best_wire = u64_to_usize(wire_len);
        *best_mode = ResidualMode::Radix64;
        *best_has_exceptions = has_exceptions;
    }
    None
}

/// Estimate full-block residual wire bytes from a sample across `Radix4`, `Radix64`, `Symbol`,
/// and `Raw`, matching the serialized wire layout byte-for-byte.
pub(super) fn estimate_framed_residuals_wire<'a, R: RowSource<'a>>(
    residual_rows: &R,
    precomputed_sample: Option<&RadixSample<'_>>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    mine_long_prefixes: bool,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> ResidualEstimate {
    let scale = context.eval_scale;
    let total_sample_bytes: usize = (0..residual_rows.len())
        .filter_map(|i| residual_rows.row_opt(i))
        .map(<[u8]>::len)
        .sum();
    if total_sample_bytes == 0 {
        return ResidualEstimate::without_symbol(0, ResidualMode::Empty, false);
    }

    let owned_sample;
    let radix_sample = match precomputed_sample {
        Some(sample) => sample,
        None => {
            owned_sample = RadixSample::from_source(residual_rows);
            &owned_sample
        }
    };

    // 1. Raw baseline.
    let mut best_wire = wire_cost::raw_residual_wire_len(
        context.row_count as usize,
        scale_bytes(total_sample_bytes, scale),
        false,
    );
    let mut best_mode = ResidualMode::Raw;
    let mut best_has_exceptions = false;

    // 2 & 3. Radix4 (`SkeletonNibble16` / `Nibble16`) and Radix64 (`Alphabet64`).
    if context.config.allow_radix()
        && let Some((fast_wire, fast_mode, fast_exc)) = estimate_framed_radix_best(
            residual_rows,
            radix_sample,
            radix4_entropy_fallback,
            total_sample_bytes,
            context.row_count as usize,
            context.sample.valid_count(),
            scale,
            &mut best_wire,
            &mut best_mode,
            &mut best_has_exceptions,
        )
    {
        return ResidualEstimate::high_entropy_radix(fast_wire, fast_mode, fast_exc);
    }

    // 4. Symbol (`U8` / `U12`).
    if context.policy.skip_symbol() {
        return ResidualEstimate::without_symbol(best_wire as u64, best_mode, best_has_exceptions);
    }
    let (symbol_wire, symbol) = estimate_framed_residuals_wire_symbol_stage(
        residual_rows,
        total_sample_bytes,
        mine_long_prefixes,
        context,
        scratch,
    );
    if let Some(symbol_estimate) = symbol_wire
        && symbol_estimate < best_wire
    {
        best_wire = symbol_estimate;
        best_mode = ResidualMode::Symbol;
        best_has_exceptions = false;
    }

    ResidualEstimate {
        wire_len: best_wire as u64,
        mode: best_mode,
        has_exceptions: best_has_exceptions,
        symbol,
    }
}

fn estimate_framed_residuals_wire_symbol_stage<'a, R: RowSource<'a>>(
    residual_rows: &R,
    total_sample_bytes: usize,
    mine_long_prefixes: bool,
    context: &MdlProbeContext<'_>,
    scratch: &mut EncodeScratch,
) -> (Option<usize>, ResidualSymbol) {
    let target_residual_bytes = scale_bytes(total_sample_bytes, context.eval_scale);
    if context.policy.materialize_symbol() {
        let trained = select_symbol_table_scaled(
            residual_rows,
            target_residual_bytes,
            context.config,
            mine_long_prefixes,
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
    let active_slot_counts = context.slot_accounting.resolve_source(residual_rows);
    let Some(SymbolProbeResult {
        table_wire_len,
        has_multi_byte_phrases,
        residual_payload_bytes,
        residual_token_offsets,
    }) = SymbolTable::probe_wire_sizes(
        residual_rows,
        target_residual_bytes,
        context.config,
        mine_long_prefixes,
        out_of_sample,
        active_slot_counts,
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
    (Some(wire), ResidualSymbol::Probed)
}

fn estimate_framed_residuals_wire_radix4<'a, R: RowSource<'a>>(
    residual_rows: &R,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    total_sample_bytes: usize,
    row_count: usize,
    scale: f64,
) -> Option<(usize, ResidualMode, bool, bool)> {
    let (
        RadixWireCount {
            mode,
            meta_bytes,
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    ) = count_radix4_wire(
        residual_rows,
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
        exception_wire_bytes > 0,
        high_entropy,
    ))
}

struct Radix64Estimate {
    wire_len: u64,
    has_exceptions: bool,
    high_entropy: bool,
}

fn estimate_framed_residuals_wire_radix64<'a, R: RowSource<'a>>(
    residual_rows: &R,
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
        residual_rows,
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
        has_exceptions: exception_wire_bytes > 0,
        high_entropy,
    })
}

/// Full-block wire estimate of `residual_rows` encoded with `trained`'s symbol table, or `None`
/// when the table has no multi-byte phrases.
pub(super) fn estimate_framed_residuals_wire_symbol<'a, R: RowSource<'a>>(
    residual_rows: &R,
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
    encoder.count_rows_uniform(residual_rows, scratch.short2_mut(), &mut token_offsets);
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

fn flat_dict_page_wire_len(
    sample_unique_rows: &[&[u8]],
    distinct_estimate: usize,
    unique_bytes_estimate: usize,
) -> (usize, usize) {
    let sample_unique_lens: Vec<u32> = sample_unique_rows
        .iter()
        .map(|row| narrow(row.len()))
        .collect();
    let dict_row_lens_wire =
        wire_cost::estimate_indexed_packed_u32_slice_scaled(&sample_unique_lens, distinct_estimate);
    let flat_slots = wire_cost::framed_section_count(wire_cost::FramedSectionSpec {
        anchor_mode: AnchorMode::Direct,
        residual_mode: if unique_bytes_estimate > 0 {
            ResidualMode::Raw
        } else {
            ResidualMode::Empty
        },
        row_count: narrow(distinct_estimate),
        prefix: wire_cost::FramedPrefixSpec::None,
        has_validity_section: false,
        has_exceptions: false,
        has_raw_payload: unique_bytes_estimate > 0,
    });
    let flat_wire =
        wire_cost::header_and_dir_wire_len(flat_slots) + dict_row_lens_wire + unique_bytes_estimate;
    (dict_row_lens_wire, flat_wire)
}

/// Estimate total wire bytes of `WholeDictionary` (`dict_page` + `MiniBlockIds`) pricing the
/// recursive `dict_page` across `Direct+Raw`, `Delta16+Raw`, and `Symbol` (matching
/// `emit_whole_dict_page_appending`).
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

    let (dict_row_lens_wire, flat_dict_page_wire) = flat_dict_page_wire_len(
        &context.sample.unique_rows,
        distinct_estimate,
        unique_bytes_estimate,
    );
    if unique_bytes_estimate < COMPACT_ANCHOR_MIN_BYTES {
        return flat_dict_page_wire + mini_ids_wire;
    }

    let mut sorted_unique = context.sample.unique_rows.clone();
    sorted_unique.sort_unstable();
    let d16 = estimate_dict_page_delta16_raw(
        &sorted_unique,
        context.sample.unique_bytes as usize,
        distinct_estimate,
        unique_bytes_estimate,
        dict_row_lens_wire,
    );
    let d16_raw_page_wire = u64_to_usize(d16.raw_page_wire);
    let use_d16 = d16_raw_page_wire < flat_dict_page_wire;
    let mut best_compact_page = d16_raw_page_wire;

    let skip_symbol = context.policy.skip_symbol()
        || (!use_d16
            && direct_is_high_entropy_radix
            && context.sample.unique_rows.len() * 100
                >= (context.sample.sampled_valid_count as usize)
                    * WHOLE_DICT_SKIP_HIGH_ENTROPY_UNIQUE_PERCENT_MIN);

    if !skip_symbol {
        let (probe_src, target_bytes, extra_plen_wire) = if use_d16 {
            (
                d16.suffixes.as_slice(),
                u64_to_usize(d16.suffix_full_bytes),
                u64_to_usize(d16.plen_wire),
            )
        } else {
            (sorted_unique.as_slice(), unique_bytes_estimate, 0)
        };
        if let Some(sym_page) = estimate_dict_page_symbol_wire(
            probe_src,
            distinct_estimate,
            target_bytes,
            dict_row_lens_wire,
            use_d16,
            extra_plen_wire,
            context.policy.out_of_sample(),
            context.config,
            scratch,
        ) {
            best_compact_page = best_compact_page.min(sym_page);
        }
    }

    let compact_max_pct = 100 - context.config.anchor_compact_margin_percent();
    let dict_page_wire = if best_compact_page < usize::MAX
        && best_compact_page * 100 <= flat_dict_page_wire * compact_max_pct
    {
        best_compact_page
    } else {
        flat_dict_page_wire
    };
    dict_page_wire + mini_ids_wire
}

struct DictPageDelta16Estimate<'a> {
    suffixes: Vec<&'a [u8]>,
    plen_wire: u64,
    suffix_full_bytes: u64,
    raw_page_wire: u64,
}

fn estimate_dict_page_delta16_raw<'a>(
    sorted_unique: &[&'a [u8]],
    sample_unique_bytes: usize,
    distinct_estimate: usize,
    unique_bytes_estimate: usize,
    dict_row_lens_wire: usize,
) -> DictPageDelta16Estimate<'a> {
    let sample_distinct = sorted_unique.len();
    let mut d16_prefix_lens = Vec::with_capacity(sample_distinct);
    let mut suffixes = Vec::with_capacity(sample_distinct);
    let mut d16_stripped = 0usize;
    for group in sorted_unique.chunks(DELTA16_GROUP_SIZE) {
        for_each_delta16_group_row(
            group.len(),
            |i| Some(group[i]),
            |_, row_opt, plen| {
                d16_prefix_lens.push(narrow(plen));
                d16_stripped += plen;
                if let Some(row) = row_opt {
                    suffixes.push(&row[plen..]);
                }
            },
        );
    }
    let plen_wire = if sample_distinct >= 2 {
        wire_cost::estimate_indexed_packed_u32_slice_scaled(&d16_prefix_lens, distinct_estimate)
    } else {
        usize::MAX
    };
    let suffix_full_bytes = if sample_unique_bytes > 0 {
        let sample_suffix = sample_unique_bytes - d16_stripped;
        f64_to_usize(
            (((unique_bytes_estimate as f64) * (sample_suffix as f64))
                / (sample_unique_bytes as f64))
                .round(),
        )
    } else {
        0
    };
    let raw_page_wire = if sample_distinct >= 2 && d16_stripped > 0 {
        let slots = wire_cost::framed_section_count(wire_cost::FramedSectionSpec {
            anchor_mode: AnchorMode::Delta16,
            residual_mode: if suffix_full_bytes > 0 {
                ResidualMode::Raw
            } else {
                ResidualMode::Empty
            },
            row_count: narrow(distinct_estimate),
            prefix: wire_cost::FramedPrefixSpec::None,
            has_validity_section: false,
            has_exceptions: false,
            has_raw_payload: suffix_full_bytes > 0,
        });
        wire_cost::header_and_dir_wire_len(slots)
            + dict_row_lens_wire
            + plen_wire
            + suffix_full_bytes
    } else {
        usize::MAX
    };
    DictPageDelta16Estimate {
        suffixes,
        plen_wire: plen_wire as u64,
        suffix_full_bytes: suffix_full_bytes as u64,
        raw_page_wire: raw_page_wire as u64,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper pricing Symbol-encoded embedded WholeDictionary dict_page"
)]
fn estimate_dict_page_symbol_wire(
    entries: &[&[u8]],
    distinct_estimate: usize,
    target_payload_bytes: usize,
    dict_row_lens_wire: usize,
    is_delta16: bool,
    d16_plen_wire: usize,
    out_of_sample: bool,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> Option<usize> {
    if entries.is_empty() || target_payload_bytes < COMPACT_ANCHOR_MIN_BYTES {
        return None;
    }
    let stride = (entries.len() / WHOLE_DICT_PROBE_ROWS_MAX).max(1);
    let mut probe_rows = Vec::with_capacity(entries.len().min(WHOLE_DICT_PROBE_ROWS_MAX));
    let mut probe_bytes = 0usize;
    for &entry in entries.iter().step_by(stride) {
        probe_rows.push(entry);
        probe_bytes += entry.len();
        if probe_rows.len() >= WHOLE_DICT_PROBE_ROWS_MAX
            || probe_bytes >= WHOLE_DICT_PROBE_BYTES_MAX
        {
            break;
        }
    }
    if probe_bytes == 0 {
        return None;
    }
    let scale = (target_payload_bytes as f64) / (probe_bytes as f64);
    let SymbolProbeResult {
        table_wire_len,
        has_multi_byte_phrases,
        residual_payload_bytes,
        residual_token_offsets,
    } = SymbolTable::probe_wire_sizes(
        &probe_rows.as_slice(),
        target_payload_bytes,
        config,
        !is_delta16 && config.allow_prefix_framing(),
        out_of_sample && scale > 1.0,
        None,
        scratch,
    )?;
    if !has_multi_byte_phrases {
        return None;
    }
    let tok_counts_est = wire_cost::estimate_indexed_packed_u32_lens_scaled_with_nulls(
        &residual_token_offsets,
        distinct_estimate,
        false,
        distinct_estimate.div_ceil(CHUNK_ROWS),
    );
    let sym_res = wire_cost::symbol_residual_total_wire_len(
        table_wire_len as usize,
        scale_bytes(u64_to_usize(residual_payload_bytes), scale),
        tok_counts_est,
    );
    let slots = wire_cost::framed_section_count(wire_cost::FramedSectionSpec {
        anchor_mode: if is_delta16 {
            AnchorMode::Delta16
        } else {
            AnchorMode::Direct
        },
        residual_mode: ResidualMode::Symbol,
        row_count: narrow(distinct_estimate),
        prefix: wire_cost::FramedPrefixSpec::None,
        has_validity_section: false,
        has_exceptions: false,
        has_raw_payload: false,
    });
    Some(wire_cost::header_and_dir_wire_len(slots) + dict_row_lens_wire + d16_plen_wire + sym_res)
}

/// Prefix lengths and valid-only suffixes extracted from aligned 16-row `Delta16` groups.
pub(super) struct Delta16EvalSample<'a> {
    pub(super) prefix_lens: Vec<u32>,
    pub(super) residuals: Vec<&'a [u8]>,
}

pub(super) fn build_delta16_eval_sample<'a>(
    eval_slots: &[SampleSlot<'a>],
    valid_capacity: usize,
    cp_len: usize,
) -> Delta16EvalSample<'a> {
    let slot_len = eval_slots.len();
    let mut prefix_lens: Vec<u32> = Vec::with_capacity(slot_len);
    let mut residuals: Vec<&'a [u8]> = Vec::with_capacity(valid_capacity);

    for group in eval_slots.chunks(DELTA16_GROUP_SIZE) {
        for_each_delta16_group_row_stripped(
            group.len(),
            cp_len,
            |i| group[i].0.then_some(group[i].1),
            |_, row_opt, prefix_len| {
                prefix_lens.push(narrow(prefix_len));
                if let Some(row) = row_opt {
                    if row.len() <= cp_len {
                        residuals.push(&[]);
                    } else {
                        residuals.push(&row[cp_len + prefix_len..]);
                    }
                }
            },
        );
    }
    Delta16EvalSample {
        prefix_lens,
        residuals,
    }
}

fn estimate_delta16_wire(
    context: &MdlProbeContext<'_>,
    eval: EvalWindow<'_>,
    cp_len: usize,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, Option<TrainedSymbol>) {
    let eval_sample = build_delta16_eval_sample(eval.slots, eval.valid.len(), cp_len);
    let (wire, mode, _, trained) = estimate_delta16_wire_from_sample(context, eval_sample, scratch);
    (wire, mode, trained)
}

pub(super) fn estimate_delta16_wire_from_sample(
    context: &MdlProbeContext<'_>,
    eval: Delta16EvalSample<'_>,
    scratch: &mut EncodeScratch,
) -> (usize, ResidualMode, bool, Option<TrainedSymbol>) {
    // Discover `Radix4` on the actual stripped suffixes so unstripped row lengths never trigger a
    // bogus `SkeletonNibble16` template. Only reuse `sample.radix` as a `Nibble16` bigram-entropy
    // fallback when stripped suffixes have too few bigrams.
    let delta16_entropy_fallback =
        (context.sample.radix.distinct_bytes <= 16).then_some(&context.sample.radix);
    let residual_estimate = estimate_framed_residuals_wire(
        &eval.residuals.as_slice(),
        None,
        delta16_entropy_fallback,
        false,
        context,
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
        + u64_to_usize(residual_estimate.wire_len);
    let residual_mode = residual_estimate.mode;
    let has_exceptions = residual_estimate.has_exceptions;
    let trained = context
        .policy
        .materialize_symbol()
        .then(|| residual_estimate.into_trained_symbol())
        .flatten();
    (wire, residual_mode, has_exceptions, trained)
}

#[cfg(test)]
mod tests {
    use super::super::inspect::{GOLDEN_RATIO_64, collect_anchor_sample, smooth_chunk_count};
    use super::*;
    use crate::CodecConfig;
    use crate::util::input::SliceRows;

    #[test]
    fn adaptive_chunk_sampling_and_eval_cap() {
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

            let (eval_slots, _) = collect_strided_eval_chunks(&sample.sample_slots);
            assert!(
                eval_slots.len() <= EVAL_CHUNKS_MAX * EVAL_CHUNK_ROWS,
                "eval_slots ({}) must stay capped at <= {} rows for {row_count}-row block",
                eval_slots.len(),
                EVAL_CHUNKS_MAX * EVAL_CHUNK_ROWS
            );
            assert_eq!(
                eval_slots.len() % DELTA16_GROUP_SIZE,
                0,
                "eval_slots must preserve DELTA16_GROUP_SIZE alignment"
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
            DELTA16_GROUP_SIZE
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
