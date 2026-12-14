//! Block-wide wire-size estimation powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
//!
//! Runs the identical `< 50 µs` zero-BPE planner ([`plan_block`]), then sizes the winning plan:
//! - `WholeDictionary`: recursively estimates the sorted unique `dict_page` via the same framed
//!   estimator plus exact `MiniBlockIds` wire sizing.
//! - Tier-1 `RadixFast`: returns exact `CountingPforSink` sizing immediately (zero BPE, including
//!   `ConstPrefix` and `RadixMultiPrefix`).
//! - Tier-2 `Direct` / `Delta16`: collects one bounded coprime-strided block-wide sample
//!   (`visit_strided_rows` + `LongRowTiler`) and runs at most one out-of-sample `Symbol` probe
//!   against `DeferredRadix` and `Raw`.

use super::anchor::for_each_delta16_group_row_stripped;
use super::inspect::{
    AnchorSample, CHUNK_ROWS, collect_anchor_sample, extrapolate_whole_dictionary_cardinality,
    scale_bytes,
};
use super::radix_prefix::{RadixMultiPrefixEstimate, estimate_radix_multi_prefix_sample};
use super::select::{
    BlockPlan, FramedPlan, RadixCountScale, WholeDictionaryCandidate, estimate_best_radix_count,
    plan_block, plan_block_scaled,
};
use super::{COMPACT_ANCHOR_MIN_BYTES, effective_block_config};
use crate::block::wire_cost::{self, FramedPrefixSpec, FramedSectionSpec};
use crate::block::{AnchorMode, DELTA16_GROUP_SIZE, ResidualMode};
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::{EncodeScratch, SymbolProbeResult, SymbolTable};
use crate::config::{CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX};
use crate::util::bytes::lcp_len;
use crate::util::input::{RowSource, SliceRows};
use crate::util::sample::{LongRowTiler, RowTilePlan, for_each_coprime_phase, visit_strided_rows};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Cap on empty `b""` rows visited during block-wide strided estimation so blocks made of millions
/// of empty strings plus a rare blob stay `O(budget)` instead of scanning `O(N)`.
const ESTIMATE_EMPTY_VISIT_CAP: usize = 65_536;
/// Cap on empty `&[]` slices materialized into strided estimate vectors (`64 KiB` max `Vec<&[u8]>`).
const ESTIMATE_EMPTY_ROWS_CAP: usize = 4_096;

/// Estimated compressed body wire size and winning modes produced by `Inspect + Plan` (without
/// emitting payloads), powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
#[derive(Debug, Clone, Copy)]
pub(in crate::block) struct ModeEstimate {
    /// Estimated section payload bytes excluding the compact header/dir, validity bitmap, and
    /// optional 4-byte CRC32C checksum.
    pub(in crate::block) body_wire_bytes: u64,
    pub(in crate::block) anchor_mode: AnchorMode,
    pub(in crate::block) residual_mode: ResidualMode,
    pub(in crate::block) prefix: FramedPrefixSpec,
    pub(in crate::block) has_exceptions: bool,
}

impl ModeEstimate {
    const fn new(
        body_wire_bytes: u64,
        anchor_mode: AnchorMode,
        residual_mode: ResidualMode,
        prefix: FramedPrefixSpec,
        has_exceptions: bool,
    ) -> Self {
        Self {
            body_wire_bytes,
            anchor_mode,
            residual_mode,
            prefix,
            has_exceptions,
        }
    }
}

fn empty_mode_estimate(row_count: usize) -> ModeEstimate {
    let body = if row_count > 0 {
        wire_cost::estimate_indexed_packed_u32_range(row_count, 0..=0) as u64
    } else {
        0
    };
    ModeEstimate::new(
        body,
        AnchorMode::Direct,
        ResidualMode::Empty,
        FramedPrefixSpec::None,
        false,
    )
}

/// Target `(row_count, raw_bytes)` for framed estimation (fixed-width fields only).
#[derive(Clone, Copy)]
struct EstimateTarget {
    row_count: u32,
    raw_bytes: u64,
}

impl EstimateTarget {
    fn new(row_count: usize, raw_bytes: usize) -> Self {
        Self {
            row_count: narrow(row_count),
            raw_bytes: raw_bytes as u64,
        }
    }

    #[inline]
    fn rows(self) -> usize {
        self.row_count as usize
    }

    #[inline]
    fn bytes(self) -> usize {
        u64_to_usize(self.raw_bytes)
    }
}

/// Run the exact same zero-BPE planner as [`plan_block`], then estimate the winning mode's
/// compressed body wire size without emitting payloads.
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

    match plan_block(sample, config, WholeDictionaryCandidate::Included) {
        BlockPlan::WholeDictionary => estimate_whole_dictionary(sample, config, scratch),
        BlockPlan::Framed(framed) => estimate_framed_from_plan(
            rows,
            sample,
            framed,
            EstimateTarget::new(row_count, exact_total_raw),
            config,
            scratch,
        ),
    }
}

fn estimate_compact_dict_page_wire(
    sample: &AnchorSample<'_>,
    target: EstimateTarget,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> usize {
    let mut sorted_unique = sample.unique_rows.clone();
    sorted_unique.sort_unstable();
    let dict_rows =
        SliceRows::new_at(&sorted_unique, None, 0).expect("deduplicated sample rows are valid");
    let dict_sample = collect_anchor_sample(&dict_rows);
    let dict_config = effective_block_config(
        &config
            .with_whole_dictionary(false)
            .with_store_validity(false)
            .with_checksum(false),
        target.bytes(),
    );
    let dict_plan = match plan_block_scaled(
        &dict_sample,
        target.rows(),
        target.bytes(),
        &dict_config,
        WholeDictionaryCandidate::Excluded,
        true,
    ) {
        BlockPlan::Framed(framed) => framed,
        BlockPlan::WholeDictionary => unreachable!("WholeDictionary excluded for dict_page"),
    };
    let dict_est = estimate_framed_from_plan(
        &dict_rows,
        &dict_sample,
        dict_plan,
        target,
        &dict_config,
        scratch,
    );
    let compact_slots = wire_cost::framed_section_count(FramedSectionSpec {
        anchor_mode: dict_est.anchor_mode,
        residual_mode: dict_est.residual_mode,
        row_count: target.row_count,
        prefix: dict_est.prefix,
        has_validity_section: false,
        has_exceptions: dict_est.has_exceptions,
        has_raw_payload: dict_est.residual_mode == ResidualMode::Raw,
    });
    wire_cost::header_and_dir_wire_len(compact_slots) + u64_to_usize(dict_est.body_wire_bytes)
}

/// Estimate `WholeDictionary` (`MiniBlockIds` + recursive sorted-unique `dict_page`), mirroring
/// `emit_whole_dict_page_appending` by running the exact same framed planner/estimator on the
/// sorted unique dictionary and gating compaction by `anchor_compact_margin_percent()`.
fn estimate_whole_dictionary(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let (est_distinct_valid, est_unique_bytes) = extrapolate_whole_dictionary_cardinality(sample);
    let est_distinct = est_distinct_valid + usize::from(sample.has_nulls());
    let mini_ids_wire = sample.estimate_whole_dict_ids_wire(est_distinct);

    let sample_unique_lens: Vec<u32> = sample
        .unique_rows
        .iter()
        .map(|row| narrow(row.len()))
        .collect();
    let dict_row_lens_wire =
        wire_cost::estimate_indexed_packed_u32_slice_scaled(&sample_unique_lens, est_distinct);
    let flat_slots = wire_cost::framed_section_count(FramedSectionSpec {
        anchor_mode: AnchorMode::Direct,
        residual_mode: if est_unique_bytes > 0 {
            ResidualMode::Raw
        } else {
            ResidualMode::Empty
        },
        row_count: narrow(est_distinct),
        prefix: FramedPrefixSpec::None,
        has_validity_section: false,
        has_exceptions: false,
        has_raw_payload: est_unique_bytes > 0,
    });
    let flat_dict_page_wire =
        wire_cost::header_and_dir_wire_len(flat_slots) + dict_row_lens_wire + est_unique_bytes;

    let dict_page_wire =
        if est_unique_bytes < COMPACT_ANCHOR_MIN_BYTES || sample.unique_rows.is_empty() {
            flat_dict_page_wire
        } else {
            let compact = estimate_compact_dict_page_wire(
                sample,
                EstimateTarget::new(est_distinct, est_unique_bytes),
                config,
                scratch,
            );
            let compact_max_pct = 100 - config.anchor_compact_margin_percent();
            if compact * 100 <= flat_dict_page_wire * compact_max_pct {
                compact
            } else {
                flat_dict_page_wire
            }
        };
    ModeEstimate::new(
        (dict_page_wire + mini_ids_wire) as u64,
        AnchorMode::WholeDictionary,
        ResidualMode::Empty,
        FramedPrefixSpec::None,
        false,
    )
}

fn estimate_framed_from_plan<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    plan: FramedPlan,
    target: EstimateTarget,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_lens_wire = if target.rows() == sample.row_count() {
        sample.estimated_row_lens_wire() as u64
    } else {
        wire_cost::estimate_indexed_packed_u32_slice_scaled(&sample.slot_lens, target.rows()) as u64
    };
    match plan {
        FramedPlan::RadixFast(radix) => ModeEstimate::new(
            row_lens_wire + radix.payload_and_aux_wire_bytes,
            radix.anchor_mode,
            radix.residual_mode,
            radix.prefix,
            radix.has_exceptions,
        ),
        FramedPlan::Direct { skip_symbol } => estimate_direct_strided(
            rows,
            sample,
            target,
            (row_lens_wire, skip_symbol),
            config,
            scratch,
        ),
        FramedPlan::Delta16 { skip_symbol } => estimate_delta16_strided(
            rows,
            sample,
            target,
            (row_lens_wire, skip_symbol),
            config,
            scratch,
        ),
    }
}

/// Active-group slot accounting corresponding to `visited_valid` sampled valid rows.
fn represented_slot_counts(
    sample: &AnchorSample<'_>,
    visited_valid: usize,
    visited_nonempty: usize,
) -> Option<(usize, usize)> {
    let active_slots = sample.active_slot_count();
    let valid_count = sample.valid_count().max(1);
    let represented_slots = f64_to_usize(
        ((visited_valid as f64) * (active_slots as f64) / (valid_count as f64)).round(),
    )
    .max(visited_valid)
    .max(visited_nonempty);
    Some((represented_slots, visited_nonempty))
}

/// One out-of-sample (when `out_of_sample` is true) `SymbolTable::probe_wire_sizes` call returning
/// total `[1] SYMBOL_TABLE + [7] RESIDUALS` wire bytes, or `None` when the table has no multi-byte
/// phrases.
#[expect(
    clippy::too_many_arguments,
    reason = "internal single-probe symbol estimator sharing target sizing and null accounting"
)]
fn probe_symbol_wire<'a, R: RowSource<'a>>(
    residual_rows: &R,
    target_residual_bytes: usize,
    eval_scale: f64,
    target_row_count: usize,
    sample: &AnchorSample<'_>,
    active_slot_counts: Option<(usize, usize)>,
    config: &CodecConfig,
    mine_long_prefixes: bool,
    out_of_sample: bool,
    scratch: &mut EncodeScratch,
) -> Option<u64> {
    let SymbolProbeResult {
        table_wire_len,
        has_multi_byte_phrases,
        residual_payload_bytes,
        residual_token_offsets,
    } = SymbolTable::probe_wire_sizes(
        residual_rows,
        target_residual_bytes,
        config,
        mine_long_prefixes,
        out_of_sample,
        active_slot_counts,
        scratch,
    )?;
    if !has_multi_byte_phrases {
        return None;
    }
    let active_groups = if target_row_count == sample.row_count() {
        sample.active_group_count()
    } else {
        target_row_count.div_ceil(CHUNK_ROWS)
    };
    let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled_with_nulls(
        &residual_token_offsets,
        target_row_count,
        sample.has_nulls(),
        active_groups,
    );
    Some(wire_cost::symbol_residual_total_wire_len(
        table_wire_len as usize,
        scale_bytes(u64_to_usize(residual_payload_bytes), eval_scale),
        offsets_wire,
    ) as u64)
}

/// Track best framed candidate comparing total wire bytes (including compact directory slot count)
/// so candidates with different section counts (`Raw` vs `Symbol` vs `ConstPrefix` vs
/// `RadixMultiPrefix`) compete byte-for-byte.
struct FramedBest {
    compare_wire: u64,
    estimate: ModeEstimate,
}

impl FramedBest {
    fn new(target_row_count: usize, estimate: ModeEstimate) -> Self {
        let slots = wire_cost::framed_section_count(FramedSectionSpec {
            anchor_mode: estimate.anchor_mode,
            residual_mode: estimate.residual_mode,
            row_count: narrow(target_row_count),
            prefix: estimate.prefix,
            has_validity_section: false,
            has_exceptions: estimate.has_exceptions,
            has_raw_payload: estimate.residual_mode == ResidualMode::Raw,
        });
        Self {
            compare_wire: (wire_cost::header_and_dir_wire_len(slots) as u64)
                + estimate.body_wire_bytes,
            estimate,
        }
    }

    fn consider(&mut self, target_row_count: usize, estimate: ModeEstimate) {
        let cand = Self::new(target_row_count, estimate);
        if cand.compare_wire < self.compare_wire {
            *self = cand;
        }
    }
}

/// Refine `sample.sample_const_prefix` across all sampled true row heads, returning `(cp_len,
/// est_nonempty, has_valid_empty)` where `cp_len == 0` when below the standard wire break-even.
fn refine_estimate_const_prefix(
    sampled: &StridedRowSample<'_>,
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
) -> (usize, usize, bool) {
    let est_nonempty = if sampled.visited_valid > 0 {
        f64_to_usize(
            (f64::from(sampled.visited_nonempty) * (sample.valid_count() as f64)
                / f64::from(sampled.visited_valid))
            .round(),
        )
    } else {
        0
    };
    let has_valid_empty = sampled.visited_nonempty < sampled.visited_valid;
    if !config.allow_prefix_framing() || sample.sample_const_prefix.is_empty() {
        return (0, est_nonempty, has_valid_empty);
    }
    let mut refined = sample.sample_const_prefix;
    for (&row, &head) in sampled.rows.iter().zip(&sampled.is_head) {
        if !head || row.is_empty() {
            continue;
        }
        let common = lcp_len(refined, row);
        if common == 0 {
            return (0, est_nonempty, has_valid_empty);
        }
        refined = &refined[..common];
    }
    if refined.len() < 2 || est_nonempty.saturating_mul(refined.len()) <= 4 + refined.len() + 16 {
        (0, est_nonempty, has_valid_empty)
    } else {
        (refined.len(), est_nonempty, has_valid_empty)
    }
}

fn strip_sampled_rows_cp<'a>(
    sampled: &StridedRowSample<'a>,
    cp_len: usize,
) -> (Vec<&'a [u8]>, usize) {
    let mut stripped_bytes = 0usize;
    let stripped = sampled
        .rows
        .iter()
        .zip(&sampled.is_head)
        .map(|(&row, &head)| {
            let s = if head && row.len() >= cp_len {
                &row[cp_len..]
            } else {
                row
            };
            stripped_bytes += s.len();
            s
        })
        .collect();
    (stripped, stripped_bytes)
}

fn estimate_direct_sampled_zero(
    row_count: usize,
    exact_total_raw: usize,
    row_lens_wire: u64,
) -> ModeEstimate {
    if exact_total_raw == 0 {
        return empty_mode_estimate(row_count);
    }
    let raw_wire = wire_cost::raw_residual_wire_len(row_count, exact_total_raw, false);
    ModeEstimate::new(
        row_lens_wire + raw_wire as u64,
        AnchorMode::Direct,
        ResidualMode::Raw,
        FramedPrefixSpec::None,
        false,
    )
}

struct DirectRadixContext<'a> {
    sample: &'a AnchorSample<'a>,
    radix_sample: Option<&'a RadixSample<'a>>,
    target: EstimateTarget,
    eval_sampled_raw: u64,
    eval_target_raw: u64,
    eval_scale: f64,
    row_lens_wire: u64,
    cp_len: u32,
    prefix: FramedPrefixSpec,
}

fn consider_direct_radix_estimates<'a>(
    sampled_source: &SampledRowsWithHeads<'a, '_>,
    ctx: &DirectRadixContext<'a>,
    config: &CodecConfig,
    best: &mut FramedBest,
) {
    let owned_rs;
    let rs = match ctx.radix_sample {
        Some(s) => s,
        None => {
            owned_rs = RadixSample::from_source(sampled_source);
            &owned_rs
        }
    };
    if let Some(rc) = estimate_best_radix_count(
        sampled_source,
        rs,
        None,
        RadixCountScale {
            sample_bytes: ctx.eval_sampled_raw,
            target_row_count: ctx.target.row_count,
            valid_count: narrow(ctx.sample.valid_count()),
            scale: ctx.eval_scale,
        },
    ) {
        best.consider(
            ctx.target.rows(),
            ModeEstimate::new(
                ctx.row_lens_wire + u64::from(ctx.cp_len) + rc.wire_len,
                AnchorMode::Direct,
                rc.mode,
                ctx.prefix,
                rc.has_exceptions,
            ),
        );
    }
    if config.allow_prefix_framing()
        && let Some(RadixMultiPrefixEstimate {
            aux_wire_bytes,
            residual_wire_bytes,
            mode,
            has_exceptions,
            ..
        }) =
            estimate_radix_multi_prefix_sample(ctx.sample, ctx.target.rows(), ctx.target.bytes())
    {
        best.consider(
            ctx.target.rows(),
            ModeEstimate::new(
                ctx.row_lens_wire + aux_wire_bytes + residual_wire_bytes,
                AnchorMode::Direct,
                mode,
                FramedPrefixSpec::RadixMultiPrefix,
                has_exceptions,
            ),
        );
    }
}

struct DirectEvalPrep<'a> {
    stripped_rows: Vec<&'a [u8]>,
    cp_len: u32,
    prefix: FramedPrefixSpec,
    eval_sampled_raw: u64,
    eval_target_raw: u64,
    has_valid_empty: bool,
}

fn prepare_direct_eval<'a>(
    sampled: &StridedRowSample<'a>,
    sample: &AnchorSample<'a>,
    target: EstimateTarget,
    config: &CodecConfig,
) -> DirectEvalPrep<'a> {
    let (cp_len, est_nonempty, has_valid_empty) =
        refine_estimate_const_prefix(sampled, sample, config);
    if cp_len == 0 {
        return DirectEvalPrep {
            stripped_rows: Vec::new(),
            cp_len: 0,
            prefix: FramedPrefixSpec::None,
            eval_sampled_raw: sampled.sampled_raw,
            eval_target_raw: target.raw_bytes,
            has_valid_empty,
        };
    }
    let (stripped_rows, stripped_bytes) = strip_sampled_rows_cp(sampled, cp_len);
    let est_full_nonempty = if target.rows() == sample.row_count() {
        est_nonempty
    } else {
        f64_to_usize(
            ((est_nonempty as f64) * (target.rows() as f64) / (sample.row_count().max(1) as f64))
                .round(),
        )
    };
    let eval_target_raw = target
        .bytes()
        .saturating_sub(est_full_nonempty.saturating_mul(cp_len)) as u64;
    DirectEvalPrep {
        stripped_rows,
        cp_len: narrow(cp_len),
        prefix: FramedPrefixSpec::ConstPrefix,
        eval_sampled_raw: stripped_bytes as u64,
        eval_target_raw,
        has_valid_empty,
    }
}

fn consider_direct_symbol_estimate<'a>(
    sampled_source: &SampledRowsWithHeads<'a, '_>,
    sampled: &StridedRowSample<'a>,
    ctx: &DirectRadixContext<'a>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    best: &mut FramedBest,
) {
    let eval_sampled_raw = u64_to_usize(ctx.eval_sampled_raw);
    let eval_target_raw = u64_to_usize(ctx.eval_target_raw);
    let is_exact_full = sampled.is_full && ctx.target.rows() == ctx.sample.row_count();
    let slot_counts = represented_slot_counts(
        ctx.sample,
        sampled.visited_valid as usize,
        sampled.visited_nonempty as usize,
    );
    if let Some(sym_wire) = probe_symbol_wire(
        sampled_source,
        eval_target_raw,
        ctx.eval_scale,
        ctx.target.rows(),
        ctx.sample,
        slot_counts,
        config,
        config.allow_prefix_framing(),
        !is_exact_full && eval_target_raw > eval_sampled_raw,
        scratch,
    ) {
        best.consider(
            ctx.target.rows(),
            ModeEstimate::new(
                ctx.row_lens_wire + u64::from(ctx.cp_len) + sym_wire,
                AnchorMode::Direct,
                ResidualMode::Symbol,
                ctx.prefix,
                false,
            ),
        );
    }
}

fn direct_raw_baseline(
    prep: &DirectEvalPrep<'_>,
    sample: &AnchorSample<'_>,
    target: EstimateTarget,
    row_lens_wire: u64,
) -> FramedBest {
    let raw_group_offsets = prep.cp_len > 0 && (sample.has_nulls() || prep.has_valid_empty);
    let raw_wire = wire_cost::raw_residual_wire_len(
        target.rows(),
        u64_to_usize(prep.eval_target_raw),
        raw_group_offsets,
    ) as u64;
    FramedBest::new(
        target.rows(),
        ModeEstimate::new(
            row_lens_wire + u64::from(prep.cp_len) + raw_wire,
            AnchorMode::Direct,
            ResidualMode::Raw,
            prep.prefix,
            false,
        ),
    )
}

fn estimate_direct_strided<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    target: EstimateTarget,
    (row_lens_wire, skip_symbol): (u64, bool),
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let budget = SymbolTable::estimate_sample_budget(config);
    let sampled = collect_strided_estimate_rows(
        rows,
        sample.valid_count(),
        sample.estimated_total_raw_bytes(),
        budget,
    );
    if sampled.sampled_raw == 0 {
        return estimate_direct_sampled_zero(target.rows(), target.bytes(), row_lens_wire);
    }
    let prep = prepare_direct_eval(&sampled, sample, target, config);
    if prep.cp_len > 0 && prep.eval_sampled_raw == 0 {
        return ModeEstimate::new(
            row_lens_wire + u64::from(prep.cp_len),
            AnchorMode::Direct,
            ResidualMode::Raw,
            FramedPrefixSpec::ConstPrefix,
            false,
        );
    }

    let eval_rows_slice = if prep.cp_len > 0 {
        prep.stripped_rows.as_slice()
    } else {
        sampled.rows.as_slice()
    };
    let eval_scale = if sampled.is_full && target.rows() == sample.row_count() {
        1.0
    } else {
        (prep.eval_target_raw as f64) / (prep.eval_sampled_raw.max(1) as f64)
    };
    let mut best = direct_raw_baseline(&prep, sample, target, row_lens_wire);
    let sampled_source = SampledRowsWithHeads {
        rows: eval_rows_slice,
        is_head: &sampled.is_head,
    };
    let ctx = DirectRadixContext {
        sample,
        radix_sample: (prep.cp_len == 0).then_some(&sample.radix),
        target,
        eval_sampled_raw: prep.eval_sampled_raw,
        eval_target_raw: prep.eval_target_raw,
        eval_scale,
        row_lens_wire,
        cp_len: prep.cp_len,
        prefix: prep.prefix,
    };
    if config.allow_radix() {
        consider_direct_radix_estimates(&sampled_source, &ctx, config, &mut best);
    }
    if !skip_symbol {
        consider_direct_symbol_estimate(
            &sampled_source,
            &sampled,
            &ctx,
            config,
            scratch,
            &mut best,
        );
    }
    best.estimate
}

/// Determine verified `const_prefix` length for `Delta16` estimation, mirroring
/// `delta16_const_prefix` (`clears_standard_threshold && leaders * cp.len() > 4 + cp.len()`).
fn resolve_delta16_estimate_cp_len<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
) -> usize {
    if !config.allow_prefix_framing() || sample.standard_cp_len < 2 {
        return 0;
    }
    let mut cp = sample.sample_const_prefix;
    let n = rows.len();
    let probes = n.min(64);
    for k in 0..probes {
        let idx = if probes == n {
            k
        } else {
            (k * (n - 1)) / (probes - 1)
        };
        if let Some(row) = rows.row_opt(idx)
            && !row.is_empty()
        {
            let common = lcp_len(cp, row);
            if common < 2 {
                return 0;
            }
            cp = &cp[..common];
        }
    }
    let est_nonempty = sample.estimated_nonempty_rows();
    let leaders = est_nonempty.div_ceil(DELTA16_GROUP_SIZE);
    if est_nonempty.saturating_mul(cp.len()) > 4 + cp.len() + 16
        && leaders.saturating_mul(cp.len()) > 4 + cp.len()
    {
        cp.len()
    } else {
        0
    }
}

struct Delta16EvalSpec {
    target: EstimateTarget,
    base_wire: u64,
    prefix: FramedPrefixSpec,
    skip_symbol: bool,
    sample_res_bytes: u64,
    target_res_bytes: u64,
}

fn consider_delta16_radix_and_symbol<'a>(
    collected: &StridedDelta16Sample<'a>,
    sample: &AnchorSample<'a>,
    spec: Delta16EvalSpec,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    best: &mut FramedBest,
) {
    let residuals_slice = collected.residuals.as_slice();
    if config.allow_radix() {
        // Discover `Radix4` on the actual stripped suffixes so unstripped row lengths never
        // trigger a bogus `SkeletonNibble16` template.
        let suffix_sample = RadixSample::from_source(&residuals_slice);
        let entropy_fallback = (sample.radix.distinct_bytes <= 16).then_some(&sample.radix);
        if let Some(rc) = estimate_best_radix_count(
            &residuals_slice,
            &suffix_sample,
            entropy_fallback,
            RadixCountScale {
                sample_bytes: spec.sample_res_bytes,
                target_row_count: spec.target.row_count,
                valid_count: narrow(sample.valid_count()),
                scale: collected.residual_scale,
            },
        ) {
            best.consider(
                spec.target.rows(),
                ModeEstimate::new(
                    spec.base_wire + rc.wire_len,
                    AnchorMode::Delta16,
                    rc.mode,
                    spec.prefix,
                    rc.has_exceptions,
                ),
            );
        }
    }

    if !spec.skip_symbol {
        let target_res_bytes = u64_to_usize(spec.target_res_bytes);
        let sample_res_bytes = u64_to_usize(spec.sample_res_bytes);
        let is_exact_full = collected.is_full && spec.target.rows() == sample.row_count();
        let slot_counts = represented_slot_counts(
            sample,
            collected.visited_valid as usize,
            collected.visited_nonempty_residuals as usize,
        );
        if let Some(sym_wire) = probe_symbol_wire(
            &residuals_slice,
            target_res_bytes,
            collected.residual_scale,
            spec.target.rows(),
            sample,
            slot_counts,
            config,
            false,
            !is_exact_full && target_res_bytes > sample_res_bytes,
            scratch,
        ) {
            best.consider(
                spec.target.rows(),
                ModeEstimate::new(
                    spec.base_wire + sym_wire,
                    AnchorMode::Delta16,
                    ResidualMode::Symbol,
                    spec.prefix,
                    false,
                ),
            );
        }
    }
}

fn estimate_delta16_strided<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    target: EstimateTarget,
    (row_lens_wire, skip_symbol): (u64, bool),
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let cp_len = resolve_delta16_estimate_cp_len(rows, sample, config);
    let prefix = if cp_len > 0 {
        FramedPrefixSpec::ConstPrefix
    } else {
        FramedPrefixSpec::None
    };
    let budget = SymbolTable::estimate_sample_budget(config);
    let collected = collect_strided_delta16_sample(
        rows,
        sample.valid_count(),
        sample.estimated_total_raw_bytes(),
        target.bytes(),
        cp_len,
        budget,
    );
    if collected.true_visited_raw == 0 {
        return estimate_direct_sampled_zero(target.rows(), target.bytes(), row_lens_wire);
    }

    let active_groups = if target.rows() == sample.row_count() {
        sample.active_group_count()
    } else {
        target.rows().div_ceil(CHUNK_ROWS)
    };
    let prefix_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &collected.prefix_lens,
        target.rows(),
        sample.has_nulls(),
        active_groups,
    ) as u64;
    let base_wire = row_lens_wire + (cp_len as u64) + prefix_lens_wire;

    let sample_res_bytes: usize = collected.residuals.iter().map(|r| r.len()).sum();
    let target_res_bytes = scale_bytes(sample_res_bytes, collected.residual_scale);
    if sample_res_bytes == 0 {
        let mode = if cp_len > 0 {
            ResidualMode::Raw
        } else {
            ResidualMode::Empty
        };
        return ModeEstimate::new(base_wire, AnchorMode::Delta16, mode, prefix, false);
    }

    let raw_group_offsets = cp_len > 0
        && (sample.has_nulls() || collected.visited_nonempty_residuals < collected.visited_valid);
    let raw_res_wire =
        wire_cost::raw_residual_wire_len(target.rows(), target_res_bytes, raw_group_offsets) as u64;
    let mut best = FramedBest::new(
        target.rows(),
        ModeEstimate::new(
            base_wire + raw_res_wire,
            AnchorMode::Delta16,
            ResidualMode::Raw,
            prefix,
            false,
        ),
    );
    consider_delta16_radix_and_symbol(
        &collected,
        sample,
        Delta16EvalSpec {
            target,
            base_wire,
            prefix,
            skip_symbol,
            sample_res_bytes: sample_res_bytes as u64,
            target_res_bytes: target_res_bytes as u64,
        },
        config,
        scratch,
        &mut best,
    );
    best.estimate
}

// ================================================================================================
// Bounded Block-Wide Coprime-Strided Samplers (`Direct` & `Delta16`)
// ================================================================================================

/// Borrowed `RowSource` over strided estimate tiles preserving true row-head flags so mid-row
/// `LongRowTiler` tiles are never mined as `LongPrefix`es during estimation.
struct SampledRowsWithHeads<'a, 'b> {
    rows: &'b [&'a [u8]],
    is_head: &'b [bool],
}

impl<'a, 'b> RowSource<'a> for SampledRowsWithHeads<'a, 'b> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        false
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        0
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'a [u8] {
        self.rows[index]
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        Some(self.rows[index])
    }
    #[inline(always)]
    fn row_is_head(&self, index: usize) -> bool {
        self.is_head[index]
    }
}

/// Result of block-wide strided `Direct` estimation sampling.
struct StridedRowSample<'a> {
    rows: Vec<&'a [u8]>,
    is_head: Vec<bool>,
    visited_valid: u32,
    visited_nonempty: u32,
    sampled_raw: u64,
    is_full: bool,
}

/// Result of block-wide strided `Delta16` estimation sampling.
struct StridedDelta16Sample<'a> {
    prefix_lens: Vec<u32>,
    residuals: Vec<&'a [u8]>,
    visited_valid: u32,
    visited_nonempty_residuals: u32,
    true_visited_raw: u64,
    residual_scale: f64,
    is_full: bool,
}

fn collect_full_estimate_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
) -> StridedRowSample<'a> {
    let mut out = Vec::with_capacity(valid_count);
    let mut is_head = Vec::with_capacity(valid_count);
    let mut bytes = 0u64;
    let mut nonempty = 0u32;
    for idx in 0..rows.len() {
        if let Some(row) = rows.row_opt(idx) {
            if !row.is_empty() {
                nonempty += 1;
            }
            out.push(row);
            is_head.push(rows.row_is_head(idx));
            bytes += row.len() as u64;
        }
    }
    StridedRowSample {
        rows: out,
        is_head,
        visited_valid: narrow(valid_count),
        visited_nonempty: nonempty,
        sampled_raw: bytes,
        is_full: true,
    }
}

/// Collect a block-wide `coprime_stride` sample of valid rows from `rows` up to `budget` bytes
/// (or every valid row verbatim when both `exact_total_raw` and `valid_count` fit within `budget`).
fn collect_strided_estimate_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    exact_total_raw: usize,
    budget: usize,
) -> StridedRowSample<'a> {
    if valid_count == 0 || exact_total_raw == 0 {
        return StridedRowSample {
            rows: Vec::new(),
            is_head: Vec::new(),
            visited_valid: 0,
            visited_nonempty: 0,
            sampled_raw: 0,
            is_full: true,
        };
    }
    if exact_total_raw <= budget && valid_count <= budget {
        return collect_full_estimate_rows(rows, valid_count);
    }

    let mean_len = exact_total_raw.div_ceil(valid_count);
    let avg_len = mean_len.clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let target_rows = budget.div_ceil(avg_len).clamp(1, valid_count);
    let plan = RowTilePlan::for_budget(mean_len, budget);
    let mut out = Vec::with_capacity(target_rows.min(16_384) + 16);
    let mut is_head = Vec::with_capacity(target_rows.min(16_384) + 16);
    let mut tiler = LongRowTiler::<bool>::default();
    let mut bytes = 0usize;
    let mut visited_valid = 0usize;
    let mut visited_nonempty = 0usize;
    let mut visited_empty = 0usize;
    let mut pushed_empty = 0usize;
    let visited_all_valid =
        visit_strided_rows(rows, valid_count, target_rows, false, |_, idx, row| {
            visited_valid += 1;
            if row.is_empty() {
                visited_empty += 1;
                if pushed_empty < ESTIMATE_EMPTY_ROWS_CAP {
                    out.push(row);
                    is_head.push(rows.row_is_head(idx));
                    pushed_empty += 1;
                }
                return visited_empty >= ESTIMATE_EMPTY_VISIT_CAP;
            }
            visited_nonempty += 1;
            let row_head = rows.row_is_head(idx);
            bytes += tiler.push_row(row, idx, plan, row_head, |tile, head, tile_is_head| {
                out.push(tile);
                is_head.push(head && tile_is_head);
            });
            bytes >= budget
        });

    if bytes < budget && !tiler.is_empty() {
        bytes += tiler.top_up(budget - bytes, |tile, head, tile_is_head| {
            out.push(tile);
            is_head.push(head && tile_is_head);
        });
    }
    StridedRowSample {
        rows: out,
        is_head,
        visited_valid: narrow(visited_valid),
        visited_nonempty: narrow(visited_nonempty),
        sampled_raw: bytes as u64,
        is_full: visited_all_valid && bytes == exact_total_raw && visited_empty == pushed_empty,
    }
}

fn collect_delta16_sample_full<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    target_raw_bytes: usize,
    cp_len: usize,
) -> StridedDelta16Sample<'a> {
    let row_count = rows.len();
    let mut prefix_lens = Vec::with_capacity(row_count);
    let mut residuals = Vec::with_capacity(valid_count);
    let mut raw_bytes = 0usize;
    let mut nonempty_res = 0usize;
    let total_groups = row_count.div_ceil(DELTA16_GROUP_SIZE);
    for g in 0..total_groups {
        let start = g * DELTA16_GROUP_SIZE;
        let group_len = (start + DELTA16_GROUP_SIZE).min(row_count) - start;
        for_each_delta16_group_row_stripped(
            group_len,
            cp_len,
            |i| rows.row_opt(start + i),
            |_, row_opt, plen| {
                prefix_lens.push(narrow(plen));
                if let Some(row) = row_opt {
                    raw_bytes += row.len();
                    let res = if row.len() <= cp_len {
                        &b""[..]
                    } else {
                        &row[cp_len + plen..]
                    };
                    if !res.is_empty() {
                        nonempty_res += 1;
                    }
                    residuals.push(res);
                }
            },
        );
    }
    let residual_scale = if raw_bytes > 0 && target_raw_bytes > raw_bytes {
        (target_raw_bytes as f64) / (raw_bytes as f64)
    } else {
        1.0
    };
    StridedDelta16Sample {
        prefix_lens,
        residuals,
        visited_valid: narrow(valid_count),
        visited_nonempty_residuals: narrow(nonempty_res),
        true_visited_raw: raw_bytes as u64,
        residual_scale,
        is_full: target_raw_bytes <= raw_bytes,
    }
}

/// Mutable accumulator for strided `Delta16` estimation across sampled 16-row groups.
struct Delta16SampleAccum<'a> {
    prefix_lens: Vec<u32>,
    residuals: Vec<&'a [u8]>,
    giant_residuals: LongRowTiler<'a, ()>,
    true_visited_raw: u64,
    true_res_bytes: u64,
    sampled_res_bytes: u64,
    sampled_effective_raw: u64,
    visited_valid: u64,
    visited_nonempty_residuals: u64,
    empty_groups_visited: u64,
}

impl<'a> Delta16SampleAccum<'a> {
    fn new(cap: usize) -> Self {
        Self {
            prefix_lens: Vec::with_capacity(cap),
            residuals: Vec::with_capacity(cap),
            giant_residuals: LongRowTiler::default(),
            true_visited_raw: 0,
            true_res_bytes: 0,
            sampled_res_bytes: 0,
            sampled_effective_raw: 0,
            visited_valid: 0,
            visited_nonempty_residuals: 0,
            empty_groups_visited: 0,
        }
    }

    fn ingest_group<R: RowSource<'a>>(
        &mut self,
        rows: &R,
        start: usize,
        cp_len: usize,
        max_group_bytes: usize,
    ) {
        let group_len = (start + DELTA16_GROUP_SIZE).min(rows.len()) - start;
        let mut group_raw = 0usize;
        let mut big_slices = 0usize;
        let mut group_valid = [false; DELTA16_GROUP_SIZE];
        let mut group_plens = [0usize; DELTA16_GROUP_SIZE];
        let mut group_res: [&'a [u8]; DELTA16_GROUP_SIZE] = [&b""[..]; DELTA16_GROUP_SIZE];

        for_each_delta16_group_row_stripped(
            group_len,
            cp_len,
            |i| rows.row_opt(start + i),
            |i, row_opt, plen| {
                if let Some(row) = row_opt {
                    group_valid[i] = true;
                    group_raw += row.len();
                    self.visited_valid += 1;
                    group_plens[i] = plen;
                    group_res[i] = if row.len() <= cp_len {
                        &b""[..]
                    } else {
                        &row[cp_len + plen..]
                    };
                    big_slices += usize::from(group_res[i].len() > TRAINING_SAMPLE_CHUNK_BYTES_MAX);
                }
            },
        );
        self.true_visited_raw += group_raw as u64;
        let slice_cap = if group_raw <= max_group_bytes {
            max_group_bytes
        } else {
            (max_group_bytes / big_slices.max(1)).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
        };
        let mut group_sampled_raw = 0usize;
        for i in 0..group_len {
            if !group_valid[i] {
                self.prefix_lens.push(0);
                continue;
            }
            let plen = group_plens[i];
            self.prefix_lens.push(narrow(plen));
            let res = group_res[i];
            self.true_res_bytes += res.len() as u64;
            if !res.is_empty() {
                self.visited_nonempty_residuals += 1;
                let added = self.giant_residuals.push_capped(
                    res,
                    start + i,
                    slice_cap,
                    (),
                    |tile, (), _| {
                        self.residuals.push(tile);
                    },
                );
                self.sampled_res_bytes += added as u64;
                group_sampled_raw += added;
            } else if self.residuals.len() < ESTIMATE_EMPTY_ROWS_CAP {
                self.residuals.push(res);
            }
            group_sampled_raw += plen.min(slice_cap);
        }
        self.sampled_effective_raw += group_sampled_raw as u64;
        self.empty_groups_visited += u64::from(group_raw == 0);
    }

    fn finish(
        mut self,
        visited_all: bool,
        target_raw_bytes: usize,
        target_budget: usize,
    ) -> StridedDelta16Sample<'a> {
        if u64_to_usize(self.sampled_res_bytes) < target_budget && !self.giant_residuals.is_empty()
        {
            let added = self.giant_residuals.top_up(
                target_budget - u64_to_usize(self.sampled_res_bytes),
                |tile, (), _| self.residuals.push(tile),
            );
            self.sampled_res_bytes += added as u64;
        }
        let true_raw = u64_to_usize(self.true_visited_raw);
        let untiled = self.sampled_res_bytes == self.true_res_bytes;
        let is_full = visited_all && true_raw == target_raw_bytes && untiled;
        let group_scale = if is_full || true_raw == 0 {
            1.0
        } else {
            (target_raw_bytes as f64) / (true_raw as f64)
        };
        let residual_scale = if self.sampled_res_bytes > 0 {
            group_scale * (self.true_res_bytes as f64) / (self.sampled_res_bytes as f64)
        } else {
            1.0
        };
        StridedDelta16Sample {
            prefix_lens: self.prefix_lens,
            residuals: self.residuals,
            visited_valid: narrow(self.visited_valid),
            visited_nonempty_residuals: narrow(self.visited_nonempty_residuals),
            true_visited_raw: self.true_visited_raw,
            residual_scale,
            is_full,
        }
    }
}

/// Collect block-wide `coprime_stride` aligned 16-row groups from `rows` for `Delta16` estimation
/// until sampled suffix bytes reach `budget`. Giant suffixes are tiled via [`LongRowTiler`] to
/// keep `estimate()` strictly `O(budget)` while preserving exact `prefix_lens` and suffix ratios.
fn collect_strided_delta16_sample<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    source_raw_bytes: usize,
    target_raw_bytes: usize,
    cp_len: usize,
    budget: usize,
) -> StridedDelta16Sample<'a> {
    let row_count = rows.len();
    let total_groups = row_count.div_ceil(DELTA16_GROUP_SIZE);
    if total_groups == 0 || valid_count == 0 || source_raw_bytes == 0 {
        return StridedDelta16Sample {
            prefix_lens: Vec::new(),
            residuals: Vec::new(),
            visited_valid: 0,
            visited_nonempty_residuals: 0,
            true_visited_raw: 0,
            residual_scale: 1.0,
            is_full: true,
        };
    }
    if source_raw_bytes <= budget && row_count <= budget {
        return collect_delta16_sample_full(rows, valid_count, target_raw_bytes, cp_len);
    }

    let target_budget = budget;
    let raw_cap = target_budget * 4;
    let max_group_bytes =
        (target_budget / 8).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX * DELTA16_GROUP_SIZE);
    let avg_group_bytes = source_raw_bytes
        .div_ceil(total_groups)
        .clamp(1, max_group_bytes);
    let target_groups = target_budget
        .div_ceil(avg_group_bytes)
        .clamp(1, total_groups);
    let bitmap = rows.validity_bitmap();
    let cap = (target_groups * DELTA16_GROUP_SIZE).min(32_768) + DELTA16_GROUP_SIZE;
    let empty_groups_cap = (ESTIMATE_EMPTY_VISIT_CAP / DELTA16_GROUP_SIZE) as u64;
    let mut acc = Delta16SampleAccum::new(cap);

    let visited_all = for_each_coprime_phase(total_groups, target_groups, |_, g| {
        if let Some(bm) = bitmap
            && valid_count * 2 < row_count
        {
            let byte0 = bm.get(g * 2).copied().unwrap_or(0);
            let byte1 = bm.get(g * 2 + 1).copied().unwrap_or(0);
            if (byte0 | byte1) == 0 {
                return false;
            }
        }
        acc.ingest_group(rows, g * DELTA16_GROUP_SIZE, cp_len, max_group_bytes);
        u64_to_usize(acc.sampled_res_bytes) >= target_budget
            || u64_to_usize(acc.sampled_effective_raw) >= raw_cap
            || acc.empty_groups_visited >= empty_groups_cap
    });

    acc.finish(visited_all, target_raw_bytes, target_budget)
}

#[cfg(test)]
mod tests {
    use super::super::inspect::{GOLDEN_RATIO_64, collect_anchor_sample};
    use super::*;
    use crate::util::input::SliceRows;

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
        assert_ne!(
            (est.anchor_mode(), est.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Empty)
        );
        assert!(
            est.estimated_bytes() >= 512 * 1024,
            "sparse-NULL 1 MiB blob estimate must not collapse to Empty, got {} B (actual {} B)",
            est.estimated_bytes(),
            buf.compressed_bytes()
        );

        let mut direct_enc = FrseEncoder::with_config(
            CodecConfig::default()
                .with_compression_level(CompressionLevel::Fast)
                .with_whole_dictionary(false),
        );
        let direct_est = direct_enc.estimate(input).expect("direct estimate");
        assert_ne!(direct_est.residual_mode(), ResidualMode::Empty);
        assert!(
            direct_est.estimated_bytes() >= 512 * 1024,
            "Direct sparse-NULL 1 MiB blob estimate must not collapse to Empty, got {} B",
            direct_est.estimated_bytes()
        );

        let src = SliceRows::new(&refs[..1000], Some(&validity[..125])).expect("rows");
        let mut visited = 0usize;
        let all = visit_strided_rows(&src, 1000, 16, false, |_, _, _| {
            visited += 1;
            false
        });
        assert!(all && visited == 1000);
        let mut sparse_val = vec![0u8; 125];
        for i in 0..100 {
            sparse_val[i / 8] |= 1u8 << (i % 8);
        }
        let sparse_src = SliceRows::new(&refs[..1000], Some(&sparse_val)).expect("rows");
        let mut seen_all = [false; 100];
        let visited_all = visit_strided_rows(&sparse_src, 100, 4, false, |_, idx, _| {
            seen_all[idx] = true;
            false
        });
        assert!(visited_all && seen_all.iter().all(|&v| v));
        let mut stopped = 0usize;
        let early = visit_strided_rows(&sparse_src, 100, 4, false, |_, _, _| {
            stopped += 1;
            stopped >= 3
        });
        assert!(!early && stopped == 3);
    }

    #[test]
    fn mostly_empty_rows_with_single_blob_keep_strided_estimate_bounded() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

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

        let row_count = 100_000usize;
        let active_rows = 1_024usize;
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in 0..active_rows {
            validity[i / 8] |= 1u8 << (i % 8);
        }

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
    fn whole_dictionary_estimate_matches_recursive_dict_page_and_rejects_oversized_dict() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder};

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
            doc_est.estimated_bytes().abs_diff(doc_actual) * 4 <= doc_actual.max(256),
            "8-doc compressed WholeDictionary estimate {} B drifted >25% from actual {} B",
            doc_est.estimated_bytes(),
            doc_actual
        );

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
        let plan = plan_block(
            &big_sample,
            &CodecConfig::default(),
            WholeDictionaryCandidate::Included,
        );
        assert_ne!(
            plan,
            BlockPlan::WholeDictionary,
            ">16 MiB unique WholeDictionary must be rejected by Tier-0 cap"
        );
    }

    #[test]
    fn sampled_bytes_zero_with_rare_tail_blob_skips_whole_dictionary_and_estimates_blob() {
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

        let blob = make_pseudo_random_bytes(200 * 1024, 0xFACE_B00C_1122_3344u64);
        let mut refs: Vec<&[u8]> = vec![b""; 257];
        refs[256] = &blob;
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = collect_anchor_sample(&src);
        assert_eq!(sample.sampled_bytes, 0);
        let plan = plan_block(
            &sample,
            &CodecConfig::default(),
            WholeDictionaryCandidate::Included,
        );
        assert_eq!(
            plan,
            BlockPlan::Framed(FramedPlan::Direct { skip_symbol: false })
        );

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
    fn delta16_sorted_hex_with_constant_prefix_discovers_nibble16_not_bogus_skeleton() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder, ResidualMode};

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
        let est = estimate_delta16_strided(
            &src,
            &sample,
            EstimateTarget::new(refs.len(), sample.estimated_total_raw_bytes()),
            (row_lens_wire, false),
            &CodecConfig::default(),
            &mut scratch,
        );
        assert_eq!(est.anchor_mode, AnchorMode::Delta16);
        assert_eq!(
            est.residual_mode,
            ResidualMode::Nibble16,
            "Delta16 estimate on stripped hex residuals must discover Nibble16, got {:?}",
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
    fn delta16_giant_rows_stay_bounded_in_strided_estimation() {
        let prefix = vec![b'P'; 256];
        let owned: Vec<Vec<u8>> = (0..32usize)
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
        let total_raw = 32 * 1024 * 1024;
        let collected =
            collect_strided_delta16_sample(&src, refs.len(), total_raw, total_raw, 0, budget);
        let sampled_payload: usize = collected.residuals.iter().map(|s| s.len()).sum();
        assert!(
            sampled_payload <= budget * 2,
            "giant Delta16 estimation sampled {sampled_payload} B (budget {budget} B)"
        );
        assert!(!collected.is_full);
        assert!(collected.residual_scale > 1.0);
    }

    #[test]
    fn bimodal_short_and_long_rows_preserve_byte_proportional_estimate_and_training() {
        use crate::{EncodeInput, FrseEncoder};

        let row_count = 10_000usize;
        let blob_count = 100usize;
        let short_owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| format!("k_{i:06}").into_bytes())
            .collect();
        fn mix<'a>(short: &'a [Vec<u8>], blobs: &'a [Vec<u8>]) -> Vec<&'a [u8]> {
            short
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    if i % 100 == 0 {
                        blobs[i / 100].as_slice()
                    } else {
                        s.as_slice()
                    }
                })
                .collect()
        }

        let rand_blobs: Vec<Vec<u8>> = (0..blob_count)
            .map(|i| {
                make_pseudo_random_bytes(128 * 1024, (i as u64 + 11).wrapping_mul(GOLDEN_RATIO_64))
            })
            .collect();
        let rand_refs = mix(&short_owned, &rand_blobs);
        let mut enc = FrseEncoder::new();
        let rand_est = enc.estimate(EncodeInput::slices(&rand_refs)).expect("est");
        let rand_actual = enc
            .encode(EncodeInput::slices(&rand_refs))
            .expect("enc")
            .compressed_bytes() as u64;
        assert!(
            rand_est.estimated_bytes().abs_diff(rand_actual) * 10 <= rand_actual,
            "bimodal random estimate {} B drifted >10% from actual {} B",
            rand_est.estimated_bytes(),
            rand_actual
        );

        let json_blobs: Vec<Vec<u8>> = (0..blob_count)
            .map(|i| {
                let mut doc = format!("{{\"record_id\":{i:04},\"events\":[");
                for j in 0.. {
                    if doc.len() >= 64 * 1024 {
                        break;
                    }
                    doc.push_str(&format!(
                        "{{\"service\":\"checkout-api\",\"region\":\"us-east-1\",\"seq\":{}}},",
                        i * 1000 + j
                    ));
                }
                doc.push_str("{\"end\":true}]}");
                doc.into_bytes()
            })
            .collect();
        let json_refs = mix(&short_owned, &json_blobs);
        let json_raw: usize = json_refs.iter().map(|r| r.len()).sum();
        let json_est = enc.estimate(EncodeInput::slices(&json_refs)).expect("est");
        let json_actual = enc
            .encode(EncodeInput::slices(&json_refs))
            .expect("enc")
            .compressed_bytes() as u64;
        assert!(
            json_actual * 3 < json_raw as u64,
            "got {json_actual} / {json_raw}"
        );
        assert!(
            json_est.estimated_bytes().abs_diff(json_actual) * 5 <= json_actual,
            "bimodal JSON estimate {} B drifted >20% from actual {} B",
            json_est.estimated_bytes(),
            json_actual
        );
    }

    fn assert_estimate_accuracy(
        enc: &mut crate::FrseEncoder,
        rows: &[Vec<u8>],
        want_anchor: crate::AnchorMode,
        want_residual: Option<crate::ResidualMode>,
        max_pct: u64,
        label: &str,
    ) {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let est = enc
            .estimate(crate::EncodeInput::slices(&refs))
            .expect("estimate");
        let buf = enc
            .encode(crate::EncodeInput::slices(&refs))
            .expect("encode");
        assert_eq!(est.anchor_mode(), want_anchor, "{label} est anchor");
        assert_eq!(
            buf.as_page().anchor_mode(),
            want_anchor,
            "{label} actual anchor"
        );
        if let Some(res) = want_residual {
            assert_eq!(est.residual_mode(), res, "{label} est residual");
            assert_eq!(
                buf.as_page().residual_mode(),
                res,
                "{label} actual residual"
            );
        }
        let actual = buf.compressed_bytes() as u64;
        assert!(
            est.estimated_bytes().abs_diff(actual) * 100 <= actual * max_pct,
            "{label}: estimate {} drifted >{max_pct}% from actual {actual}",
            est.estimated_bytes()
        );
    }

    #[test]
    fn estimate_tracks_const_prefix_and_radix_multi_prefix() {
        use crate::{AnchorMode, FrseEncoder, ResidualMode};

        let mut enc = FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
        let mut rng = 0x1357_2468_9ACE_BDF0u64;
        let mut next_hex = |len: usize| -> Vec<u8> {
            (0..len)
                .map(|_| {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    b"0123456789abcdef"[(rng >> 60) as usize]
                })
                .collect()
        };

        let cp_hex: Vec<Vec<u8>> = (0..4_096usize)
            .map(|_| [b"0x".as_slice(), &next_hex(64)].concat())
            .collect();
        assert_estimate_accuracy(
            &mut enc,
            &cp_hex,
            AnchorMode::Direct,
            Some(ResidualMode::Nibble16),
            5,
            "const_prefix+Nibble16",
        );

        let rmp_prefixes = [
            "https://s3.us-east-1.example.org/obj/",
            "https://s3.eu-west-1.example.org/obj/",
            "arn:aws:s3:::prod-lake/blob/",
            "gs://analytics-archive/sha/",
            "az://blob-store/digest/",
        ];
        let rmp_rows: Vec<Vec<u8>> = (0..4_096usize)
            .map(|i| {
                [
                    rmp_prefixes[i % rmp_prefixes.len()].as_bytes(),
                    &next_hex(32),
                ]
                .concat()
            })
            .collect();
        assert_estimate_accuracy(
            &mut enc,
            &rmp_rows,
            AnchorMode::Direct,
            Some(ResidualMode::Nibble16),
            5,
            "RadixMultiPrefix+Nibble16",
        );
    }

    #[test]
    fn estimate_tracks_long_prefix_and_delta16() {
        use crate::{AnchorMode, FrseEncoder, ResidualMode};

        let mut enc = FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
        let lp_prefixes = [
            "https://alpha-cluster.internal.org/v1/",
            "https://bravo-cluster.internal.org/v2/",
            "https://delta-cluster.internal.org/v3/",
            "https://omega-cluster.internal.org/v4/",
        ];
        let lp_rows: Vec<Vec<u8>> = (0..4_096usize)
            .map(|i| {
                format!(
                    "{}order_{:06}_region_{}_status_{}_ref_{:04}",
                    lp_prefixes[i % lp_prefixes.len()],
                    i * 17,
                    ["us-east", "eu-west", "ap-south"][i % 3],
                    ["ok", "retry", "pending", "failed"][i % 4],
                    (i * 31) % 997
                )
                .into_bytes()
            })
            .collect();
        assert_estimate_accuracy(
            &mut enc,
            &lp_rows,
            AnchorMode::Direct,
            Some(ResidualMode::Symbol),
            15,
            "Direct+LongPrefix+Symbol",
        );

        let kinds = ["events", "orders", "clickstream", "metrics", "audit-log"];
        let mut d16_rows: Vec<Vec<u8>> = (0..4_096usize)
            .map(|i| {
                format!(
                    "/var/warehouse/prod/tenant-{:03}/bucket-{:02}/{}-event-{i}-payload-ok",
                    i / 32,
                    (i / 8) % 16,
                    kinds[i % kinds.len()]
                )
                .into_bytes()
            })
            .collect();
        d16_rows.sort();
        assert_estimate_accuracy(
            &mut enc,
            &d16_rows,
            AnchorMode::Delta16,
            None,
            15,
            "Delta16+const_prefix",
        );
    }

    #[test]
    fn collect_strided_estimate_rows_preserves_row_head_on_long_row_top_up() {
        struct TaggedRows<'a> {
            rows: &'a [&'a [u8]],
            heads: &'a [bool],
        }
        impl<'a> RowSource<'a> for TaggedRows<'a> {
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
                self.heads[index]
            }
        }

        // Long rows (`> 512 B`) whose total raw bytes exceed `budget` trigger `LongRowTiler::top_up`.
        let blob_a = vec![b'A'; 4_096];
        let blob_b = vec![b'B'; 4_096];
        let rows = [blob_a.as_slice(), blob_b.as_slice()];
        let non_head_src = TaggedRows {
            rows: &rows,
            heads: &[false, false],
        };
        let sampled = collect_strided_estimate_rows(&non_head_src, 2, 8_192, 4_096);
        assert!(sampled.rows.len() >= 4, "top_up should emit multiple tiles");
        assert!(
            sampled.is_head.iter().all(|&h| !h),
            "tiles from non-head rows must never be marked as row heads during top_up"
        );
    }
}
