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

use super::anchor::{delta16_const_prefix_worthwhile, for_each_delta16_group_row_stripped};
use super::inspect::AnchorSample;
use super::radix_prefix::{RadixMultiPrefixEstimate, estimate_radix_multi_prefix_sample_with_kept};
use super::residual::{
    ROW_LZ_DICT_MAX_BUDGET, ROW_LZ_OVER_SYMBOL_MAX_PCT, RadixCountScale, estimate_best_radix_count,
    row_lz_admits_rows,
};
use super::select::{
    BlockPlan, FramedPlan, WholeDictionaryCandidate, plan_block, plan_block_scaled,
};
use super::wire_cost::{
    self, COMPACT_ANCHOR_MIN_BYTES, FramedPrefixSpec, FramedSectionSpec, effective_block_config,
    scale_bytes,
};
use crate::codecs::radix::RadixSample;
use crate::codecs::row_lz::{RowLzEncoder, build_preset_dict};
use crate::codecs::symbol::{EncodeScratch, SymbolProbeOptions, SymbolProbeResult, SymbolTable};
use crate::config::{CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX};
use crate::page::layout::{AnchorMode, DELTA16_GROUP_SIZE, ResidualMode};
use crate::util::bytes::lcp_len;
use crate::util::input::{RowSource, SliceRows};
use crate::util::sample::{LongRowTiler, RowTilePlan, for_each_coprime_phase, visit_strided_rows};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

/// Cap on empty `b""` rows visited during block-wide strided estimation so blocks made of millions
/// of empty strings plus a rare blob stay `O(budget)` instead of scanning `O(N)`.
const ESTIMATE_EMPTY_VISIT_CAP: usize = 65_536;
/// Cap on empty `&[]` slices materialized into strided estimate vectors (`64 KiB` max `Vec<&[u8]>`).
const ESTIMATE_EMPTY_ROWS_CAP: usize = 4_096;

/// Estimated wire size and winning stage modes returned by [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizeEstimate {
    estimated_bytes: u64,
    anchor_mode: AnchorMode,
    residual_mode: ResidualMode,
}

impl SizeEstimate {
    /// Estimated total serialized wire size in bytes (including header, directory, optional
    /// validity bitmap, and optional trailing checksum).
    #[inline]
    #[must_use]
    pub const fn estimated_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    /// Winning Stage 1 anchor framing mode selected by the planner.
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.anchor_mode
    }

    /// Winning Stage 2 residual coding mode selected by the planner.
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        self.residual_mode
    }
}

/// Estimate the compressed wire size and winning modes for `rows` without emitting payloads.
pub(super) fn estimate_source<'a, R: RowSource<'a>>(
    rows: &R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> SizeEstimate {
    let row_count = rows.len();
    let null_count = rows.null_count();
    let validity_len = wire_cost::validity_wire_len(row_count, null_count, config.store_validity());
    let has_validity_section = validity_len > 0;
    let checksum_len = wire_cost::checksum_wire_len(config.checksum());

    if null_count == row_count {
        let section_count = usize::from(row_count > 0);
        let row_lens_bytes = if row_count > 0 {
            wire_cost::estimate_indexed_packed_u32_range(row_count, 0..=0) as u64
        } else {
            0
        };
        let header_len = wire_cost::header_and_dir_wire_len(section_count) as u64;
        return SizeEstimate {
            estimated_bytes: header_len + checksum_len as u64 + row_lens_bytes,
            anchor_mode: AnchorMode::Direct,
            residual_mode: ResidualMode::Empty,
        };
    }

    let sample = AnchorSample::collect(rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let ModeEstimate {
        body_wire_bytes,
        anchor_mode,
        residual_mode,
        prefix,
        has_exceptions,
        has_raw_payload,
    } = estimate_block_mode(rows, &sample, &effective_config, scratch);
    let section_count = match anchor_mode {
        AnchorMode::WholeDictionary => wire_cost::whole_dict_section_count(has_validity_section),
        AnchorMode::Delta16 | AnchorMode::Direct => {
            wire_cost::framed_section_count(FramedSectionSpec {
                anchor_mode,
                residual_mode,
                row_count: narrow(row_count),
                prefix,
                has_validity_section,
                has_exceptions,
                has_raw_payload,
            })
        }
    };
    let framing_overhead =
        (wire_cost::header_and_dir_wire_len(section_count) + validity_len + checksum_len) as u64;
    SizeEstimate {
        estimated_bytes: framing_overhead + body_wire_bytes,
        anchor_mode,
        residual_mode,
    }
}

/// Estimated compressed body wire size and winning modes produced by `Inspect + Plan` (without
/// emitting payloads), powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
#[derive(Debug, Clone, Copy)]
struct ModeEstimate {
    /// Estimated section payload bytes excluding the compact header/dir, validity bitmap, and
    /// optional 4-byte CRC32C checksum.
    body_wire_bytes: u64,
    anchor_mode: AnchorMode,
    residual_mode: ResidualMode,
    prefix: FramedPrefixSpec,
    has_exceptions: bool,
    /// True iff `[7] RESIDUALS` is present for a `ResidualMode::Raw` page (`emit_raw_into` omits
    /// `[7] RESIDUALS` when `total_residual_bytes == 0`, e.g., exact `const_prefix` pages).
    has_raw_payload: bool,
}

impl ModeEstimate {
    const fn new(
        body_wire_bytes: u64,
        anchor_mode: AnchorMode,
        residual_mode: ResidualMode,
        prefix: FramedPrefixSpec,
        has_exceptions: bool,
    ) -> Self {
        assert!(
            !matches!(residual_mode, ResidualMode::Raw),
            "use ModeEstimate::raw for ResidualMode::Raw"
        );
        Self {
            body_wire_bytes,
            anchor_mode,
            residual_mode,
            prefix,
            has_exceptions,
            has_raw_payload: false,
        }
    }

    const fn raw(
        body_wire_bytes: u64,
        anchor_mode: AnchorMode,
        prefix: FramedPrefixSpec,
        has_raw_payload: bool,
    ) -> Self {
        Self {
            body_wire_bytes,
            anchor_mode,
            residual_mode: ResidualMode::Raw,
            prefix,
            has_exceptions: false,
            has_raw_payload,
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
fn estimate_block_mode<'a, R: RowSource<'a>>(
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

/// Exact total framed wire bytes (header + directory + body) for a framed `ModeEstimate`
/// excluding validity and checksum, used for apples-to-apples comparisons across slot counts.
fn framed_total_wire(row_count: u32, estimate: ModeEstimate) -> u64 {
    let slots = wire_cost::framed_section_count(FramedSectionSpec {
        anchor_mode: estimate.anchor_mode,
        residual_mode: estimate.residual_mode,
        row_count,
        prefix: estimate.prefix,
        has_validity_section: false,
        has_exceptions: estimate.has_exceptions,
        has_raw_payload: estimate.has_raw_payload,
    });
    (wire_cost::header_and_dir_wire_len(slots) as u64) + estimate.body_wire_bytes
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
    let dict_sample = AnchorSample::collect(&dict_rows);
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
    u64_to_usize(framed_total_wire(target.row_count, dict_est))
}

/// Estimate `WholeDictionary` (`MiniBlockIds` + recursive sorted-unique `dict_page`), mirroring
/// `emit_whole_dict_page_appending` by running the exact same framed planner/estimator on the
/// sorted unique dictionary and gating compaction by `anchor_compact_margin_percent()`.
fn estimate_whole_dictionary(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let (est_distinct_valid, est_unique_bytes) = sample.extrapolate_whole_dictionary_cardinality();
    let est_distinct = est_distinct_valid + usize::from(sample.has_nulls());
    let mini_ids_wire = sample.estimate_whole_dict_ids_wire(est_distinct);
    let dict_row_lens_wire = sample.estimate_unique_row_lens_wire(est_distinct);
    let flat_dict_page_wire = wire_cost::flat_dict_page_wire_len(
        narrow(est_distinct),
        dict_row_lens_wire,
        est_unique_bytes,
    );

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
            let flat_whole_page_wire = flat_dict_page_wire.saturating_add(mini_ids_wire);
            let page_savings_ok = flat_dict_page_wire.saturating_sub(compact) * 100
                >= flat_whole_page_wire * config.indirection_margin_percent();
            if compact * 100 <= flat_dict_page_wire * compact_max_pct && page_savings_ok {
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

/// Context for unified `Direct` / `Delta16` residual evaluation across `Raw`, `Radix`,
/// `RadixMultiPrefix` (`Direct` only), `RowLz`, and out-of-sample `Symbol`.
struct FramedEvalCtx<'s, 'a> {
    sample: &'s AnchorSample<'a>,
    target: EstimateTarget,
    anchor_mode: AnchorMode,
    prefix: FramedPrefixSpec,
    base_wire: u64,
    row_lens_wire: u64,
    sample_res_bytes: u64,
    target_res_bytes: u64,
    eval_scale: f64,
    raw_group_offsets: bool,
    skip_symbol: bool,
    is_exact_full: bool,
    visited_valid: u32,
    visited_nonempty: u32,
}

/// Maximum per-row byte slice encoded during strided `RowLz` estimation (`16 KiB` preserves
/// intra-row LZ77 context while bounding work on multi-megabyte blobs).
const ROW_LZ_PROBE_ROW_CAP: usize = 16 * 1024;
/// Total sampled bytes budget for strided `RowLz` estimation (`64 KiB`).
const ROW_LZ_PROBE_BUDGET: usize = 64 * 1024;

/// Sample contiguous untiled row prefixes for strided `Direct` `RowLz` probing and return
/// `(dict_len, scaled_stream_bytes, comp_offsets)`.
fn probe_row_lz_direct_strided<'a, O: RowSource<'a>>(
    orig: &O,
    cp_len: usize,
    target_bytes: usize,
    dict_budget: usize,
) -> Option<(usize, usize, Vec<u32>)> {
    let mut slices: Vec<&[u8]> = Vec::with_capacity(256);
    let mut full_lens: Vec<usize> = Vec::with_capacity(256);
    let mut sampled_bytes = 0usize;
    let mut visited_raw = 0usize;
    let mut empty_visits = 0usize;
    let valid_est = orig.len().saturating_sub(orig.null_count());
    visit_strided_rows(orig, valid_est, 512, false, |_pass, _idx, raw: &'a [u8]| {
        let body = if raw.len() >= cp_len {
            &raw[cp_len..]
        } else {
            raw
        };
        if body.is_empty() {
            empty_visits += 1;
            if slices.len() < ESTIMATE_EMPTY_ROWS_CAP {
                slices.push(body);
                full_lens.push(0);
            }
            return empty_visits >= ESTIMATE_EMPTY_VISIT_CAP;
        }
        let take = body.len().min(ROW_LZ_PROBE_ROW_CAP);
        slices.push(&body[..take]);
        full_lens.push(body.len());
        sampled_bytes += take;
        visited_raw += body.len();
        sampled_bytes >= ROW_LZ_PROBE_BUDGET
    });
    if visited_raw == 0 {
        return None;
    }
    let src = SliceRows::new_at(&slices, None, 0).expect("sampled RowLz slices valid");
    let dict = build_preset_dict(&src, dict_budget);
    let mut enc = RowLzEncoder::new(&dict);
    let mut comp_buf = Vec::new();
    let mut comp_offsets = Vec::with_capacity(slices.len() + 1);
    let mut est_comp_sum = 0.0f64;
    let mut raw_comp_off = 0usize;
    for (&slice, &full_len) in slices.iter().zip(&full_lens) {
        if raw_comp_off > u32::MAX as usize {
            return None;
        }
        comp_offsets.push(narrow::<u32, _>(raw_comp_off));
        if !slice.is_empty() {
            comp_buf.clear();
            enc.encode_row(slice, &mut comp_buf);
            let row_est = if full_len == slice.len() {
                comp_buf.len() as f64
            } else {
                (comp_buf.len() as f64) * (full_len as f64) / (slice.len() as f64)
            };
            est_comp_sum += row_est;
            raw_comp_off = raw_comp_off.saturating_add(f64_to_usize(row_est.round()));
        }
    }
    if raw_comp_off > u32::MAX as usize {
        return None;
    }
    comp_offsets.push(narrow::<u32, _>(raw_comp_off));
    let scale = (target_bytes as f64) / (visited_raw as f64);
    Some((
        dict.len(),
        f64_to_usize((est_comp_sum * scale).round()),
        comp_offsets,
    ))
}

impl FramedEvalCtx<'_, '_> {
    /// Active-group slot accounting corresponding to `self.visited_valid` sampled valid rows.
    fn represented_slot_counts(&self) -> Option<(u32, u32)> {
        let active_slots = self.sample.active_slot_count();
        let valid_count = self.sample.valid_count().max(1);
        let visited_valid = self.visited_valid as usize;
        let visited_nonempty = self.visited_nonempty as usize;
        let represented_slots = f64_to_usize(
            ((visited_valid as f64) * (active_slots as f64) / (valid_count as f64)).round(),
        )
        .max(visited_valid)
        .max(visited_nonempty);
        Some((narrow(represented_slots), narrow(visited_nonempty)))
    }

    /// One out-of-sample (when `!self.is_exact_full && target > sample`)
    /// `SymbolTable::probe_wire_sizes` call returning total `[1] SYMBOL_TABLE + [7] RESIDUALS`
    /// wire bytes, or `None` when the table has no multi-byte phrases.
    fn probe_symbol_wire<'r, R: RowSource<'r>>(
        &self,
        residual_rows: &R,
        config: &CodecConfig,
        scratch: &mut EncodeScratch,
    ) -> Option<u64> {
        let SymbolProbeResult {
            table_wire_len,
            has_multi_byte_phrases,
            residual_payload_bytes,
            residual_token_offsets,
        } = SymbolTable::probe_wire_sizes(
            residual_rows,
            config,
            SymbolProbeOptions {
                target_raw_bytes: self.target_res_bytes,
                mine_long_prefixes: self.anchor_mode == AnchorMode::Direct
                    && config.allow_long_prefix(),
                out_of_sample: !self.is_exact_full && self.target_res_bytes > self.sample_res_bytes,
                active_slot_counts: self.represented_slot_counts(),
            },
            scratch,
        )?;
        if !has_multi_byte_phrases {
            return None;
        }
        let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled_with_nulls(
            &residual_token_offsets,
            self.target.rows(),
            self.sample.has_nulls(),
            self.sample.active_groups_for(self.target.rows()),
        );
        Some(wire_cost::symbol_residual_total_wire_len(
            table_wire_len as usize,
            scale_bytes(u64_to_usize(residual_payload_bytes), self.eval_scale),
            offsets_wire,
        ) as u64)
    }

    /// Bounded sample probe for `ResidualMode::RowLz`, mirroring `try_emit_row_lz_into` without
    /// allocating the full stream payload.
    fn probe_row_lz_wire<'r, 'b, R: RowSource<'r>, O: RowSource<'b>>(
        &self,
        residual_rows: &R,
        orig_direct: Option<(&O, usize)>,
    ) -> Option<u64> {
        let target_bytes = u64_to_usize(self.target_res_bytes);
        let valid_rows = if self.target.rows() == self.sample.row_count() {
            self.sample.valid_count()
        } else {
            self.target.rows()
        };
        let admits = match orig_direct {
            Some((orig, cp_len)) => row_lz_admits_rows(orig, cp_len, target_bytes, valid_rows),
            None => row_lz_admits_rows(residual_rows, 0, target_bytes, valid_rows),
        };
        if !admits || residual_rows.len() == 0 {
            return None;
        }
        let dict_budget = (target_bytes / 10).min(ROW_LZ_DICT_MAX_BUDGET);
        let (dict_len, scaled_stream, comp_offsets) = if let Some((orig, cp_len)) = orig_direct {
            probe_row_lz_direct_strided(orig, cp_len, target_bytes, dict_budget)?
        } else {
            let dict = build_preset_dict(residual_rows, dict_budget);
            let mut enc = RowLzEncoder::new(&dict);
            let mut comp_buf = Vec::new();
            let mut comp_offsets = Vec::with_capacity(residual_rows.len() + 1);
            let mut stream_len = 0usize;
            for i in 0..residual_rows.len() {
                if stream_len > u32::MAX as usize {
                    return None;
                }
                comp_offsets.push(narrow::<u32, _>(stream_len));
                if let Some(row) = residual_rows.row_opt(i) {
                    comp_buf.clear();
                    enc.encode_row(row, &mut comp_buf);
                    stream_len = stream_len.saturating_add(comp_buf.len());
                }
            }
            if stream_len > u32::MAX as usize {
                return None;
            }
            comp_offsets.push(narrow::<u32, _>(stream_len));
            (
                dict.len(),
                scale_bytes(stream_len, self.eval_scale),
                comp_offsets,
            )
        };
        let offsets_wire = wire_cost::estimate_indexed_packed_u32_lens_scaled_with_nulls(
            &comp_offsets,
            self.target.rows(),
            self.sample.has_nulls(),
            self.sample.active_groups_for(self.target.rows()),
        );
        Some(wire_cost::row_lz_residual_wire_len(dict_len, scaled_stream, offsets_wire) as u64)
    }

    fn consider_framed_radix<'r, R: RowSource<'r>>(
        &self,
        residual_rows: &R,
        radix_sample: Option<&RadixSample<'_>>,
        config: &CodecConfig,
        consider: &mut impl FnMut(ModeEstimate),
    ) {
        let owned_rs;
        let rs = match radix_sample {
            Some(s) => s,
            None => {
                owned_rs = RadixSample::from_source(residual_rows);
                &owned_rs
            }
        };
        let entropy_fallback = (self.anchor_mode == AnchorMode::Delta16
            && self.sample.radix.distinct_bytes <= 16)
            .then_some(&self.sample.radix);
        if let Some(rc) = estimate_best_radix_count(
            residual_rows,
            rs,
            entropy_fallback,
            RadixCountScale {
                sample_bytes: self.sample_res_bytes,
                target_row_count: self.target.row_count,
                valid_count: narrow(self.sample.valid_count()),
                scale: self.eval_scale,
            },
        ) {
            consider(ModeEstimate::new(
                self.base_wire + rc.wire_len,
                self.anchor_mode,
                rc.mode,
                self.prefix,
                rc.has_exceptions,
            ));
        }
        if self.anchor_mode == AnchorMode::Direct
            && config.allow_radix_multi_prefix()
            && let Some((
                RadixMultiPrefixEstimate {
                    aux_wire_bytes,
                    radix,
                },
                _,
            )) = estimate_radix_multi_prefix_sample_with_kept(
                self.sample,
                self.target.rows(),
                self.target.bytes(),
            )
        {
            consider(ModeEstimate::new(
                self.row_lens_wire + aux_wire_bytes + radix.wire_len,
                AnchorMode::Direct,
                radix.mode,
                FramedPrefixSpec::RadixMultiPrefix,
                radix.has_exceptions,
            ));
        }
    }

    /// Evaluate `Raw`, `Radix` (+ `RadixMultiPrefix` for `Direct`), `Symbol`, and `RowLz` over
    /// `residual_rows` and return the lowest-wire [`ModeEstimate`] comparing total framed wire
    /// bytes (including directory slot-count deltas).
    fn evaluate_framed_residuals<'r, 'b, R: RowSource<'r>, O: RowSource<'b>>(
        &self,
        residual_rows: &R,
        orig_direct: Option<(&O, usize)>,
        radix_sample: Option<&RadixSample<'_>>,
        config: &CodecConfig,
        scratch: &mut EncodeScratch,
    ) -> ModeEstimate {
        let raw_wire = wire_cost::raw_residual_wire_len(
            self.target.rows(),
            u64_to_usize(self.target_res_bytes),
            self.raw_group_offsets,
        ) as u64;
        let mut best_est = ModeEstimate::raw(
            self.base_wire + raw_wire,
            self.anchor_mode,
            self.prefix,
            self.target_res_bytes > 0,
        );
        let mut best_wire = framed_total_wire(self.target.row_count, best_est);
        let mut consider = |cand: ModeEstimate| {
            let w = framed_total_wire(self.target.row_count, cand);
            if w < best_wire {
                best_wire = w;
                best_est = cand;
            }
        };

        if config.allow_radix() {
            self.consider_framed_radix(residual_rows, radix_sample, config, &mut consider);
        }
        if !self.skip_symbol
            && let Some(sym_wire) = self.probe_symbol_wire(residual_rows, config, scratch)
        {
            consider(ModeEstimate::new(
                self.base_wire + sym_wire,
                self.anchor_mode,
                ResidualMode::Symbol,
                self.prefix,
                false,
            ));
        }
        if config.allow_row_lz()
            && let Some(lz_wire) = self.probe_row_lz_wire(residual_rows, orig_direct)
        {
            let cand = ModeEstimate::new(
                self.base_wire + lz_wire,
                self.anchor_mode,
                ResidualMode::RowLz,
                self.prefix,
                false,
            );
            let cand_wire = framed_total_wire(self.target.row_count, cand);
            let max_wire = if best_est.residual_mode == ResidualMode::Symbol {
                best_wire.saturating_mul(ROW_LZ_OVER_SYMBOL_MAX_PCT as u64) / 100
            } else {
                best_wire
            };
            if cand_wire < max_wire {
                best_est = cand;
            }
        }
        best_est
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
    if !config.allow_const_prefix() || sample.sample_const_prefix.is_empty() {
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

fn estimate_direct_sampled_zero(
    row_count: usize,
    exact_total_raw: usize,
    row_lens_wire: u64,
) -> ModeEstimate {
    if exact_total_raw == 0 {
        return empty_mode_estimate(row_count);
    }
    let raw_wire = wire_cost::raw_residual_wire_len(row_count, exact_total_raw, false);
    ModeEstimate::raw(
        row_lens_wire + raw_wire as u64,
        AnchorMode::Direct,
        FramedPrefixSpec::None,
        true,
    )
}

fn strip_direct_cp_sample<'a>(
    sampled: &StridedRowSample<'a>,
    sample: &AnchorSample<'_>,
    target: EstimateTarget,
    cp_len: usize,
    est_nonempty: usize,
) -> (Vec<&'a [u8]>, u64, u64) {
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
    let est_full_nonempty = if target.rows() == sample.row_count() {
        est_nonempty
    } else {
        f64_to_usize(
            ((est_nonempty as f64) * (target.rows() as f64) / (sample.row_count().max(1) as f64))
                .round(),
        )
    };
    let target_body = target
        .bytes()
        .saturating_sub(est_full_nonempty.saturating_mul(cp_len)) as u64;
    (stripped, stripped_bytes as u64, target_body)
}

fn estimate_direct_strided<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    target: EstimateTarget,
    (row_lens_wire, skip_symbol): (u64, bool),
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let sampled = collect_strided_estimate_rows(
        rows,
        sample.valid_count(),
        sample.estimated_total_raw_bytes(),
        SymbolTable::estimate_sample_budget(config),
    );
    if sampled.sampled_raw == 0 {
        return estimate_direct_sampled_zero(target.rows(), target.bytes(), row_lens_wire);
    }
    let (cp_len, est_nonempty, has_valid_empty) =
        refine_estimate_const_prefix(&sampled, sample, config);
    let (stripped_rows, prefix, sample_res_bytes, target_res_bytes) = if cp_len == 0 {
        (
            Vec::new(),
            FramedPrefixSpec::None,
            sampled.sampled_raw,
            target.raw_bytes,
        )
    } else {
        let (stripped, bytes, target_body) =
            strip_direct_cp_sample(&sampled, sample, target, cp_len, est_nonempty);
        (stripped, FramedPrefixSpec::ConstPrefix, bytes, target_body)
    };
    if cp_len > 0 && sample_res_bytes == 0 {
        return ModeEstimate::raw(
            row_lens_wire + (cp_len as u64),
            AnchorMode::Direct,
            FramedPrefixSpec::ConstPrefix,
            false,
        );
    }

    let is_exact_full = sampled.is_full && target.rows() == sample.row_count();
    let eval_scale = if is_exact_full {
        1.0
    } else {
        (target_res_bytes as f64) / (sample_res_bytes.max(1) as f64)
    };
    let sampled_source = SampledRowsWithHeads {
        rows: if cp_len > 0 {
            &stripped_rows
        } else {
            &sampled.rows
        },
        is_head: &sampled.is_head,
    };
    let ctx = FramedEvalCtx {
        sample,
        target,
        anchor_mode: AnchorMode::Direct,
        prefix,
        base_wire: row_lens_wire + (cp_len as u64),
        row_lens_wire,
        sample_res_bytes,
        target_res_bytes,
        eval_scale,
        raw_group_offsets: cp_len > 0 && (sample.has_nulls() || has_valid_empty),
        skip_symbol,
        is_exact_full,
        visited_valid: sampled.visited_valid,
        visited_nonempty: sampled.visited_nonempty,
    };
    ctx.evaluate_framed_residuals(
        &sampled_source,
        Some((rows, cp_len)),
        (cp_len == 0).then_some(&sample.radix),
        config,
        scratch,
    )
}

/// Determine verified `const_prefix` length for `Delta16` estimation, mirroring
/// `delta16_const_prefix` (`clears_standard_threshold && leaders * cp.len() > 4 + cp.len()`).
fn resolve_delta16_estimate_cp_len<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
) -> usize {
    if !config.allow_const_prefix() || sample.standard_cp_len < 2 {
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
    if est_nonempty.saturating_mul(cp.len()) > 4 + cp.len() + 16
        && delta16_const_prefix_worthwhile(est_nonempty, cp.len())
    {
        cp.len()
    } else {
        0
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

    let prefix_lens_wire = wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
        &collected.prefix_lens,
        target.rows(),
        sample.has_nulls(),
        sample.active_groups_for(target.rows()),
    ) as u64;
    let base_wire = row_lens_wire + (cp_len as u64) + prefix_lens_wire;

    let sample_res_bytes: usize = collected.residuals.iter().map(|r| r.len()).sum();
    if sample_res_bytes == 0 {
        return if cp_len > 0 {
            ModeEstimate::raw(base_wire, AnchorMode::Delta16, prefix, false)
        } else {
            ModeEstimate::new(
                base_wire,
                AnchorMode::Delta16,
                ResidualMode::Empty,
                prefix,
                false,
            )
        };
    }

    let target_res_bytes = scale_bytes(sample_res_bytes, collected.residual_scale) as u64;
    let ctx = FramedEvalCtx {
        sample,
        target,
        anchor_mode: AnchorMode::Delta16,
        prefix,
        base_wire,
        row_lens_wire,
        sample_res_bytes: sample_res_bytes as u64,
        target_res_bytes,
        eval_scale: collected.residual_scale,
        raw_group_offsets: cp_len > 0
            && (sample.has_nulls()
                || collected.visited_nonempty_residuals < collected.visited_valid),
        skip_symbol,
        is_exact_full: collected.is_full && target.rows() == sample.row_count(),
        visited_valid: collected.visited_valid,
        visited_nonempty: collected.visited_nonempty_residuals,
    };
    ctx.evaluate_framed_residuals(
        &collected.residuals.as_slice(),
        None::<(&R, usize)>,
        None,
        config,
        scratch,
    )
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
#[derive(Default)]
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

/// Collect a block-wide `coprime_stride` sample of valid rows from `rows` up to `budget` bytes
/// (or every valid row verbatim when both `exact_total_raw` and `rows.len()` fit within `budget`).
fn collect_strided_estimate_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
    exact_total_raw: usize,
    budget: usize,
) -> StridedRowSample<'a> {
    if valid_count == 0 || exact_total_raw == 0 {
        return StridedRowSample {
            is_full: true,
            ..Default::default()
        };
    }
    if exact_total_raw <= budget && rows.len() <= budget {
        let mut s = StridedRowSample {
            rows: Vec::with_capacity(valid_count),
            is_head: Vec::with_capacity(valid_count),
            visited_valid: narrow(valid_count),
            is_full: true,
            ..Default::default()
        };
        for idx in 0..rows.len() {
            if let Some(row) = rows.row_opt(idx) {
                s.visited_nonempty += u32::from(!row.is_empty());
                s.rows.push(row);
                s.is_head.push(rows.row_is_head(idx));
                s.sampled_raw += row.len() as u64;
            }
        }
        return s;
    }

    let mean_len = exact_total_raw.div_ceil(valid_count);
    let target_rows = budget
        .div_ceil(mean_len.clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX))
        .clamp(1, valid_count);
    let plan = RowTilePlan::for_budget(mean_len, budget);
    let cap = target_rows.min(16_384) + 16;
    let (mut out, mut is_head) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
    let mut tiler = LongRowTiler::<bool>::default();
    let (mut bytes, mut visited_valid, mut visited_nonempty, mut visited_empty, mut pushed_empty) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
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

/// Mutable accumulator for full or strided `Delta16` estimation across 16-row groups.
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
        full_block: bool,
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
            } else if full_block || self.residuals.len() < ESTIMATE_EMPTY_ROWS_CAP {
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
        let is_full = visited_all && untiled && target_raw_bytes <= true_raw;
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
        let mut acc = Delta16SampleAccum::new(row_count);
        for g in 0..total_groups {
            acc.ingest_group(rows, g * DELTA16_GROUP_SIZE, cp_len, usize::MAX, true);
        }
        return acc.finish(true, target_raw_bytes, usize::MAX);
    }

    let raw_cap = budget * 4;
    let max_group_bytes = (budget / 8).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX * DELTA16_GROUP_SIZE);
    let avg_group_bytes = source_raw_bytes
        .div_ceil(total_groups)
        .clamp(1, max_group_bytes);
    let target_groups = budget.div_ceil(avg_group_bytes).clamp(1, total_groups);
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
        acc.ingest_group(rows, g * DELTA16_GROUP_SIZE, cp_len, max_group_bytes, false);
        u64_to_usize(acc.sampled_res_bytes) >= budget
            || u64_to_usize(acc.sampled_effective_raw) >= raw_cap
            || acc.empty_groups_visited >= empty_groups_cap
    });

    acc.finish(visited_all, target_raw_bytes, budget)
}

#[cfg(test)]
mod tests {
    use super::super::inspect::GOLDEN_RATIO_64;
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
        use crate::{EncodeInput, FrseEncoder, ResidualMode};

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
        let mut enc = FrseEncoder::with_config(CodecConfig::default());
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

        let mut direct_enc =
            FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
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
        let big_sample = AnchorSample::collect(&big_src);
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
        let sample = AnchorSample::collect(&src);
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
        let sample = AnchorSample::collect(&src);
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

    #[test]
    fn collect_strided_estimate_rows_avoids_per_row_scan_on_sparse_null_block() {
        use std::cell::Cell;

        struct SparseCountingSource<'a> {
            row_count: usize,
            null_count: usize,
            validity: Vec<u8>,
            payload: &'a [u8],
            row_opt_calls: Cell<usize>,
        }

        impl<'a> RowSource<'a> for SparseCountingSource<'a> {
            fn len(&self) -> usize {
                self.row_count
            }
            fn has_nulls(&self) -> bool {
                self.null_count > 0
            }
            fn null_count(&self) -> usize {
                self.null_count
            }
            fn row(&self, index: usize) -> &'a [u8] {
                self.row_opt(index).unwrap_or(&[])
            }
            fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
                self.row_opt_calls.set(self.row_opt_calls.get() + 1);
                let bit = (self.validity[index / 8] >> (index % 8)) & 1;
                (bit != 0).then_some(self.payload)
            }
            fn validity_bitmap(&self) -> Option<&[u8]> {
                Some(&self.validity)
            }
        }

        // 1,000,000 rows with only 64 valid rows (`64 * 32 = 2,048 B <= budget`):
        // must use bitmap word skipping via `visit_strided_rows` rather than an O(N) per-row loop.
        let row_count = 1_000_000usize;
        let valid_count = 64usize;
        let payload = b"sparse_valid_row_payload_0123456";
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for k in 0..valid_count {
            let idx = (k * (row_count - 1)) / (valid_count - 1);
            validity[idx / 8] |= 1u8 << (idx % 8);
        }
        let src = SparseCountingSource {
            row_count,
            null_count: row_count - valid_count,
            validity,
            payload,
            row_opt_calls: Cell::new(0),
        };
        let budget = 65_536usize;
        let exact_total_raw = valid_count * payload.len();
        let sampled = collect_strided_estimate_rows(&src, valid_count, exact_total_raw, budget);
        assert_eq!(sampled.visited_valid as usize, valid_count);
        assert_eq!(u64_to_usize(sampled.sampled_raw), exact_total_raw);
        assert!(sampled.is_full);
        assert_eq!(
            src.row_opt_calls.get(),
            valid_count,
            "sparse-NULL estimate must only touch valid rows, not scan all {row_count} slots"
        );
    }

    #[test]
    fn estimate_exact_const_prefix_raw_page_matches_encoded_bytes_exactly() {
        use crate::{EncodeInput, FrseEncoder};

        let mut enc = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_checksum(false),
        );
        let rows: Vec<&[u8]> = vec![b"exact_shared_prefix_value"; 64];
        let est = enc.estimate(EncodeInput::slices(&rows)).expect("estimate");
        let buf = enc.encode(EncodeInput::slices(&rows)).expect("encode");
        assert_eq!(est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(est.residual_mode(), ResidualMode::Raw);
        assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Raw);
        assert_eq!(
            est.estimated_bytes(),
            buf.compressed_bytes() as u64,
            "exact const_prefix Raw page omits SLOT_RESIDUALS and must match estimate byte-for-byte"
        );

        // Also check exact const_prefix mixed with NULLs (under store_validity=true):
        // SLOT_RESIDUALS is still omitted because total_residual_bytes == 0.
        let mut validity = [0xFFu8; 8];
        validity[0] = 0b1010_1010;
        let est_nulls = enc
            .estimate(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("estimate with nulls");
        let buf_nulls = enc
            .encode(EncodeInput::slices(&rows).with_validity(&validity))
            .expect("encode with nulls");
        assert_eq!(est_nulls.anchor_mode(), AnchorMode::Direct);
        assert_eq!(est_nulls.residual_mode(), ResidualMode::Raw);
        assert_eq!(
            est_nulls.estimated_bytes(),
            buf_nulls.compressed_bytes() as u64,
            "exact const_prefix Raw page with NULLs must match estimate byte-for-byte"
        );
    }
}
