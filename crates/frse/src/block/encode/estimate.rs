//! Block-wide strided wire-size estimation powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
//!
//! Runs the identical Stage 1 anchor selector (`select_anchor_mode`), then sizes the winning mode
//! over a bounded coprime-strided block-wide sample (`O(budget)` with byte-proportional long-row
//! tiling and out-of-sample symbol validation) without emitting payloads.

use super::anchor::for_each_delta16_group_row;
use super::inspect::AnchorSample;
use super::select::{
    ActiveSlotAccounting, AnchorChoice, Delta16EvalSample, FramedChoice, MdlProbeContext,
    ProbePolicy, TrainedSymbol, WholeDictionaryCandidate, WholeDictionaryPrefilter,
    build_delta16_eval_sample, estimate_delta16_wire_from_sample, estimate_framed_radix_best,
    estimate_framed_residuals_wire, estimate_framed_residuals_wire_symbol,
    estimate_whole_dictionary_prefilter, estimate_whole_dictionary_wire, select_anchor_mode,
};
use crate::block::wire_cost;
use crate::block::{AnchorMode, DELTA16_GROUP_SIZE, ResidualMode};
use crate::codecs::symbol::{EncodeScratch, SymbolTable};
use crate::config::{CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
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
    pub(in crate::block) has_const_prefix: bool,
    pub(in crate::block) has_exceptions: bool,
}

impl ModeEstimate {
    const fn new(
        body_wire_bytes: u64,
        anchor_mode: AnchorMode,
        residual_mode: ResidualMode,
        has_const_prefix: bool,
        has_exceptions: bool,
    ) -> Self {
        Self {
            body_wire_bytes,
            anchor_mode,
            residual_mode,
            has_const_prefix,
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
    ModeEstimate::new(body, AnchorMode::Direct, ResidualMode::Empty, false, false)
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
        AnchorChoice::Framed(FramedChoice::Direct(Some(trained))) if trained.cp_len == 0 => {
            estimate_direct_trained(sample, config, row_lens_wire, &trained.trained, scratch)
        }
        AnchorChoice::Framed(FramedChoice::Direct(_)) => {
            estimate_direct_strided(rows, sample, config, row_lens_wire, budget, scratch)
        }
        AnchorChoice::Framed(FramedChoice::Delta16(_)) => {
            estimate_delta16_strided(rows, sample, config, row_lens_wire, budget, scratch)
        }
    }
}

fn estimate_whole_dictionary_fast_path(
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
    prefilter: &WholeDictionaryPrefilter,
    scratch: &mut EncodeScratch,
) -> ModeEstimate {
    let row_count = sample.row_count();
    let eval_scale = (sample.valid_count() as f64) / (sample.radix.rows.len().max(1) as f64);
    let context = MdlProbeContext {
        sample,
        slot_accounting: ActiveSlotAccounting::WindowSlots(narrow(sample.sample_slots.len())),
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: 0,
        policy: ProbePolicy::BlockEstimate {
            out_of_sample: true,
        },
        config,
    };
    let wd_wire = estimate_whole_dictionary_wire(&context, prefilter, usize::MAX, false, scratch);
    ModeEstimate::new(
        wd_wire as u64,
        AnchorMode::WholeDictionary,
        ResidualMode::Empty,
        false,
        false,
    )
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
    let mut best_wire = wire_cost::raw_residual_wire_len(row_count, exact_total_raw, false);
    let mut best_mode = ResidualMode::Raw;
    let mut best_has_exceptions = false;
    let sample_rows = sample.radix.rows.as_slice();
    if config.allow_radix()
        && let Some((radix_wire, radix_mode, has_exc)) = estimate_framed_radix_best(
            &sample_rows,
            &sample.radix,
            None,
            sample.sampled_bytes as usize,
            row_count,
            sample.valid_count(),
            eval_scale,
            &mut best_wire,
            &mut best_mode,
            &mut best_has_exceptions,
        )
    {
        return ModeEstimate::new(
            row_lens_wire + radix_wire,
            AnchorMode::Direct,
            radix_mode,
            false,
            has_exc,
        );
    }
    if let Some(sym_wire) =
        estimate_framed_residuals_wire_symbol(&sample_rows, trained, sample, eval_scale, scratch)
        && sym_wire < best_wire
    {
        best_wire = sym_wire;
        best_mode = ResidualMode::Symbol;
        best_has_exceptions = false;
    }
    ModeEstimate::new(
        row_lens_wire + best_wire as u64,
        AnchorMode::Direct,
        best_mode,
        false,
        best_has_exceptions,
    )
}

/// Active-group slot accounting corresponding to `visited_valid` sampled valid rows.
fn represented_slot_accounting(
    sample: &AnchorSample<'_>,
    visited_valid: usize,
    visited_nonempty: usize,
) -> ActiveSlotAccounting {
    let active_slots = sample.active_slot_count();
    let valid_count = sample.valid_count().max(1);
    let represented_slots = f64_to_usize(
        ((visited_valid as f64) * (active_slots as f64) / (valid_count as f64)).round(),
    )
    .max(visited_valid)
    .max(visited_nonempty);
    ActiveSlotAccounting::Explicit {
        total_slots: narrow(represented_slots),
        nonempty_slots: narrow(visited_nonempty),
    }
}

/// Refine `sample.sample_const_prefix` across all sampled true row heads, returning the verified
/// prefix length (`0` when it doesn't clear the standard wire-cost break-even threshold) and the
/// estimated full-block non-empty row count.
fn refine_estimate_const_prefix(
    sampled: &StridedRowSample<'_>,
    sample: &AnchorSample<'_>,
    config: &CodecConfig,
) -> (usize, usize) {
    let est_nonempty = if sampled.visited_valid > 0 {
        f64_to_usize(
            ((sampled.visited_nonempty as f64) * (sample.valid_count() as f64)
                / (sampled.visited_valid as f64))
                .round(),
        )
    } else {
        0
    };
    if !config.allow_prefix_framing() || sample.sample_const_prefix.is_empty() {
        return (0, est_nonempty);
    }
    let mut refined = sample.sample_const_prefix;
    for (&row, &head) in sampled.rows.iter().zip(&sampled.is_head) {
        if !head || row.is_empty() {
            continue;
        }
        let common = lcp_len(refined, row);
        if common == 0 {
            return (0, est_nonempty);
        }
        refined = &refined[..common];
    }
    if refined.len() < 2 || est_nonempty.saturating_mul(refined.len()) <= 4 + refined.len() + 16 {
        (0, est_nonempty)
    } else {
        (refined.len(), est_nonempty)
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
        false,
        false,
    )
}

fn build_direct_probe_context<'a>(
    sample: &'a AnchorSample<'a>,
    sampled: &StridedRowSample<'_>,
    eval_scale: f64,
    row_lens_wire: u64,
    config: &'a CodecConfig,
) -> MdlProbeContext<'a> {
    MdlProbeContext {
        sample,
        slot_accounting: represented_slot_accounting(
            sample,
            sampled.visited_valid,
            sampled.visited_nonempty,
        ),
        row_count: narrow(sample.row_count()),
        eval_scale,
        row_lens_wire,
        policy: ProbePolicy::BlockEstimate {
            out_of_sample: !sampled.is_full,
        },
        config,
    }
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
        return estimate_direct_sampled_zero(row_count, exact_total_raw, row_lens_wire);
    }
    let (cp_len, est_nonempty) = refine_estimate_const_prefix(&sampled, sample, config);
    let stripped_rows: Vec<&[u8]>;
    let (eval_rows_slice, eval_sampled_raw, eval_target_raw, radix_sample_opt) = if cp_len > 0 {
        let (rows_vec, stripped_bytes) = strip_sampled_rows_cp(&sampled, cp_len);
        stripped_rows = rows_vec;
        let body_total_raw = exact_total_raw.saturating_sub(est_nonempty.saturating_mul(cp_len));
        (
            stripped_rows.as_slice(),
            stripped_bytes,
            body_total_raw,
            None,
        )
    } else {
        (
            sampled.rows.as_slice(),
            sampled.sampled_raw,
            exact_total_raw,
            Some(&sample.radix),
        )
    };
    if cp_len > 0 && eval_sampled_raw == 0 {
        return ModeEstimate::new(
            row_lens_wire + cp_len as u64,
            AnchorMode::Direct,
            ResidualMode::Raw,
            true,
            false,
        );
    }
    let eval_scale = if sampled.is_full {
        1.0
    } else {
        (eval_target_raw as f64) / (eval_sampled_raw.max(1) as f64)
    };
    let context = build_direct_probe_context(sample, &sampled, eval_scale, row_lens_wire, config);
    let sampled_source = SampledRowsWithHeads {
        rows: eval_rows_slice,
        is_head: &sampled.is_head,
    };
    let res = estimate_framed_residuals_wire(
        &sampled_source,
        radix_sample_opt,
        None,
        config.allow_prefix_framing(),
        &context,
        scratch,
    );
    ModeEstimate::new(
        row_lens_wire + cp_len as u64 + res.wire_len,
        AnchorMode::Direct,
        res.mode,
        cp_len > 0,
        res.has_exceptions,
    )
}

fn estimate_delta16_strided<'a, R: RowSource<'a>>(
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
        collect_strided_delta16_sample(rows, sample.valid_count(), exact_total_raw, budget);
    if collected.true_visited_raw == 0 {
        if exact_total_raw == 0 {
            return empty_mode_estimate(row_count);
        }
        let raw_wire = wire_cost::raw_residual_wire_len(row_count, exact_total_raw, false);
        return ModeEstimate::new(
            row_lens_wire + raw_wire as u64,
            AnchorMode::Direct,
            ResidualMode::Raw,
            false,
            false,
        );
    }
    let context = MdlProbeContext {
        sample,
        slot_accounting: represented_slot_accounting(
            sample,
            collected.visited_valid,
            collected.visited_nonempty_residuals,
        ),
        row_count: narrow(row_count),
        eval_scale: collected.residual_scale,
        row_lens_wire,
        policy: ProbePolicy::BlockEstimate {
            out_of_sample: !collected.is_full,
        },
        config,
    };
    let (wire, res_mode, has_exceptions, _) =
        estimate_delta16_wire_from_sample(&context, collected.eval, scratch);
    ModeEstimate::new(
        wire as u64,
        AnchorMode::Delta16,
        res_mode,
        false,
        has_exceptions,
    )
}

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
    visited_valid: usize,
    visited_nonempty: usize,
    sampled_raw: usize,
    is_full: bool,
}

/// Result of block-wide strided `Delta16` estimation sampling.
struct StridedDelta16Sample<'a> {
    eval: Delta16EvalSample<'a>,
    visited_valid: usize,
    visited_nonempty_residuals: usize,
    true_visited_raw: usize,
    residual_scale: f64,
    is_full: bool,
}

fn collect_full_estimate_rows<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
) -> StridedRowSample<'a> {
    let mut out = Vec::with_capacity(valid_count);
    let mut is_head = Vec::with_capacity(valid_count);
    let mut bytes = 0usize;
    let mut nonempty = 0usize;
    for idx in 0..rows.len() {
        if let Some(row) = rows.row_opt(idx) {
            if !row.is_empty() {
                nonempty += 1;
            }
            out.push(row);
            is_head.push(rows.row_is_head(idx));
            bytes += row.len();
        }
    }
    StridedRowSample {
        rows: out,
        is_head,
        visited_valid: valid_count,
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
    let mut tiler = LongRowTiler::<()>::default();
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
            bytes += tiler.push_row(row, idx, plan, (), |tile, (), tile_is_head| {
                out.push(tile);
                is_head.push(row_head && tile_is_head);
            });
            bytes >= budget
        });

    if bytes < budget && !tiler.is_empty() {
        bytes += tiler.top_up(budget - bytes, |tile, (), tile_is_head| {
            out.push(tile);
            is_head.push(tile_is_head);
        });
    }
    StridedRowSample {
        rows: out,
        is_head,
        visited_valid,
        visited_nonempty,
        sampled_raw: bytes,
        is_full: visited_all_valid && bytes == exact_total_raw && visited_empty == pushed_empty,
    }
}

fn collect_delta16_sample_full<'a, R: RowSource<'a>>(
    rows: &R,
    valid_count: usize,
) -> StridedDelta16Sample<'a> {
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
    let eval = build_delta16_eval_sample(&slots, valid_count, 0);
    let visited_nonempty_residuals = eval.residuals.iter().filter(|r| !r.is_empty()).count();
    StridedDelta16Sample {
        eval,
        visited_valid: valid_count,
        visited_nonempty_residuals,
        true_visited_raw: raw_bytes,
        residual_scale: 1.0,
        is_full: true,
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

    fn ingest_group<R: RowSource<'a>>(&mut self, rows: &R, start: usize, max_group_bytes: usize) {
        let group_len = (start + DELTA16_GROUP_SIZE).min(rows.len()) - start;
        let mut group_raw = 0usize;
        let mut big_slices = 0usize;
        let mut group_valid = [false; DELTA16_GROUP_SIZE];
        let mut group_plens = [0usize; DELTA16_GROUP_SIZE];
        let mut group_res: [&'a [u8]; DELTA16_GROUP_SIZE] = [&b""[..]; DELTA16_GROUP_SIZE];

        for_each_delta16_group_row(
            group_len,
            |i| rows.row_opt(start + i),
            |i, row_opt, plen| {
                if let Some(row) = row_opt {
                    group_valid[i] = true;
                    group_raw += row.len();
                    self.visited_valid += 1;
                    group_plens[i] = plen;
                    group_res[i] = &row[plen..];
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
        exact_total_raw: usize,
        target_raw: usize,
    ) -> StridedDelta16Sample<'a> {
        if u64_to_usize(self.sampled_res_bytes) < target_raw && !self.giant_residuals.is_empty() {
            let added = self.giant_residuals.top_up(
                target_raw - u64_to_usize(self.sampled_res_bytes),
                |tile, (), _| self.residuals.push(tile),
            );
            self.sampled_res_bytes += added as u64;
        }
        let true_raw = u64_to_usize(self.true_visited_raw);
        let untiled = self.sampled_res_bytes == self.true_res_bytes;
        let is_full = visited_all && true_raw == exact_total_raw && untiled;
        let group_scale = if is_full || true_raw == 0 {
            1.0
        } else {
            (exact_total_raw as f64) / (true_raw as f64)
        };
        let residual_scale = if self.sampled_res_bytes > 0 {
            group_scale * (self.true_res_bytes as f64) / (self.sampled_res_bytes as f64)
        } else {
            1.0
        };
        StridedDelta16Sample {
            eval: Delta16EvalSample {
                prefix_lens: self.prefix_lens,
                residuals: self.residuals,
            },
            visited_valid: u64_to_usize(self.visited_valid),
            visited_nonempty_residuals: u64_to_usize(self.visited_nonempty_residuals),
            true_visited_raw: true_raw,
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
    exact_total_raw: usize,
    budget: usize,
) -> StridedDelta16Sample<'a> {
    let row_count = rows.len();
    let total_groups = row_count.div_ceil(DELTA16_GROUP_SIZE);
    if total_groups == 0 || valid_count == 0 || exact_total_raw == 0 {
        return StridedDelta16Sample {
            eval: Delta16EvalSample {
                prefix_lens: Vec::new(),
                residuals: Vec::new(),
            },
            visited_valid: 0,
            visited_nonempty_residuals: 0,
            true_visited_raw: 0,
            residual_scale: 1.0,
            is_full: true,
        };
    }
    if exact_total_raw <= budget && row_count <= budget {
        return collect_delta16_sample_full(rows, valid_count);
    }

    let target_raw = budget;
    let raw_cap = target_raw * 4;
    let max_group_bytes =
        (target_raw / 8).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX * DELTA16_GROUP_SIZE);
    let avg_group_bytes = exact_total_raw
        .div_ceil(total_groups)
        .clamp(1, max_group_bytes);
    let target_groups = target_raw.div_ceil(avg_group_bytes).clamp(1, total_groups);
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
        acc.ingest_group(rows, g * DELTA16_GROUP_SIZE, max_group_bytes);
        u64_to_usize(acc.sampled_res_bytes) >= target_raw
            || u64_to_usize(acc.sampled_effective_raw) >= raw_cap
            || acc.empty_groups_visited >= empty_groups_cap
    });

    acc.finish(visited_all, exact_total_raw, target_raw)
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
        let mut scratch = EncodeScratch::default();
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
        let budget = SymbolTable::estimate_sample_budget(&CodecConfig::default());
        let est = estimate_delta16_strided(
            &src,
            &sample,
            &CodecConfig::default(),
            row_lens_wire,
            budget,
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
        let collected = collect_strided_delta16_sample(&src, refs.len(), 32 * 1024 * 1024, budget);
        let sampled_payload: usize = collected.eval.residuals.iter().map(|s| s.len()).sum();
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
}
