//! Block-wide strided wire-size estimation powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
//!
//! Runs the identical Stage 1 anchor selector (`select_anchor_mode`), then sizes the winning mode
//! over a bounded coprime-strided block-wide sample (`O(budget)` with byte-proportional long-row
//! tiling and out-of-sample symbol validation) without emitting payloads.

use super::anchor::{
    encode_prefix_dictionary_match, for_each_stride8_group_row, prefix_first_byte_buckets,
};
use super::inspect::AnchorSample;
use super::select::{
    ActiveSlotAccounting, AnchorChoice, FramedChoice, MdlProbeContext, ProbePolicy,
    Stride8EvalSample, TrainedSymbol, WholeDictionaryCandidate, WholeDictionaryPrefilter,
    build_stride8_eval_sample, estimate_framed_radix_best, estimate_framed_residuals_wire,
    estimate_framed_residuals_wire_symbol, estimate_stride8_wire_from_sample,
    estimate_whole_dictionary_prefilter, estimate_whole_dictionary_wire, select_anchor_mode,
};
use crate::block::wire_cost;
use crate::block::{AnchorMode, ResidualMode, STRIDE8_ROWS};
use crate::codecs::symbol::{EncodeScratch, SymbolTable};
use crate::config::{CodecConfig, TRAINING_SAMPLE_CHUNK_BYTES_MAX};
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
    /// Estimated section payload bytes excluding the 80-byte header/dir, validity bitmap, and
    /// optional 4-byte CRC32C checksum.
    pub(in crate::block) body_wire_bytes: u64,
    pub(in crate::block) anchor_mode: AnchorMode,
    pub(in crate::block) residual_mode: ResidualMode,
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
    if let Some(sym_wire) = estimate_framed_residuals_wire_symbol(
        &sample.radix.rows,
        trained,
        sample,
        eval_scale,
        scratch,
    ) && sym_wire < best_wire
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
    let context = MdlProbeContext {
        sample,
        slot_accounting: represented_slot_accounting(
            sample,
            sampled.visited_valid,
            sampled.visited_nonempty,
        ),
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire,
        policy: ProbePolicy::BlockEstimate {
            out_of_sample: !sampled.is_full,
        },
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
    let context = MdlProbeContext {
        sample,
        slot_accounting: represented_slot_accounting(
            sample,
            sampled.visited_valid,
            sampled.visited_nonempty,
        ),
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire,
        policy: ProbePolicy::BlockEstimate {
            out_of_sample: !sampled.is_full,
        },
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
    let (wire, res_mode, _) = estimate_stride8_wire_from_sample(
        &context,
        collected.eval,
        collected.anchor_scale,
        scratch,
    );
    ModeEstimate::new(wire as u64, AnchorMode::Stride8Prefix, res_mode)
}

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

    let mean_len = exact_total_raw.div_ceil(valid_count);
    let avg_len = mean_len.clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    let target_rows = budget.div_ceil(avg_len).clamp(1, valid_count);
    let plan = RowTilePlan::for_budget(mean_len, budget);
    let mut out = Vec::with_capacity(target_rows.min(16_384) + 16);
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
                    pushed_empty += 1;
                }
                return visited_empty >= ESTIMATE_EMPTY_VISIT_CAP;
            }
            visited_nonempty += 1;
            bytes += tiler.push_row(row, idx, plan, (), |tile, ()| {
                out.push(tile);
            });
            bytes >= budget
        });

    if bytes < budget && !tiler.is_empty() {
        bytes += tiler.top_up(budget - bytes, |tile, ()| out.push(tile));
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
    let mean_len = exact_total_raw.div_ceil(valid_count);
    let avg_len = mean_len.clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    // Prefix stripping shrinks rows, so aim for 2x target_rows per pass to fill residual budget in
    // one coprime pass.
    let target_rows = (budget * 2).div_ceil(avg_len).clamp(1, valid_count);
    let plan = RowTilePlan::for_budget(mean_len, budget);
    let mut residuals = Vec::with_capacity(target_rows.min(16_384) + 16);
    let mut tiler = LongRowTiler::<()>::default();
    let mut raw_bytes = 0usize;
    let mut res_bytes = 0usize;
    let mut visited_valid = 0usize;
    let mut visited_nonempty = 0usize;
    let mut visited_empty = 0usize;
    let mut pushed_empty = 0usize;
    let visited_all = visit_strided_rows(rows, valid_count, target_rows, false, |_, idx, row| {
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
        let added = tiler.push_row(res, idx, plan, (), |tile, ()| {
            residuals.push(tile);
        });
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

    if res_bytes < budget && !tiler.is_empty() {
        raw_bytes += tiler.top_up(budget - res_bytes, |tile, ()| residuals.push(tile));
    }
    StridedRowSample {
        rows: residuals,
        visited_valid,
        visited_nonempty,
        sampled_raw: raw_bytes,
        is_full: visited_all && raw_bytes == exact_total_raw && visited_empty == pushed_empty,
    }
}

/// Incremental builder for block-wide strided `Stride8Prefix` estimation with giant-row tiling.
struct Stride8SampleBuilder<'a> {
    anchors: Vec<&'a [u8]>,
    anchor_lens: Vec<u32>,
    prefix_lens: Vec<u32>,
    residuals: Vec<&'a [u8]>,
    giant_anchors: LongRowTiler<'a>,
    giant_residuals: LongRowTiler<'a>,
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
            giant_anchors: LongRowTiler::default(),
            giant_residuals: LongRowTiler::default(),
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
        let max_group_bytes = self.max_row_bytes as usize;
        let group_len = end - start;
        let mut anchor: &'a [u8] = &[];
        let mut group_valid = [false; STRIDE8_ROWS];
        let mut group_prefix_lens = [0usize; STRIDE8_ROWS];
        let mut group_res: [&'a [u8]; STRIDE8_ROWS] = [&b""[..]; STRIDE8_ROWS];
        let mut group_raw = 0usize;
        let mut big_slices = 0usize;

        for_each_stride8_group_row(
            group_len,
            |i| rows.row_opt(start + i),
            |anc| anchor = anc,
            |i, row_opt, _, prefix_len| {
                if let Some(row) = row_opt {
                    group_valid[i] = true;
                    group_raw += row.len();
                    self.visited_valid += 1;
                    group_prefix_lens[i] = prefix_len;
                    group_res[i] = &row[prefix_len..];
                    big_slices += usize::from(group_res[i].len() > TRAINING_SAMPLE_CHUNK_BYTES_MAX);
                }
            },
        );
        big_slices += usize::from(anchor.len() > TRAINING_SAMPLE_CHUNK_BYTES_MAX);
        self.true_visited_raw += group_raw as u64;

        // Divide the per-group byte cap across only the long slices in this group so a single
        // bimodal blob keeps up to `max_group_bytes` (no 8x penalty), while an all-giant group
        // still caps total sampled bytes to `max_group_bytes`.
        let slice_cap = if group_raw <= max_group_bytes {
            max_group_bytes
        } else {
            (max_group_bytes / big_slices.max(1)).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
        };

        self.anchor_lens.push(narrow(anchor.len()));
        self.true_anchor_bytes += anchor.len() as u64;
        let anchors_out = &mut self.anchors;
        let added_anchor =
            self.giant_anchors
                .push_capped(anchor, start, slice_cap, (), |tile, ()| {
                    anchors_out.push(tile);
                });
        self.sampled_anchor_bytes += added_anchor as u64;

        let mut group_sampled_raw = added_anchor;
        for i in 0..group_len {
            if !group_valid[i] {
                self.prefix_lens.push(0);
                continue;
            }
            let prefix_len = group_prefix_lens[i];
            self.prefix_lens.push(narrow(prefix_len));
            let res = group_res[i];
            self.true_res_bytes += res.len() as u64;
            if !res.is_empty() {
                self.visited_nonempty_residuals += 1;
                let residuals_out = &mut self.residuals;
                let added_res =
                    self.giant_residuals
                        .push_capped(res, start + i, slice_cap, (), |tile, ()| {
                            residuals_out.push(tile);
                        });
                self.sampled_res_bytes += added_res as u64;
                group_sampled_raw += added_res;
            } else if self.residuals.len() < ESTIMATE_EMPTY_ROWS_CAP {
                self.residuals.push(res);
            }
            group_sampled_raw += prefix_len.min(slice_cap);
        }
        self.sampled_effective_raw += group_sampled_raw as u64;
        self.empty_groups_visited += u32::from(group_raw == 0);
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
        if !self.giant_anchors.is_empty() && sampled_anchor < anchor_budget {
            let anchors_out = &mut self.anchors;
            sampled_anchor +=
                self.giant_anchors
                    .top_up(anchor_budget - sampled_anchor, |tile, ()| {
                        anchors_out.push(tile);
                    });
        }
        let res_budget = target_raw.saturating_sub(sampled_anchor);
        if !self.giant_residuals.is_empty() && sampled_res < res_budget {
            let residuals_out = &mut self.residuals;
            sampled_res += self
                .giant_residuals
                .top_up(res_budget - sampled_res, |tile, ()| {
                    residuals_out.push(tile);
                });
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
    // training volume, capping each group's sampled tiles so >= 8 groups fit in `target_raw`.
    let target_raw = budget + budget / 2;
    let raw_cap = target_raw * 4;
    let max_group_bytes = (target_raw / 8).max(TRAINING_SAMPLE_CHUNK_BYTES_MAX * STRIDE8_ROWS);
    let avg_group_bytes = exact_total_raw
        .div_ceil(total_groups)
        .clamp(1, max_group_bytes);
    let target_groups = target_raw.div_ceil(avg_group_bytes).clamp(1, total_groups);
    let bitmap = rows.validity_bitmap();
    let cap = (target_groups * STRIDE8_ROWS).min(32_768) + STRIDE8_ROWS;
    let empty_groups_cap = ESTIMATE_EMPTY_VISIT_CAP / STRIDE8_ROWS;
    let mut builder = Stride8SampleBuilder::new(cap, max_group_bytes);

    let visited_all = for_each_coprime_phase(total_groups, target_groups, |_, g| {
        // Skip all-null 8-row groups in O(1) when sparse NULLs are present.
        if let Some(bm) = bitmap
            && valid_count * 2 < row_count
            && bm.get(g).copied().unwrap_or(0) == 0
        {
            return false;
        }
        let start = g * STRIDE8_ROWS;
        let end = (start + STRIDE8_ROWS).min(row_count);
        builder.push_group(rows, start, end);
        builder.budget_reached(target_raw, raw_cap, empty_groups_cap)
    });

    builder.top_up_giants(target_raw);
    builder.finish(exact_total_raw, visited_all)
}

#[cfg(test)]
mod tests {
    use super::super::inspect::{GOLDEN_RATIO_64, collect_anchor_sample};
    use super::super::select::estimate_anchor_payload_wire_standalone;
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
        assert_ne!(est.residual_mode(), ResidualMode::Empty);
        assert!(
            est.estimated_bytes() >= 512 * 1024,
            "sparse-NULL 1 MiB blob estimate must not collapse to Empty, got {} B (actual {} B)",
            est.estimated_bytes(),
            buf.compressed_bytes()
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
    fn whole_dictionary_and_stride8_anchor_estimate_match_emitter_contracts() {
        use crate::{AnchorMode, EncodeInput, FrseEncoder};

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
