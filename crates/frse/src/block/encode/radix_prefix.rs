//! Row-head LCP and repeated-outlier prefix discovery plus full-block emission for
//! `FLAG_RADIX_MULTI_PREFIX` (`Direct` + `[5] AUX` prefix table + `MiniBlockIds` + `Radix` tails).
//!
//! Runs with zero BPE in `< 50 µs` on sampled non-empty rows whenever the tail byte alphabet admits
//! Radix coding (`SkeletonNibble16`, `Nibble16`, or `Radix64`):
//! - **Case A (Multi-prefix host/path + radix/skeleton tail):** Reuses
//!   [`mine_branch_intervals`] (`min_len = 4`) to extract `2..=128` disjoint/nested row-head
//!   prefixes covering `>= 85%` of non-empty sampled rows (e.g., multi-host URLs/ARNs paired with
//!   `SkeletonNibble16`, `Nibble16`, or `Radix64` tails).
//! - **Case B (Radix majority + repeated non-radix outliers):** When `>= 75%` of sampled rows fit
//!   a 16- or 64-byte radix alphabet and the remaining non-radix rows collapse into `1..=32`
//!   repeated strings (e.g., periodic JSON rows inside hex IDs), places those outlier strings at
//!   prefix IDs `1..=K` (stripping them to `""`) and ID `0 = ""` for all radix rows.

use std::cmp::Reverse;
use std::collections::HashMap;

use super::inspect::{AnchorSample, CHUNK_ROWS, scale_bytes};
use super::residual::{
    DeferredRadix, EmittedResidual, FastResidual, RadixWireCount, count_radix4_wire,
    count_radix64_wire, deferred_radix_beats_ceiling, emit_or_defer_radix4_into,
    try_emit_deferred_radix_into, try_emit_radix64_into,
};
use crate::block::ResidualMode;
use crate::block::layout::{BuilderCheckpoint, SLOT_AUX, WireBlockBuilder};
use crate::block::page::write_radix_multi_prefix;
use crate::block::wire_cost;
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{PFOR_ROWS_DIVISOR, RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{BranchInterval, mine_branch_intervals};
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::errors::FrseError;
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::sample::golden_coprime_step;
use crate::util::{narrow, u64_to_usize};

/// Maximum strided non-empty rows scanned during prefix discovery.
const DISCOVER_ROWS_MAX: usize = 512;
/// Minimum non-empty sampled rows needed to justify multi-prefix discovery.
const DISCOVER_ROWS_MIN: usize = 4;
/// Minimum row-head LCP length mined for Case A (`mine_branch_intervals` 4-byte head prefilter).
const MULTI_PREFIX_LEN_MIN: usize = 4;
/// Maximum kept non-empty prefix buckets (leaving room for optional entry 0 `b""`).
const MULTI_PREFIX_CANDIDATES_MAX: usize = 128;
/// Maximum byte length of any single discovered prefix (prevents giant-blob prefix bloat).
const MULTI_PREFIX_LEN_MAX: usize = 512;
/// Minimum Case-A row coverage percentage (`>= 85%`) of non-empty sampled rows.
const MULTI_PREFIX_COVERAGE_PERCENT_MIN: usize = 85;
/// Minimum child-row retention (`>= 85%`) when replacing a parent LCP node with its children.
const FRONTIER_CHILD_COVERAGE_PERCENT_MIN: usize = 85;
/// Minimum Case-B radix-matching majority percentage (`>= 75%`) of non-empty sampled rows.
const OUTLIER_RADIX_MAJORITY_PERCENT_MIN: usize = 75;
/// Maximum repeated non-radix outlier strings promoted to Case-B prefixes.
const OUTLIER_PREFIX_MAX: usize = 32;
/// Maximum sampled 64-row chunks evaluated during `RadixMultiPrefix` sizing (`<= 512` rows).
const ESTIMATE_RMP_CHUNKS_MAX: usize = 8;

#[inline(always)]
const fn mix_head4(head4: u32) -> u32 {
    head4.wrapping_mul(0x9E37_79B1) >> 16
}

/// Full-block prefix assignment ready for `FLAG_RADIX_MULTI_PREFIX` emission.
pub(in crate::block) struct MultiPrefixAssignment<'a> {
    prefixes: Vec<&'a [u8]>,
    ids: Vec<u32>,
    mini_ids: MiniBlockIds,
    total_tail_bytes: u64,
    aux_wire_bytes: u32,
    prefixes_all_ascii: bool,
}

/// Low-entropy `RadixMultiPrefix` candidate deferred to compete against `(const_prefix +) Symbol`.
pub(in crate::block) struct DeferredRadixMultiPrefix<'a> {
    assignment: MultiPrefixAssignment<'a>,
    deferred_radix: DeferredRadix,
}

/// Outcome of [`try_discover_and_emit_radix_multi_prefix`] /
/// [`try_emit_radix_multi_prefix_with_kept`].
pub(in crate::block) enum RadixMultiPrefixResult<'a> {
    /// High-entropy `RadixMultiPrefix` already emitted (`SLOT_AUX`, `SLOT_RADIX_META`,
    /// `SLOT_RESIDUALS`, optional `SLOT_EXCEPTIONS`) into the builder.
    Emitted(EmittedResidual),
    /// Low-entropy `RadixMultiPrefix` candidate to compare against `(const_prefix +) Symbol`.
    Deferred(DeferredRadixMultiPrefix<'a>),
    /// No viable `RadixMultiPrefix` candidate found.
    None,
}

/// Zero-allocation `RowSource` stripping each row's assigned multi-prefix.
struct MultiPrefixResiduals<'a, 'b, R> {
    rows: &'b R,
    prefixes: &'b [&'a [u8]],
    ids: &'b [u32],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for MultiPrefixResiduals<'a, 'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'b [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'b [u8]> {
        let row = self.rows.row_opt(index)?;
        let plen = self.prefixes[self.ids[index] as usize].len();
        if row.len() <= plen {
            Some(&[])
        } else {
            Some(&row[plen..])
        }
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
}

/// Sample-based zero-BPE wire-size estimate for `FLAG_RADIX_MULTI_PREFIX` (`[5] AUX` prefix table
/// + `MiniBlockIds` + `Radix` tails), shared by Tier 1 planning and `estimate.rs`.
#[derive(Clone, Copy)]
pub(super) struct RadixMultiPrefixEstimate {
    /// Wire bytes of `[5] AUX` (`prefix_table + MiniBlockIds`, excluding the 4-byte dir entry).
    pub(super) aux_wire_bytes: u64,
    /// Wire bytes of `[2] RADIX_META + [6] EXCEPTIONS + [7] RESIDUALS`.
    pub(super) residual_wire_bytes: u64,
    pub(super) mode: ResidualMode,
    pub(super) has_exceptions: bool,
    pub(super) high_entropy: bool,
}

struct RmpSampleTails<'a> {
    tail_rows: Vec<&'a [u8]>,
    chunk_exc_rates: Vec<f32>,
    const_chunks: u32,
    sampled_chunks: u32,
    used_empty: bool,
    sample_raw_bytes: u64,
    sample_tail_bytes: u64,
}

fn match_rmp_chunk<'a>(
    chunk: &[(bool, &'a [u8])],
    kept: &[&[u8]],
    matcher: &MultiPrefixMatcher<'_>,
    out: &mut RmpSampleTails<'a>,
) {
    let mut chunk_ids = [0u32; CHUNK_ROWS];
    let mut all_same = true;
    let mut majority = 0u32;
    let mut balance = 0i32;
    for (lane, &(valid, row)) in chunk.iter().enumerate() {
        let id = if !valid || row.is_empty() {
            out.used_empty = true;
            if valid {
                out.tail_rows.push(&[]);
            }
            0u32
        } else {
            out.sample_raw_bytes += row.len() as u64;
            match matcher.match_row(row) {
                Some(matched_id) => {
                    let tail = &row[kept[matched_id as usize - 1].len()..];
                    out.sample_tail_bytes += tail.len() as u64;
                    out.tail_rows.push(tail);
                    matched_id
                }
                None => {
                    out.used_empty = true;
                    out.sample_tail_bytes += row.len() as u64;
                    out.tail_rows.push(row);
                    0u32
                }
            }
        };
        chunk_ids[lane] = id;
        if lane == 0 {
            majority = id;
            balance = 1;
        } else {
            all_same &= id == chunk_ids[0];
            if balance == 0 {
                majority = id;
                balance = 1;
            } else if id == majority {
                balance += 1;
            } else {
                balance -= 1;
            }
        }
    }
    if all_same {
        out.const_chunks += 1;
    } else {
        let exc = chunk_ids[..chunk.len()]
            .iter()
            .filter(|&&id| id != majority)
            .count();
        out.chunk_exc_rates
            .push((exc as f32) / (chunk.len() as f32));
    }
}

fn collect_rmp_sample_tails<'a>(
    sample: &AnchorSample<'a>,
    kept: &[&[u8]],
    matcher: &MultiPrefixMatcher<'_>,
) -> RmpSampleTails<'a> {
    let total_sampled_chunks = sample.sample_slots.len().div_ceil(CHUNK_ROWS);
    let chunk_stride = (total_sampled_chunks / ESTIMATE_RMP_CHUNKS_MAX).max(1);
    let mut out = RmpSampleTails {
        tail_rows: Vec::with_capacity(
            sample
                .sample_slots
                .len()
                .min(ESTIMATE_RMP_CHUNKS_MAX * CHUNK_ROWS),
        ),
        chunk_exc_rates: Vec::with_capacity(ESTIMATE_RMP_CHUNKS_MAX),
        const_chunks: 0,
        sampled_chunks: 0,
        used_empty: false,
        sample_raw_bytes: 0,
        sample_tail_bytes: 0,
    };
    for (chunk_idx, chunk) in sample.sample_slots.chunks(CHUNK_ROWS).enumerate() {
        if chunk_idx % chunk_stride != 0 || (out.sampled_chunks as usize) >= ESTIMATE_RMP_CHUNKS_MAX
        {
            continue;
        }
        out.sampled_chunks += 1;
        match_rmp_chunk(chunk, kept, matcher, &mut out);
    }
    out
}

fn score_rmp_tails(
    tails: &RmpSampleTails<'_>,
    valid_count: usize,
    target_row_count: usize,
    target_raw_bytes: usize,
    aux_wire_bytes: usize,
) -> Option<RadixMultiPrefixEstimate> {
    let tail_slice = tails.tail_rows.as_slice();
    let tail_sample = RadixSample::from_source(&tail_slice);
    if !tail_sample.tail_admits_radix(valid_count) {
        return None;
    }
    let sample_tail_bytes = u64_to_usize(tails.sample_tail_bytes);
    let scale = (target_raw_bytes as f64) / (tails.sample_raw_bytes as f64);
    let (
        RadixWireCount {
            mode,
            meta_bytes,
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    ) = if let Some(r4) = count_radix4_wire(&tail_slice, &tail_sample, None, sample_tail_bytes) {
        r4
    } else {
        let cand = discover_radix64_sample(&tail_sample)?;
        let high_ent = cand.high_entropy;
        let r64 = count_radix64_wire(&tail_slice, sample_tail_bytes, sample_tail_bytes, cand)?;
        (r64, high_ent)
    };
    let residual_wire_bytes = wire_cost::radix_residual_wire_len(
        target_row_count,
        meta_bytes as usize,
        scale_bytes(u64_to_usize(payload_bytes), scale),
        scale_bytes(u64_to_usize(exception_wire_bytes), scale),
    );
    Some(RadixMultiPrefixEstimate {
        aux_wire_bytes: aux_wire_bytes as u64,
        residual_wire_bytes: residual_wire_bytes as u64,
        mode,
        has_exceptions: exception_wire_bytes > 0,
        high_entropy,
    })
}

/// Discover and size `FLAG_RADIX_MULTI_PREFIX` directly over `sample` using `CountingPforSink`
/// (zero BPE, zero full-block scan), also returning the discovered non-empty prefixes so Tier-1
/// emission skips redundant discovery.
pub(super) fn estimate_radix_multi_prefix_sample_with_kept<'a>(
    sample: &AnchorSample<'a>,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> Option<(RadixMultiPrefixEstimate, Vec<&'a [u8]>)> {
    if sample.valid_count() < DISCOVER_ROWS_MIN || !sample.tail_admits_radix() {
        return None;
    }
    let kept = discover_candidate_prefixes(sample)?;
    let matcher = MultiPrefixMatcher::new(&kept);
    let tails = collect_rmp_sample_tails(sample, &kept, &matcher);

    let prefix_count = kept.len() + usize::from(tails.used_empty);
    if (!tails.used_empty && kept.len() < 2)
        || prefix_count < 2
        || tails.sample_tail_bytes == 0
        || tails.sample_raw_bytes == 0
    {
        return None;
    }

    let total_prefix_bytes: usize = kept.iter().map(|p| p.len()).sum();
    let prefix_table_wire =
        wire_cost::radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes);
    let bit_width = (prefix_count - 1).ilog2() as usize + 1;
    let total_groups = target_row_count.div_ceil(CHUNK_ROWS);
    let active_groups = if target_row_count == sample.row_count() {
        sample.active_group_count()
    } else {
        total_groups
    };
    let constant_fraction = if total_groups == 0 {
        1.0
    } else {
        let inactive = (total_groups - active_groups) as f64;
        let sampled_const = f64::from(tails.const_chunks) / f64::from(tails.sampled_chunks.max(1));
        (inactive + (active_groups as f64) * sampled_const) / (total_groups as f64)
    };
    let aux_wire_bytes = prefix_table_wire
        + wire_cost::estimate_mini_block_ids_wire(
            target_row_count,
            bit_width,
            constant_fraction,
            &tails.chunk_exc_rates,
        );
    let est = score_rmp_tails(
        &tails,
        sample.valid_count(),
        target_row_count,
        target_raw_bytes,
        aux_wire_bytes,
    )?;
    Some((est, kept))
}

/// Discover and size `FLAG_RADIX_MULTI_PREFIX` directly over `sample` using `CountingPforSink`.
pub(super) fn estimate_radix_multi_prefix_sample(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> Option<RadixMultiPrefixEstimate> {
    estimate_radix_multi_prefix_sample_with_kept(sample, target_row_count, target_raw_bytes)
        .map(|(est, _)| est)
}

/// Emit `FLAG_RADIX_MULTI_PREFIX` using already-discovered `kept_prefixes` (skipping sample
/// discovery when Tier 1 already selected `RadixMultiPrefix`).
pub(in crate::block) fn try_emit_radix_multi_prefix_with_kept<'a, R: RowSource<'a>>(
    rows: &R,
    kept_prefixes: &[&'a [u8]],
    ceiling_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    let valid_count = rows.len() - rows.null_count();
    let Some(assignment) = assign_multi_prefixes(rows, kept_prefixes) else {
        return Ok(RadixMultiPrefixResult::None);
    };
    let extra_meta_bytes = 4 + assignment.aux_wire_bytes as usize;
    if extra_meta_bytes >= ceiling_bytes {
        return Ok(RadixMultiPrefixResult::None);
    }

    let total_tail_bytes = u64_to_usize(assignment.total_tail_bytes);
    let fast = {
        let tail_rows = MultiPrefixResiduals {
            rows,
            prefixes: &assignment.prefixes,
            ids: &assignment.ids,
        };
        let tail_sample = RadixSample::from_source(&tail_rows);
        if !tail_sample.tail_admits_radix(valid_count) {
            return Ok(RadixMultiPrefixResult::None);
        }
        if let Some(fast) = emit_or_defer_radix4_into(
            &tail_rows,
            &tail_sample,
            total_tail_bytes,
            ceiling_bytes,
            extra_meta_bytes,
            builder,
        )? {
            Some(fast)
        } else {
            emit_or_defer_radix64_into(
                &tail_rows,
                &tail_sample,
                total_tail_bytes,
                ceiling_bytes,
                extra_meta_bytes,
                builder,
            )?
        }
    };
    let Some(fast) = fast else {
        return Ok(RadixMultiPrefixResult::None);
    };
    finish_radix_multi_prefix(fast, assignment, builder)
}

/// Discover multi-prefix buckets on `sample`, assign prefixes across `rows`, and either emit
/// high-entropy `RadixMultiPrefix + Radix` directly into `builder` (when strictly beating
/// `ceiling_bytes`) or return a deferred low-entropy candidate.
pub(in crate::block) fn try_discover_and_emit_radix_multi_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    ceiling_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    let valid_count = rows.len() - rows.null_count();
    if valid_count < DISCOVER_ROWS_MIN || !sample.radix.tail_admits_radix(valid_count) {
        return Ok(RadixMultiPrefixResult::None);
    }
    let Some(kept_prefixes) = discover_candidate_prefixes(sample) else {
        return Ok(RadixMultiPrefixResult::None);
    };
    try_emit_radix_multi_prefix_with_kept(rows, &kept_prefixes, ceiling_bytes, builder)
}

fn finish_radix_multi_prefix<'a>(
    fast: FastResidual,
    assignment: MultiPrefixAssignment<'a>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    match fast {
        FastResidual::Emitted(mut emitted) => {
            emit_aux_section(&assignment, builder)?;
            emitted.all_ascii &= assignment.prefixes_all_ascii;
            Ok(RadixMultiPrefixResult::Emitted(emitted))
        }
        FastResidual::Deferred(Some(deferred_radix)) => {
            Ok(RadixMultiPrefixResult::Deferred(DeferredRadixMultiPrefix {
                assignment,
                deferred_radix,
            }))
        }
        FastResidual::Deferred(None) => Ok(RadixMultiPrefixResult::None),
    }
}

fn emit_or_defer_radix64_into<'a, R: RowSource<'a>>(
    tail_rows: &R,
    tail_sample: &RadixSample<'_>,
    total_tail_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<FastResidual>, FrseError> {
    let Some(candidate) = discover_radix64_sample(tail_sample) else {
        return Ok(None);
    };
    if !candidate.high_entropy {
        return Ok(Some(FastResidual::Deferred(Some(DeferredRadix::Radix64 {
            candidate,
            extra_meta_bytes: narrow(extra_meta_bytes),
        }))));
    }
    Ok(try_emit_radix64_into(
        tail_rows,
        total_tail_bytes,
        ceiling_bytes,
        extra_meta_bytes,
        candidate,
        builder,
    )?
    .map(FastResidual::Emitted))
}

/// Compete a deferred low-entropy `RadixMultiPrefix` candidate against an already-emitted
/// `(const_prefix +) Symbol / Radix / Raw` branch (which occupies `branch_wire_bytes` starting at
/// `branch_cp`), rolling `builder` back to `branch_cp` and emitting `RadixMultiPrefix` only when
/// it strictly beats `branch_wire_bytes`.
pub(in crate::block) fn try_replace_with_deferred_radix_multi_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    mut deferred: DeferredRadixMultiPrefix<'a>,
    branch_cp: BuilderCheckpoint,
    branch_wire_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let total_tail_bytes = u64_to_usize(deferred.assignment.total_tail_bytes);
    let tail_rows = MultiPrefixResiduals {
        rows,
        prefixes: &deferred.assignment.prefixes,
        ids: &deferred.assignment.ids,
    };
    if !deferred_radix_beats_ceiling(
        &tail_rows,
        total_tail_bytes,
        branch_wire_bytes,
        &mut deferred.deferred_radix,
    ) {
        return Ok(None);
    }
    builder.rollback(branch_cp);
    let mut emitted = try_emit_deferred_radix_into(
        &tail_rows,
        total_tail_bytes,
        branch_wire_bytes,
        deferred.deferred_radix,
        None,
        builder,
    )?
    .expect("deferred_radix_beats_ceiling verified exact wire budget");
    emit_aux_section(&deferred.assignment, builder)?;
    emitted.all_ascii &= deferred.assignment.prefixes_all_ascii;
    Ok(Some(emitted))
}

fn emit_aux_section(
    assignment: &MultiPrefixAssignment<'_>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<(), FrseError> {
    let aux_start = builder.begin_section(SLOT_AUX);
    write_radix_multi_prefix(
        &assignment.prefixes,
        &assignment.mini_ids,
        builder.buf_mut(),
    );
    builder.finish_section(SLOT_AUX, aux_start)
}

// ================================================================================================
// Unified Row-Head LCP (Case A) + Repeated-Outlier (Case B) Prefix Discovery
// ================================================================================================

/// Collect up to `DISCOVER_ROWS_MAX` coprime-strided non-empty sampled rows tagged with their
/// 64-row sample chunk index, plus `require_multi_chunk` (true when `sample` is a chunked
/// subsample of a larger block so single-chunk runs cannot overfit sorted columns).
fn collect_strided_tagged<'a>(sample: &AnchorSample<'a>) -> (Vec<(&'a [u8], u32)>, bool) {
    if (sample.sampled_nonempty_count as usize) >= DISCOVER_ROWS_MIN {
        let slots = &sample.sample_slots;
        let n = slots.len();
        let step = golden_coprime_step(n);
        let mut tagged = Vec::with_capacity(n.min(DISCOVER_ROWS_MAX));
        let mut idx = 0usize;
        for _ in 0..n {
            let (valid, row) = slots[idx];
            if valid && !row.is_empty() {
                tagged.push((row, narrow(idx / CHUNK_ROWS)));
                if tagged.len() >= DISCOVER_ROWS_MAX {
                    break;
                }
            }
            idx += step;
            if idx >= n {
                idx -= n;
            }
        }
        let require_multi_chunk =
            sample.chunk_count >= 2 && (sample.sampled_slots as usize) < sample.row_count();
        return (tagged, require_multi_chunk);
    }
    let rows = &sample.radix.rows;
    let n = rows.len();
    if n == 0 {
        return (Vec::new(), false);
    }
    let step = golden_coprime_step(n);
    let mut tagged = Vec::with_capacity(n.min(DISCOVER_ROWS_MAX));
    let mut idx = 0usize;
    for _ in 0..n {
        let row = rows[idx];
        if !row.is_empty() {
            tagged.push((row, 0));
            if tagged.len() >= DISCOVER_ROWS_MAX {
                break;
            }
        }
        idx += step;
        if idx >= n {
            idx -= n;
        }
    }
    (tagged, false)
}

/// Score a candidate prefix set directly on `strided` (`<= 512` rows) scaled to `valid_count`:
/// `prefix_table_wire + dense_ids_wire + best_radix_residual_wire`. Evaluates every LCP level and
/// Case-B outlier candidate on exact wire bytes so uneven deeper splits never break uniform
/// `SkeletonNibble16` tails.
fn score_candidate_prefixes<'a>(
    strided: &[&'a [u8]],
    kept: &[&'a [u8]],
    valid_count: usize,
) -> Option<u64> {
    let matcher = MultiPrefixMatcher::new(kept);
    let mut stripped: Vec<&'a [u8]> = Vec::with_capacity(strided.len());
    let mut total_tail = 0usize;
    let mut used_empty = false;
    for &row in strided {
        let tail = match matcher.match_row(row) {
            Some(id) => &row[kept[id as usize - 1].len()..],
            None => {
                used_empty = true;
                row
            }
        };
        total_tail += tail.len();
        stripped.push(tail);
    }
    let prefix_count = kept.len() + usize::from(used_empty);
    if total_tail == 0 || prefix_count < 2 || (!used_empty && kept.len() < 2) {
        return None;
    }
    let tail_slice = stripped.as_slice();
    let tail_sample = RadixSample::from_source(&tail_slice);
    if !tail_sample.tail_admits_radix(valid_count) {
        return None;
    }
    let scale = (valid_count as f64) / (strided.len() as f64);
    let mut best_res_wire: Option<usize> = None;
    let mut r4_clean = false;
    if let Some((wc, _)) = count_radix4_wire(&tail_slice, &tail_sample, None, total_tail) {
        r4_clean = wc.exception_wire_bytes == 0;
        best_res_wire = Some(wire_cost::radix_residual_wire_len(
            valid_count,
            wc.meta_bytes as usize,
            scale_bytes(u64_to_usize(wc.payload_bytes), scale),
            scale_bytes(u64_to_usize(wc.exception_wire_bytes), scale),
        ));
    }
    if !r4_clean
        && let Some(cand) = discover_radix64_sample(&tail_sample)
        && let Some(wc) = count_radix64_wire(&tail_slice, total_tail, total_tail, cand)
    {
        let r64_wire = wire_cost::radix_residual_wire_len(
            valid_count,
            wc.meta_bytes as usize,
            scale_bytes(u64_to_usize(wc.payload_bytes), scale),
            scale_bytes(u64_to_usize(wc.exception_wire_bytes), scale),
        );
        if best_res_wire.is_none_or(|cur| r64_wire < cur) {
            best_res_wire = Some(r64_wire);
        }
    }
    let res_wire = best_res_wire?;
    let total_prefix_bytes: usize = kept.iter().map(|p| p.len()).sum();
    let prefix_table_wire =
        wire_cost::radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes);
    let bit_width = (prefix_count - 1).ilog2() as usize + 1;
    let ids_wire = valid_count.saturating_mul(bit_width).div_ceil(8);
    Some((prefix_table_wire + ids_wire + res_wire) as u64)
}

/// Build the parent-child hierarchy of maximal LCP intervals in one `O(M)` stack pass.
fn build_lcp_hierarchy(
    intervals: &[BranchInterval],
) -> (Vec<BranchInterval>, Vec<usize>, Vec<Vec<usize>>) {
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable_by_key(|iv| (iv.start(), Reverse(iv.end()), iv.height()));
    let mut roots = Vec::new();
    let mut children = vec![Vec::new(); sorted.len()];
    let mut stack: Vec<usize> = Vec::with_capacity(32);
    for (idx, iv) in sorted.iter().enumerate() {
        while let Some(&top) = stack.last() {
            if sorted[top].end() >= iv.end() {
                break;
            }
            stack.pop();
        }
        if let Some(&parent) = stack.last() {
            children[parent].push(idx);
        } else {
            roots.push(idx);
        }
        stack.push(idx);
    }
    (sorted, roots, children)
}

/// True iff `u`'s direct children `cs` are 1-byte intermediate trie nodes (e.g., `"shop-0"` /
/// `"shop-1"`) whose own children jump by `>= 2 B` (e.g., `"shop-00.example.com/..."`), so
/// expanding `u` unlocks a multi-byte prefix split without descending into random tail digits.
fn has_multibyte_grandchildren(
    sorted: &[BranchInterval],
    children: &[Vec<usize>],
    cs: &[usize],
) -> bool {
    cs.iter().any(|&c| {
        let gcs = &children[c];
        if gcs.is_empty() {
            return false;
        }
        let c_iv = sorted[c];
        let gc_rows: usize = gcs.iter().map(|&g| sorted[g].count()).sum();
        let gc_extra: usize = gcs
            .iter()
            .map(|&g| (sorted[g].height() - c_iv.height()) * sorted[g].count())
            .sum();
        gc_rows * 100 >= c_iv.count() * FRONTIER_CHILD_COVERAGE_PERCENT_MIN
            && gc_extra >= 2 * gc_rows
    })
}

fn expand_lcp_frontier_step(
    frontier: Vec<usize>,
    sorted: &[BranchInterval],
    children: &[Vec<usize>],
    total_strided: usize,
) -> (Vec<usize>, bool) {
    let mut expanded_any = false;
    let mut next = Vec::with_capacity(frontier.len());
    let mut cur_len = frontier.len();
    for u in frontier {
        let cs = &children[u];
        if cs.is_empty() {
            next.push(u);
            continue;
        }
        let u_iv = sorted[u];
        let child_rows: usize = cs.iter().map(|&c| sorted[c].count()).sum();
        let extra_bytes: usize = cs
            .iter()
            .map(|&c| (sorted[c].height() - u_iv.height()) * sorted[c].count())
            .sum();
        let retains_cov = child_rows * 100 >= u_iv.count() * FRONTIER_CHILD_COVERAGE_PERCENT_MIN;
        let good_gain = extra_bytes >= 2 * child_rows
            || (cs.len() <= 8
                && child_rows * 100 >= u_iv.count() * 98
                && has_multibyte_grandchildren(sorted, children, cs));
        if retains_cov && good_gain && cur_len - 1 + cs.len() <= MULTI_PREFIX_CANDIDATES_MAX {
            cur_len = cur_len - 1 + cs.len();
            next.extend_from_slice(cs);
            expanded_any = true;
        } else {
            next.push(u);
            if !retains_cov {
                for &c in cs {
                    if cur_len < MULTI_PREFIX_CANDIDATES_MAX
                        && sorted[c].height() - u_iv.height() >= 2
                        && sorted[c].count() * 20 >= total_strided
                    {
                        next.push(c);
                        cur_len += 1;
                    }
                }
            }
        }
    }
    (next, expanded_any)
}

fn expand_low_fanout_step(
    frontier: Vec<usize>,
    sorted: &[BranchInterval],
    children: &[Vec<usize>],
) -> Vec<usize> {
    let mut next = Vec::with_capacity(frontier.len());
    let mut cur_len = frontier.len();
    for u in frontier {
        let cs = &children[u];
        let child_rows: usize = cs.iter().map(|&c| sorted[c].count()).sum();
        if !cs.is_empty()
            && cs.len() <= 4
            && child_rows * 100 >= sorted[u].count() * 98
            && cur_len - 1 + cs.len() <= MULTI_PREFIX_CANDIDATES_MAX
        {
            cur_len = cur_len - 1 + cs.len();
            next.extend_from_slice(cs);
        } else {
            next.push(u);
        }
    }
    next
}

fn materialize_frontier<'a>(
    frontier: &[usize],
    sorted: &[BranchInterval],
    slices: &[&'a [u8]],
    total_strided: usize,
    require_multi_chunk: bool,
) -> Option<Vec<&'a [u8]>> {
    let mut covered = vec![false; slices.len()];
    let mut single_chunk_rows = 0usize;
    let mut kept = Vec::with_capacity(frontier.len());
    for &u in frontier {
        let iv = sorted[u];
        if require_multi_chunk && iv.span() == 0 {
            single_chunk_rows += iv.count();
        }
        kept.push(&slices[iv.start()][..iv.height()]);
        covered[iv.start()..iv.end()].fill(true);
    }
    // On a chunked subsample of a larger block, a frontier where > 5% of sampled rows belong to
    // single-chunk intervals (`span == 0`) overfits sorted sub-partitions and leaves unsampled
    // chunks unmatched (breaking uniform SkeletonNibble16 tails on the full block).
    if require_multi_chunk && single_chunk_rows * 20 > total_strided {
        return None;
    }
    let covered_rows = covered.iter().filter(|&&b| b).count();
    if covered_rows * 100 < total_strided * MULTI_PREFIX_COVERAGE_PERCENT_MIN {
        return None;
    }
    // Wire format requires `prefix_count >= 2`: either >= 2 mined prefixes, or 1 mined prefix +
    // unmatched rows (ID `0 = ""`). A single 100%-covering prefix is handled by `const_prefix`.
    if kept.len() < 2 && covered_rows >= total_strided {
        return None;
    }
    Some(kept)
}

/// Collect valid candidate prefix sets across each top-down expansion level of the LCP hierarchy
/// (plus one final low-fanout 1-byte delimiter split), so wire scoring picks the cleanest depth
/// (e.g., 4 uniform hosts before uneven sub-partition branching breaks `SkeletonNibble16`).
fn collect_lcp_frontiers<'a>(
    sorted: &[BranchInterval],
    roots: &[usize],
    children: &[Vec<usize>],
    slices: &[&'a [u8]],
    total_strided: usize,
    require_multi_chunk: bool,
) -> Vec<Vec<&'a [u8]>> {
    let mut frontier: Vec<usize> = roots.to_vec();
    if frontier.len() > MULTI_PREFIX_CANDIDATES_MAX {
        frontier.sort_unstable_by_key(|&u| Reverse(sorted[u].count()));
        frontier.truncate(MULTI_PREFIX_CANDIDATES_MAX);
    }
    let mut out = Vec::new();
    if let Some(kept) = materialize_frontier(
        &frontier,
        sorted,
        slices,
        total_strided,
        require_multi_chunk,
    ) {
        out.push(kept);
    }
    for _ in 0..6 {
        let (next, expanded_any) =
            expand_lcp_frontier_step(frontier, sorted, children, total_strided);
        frontier = next;
        if !expanded_any {
            break;
        }
        if let Some(kept) = materialize_frontier(
            &frontier,
            sorted,
            slices,
            total_strided,
            require_multi_chunk,
        ) {
            out.push(kept);
        }
    }
    let low_fanout = expand_low_fanout_step(frontier.clone(), sorted, children);
    if low_fanout != frontier
        && let Some(kept) = materialize_frontier(
            &low_fanout,
            sorted,
            slices,
            total_strided,
            require_multi_chunk,
        )
    {
        out.push(kept);
    }
    out
}

/// Case B: when `>= 75%` of non-empty sampled rows fit a 16- or 64-byte radix alphabet and the
/// remaining non-radix outliers collapse into `1..=32` repeated exact strings, emit those repeated
/// outlier strings as prefixes (IDs `1..=K`, stripping them to `""`) with ID `0 = ""` for the
/// radix rows.
fn discover_outlier_prefixes<'a>(strided: &[&'a [u8]]) -> Vec<Vec<&'a [u8]>> {
    let mut row_masks: Vec<[u64; 4]> = Vec::with_capacity(strided.len());
    let mut byte_row_hits = [0u32; 256];
    for &row in strided {
        let mut mask = [0u64; 4];
        for &b in row.iter().take(TRAINING_SAMPLE_CHUNK_BYTES_MAX) {
            mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        for (w, &word) in mask.iter().enumerate() {
            let mut rem = word;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                byte_row_hits[(w << 6) | bit] += 1;
                rem &= rem - 1;
            }
        }
        row_masks.push(mask);
    }
    let mut ranked: Vec<(u8, u32)> = byte_row_hits
        .iter()
        .enumerate()
        .filter_map(|(b, &c)| (c > 0).then_some((narrow(b), c)))
        .collect();
    ranked.sort_unstable_by_key(|&(b, c)| (Reverse(c), b));

    let mut out = Vec::new();
    for k in [16usize, 64usize] {
        if ranked.len() <= k {
            continue;
        }
        let mut alpha_mask = [0u64; 4];
        for &(b, _) in ranked.iter().take(k) {
            alpha_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
        let mut matching = 0usize;
        let mut outlier_counts: HashMap<&'a [u8], u32> = HashMap::new();
        for (&row, mask) in strided.iter().zip(&row_masks) {
            let fits = (0..4).all(|w| (mask[w] & !alpha_mask[w]) == 0);
            if fits {
                matching += 1;
            } else if row.len() <= MULTI_PREFIX_LEN_MAX {
                *outlier_counts.entry(row).or_insert(0) += 1;
            }
        }
        if matching * 100 < strided.len() * OUTLIER_RADIX_MAJORITY_PERCENT_MIN
            || matching == strided.len()
        {
            continue;
        }
        let mut repeated: Vec<(&'a [u8], u32)> = outlier_counts
            .into_iter()
            .filter(|&(_, freq)| freq >= 2)
            .collect();
        if repeated.is_empty() {
            continue;
        }
        repeated.sort_unstable_by(|&(pa, fa), &(pb, fb)| fb.cmp(&fa).then_with(|| pa.cmp(pb)));
        repeated.truncate(OUTLIER_PREFIX_MAX);
        let covered_outliers: usize = repeated.iter().map(|&(_, f)| f as usize).sum();
        let uncovered = (strided.len() - matching).saturating_sub(covered_outliers);
        if uncovered * PFOR_ROWS_DIVISOR <= strided.len() {
            out.push(repeated.into_iter().map(|(p, _)| p).collect());
        }
    }
    out
}

/// Discover the lowest-wire-cost candidate prefix set across all Case-A LCP levels and Case-B
/// repeated-outlier sets on up to `DISCOVER_ROWS_MAX` coprime-strided non-empty sampled rows.
fn discover_candidate_prefixes<'a>(sample: &AnchorSample<'a>) -> Option<Vec<&'a [u8]>> {
    let valid_count = sample.valid_count();
    if valid_count < DISCOVER_ROWS_MIN {
        return None;
    }
    let (heads, require_multi_chunk) = collect_strided_tagged(sample);
    if heads.len() < DISCOVER_ROWS_MIN {
        return None;
    }
    let strided: Vec<&'a [u8]> = heads.iter().map(|&(r, _)| r).collect();

    let mut best: Option<(u64, Vec<&'a [u8]>)> = None;
    let mut consider = |kept: Vec<&'a [u8]>| {
        if let Some(score) = score_candidate_prefixes(&strided, &kept, valid_count)
            && best.as_ref().is_none_or(|&(cur, _)| score < cur)
        {
            best = Some((score, kept));
        }
    };

    // Case A: Unified row-head LCP miner (`min_len = 4`) across every expansion level.
    let min_hits = if heads.len() >= 32 { 3 } else { 2 };
    let mined = mine_branch_intervals(
        &heads,
        0,
        MULTI_PREFIX_LEN_MIN,
        MULTI_PREFIX_LEN_MAX,
        min_hits,
    );
    if !mined.is_empty() {
        let (sorted, roots, children) = build_lcp_hierarchy(mined.intervals());
        for kept in collect_lcp_frontiers(
            &sorted,
            &roots,
            &children,
            mined.slices(),
            strided.len(),
            require_multi_chunk,
        ) {
            consider(kept);
        }
    }

    // Case B: Radix majority (>= 75%) + 1..=32 repeated non-radix outlier strings.
    for kept in discover_outlier_prefixes(&strided) {
        consider(kept);
    }

    best.map(|(_, kept)| kept)
}

// ================================================================================================
// Zero-SipHash Distinguishing-Offset Longest-Prefix Matcher + Full-Block Assignment
// ================================================================================================

/// Fast zero-SipHash longest-prefix matcher for `<= 128` kept non-empty prefixes (1-based IDs
/// `1..=kept.len()`, leaving ID `0` for empty/unmatched rows).
struct MultiPrefixMatcher<'a> {
    long_prefixes: Vec<(&'a [u8], u32)>,
    long_head4: Vec<u32>,
    buckets: Vec<u16>,
    next: Vec<u16>,
    mask: u32,
    disc_off: u32,
    /// Rare `1..=3 B` Case-B outlier prefixes sorted descending by length.
    short_prefixes: Vec<(&'a [u8], u32)>,
}

impl<'a> MultiPrefixMatcher<'a> {
    fn new(kept: &[&'a [u8]]) -> Self {
        let mut long_prefixes: Vec<(&'a [u8], u32)> = Vec::new();
        let mut short_prefixes: Vec<(&'a [u8], u32)> = Vec::new();
        for (i, &p) in kept.iter().enumerate() {
            let id: u32 = narrow(i + 1);
            if p.len() >= 4 {
                long_prefixes.push((p, id));
            } else {
                short_prefixes.push((p, id));
            }
        }
        short_prefixes.sort_unstable_by_key(|&(p, _)| Reverse(p.len()));
        if long_prefixes.is_empty() {
            return Self {
                long_prefixes,
                long_head4: Vec::new(),
                buckets: Vec::new(),
                next: Vec::new(),
                mask: 0,
                disc_off: 0,
                short_prefixes,
            };
        }
        // Hash 4 bytes starting at the global LCP of all `>= 4 B` prefixes when it fits within
        // every prefix, separating shared-scheme hosts (e.g. `"https://"`) into distinct buckets
        // while keeping nested prefixes in the exact same bucket (ordered longest-first).
        let min_len = long_prefixes
            .iter()
            .map(|&(p, _)| p.len())
            .min()
            .expect("non-empty long_prefixes");
        let mut common = long_prefixes[0].0.len();
        for &(p, _) in &long_prefixes[1..] {
            common = common.min(lcp_len(long_prefixes[0].0, p));
            if common == 0 {
                break;
            }
        }
        let disc_off = if common + 4 <= min_len { common } else { 0 };
        let count = long_prefixes.len();
        let num_buckets = (count * 4).next_power_of_two().max(64);
        let mask: u32 = narrow(num_buckets - 1);
        let mut buckets = vec![u16::MAX; num_buckets];
        let mut next = vec![u16::MAX; count];
        let mut long_head4 = Vec::with_capacity(count);
        for &(p, _) in &long_prefixes {
            let chunk = *p[disc_off..]
                .first_chunk::<4>()
                .expect("disc_off + 4 <= min_len");
            long_head4.push(u32::from_le_bytes(chunk));
        }
        // Insert shortest first so prepending puts longest prefixes at bucket heads.
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_unstable_by_key(|&pi| long_prefixes[pi].0.len());
        for pi in order {
            let slot = (mix_head4(long_head4[pi]) & mask) as usize;
            next[pi] = buckets[slot];
            buckets[slot] = narrow(pi);
        }
        Self {
            long_prefixes,
            long_head4,
            buckets,
            next,
            mask,
            disc_off: narrow(disc_off),
            short_prefixes,
        }
    }

    #[inline(always)]
    fn match_row(&self, row: &[u8]) -> Option<u32> {
        let off = self.disc_off as usize;
        if !self.buckets.is_empty()
            && let Some(chunk) = row.get(off..).and_then(|s| s.first_chunk::<4>())
        {
            let h4 = u32::from_le_bytes(*chunk);
            let slot = (mix_head4(h4) & self.mask) as usize;
            let mut idx = self.buckets[slot];
            while idx != u16::MAX {
                let pi = usize::from(idx);
                if self.long_head4[pi] == h4 {
                    let (p, id) = self.long_prefixes[pi];
                    if row.len() >= p.len() && row[..p.len()] == *p {
                        return Some(id);
                    }
                }
                idx = self.next[pi];
            }
        }
        for &(p, id) in &self.short_prefixes {
            if row.len() >= p.len() && row[..p.len()] == *p {
                return Some(id);
            }
        }
        None
    }
}

fn assign_multi_prefixes<'a, R: RowSource<'a>>(
    rows: &R,
    kept: &[&'a [u8]],
) -> Option<MultiPrefixAssignment<'a>> {
    let row_count = rows.len();
    let matcher = MultiPrefixMatcher::new(kept);
    let mut ids = Vec::with_capacity(row_count);
    let mut used_empty = false;
    let mut total_tail_bytes = 0u64;

    for row_index in 0..row_count {
        let Some(row) = rows.row_opt(row_index) else {
            ids.push(0);
            used_empty = true;
            continue;
        };
        if row.is_empty() {
            ids.push(0);
            used_empty = true;
            continue;
        }
        match matcher.match_row(row) {
            Some(id) => {
                let plen = kept[id as usize - 1].len();
                ids.push(id);
                total_tail_bytes += (row.len() - plen) as u64;
            }
            None => {
                ids.push(0);
                used_empty = true;
                total_tail_bytes += row.len() as u64;
            }
        }
    }
    if total_tail_bytes == 0 {
        return None;
    }

    let prefixes: Vec<&'a [u8]> = if used_empty {
        let mut all = Vec::with_capacity(kept.len() + 1);
        all.push(&b""[..]);
        all.extend_from_slice(kept);
        all
    } else {
        if kept.len() < 2 {
            return None;
        }
        for id in &mut ids {
            *id -= 1;
        }
        kept.to_vec()
    };
    if prefixes.len() < 2 {
        return None;
    }

    let mini_ids = MiniBlockIds::encode(&ids, prefixes.len())?;
    let total_prefix_bytes: usize = prefixes.iter().map(|p| p.len()).sum();
    let aux_wire_bytes =
        wire_cost::radix_multi_prefix_table_wire_len(prefixes.len(), total_prefix_bytes)
            + mini_ids.indexed_wire_len();
    let prefixes_all_ascii = prefixes.iter().all(|p| p.is_ascii());

    Some(MultiPrefixAssignment {
        prefixes,
        ids,
        mini_ids,
        total_tail_bytes,
        aux_wire_bytes: narrow(aux_wire_bytes),
        prefixes_all_ascii,
    })
}
