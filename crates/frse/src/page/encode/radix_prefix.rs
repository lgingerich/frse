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

use super::inspect::{AnchorSample, CHUNK_ROWS, record_chunk_majority};
use super::residual::{
    DeferredRadix, EmittedResidual, FastResidual, RadixBudget, emit_or_defer_radix_into,
    try_emit_deferred_radix_into,
};
use super::select::{RadixCountEstimate, RadixCountScale, estimate_best_radix_count};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::{PFOR_ROWS_DIVISOR, RadixSample};
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::errors::FrseError;
use crate::page::encode::wire_cost;
use crate::page::layout::{BuilderCheckpoint, SLOT_AUX, WireBlockBuilder};
use crate::page::repr::RADIX_MULTI_PREFIX_MAX;
use crate::util::bytes::{BranchInterval, PrefixHashMatcher, mine_branch_intervals};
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

/// Full-block prefix assignment ready for `FLAG_RADIX_MULTI_PREFIX` emission.
pub(super) struct MultiPrefixAssignment<'a> {
    prefixes: Vec<&'a [u8]>,
    ids: Vec<u32>,
    mini_ids: MiniBlockIds,
    total_tail_bytes: u64,
    aux_wire_bytes: u32,
    prefixes_all_ascii: bool,
}

/// Low-entropy `RadixMultiPrefix` candidate deferred to compete against `(const_prefix +) Symbol`.
pub(super) struct DeferredRadixMultiPrefix<'a> {
    assignment: MultiPrefixAssignment<'a>,
    deferred_radix: DeferredRadix,
}

/// Outcome of [`try_discover_and_emit_radix_multi_prefix`] /
/// [`try_emit_radix_multi_prefix_with_kept`].
pub(super) enum RadixMultiPrefixResult<'a> {
    /// High-entropy `RadixMultiPrefix` already emitted (`SLOT_AUX`, `SLOT_RADIX_META`,
    /// `SLOT_RESIDUALS`, optional `SLOT_EXCEPTIONS`) into the builder.
    Emitted(EmittedResidual),
    /// Low-entropy `RadixMultiPrefix` candidate to compare against `(const_prefix +) Symbol`.
    Deferred(Box<DeferredRadixMultiPrefix<'a>>),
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
    /// Estimated `[2] RADIX_META + [6] EXCEPTIONS + [7] RESIDUALS` wire bytes and mode metadata.
    pub(super) radix: RadixCountEstimate,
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
    matcher: &PrefixHashMatcher,
    out: &mut RmpSampleTails<'a>,
) {
    let mut chunk_ids = [0u32; CHUNK_ROWS];
    for (lane, &(valid, row)) in chunk.iter().enumerate() {
        chunk_ids[lane] = if !valid || row.is_empty() {
            out.used_empty = true;
            if valid {
                out.tail_rows.push(&[]);
            }
            0u32
        } else {
            out.sample_raw_bytes += row.len() as u64;
            match matcher.match_slices(row, kept) {
                Some((plen, pi)) => {
                    let tail = &row[plen..];
                    out.sample_tail_bytes += tail.len() as u64;
                    out.tail_rows.push(tail);
                    narrow::<u32, _>(pi + 1)
                }
                None => {
                    out.used_empty = true;
                    out.sample_tail_bytes += row.len() as u64;
                    out.tail_rows.push(row);
                    0u32
                }
            }
        };
    }
    record_chunk_majority(
        chunk_ids[..chunk.len()].iter().copied(),
        &mut out.const_chunks,
        &mut out.chunk_exc_rates,
    );
}

fn collect_rmp_sample_tails<'a>(
    sample: &AnchorSample<'a>,
    kept: &[&[u8]],
    matcher: &PrefixHashMatcher,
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
    let matcher = PrefixHashMatcher::from_slices(&kept);
    let tails = collect_rmp_sample_tails(sample, &kept, &matcher);

    let prefix_count = kept.len() + usize::from(tails.used_empty);
    if (!tails.used_empty && kept.len() < 2)
        || prefix_count < 2
        || tails.sample_tail_bytes == 0
        || tails.sample_raw_bytes == 0
    {
        return None;
    }

    let tail_slice = tails.tail_rows.as_slice();
    let tail_sample = RadixSample::from_source(&tail_slice);
    let radix = estimate_best_radix_count(
        &tail_slice,
        &tail_sample,
        None,
        RadixCountScale {
            sample_bytes: tails.sample_tail_bytes,
            target_row_count: narrow(target_row_count),
            valid_count: narrow(sample.valid_count()),
            scale: (target_raw_bytes as f64) / (tails.sample_raw_bytes as f64),
        },
    )?;

    let total_prefix_bytes: usize = kept.iter().map(|p| p.len()).sum();
    let aux_wire_bytes =
        wire_cost::radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes)
            + sample.estimate_mini_block_ids_wire_for(
                target_row_count,
                prefix_count,
                tails.const_chunks,
                tails.sampled_chunks,
                &tails.chunk_exc_rates,
            );
    Some((
        RadixMultiPrefixEstimate {
            aux_wire_bytes: aux_wire_bytes as u64,
            radix,
        },
        kept,
    ))
}

/// Emit `FLAG_RADIX_MULTI_PREFIX` using already-discovered `kept_prefixes` (skipping sample
/// discovery when Tier 1 already selected `RadixMultiPrefix`).
pub(super) fn try_emit_radix_multi_prefix_with_kept<'a, R: RowSource<'a>>(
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
        emit_or_defer_radix_into(
            &tail_rows,
            &tail_sample,
            RadixBudget::new(total_tail_bytes, ceiling_bytes, extra_meta_bytes),
            builder,
        )?
    };
    finish_radix_multi_prefix(fast, assignment, builder)
}

/// Discover multi-prefix buckets on `sample`, assign prefixes across `rows`, and either emit
/// high-entropy `RadixMultiPrefix + Radix` directly into `builder` (when strictly beating
/// `ceiling_bytes`) or return a deferred low-entropy candidate.
pub(super) fn try_discover_and_emit_radix_multi_prefix<'a, R: RowSource<'a>>(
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
        FastResidual::Deferred(Some(deferred_radix)) => Ok(RadixMultiPrefixResult::Deferred(
            Box::new(DeferredRadixMultiPrefix {
                assignment,
                deferred_radix,
            }),
        )),
        FastResidual::Deferred(None) => Ok(RadixMultiPrefixResult::None),
    }
}

/// Compete a deferred low-entropy `RadixMultiPrefix` candidate against an already-emitted
/// `(const_prefix +) Symbol / Radix / Raw` branch (which occupies `branch_wire_bytes` starting at
/// `branch_cp`), rolling `builder` back to `branch_cp` and emitting `RadixMultiPrefix` only when
/// it strictly beats `branch_wire_bytes`.
pub(super) fn try_replace_with_deferred_radix_multi_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    deferred: DeferredRadixMultiPrefix<'a>,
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
    let Some(mut emitted) = try_emit_deferred_radix_into(
        &tail_rows,
        total_tail_bytes,
        branch_wire_bytes,
        deferred.deferred_radix,
        Some(branch_cp),
        builder,
    )?
    else {
        return Ok(None);
    };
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

/// Serialize a `FLAG_RADIX_MULTI_PREFIX` `[5] AUX` section directly into `out`:
/// `[prefix_count: u16 LE][prefix_offsets: [u32 LE; P+1]][prefix_bytes][MiniBlockIds]`.
fn write_radix_multi_prefix(prefixes: &[&[u8]], mini_ids: &MiniBlockIds, out: &mut Vec<u8>) {
    assert!(
        (2..=RADIX_MULTI_PREFIX_MAX).contains(&prefixes.len()),
        "RadixMultiPrefix requires 2..=256 prefixes"
    );
    let prefix_count: u16 = narrow(prefixes.len());
    out.extend_from_slice(&prefix_count.to_le_bytes());
    let mut running = 0u32;
    out.extend_from_slice(&0u32.to_le_bytes());
    for &p in prefixes {
        running += narrow::<u32, _>(p.len());
        out.extend_from_slice(&running.to_le_bytes());
    }
    for &p in prefixes {
        out.extend_from_slice(p);
    }
    mini_ids.write_indexed_wire(out);
}

// ================================================================================================
// Unified Row-Head LCP (Case A) + Repeated-Outlier (Case B) Prefix Discovery
// ================================================================================================

/// Collect up to `DISCOVER_ROWS_MAX` coprime-strided non-empty sampled rows tagged with their
/// 64-row sample chunk index, plus `require_multi_chunk` (true when `sample` is a chunked
/// subsample of a larger block so single-chunk runs cannot overfit sorted columns).
fn collect_strided_tagged<'a>(sample: &AnchorSample<'a>) -> (Vec<(&'a [u8], u32)>, bool) {
    let use_slots = (sample.sampled_nonempty_count as usize) >= DISCOVER_ROWS_MIN;
    let n = if use_slots {
        sample.sample_slots.len()
    } else {
        sample.radix.rows.len()
    };
    if n == 0 {
        return (Vec::new(), false);
    }
    let step = golden_coprime_step(n);
    let mut tagged = Vec::with_capacity(n.min(DISCOVER_ROWS_MAX));
    let mut idx = 0usize;
    for _ in 0..n {
        let entry = if use_slots {
            let (valid, row) = sample.sample_slots[idx];
            (valid && !row.is_empty()).then(|| (row, narrow(idx / CHUNK_ROWS)))
        } else {
            let row = sample.radix.rows[idx];
            (!row.is_empty()).then_some((row, 0u32))
        };
        if let Some(pair) = entry {
            tagged.push(pair);
            if tagged.len() >= DISCOVER_ROWS_MAX {
                break;
            }
        }
        idx += step;
        if idx >= n {
            idx -= n;
        }
    }
    let require_multi_chunk = use_slots
        && sample.chunk_count >= 2
        && (sample.sampled_slots as usize) < sample.row_count();
    (tagged, require_multi_chunk)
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
    let matcher = PrefixHashMatcher::from_slices(kept);
    let mut stripped: Vec<&'a [u8]> = Vec::with_capacity(strided.len());
    let mut total_tail = 0usize;
    let mut used_empty = false;
    for &row in strided {
        let tail = match matcher.match_slices(row, kept) {
            Some((plen, _)) => &row[plen..],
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
    let rc = estimate_best_radix_count(
        &tail_slice,
        &tail_sample,
        None,
        RadixCountScale {
            sample_bytes: total_tail as u64,
            target_row_count: narrow(valid_count),
            valid_count: narrow(valid_count),
            scale: (valid_count as f64) / (strided.len() as f64),
        },
    )?;
    let total_prefix_bytes: usize = kept.iter().map(|p| p.len()).sum();
    let prefix_table_wire =
        wire_cost::radix_multi_prefix_table_wire_len(prefix_count, total_prefix_bytes);
    let bit_width = (prefix_count - 1).ilog2() as usize + 1;
    let ids_wire = valid_count.saturating_mul(bit_width).div_ceil(8);
    Some(((prefix_table_wire + ids_wire) as u64) + rc.wire_len)
}

#[inline]
fn children_gain(
    sorted: &[BranchInterval],
    parent: BranchInterval,
    cs: &[usize],
) -> (usize, usize) {
    let mut child_rows = 0usize;
    let mut extra_bytes = 0usize;
    for &c in cs {
        let count = sorted[c].count();
        child_rows += count;
        extra_bytes += (sorted[c].height() - parent.height()) * count;
    }
    (child_rows, extra_bytes)
}

#[inline]
fn push_unpromoted_children(cs: &[usize], promoted: &mut [bool], next: &mut Vec<usize>) {
    for &c in cs {
        if !promoted[c] {
            promoted[c] = true;
            next.push(c);
        }
    }
}

fn expand_frontier_step(
    frontier: Vec<usize>,
    sorted: &[BranchInterval],
    children: &[Vec<usize>],
    promoted: &mut [bool],
    total_strided: usize,
    low_fanout: bool,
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
        let (child_rows, extra_bytes) = children_gain(sorted, u_iv, cs);
        let new_children = cs.iter().filter(|&&c| !promoted[c]).count();
        let fits = cur_len - 1 + new_children <= MULTI_PREFIX_CANDIDATES_MAX;
        if low_fanout {
            if fits && cs.len() <= 4 && child_rows * 100 >= u_iv.count() * 98 {
                cur_len = cur_len - 1 + new_children;
                push_unpromoted_children(cs, promoted, &mut next);
                expanded_any = true;
            } else {
                next.push(u);
            }
            continue;
        }
        let retains_cov = child_rows * 100 >= u_iv.count() * FRONTIER_CHILD_COVERAGE_PERCENT_MIN;
        let has_multibyte_gc = cs.len() <= 8
            && child_rows * 100 >= u_iv.count() * 98
            && cs.iter().any(|&c| {
                let gcs = &children[c];
                if gcs.is_empty() {
                    return false;
                }
                let (gc_rows, gc_extra) = children_gain(sorted, sorted[c], gcs);
                gc_rows * 100 >= sorted[c].count() * FRONTIER_CHILD_COVERAGE_PERCENT_MIN
                    && gc_extra >= 2 * gc_rows
            });
        if fits && retains_cov && (extra_bytes >= 2 * child_rows || has_multibyte_gc) {
            cur_len = cur_len - 1 + new_children;
            push_unpromoted_children(cs, promoted, &mut next);
            expanded_any = true;
        } else {
            next.push(u);
            if !retains_cov {
                for &c in cs {
                    if !promoted[c]
                        && cur_len < MULTI_PREFIX_CANDIDATES_MAX
                        && sorted[c].height() - u_iv.height() >= 2
                        && sorted[c].count() * 20 >= total_strided
                    {
                        promoted[c] = true;
                        next.push(c);
                        cur_len += 1;
                        expanded_any = true;
                    }
                }
            }
        }
    }
    assert_eq!(cur_len, next.len(), "frontier length tracks pushed nodes");
    (next, expanded_any)
}

/// Build the sorted LCP interval tree in one `O(M)` stack pass, returning
/// `(sorted_intervals, initial_root_frontier, children_by_node)`.
fn build_lcp_hierarchy(
    intervals: &[BranchInterval],
) -> (Vec<BranchInterval>, Vec<usize>, Vec<Vec<usize>>) {
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable_by_key(|iv| (iv.start(), Reverse(iv.end()), iv.height()));
    let mut frontier = Vec::new();
    let mut children = vec![Vec::new(); sorted.len()];
    let mut stack: Vec<usize> = Vec::with_capacity(32);
    for (idx, iv) in sorted.iter().enumerate() {
        while stack
            .last()
            .is_some_and(|&top| sorted[top].end() < iv.end())
        {
            stack.pop();
        }
        if let Some(&parent) = stack.last() {
            children[parent].push(idx);
        } else {
            frontier.push(idx);
        }
        stack.push(idx);
    }
    if frontier.len() > MULTI_PREFIX_CANDIDATES_MAX {
        frontier.sort_unstable_by_key(|&u| Reverse(sorted[u].count()));
        frontier.truncate(MULTI_PREFIX_CANDIDATES_MAX);
    }
    (sorted, frontier, children)
}

/// Build the LCP parent-child hierarchy in one `O(M)` stack pass and visit valid candidate prefix
/// sets across top-down expansion levels (plus one final low-fanout 1-byte delimiter split).
fn visit_lcp_frontiers<'a>(
    intervals: &[BranchInterval],
    slices: &[&'a [u8]],
    total_strided: usize,
    require_multi_chunk: bool,
    mut on_frontier: impl FnMut(Vec<&'a [u8]>),
) {
    let (sorted, mut frontier, children) = build_lcp_hierarchy(intervals);

    let mut covered = vec![false; slices.len()];
    let mut emit = |nodes: &[usize]| {
        covered.fill(false);
        let mut single_chunk_rows = 0usize;
        let mut kept = Vec::with_capacity(nodes.len());
        for &u in nodes {
            let iv = sorted[u];
            if require_multi_chunk && iv.span() == 0 {
                single_chunk_rows += iv.count();
            }
            kept.push(&slices[iv.start()][..iv.height()]);
            covered[iv.start()..iv.end()].fill(true);
        }
        // Reject frontiers where > 5% of sampled rows belong to single-chunk intervals (`span == 0`)
        // on chunked subsamples, and require `>= 85%` coverage plus `prefix_count >= 2`.
        if require_multi_chunk && single_chunk_rows * 20 > total_strided {
            return;
        }
        let covered_rows = covered.iter().filter(|&&b| b).count();
        if covered_rows * 100 >= total_strided * MULTI_PREFIX_COVERAGE_PERCENT_MIN
            && (kept.len() >= 2 || covered_rows < total_strided)
        {
            on_frontier(kept);
        }
    };

    let mut promoted = vec![false; sorted.len()];
    for &u in &frontier {
        promoted[u] = true;
    }

    emit(&frontier);
    for _ in 0..6 {
        let (next, expanded) = expand_frontier_step(
            frontier,
            &sorted,
            &children,
            &mut promoted,
            total_strided,
            false,
        );
        frontier = next;
        if !expanded {
            break;
        }
        emit(&frontier);
    }
    let (low_fanout, expanded) = expand_frontier_step(
        frontier,
        &sorted,
        &children,
        &mut promoted,
        total_strided,
        true,
    );
    if expanded {
        emit(&low_fanout);
    }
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
    let mined = mine_branch_intervals(&heads, MULTI_PREFIX_LEN_MIN, MULTI_PREFIX_LEN_MAX, min_hits);
    if !mined.is_empty() {
        visit_lcp_frontiers(
            mined.intervals(),
            mined.slices(),
            strided.len(),
            require_multi_chunk,
            &mut consider,
        );
    }

    // Case B: Radix majority (>= 75%) + 1..=32 repeated non-radix outlier strings.
    for kept in discover_outlier_prefixes(&strided) {
        consider(kept);
    }

    best.map(|(_, kept)| kept)
}

// ================================================================================================
// Full-Block Multi-Prefix Assignment
// ================================================================================================

fn assign_multi_prefixes<'a, R: RowSource<'a>>(
    rows: &R,
    kept: &[&'a [u8]],
) -> Option<MultiPrefixAssignment<'a>> {
    let row_count = rows.len();
    let matcher = PrefixHashMatcher::from_slices(kept);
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
        match matcher.match_slices(row, kept) {
            Some((plen, pi)) => {
                ids.push(narrow::<u32, _>(pi + 1));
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

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn lcp_frontier_mixed_expansion_and_child_promotion_has_no_duplicate_prefixes() {
        // Root A (`"aaaa/"`) fully expands across two rounds (`"aaaa/sub1/"` -> `"aaaa/sub1/deep1/"`
        // and `"aaaa/sub1/deep2/"`, plus `"aaaa/sub2/"`).
        // Root B (`"bbbb/"`) does NOT retain >=85% coverage across branch children because half of
        // its rows diverge immediately, while the other half share heavy child `"bbbb/heavy/"`.
        // Across multiple rounds, `"bbbb/heavy/"` must be promoted once without duplicating it.
        let mut storage: Vec<Vec<u8>> = Vec::new();
        for i in 0..10u8 {
            let tag = i.wrapping_mul(17);
            storage.push(format!("aaaa/sub1/deep1/{tag:02x}").into_bytes());
            storage.push(format!("aaaa/sub1/deep2/{tag:02x}").into_bytes());
            storage.push(format!("aaaa/sub2/leaf/{tag:02x}").into_bytes());
        }
        for i in 0..15u8 {
            let tag = i.wrapping_mul(17);
            storage.push(format!("bbbb/heavy/{tag:02x}").into_bytes());
        }
        for i in 0..15u8 {
            // Unique first byte after `"bbbb/"` so these rows form no child branch interval.
            let ch = b'A' + i;
            storage.push(format!("bbbb/{}{i:02x}", ch as char).into_bytes());
        }
        let heads: Vec<(&[u8], u32)> = storage
            .iter()
            .enumerate()
            .map(|(idx, row)| (row.as_slice(), narrow(idx % 4)))
            .collect();
        let mined = mine_branch_intervals(&heads, MULTI_PREFIX_LEN_MIN, MULTI_PREFIX_LEN_MAX, 3);
        let mut emitted: Vec<Vec<&[u8]>> = Vec::new();
        visit_lcp_frontiers(
            mined.intervals(),
            mined.slices(),
            heads.len(),
            false,
            |kept| emitted.push(kept),
        );

        assert!(
            emitted.len() >= 3,
            "expected multi-round frontier expansion, got {} frontiers",
            emitted.len()
        );
        for frontier in &emitted {
            let unique: HashSet<&[u8]> = frontier.iter().copied().collect();
            assert_eq!(
                unique.len(),
                frontier.len(),
                "emitted frontier must not contain duplicate prefixes: {frontier:?}"
            );
        }
        assert!(
            emitted
                .iter()
                .any(|f| f.contains(&b"bbbb/heavy/".as_slice())
                    && f.contains(&b"aaaa/sub1/deep1/".as_slice())),
            "final frontier should contain both promoted heavy child and multi-round expanded sibling"
        );
    }

    #[test]
    fn lcp_frontier_sole_child_promotion_is_emitted_not_silently_dropped() {
        // Two roots (`"xxxx/"`, `"yyyy/"`) where neither retains >=85% child coverage, so no
        // sibling takes the full-replacement branch; `"xxxx/"` has one heavy child
        // `"xxxx/heavy_sub/"` (>= 5% of total rows, >= 2 bytes deeper). The promoted child must
        // set `expanded_any = true` and be emitted rather than silently discarded.
        let mut storage: Vec<Vec<u8>> = Vec::new();
        for i in 0..12u8 {
            let tag = i.wrapping_mul(17);
            storage.push(format!("xxxx/heavy_sub/{tag:02x}").into_bytes());
        }
        for i in 0..18u8 {
            let ch = b'A' + i;
            storage.push(format!("xxxx/{}{i:02x}", ch as char).into_bytes());
        }
        for i in 0..18u8 {
            let ch = b'A' + i;
            storage.push(format!("yyyy/{}{i:02x}", ch as char).into_bytes());
        }
        let heads: Vec<(&[u8], u32)> = storage
            .iter()
            .enumerate()
            .map(|(idx, row)| (row.as_slice(), narrow(idx % 4)))
            .collect();
        let mined = mine_branch_intervals(&heads, MULTI_PREFIX_LEN_MIN, MULTI_PREFIX_LEN_MAX, 3);
        let mut emitted: Vec<Vec<&[u8]>> = Vec::new();
        visit_lcp_frontiers(
            mined.intervals(),
            mined.slices(),
            heads.len(),
            false,
            |kept| emitted.push(kept),
        );

        assert!(
            emitted
                .iter()
                .any(|f| f.contains(&b"xxxx/heavy_sub/".as_slice())),
            "sole heavy-child promotion must be emitted rather than dropped: {emitted:?}"
        );
    }
}
