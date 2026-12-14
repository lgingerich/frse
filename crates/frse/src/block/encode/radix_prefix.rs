//! Backward-from-tail prefix discovery and full-block emission for `FLAG_RADIX_MULTI_PREFIX`
//! (`Direct` + `[5] AUX` prefix table + `MiniBlockIds` + `Radix` tails).
//!
//! Runs with zero BPE in `< 50 µs` on sampled non-empty rows whenever the tail byte alphabet admits
//! Radix coding (`SkeletonNibble16`, `Nibble16`, or `Radix64`).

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
use crate::codecs::radix::{Radix4Candidate, RadixSample, discover_radix64_sample};
use crate::errors::FrseError;
use crate::util::input::RowSource;
use crate::util::sample::golden_coprime_step;
use crate::util::{narrow, u64_to_usize};

/// Maximum strided non-empty rows scanned during backward-from-tail prefix discovery.
const DISCOVER_ROWS_MAX: usize = 512;
/// Minimum non-empty sampled rows needed to justify multi-prefix discovery.
const DISCOVER_ROWS_MIN: usize = 4;
/// Trailing byte window inspected for tail alphabet discovery.
const TAIL_HIST_BYTES: usize = 8;
/// Wider trailing window inspected for constant skeleton delimiters (`-`, `:`, `.`, `_`).
const TAIL_PUNCT_BYTES: usize = 16;
/// Maximum kept non-empty prefix buckets (leaving room for optional entry 0 `b""`).
const MULTI_PREFIX_CANDIDATES_MAX: usize = 128;
/// Maximum byte length of any single discovered prefix (prevents giant-blob prefix bloat).
const MULTI_PREFIX_LEN_MAX: usize = 512;
/// Minimum stripped tail length required for a row to count as matching a discovered prefix.
const MULTI_PREFIX_MIN_TAIL_BYTES: usize = 4;
/// Minimum sample coverage percentage (`>= 90%`) required for discovered prefixes.
const MULTI_PREFIX_COVERAGE_PERCENT_MIN: usize = 90;
/// Minimum tail-byte histogram coverage (`>= 92%`) for a candidate 16- or 64-byte tail alphabet.
const TAIL_ALPHABET_COVERAGE_PERCENT_MIN: usize = 92;
/// Maximum distinct lengths probed directly before falling back to backward-walk lookup.
const DIRECT_LEN_PROBE_MAX: usize = 4;
/// Punctuation candidates checked for skeleton-delimited 4-bit tails (e.g., UUID `-`, MAC `:`).
const SKELETON_PUNCT_CANDIDATES: [u8; 4] = *b"-:._";
/// Maximum extra skeleton punctuation bytes added to a 16-char tail alphabet.
const SKELETON_PUNCT_MAX: usize = 2;

#[inline(always)]
fn mask_has(mask: &[u64; 4], byte: u8) -> bool {
    (mask[usize::from(byte >> 6)] & (1u64 << (byte & 63))) != 0
}

#[inline(always)]
fn mask_set(mask: &mut [u64; 4], byte: u8) {
    mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
}

#[inline(always)]
fn backward_prefix_end(row: &[u8], tail_mask: &[u64; 4]) -> usize {
    let mut pos = row.len();
    while pos > 0 && mask_has(tail_mask, row[pos - 1]) {
        pos -= 1;
    }
    pos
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

/// Outcome of [`try_discover_and_emit_radix_multi_prefix`].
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

/// Maximum sampled 64-row chunks evaluated during `RadixMultiPrefix` sizing (`<= 512` rows).
const ESTIMATE_RMP_CHUNKS_MAX: usize = 8;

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
/// (zero BPE, zero full-block scan).
pub(super) fn estimate_radix_multi_prefix_sample(
    sample: &AnchorSample<'_>,
    target_row_count: usize,
    target_raw_bytes: usize,
) -> Option<RadixMultiPrefixEstimate> {
    if sample.valid_count() < DISCOVER_ROWS_MIN || !sample.tail_admits_radix() {
        return None;
    }
    let (kept, tail_mask) = discover_candidate_prefixes(&sample.radix)?;
    let matcher = MultiPrefixMatcher::new(&kept, tail_mask);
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
    score_rmp_tails(
        &tails,
        sample.valid_count(),
        target_row_count,
        target_raw_bytes,
        aux_wire_bytes,
    )
}

/// Discover multi-prefix buckets backward from the tail on `sample`, assign prefixes across
/// `rows`, and either emit high-entropy `RadixMultiPrefix + Radix` directly into `builder` (when
/// strictly beating `ceiling_bytes`) or return a deferred low-entropy candidate.
pub(in crate::block) fn try_discover_and_emit_radix_multi_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'a>,
    ceiling_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<RadixMultiPrefixResult<'a>, FrseError> {
    let valid_count = rows.len() - rows.null_count();
    if valid_count < DISCOVER_ROWS_MIN || !sample.tail_admits_radix(valid_count) {
        return Ok(RadixMultiPrefixResult::None);
    }
    let Some((kept_prefixes, tail_mask)) = discover_candidate_prefixes(sample) else {
        return Ok(RadixMultiPrefixResult::None);
    };
    let Some(assignment) = assign_multi_prefixes(rows, &kept_prefixes, &tail_mask) else {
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

        // 1. Prefer 4-bit Radix (`SkeletonNibble16` / `Nibble16`) over 6-bit `Radix64`.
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
            // 2. Fallback to 6-bit `Radix64` on the stripped tails.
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

/// Candidate tail alphabet built from the sampled tail histogram.
struct CandidateTailAlphabet {
    mask: [u64; 4],
}

/// Collect up to `DISCOVER_ROWS_MAX` coprime-strided non-empty sampled rows.
fn collect_strided_nonempty<'a>(sample: &RadixSample<'a>) -> Vec<&'a [u8]> {
    let n = sample.rows.len();
    let step = golden_coprime_step(n);
    let mut strided: Vec<&'a [u8]> = Vec::with_capacity(n.min(DISCOVER_ROWS_MAX));
    let mut idx = 0usize;
    for _ in 0..n {
        let row = sample.rows[idx];
        idx += step;
        if idx >= n {
            idx -= n;
        }
        if !row.is_empty() {
            strided.push(row);
            if strided.len() >= DISCOVER_ROWS_MAX {
                break;
            }
        }
    }
    strided
}

/// Discover the best candidate `(kept_prefixes, tail_mask)` from up to `DISCOVER_ROWS_MAX`
/// coprime-strided non-empty sampled rows, preferring 4-bit Radix4-unlocking prefixes over 6-bit
/// Radix64-only prefixes.
fn discover_candidate_prefixes<'a>(sample: &RadixSample<'a>) -> Option<(Vec<&'a [u8]>, [u64; 4])> {
    if sample.rows.len() < DISCOVER_ROWS_MIN {
        return None;
    }
    let strided = collect_strided_nonempty(sample);
    if strided.len() < DISCOVER_ROWS_MIN {
        return None;
    }

    let mut tail8_counts = [0u32; 256];
    let mut tail8_total = 0u32;
    let mut tail16_row_presence = [0u32; 256];
    let mut trailing_eq_rows = 0u32;
    for &row in &strided {
        let t8_start = row.len().saturating_sub(TAIL_HIST_BYTES);
        for &b in &row[t8_start..] {
            tail8_counts[usize::from(b)] += 1;
            tail8_total += 1;
        }
        let t16_start = row.len().saturating_sub(TAIL_PUNCT_BYTES);
        let mut seen_punct = 0u8;
        for &b in &row[t16_start..] {
            for (pi, &cand) in SKELETON_PUNCT_CANDIDATES.iter().enumerate() {
                if b == cand {
                    seen_punct |= 1u8 << pi;
                }
            }
        }
        for (pi, &cand) in SKELETON_PUNCT_CANDIDATES.iter().enumerate() {
            if ((seen_punct >> pi) & 1) != 0 {
                tail16_row_presence[usize::from(cand)] += 1;
            }
        }
        if row.last() == Some(&b'=') {
            trailing_eq_rows += 1;
        }
    }
    if tail8_total == 0 {
        return None;
    }

    let mut ranked: Vec<(u8, u32)> = tail8_counts
        .iter()
        .enumerate()
        .filter_map(|(b, &c)| (c > 0).then_some((narrow(b), c)))
        .collect();
    ranked.sort_unstable_by_key(|&(b, c)| (Reverse(c), b));

    let candidates = build_tail_alphabets(
        &ranked,
        tail8_total,
        &tail16_row_presence,
        trailing_eq_rows,
        narrow(strided.len()),
    );

    let mut radix64_fallback: Option<(Vec<&'a [u8]>, [u64; 4])> = None;
    for cand in candidates {
        let Some(kept) = extract_prefixes_for_mask(&strided, &cand.mask) else {
            continue;
        };
        match precheck_sample_tails(&strided, &kept, &cand.mask) {
            SampleTailViability::Radix4 => return Some((kept, cand.mask)),
            SampleTailViability::Radix64 if radix64_fallback.is_none() => {
                radix64_fallback = Some((kept, cand.mask));
            }
            SampleTailViability::Radix64 | SampleTailViability::None => {}
        }
    }
    radix64_fallback
}

fn build_tail_alphabets(
    ranked: &[(u8, u32)],
    tail8_total: u32,
    tail16_row_presence: &[u32; 256],
    trailing_eq_rows: u32,
    row_count: u32,
) -> Vec<CandidateTailAlphabet> {
    let mut out = Vec::with_capacity(3);
    let min_cov = u64::from(tail8_total) * (TAIL_ALPHABET_COVERAGE_PERCENT_MIN as u64);

    // 1. Pure 16-byte tail alphabet (`Nibble16`).
    let mut top16_mask = [0u64; 4];
    let mut top16_cov = 0u64;
    for &(b, c) in ranked.iter().take(16) {
        mask_set(&mut top16_mask, b);
        top16_cov += u64::from(c);
    }
    if top16_cov * 100 >= min_cov {
        out.push(CandidateTailAlphabet { mask: top16_mask });
    }

    // 2. Skeleton 16-byte tail alphabet: top 16 bytes + up to 2 delimiter bytes appearing in the
    //    last 16 bytes of >= 50% of sampled non-empty rows (e.g., `-` in UUIDs, `:` in MACs).
    let mut punct_ranked: Vec<(u8, u32)> = SKELETON_PUNCT_CANDIDATES
        .iter()
        .copied()
        .filter(|&b| !mask_has(&top16_mask, b))
        .filter_map(|b| {
            let rows_with = tail16_row_presence[usize::from(b)];
            (rows_with.saturating_mul(2) >= row_count).then_some((b, rows_with))
        })
        .collect();
    punct_ranked.sort_unstable_by_key(|&(b, c)| (Reverse(c), b));
    if !punct_ranked.is_empty() {
        let mut skel_mask = top16_mask;
        let mut skel_cov = top16_cov;
        for &(b, _) in punct_ranked.iter().take(SKELETON_PUNCT_MAX) {
            mask_set(&mut skel_mask, b);
            if let Some(&(_, c)) = ranked.iter().find(|&&(rb, _)| rb == b) {
                skel_cov += u64::from(c);
            }
        }
        if skel_cov * 100 >= min_cov {
            out.push(CandidateTailAlphabet { mask: skel_mask });
        }
    }

    // 3. 64-byte tail alphabet (`Radix64`: Base64url, Base32/ULID, Base58, etc.).
    if ranked.len() > 16 {
        let mut top64_mask = [0u64; 4];
        let mut top64_cov = 0u64;
        for &(b, c) in ranked.iter().take(64) {
            mask_set(&mut top64_mask, b);
            top64_cov += u64::from(c);
        }
        if trailing_eq_rows.saturating_mul(4) >= row_count && !mask_has(&top64_mask, b'=') {
            mask_set(&mut top64_mask, b'=');
        }
        if top64_cov * 100 >= min_cov {
            out.push(CandidateTailAlphabet { mask: top64_mask });
        }
    }

    out
}

fn extract_prefixes_for_mask<'a>(
    strided: &[&'a [u8]],
    tail_mask: &[u64; 4],
) -> Option<Vec<&'a [u8]>> {
    let mut index_by_prefix: HashMap<&'a [u8], usize> = HashMap::new();
    let mut entries: Vec<(&'a [u8], u32)> = Vec::new();
    for &row in strided {
        let pos = backward_prefix_end(row, tail_mask);
        if pos == 0 || pos > MULTI_PREFIX_LEN_MAX || row.len() - pos < MULTI_PREFIX_MIN_TAIL_BYTES {
            continue;
        }
        let prefix = &row[..pos];
        if let Some(&slot) = index_by_prefix.get(prefix) {
            entries[slot].1 += 1;
        } else {
            let slot = entries.len();
            entries.push((prefix, 1));
            index_by_prefix.insert(prefix, slot);
        }
    }
    if entries.is_empty() {
        return None;
    }

    let min_freq: u32 = if strided.len() >= 16 { 2 } else { 1 };
    entries.retain(|&(_, freq)| freq >= min_freq);
    if entries.is_empty() {
        return None;
    }
    entries.sort_unstable_by(|&(pa, fa), &(pb, fb)| fb.cmp(&fa).then_with(|| pa.cmp(pb)));
    entries.truncate(MULTI_PREFIX_CANDIDATES_MAX);

    let covered: usize = entries.iter().map(|&(_, freq)| freq as usize).sum();
    if covered * 100 < strided.len() * MULTI_PREFIX_COVERAGE_PERCENT_MIN {
        return None;
    }
    let kept: Vec<&'a [u8]> = entries.into_iter().map(|(p, _)| p).collect();
    Some(kept)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleTailViability {
    None,
    Radix64,
    Radix4,
}

fn precheck_sample_tails<'a>(
    strided: &[&'a [u8]],
    kept: &[&'a [u8]],
    tail_mask: &[u64; 4],
) -> SampleTailViability {
    let matcher = MultiPrefixMatcher::new(kept, *tail_mask);
    let mut stripped: Vec<&'a [u8]> = Vec::with_capacity(strided.len());
    let mut total_tail = 0usize;
    for &row in strided {
        let tail = match matcher.match_row(row) {
            Some(id) => &row[kept[id as usize - 1].len()..],
            None => row,
        };
        total_tail += tail.len();
        stripped.push(tail);
    }
    if total_tail == 0 {
        return SampleTailViability::None;
    }
    let tail_sample = RadixSample::from_source(&stripped.as_slice());
    if !tail_sample.tail_admits_radix(stripped.len()) {
        return SampleTailViability::None;
    }
    if Radix4Candidate::discover(&tail_sample, &stripped.as_slice()).is_some() {
        return SampleTailViability::Radix4;
    }
    if discover_radix64_sample(&tail_sample).is_some() {
        return SampleTailViability::Radix64;
    }
    SampleTailViability::None
}

/// Fast longest-prefix matcher for `<= 128` kept non-empty prefixes (1-based IDs `1..=kept.len()`).
struct MultiPrefixMatcher<'a> {
    map: HashMap<&'a [u8], u32>,
    distinct_lens_desc: Vec<u32>,
    max_len: u32,
    tail_mask: [u64; 4],
}

impl<'a> MultiPrefixMatcher<'a> {
    fn new(kept: &[&'a [u8]], tail_mask: [u64; 4]) -> Self {
        let mut map = HashMap::with_capacity(kept.len());
        let mut distinct_lens_desc: Vec<u32> = Vec::with_capacity(kept.len());
        let mut max_len = 0u32;
        for (i, &p) in kept.iter().enumerate() {
            let len: u32 = narrow(p.len());
            max_len = max_len.max(len);
            distinct_lens_desc.push(len);
            // 1-based ID so 0 stays reserved for empty/unmatched.
            map.insert(p, narrow(i + 1));
        }
        distinct_lens_desc.sort_unstable_by_key(|&l| Reverse(l));
        distinct_lens_desc.dedup();
        Self {
            map,
            distinct_lens_desc,
            max_len,
            tail_mask,
        }
    }

    #[inline]
    fn match_row(&self, row: &[u8]) -> Option<u32> {
        if self.distinct_lens_desc.len() <= DIRECT_LEN_PROBE_MAX {
            for &len in &self.distinct_lens_desc {
                let len = len as usize;
                if row.len() >= len
                    && let Some(&id) = self.map.get(&row[..len])
                {
                    return Some(id);
                }
            }
            return None;
        }
        let pos = backward_prefix_end(row, &self.tail_mask);
        if pos > 0
            && pos <= self.max_len as usize
            && let Some(&id) = self.map.get(&row[..pos])
        {
            return Some(id);
        }
        for &len in &self.distinct_lens_desc {
            let len = len as usize;
            if row.len() >= len
                && let Some(&id) = self.map.get(&row[..len])
            {
                return Some(id);
            }
        }
        None
    }
}

fn assign_multi_prefixes<'a, R: RowSource<'a>>(
    rows: &R,
    kept: &[&'a [u8]],
    tail_mask: &[u64; 4],
) -> Option<MultiPrefixAssignment<'a>> {
    let row_count = rows.len();
    let matcher = MultiPrefixMatcher::new(kept, *tail_mask);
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
