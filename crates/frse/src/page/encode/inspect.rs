//! Unified 64-row stratified block inspection (`Inspect`), Chao2 cardinality extrapolation, and
//! byte-budgeted sample telemetry feeding Stage 1 anchor selection and Stage 2 radix discovery.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{Hash, Hasher};

use super::wire_cost::{self, for_each_delta16_group_row_stripped, scale_bytes};
use crate::codecs::mini_block::MINI_BLOCK_ROWS;
use crate::codecs::radix::{RADIX64_DISTINCT_BYTES_MAX, RadixSample, RadixTelemetry};
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::page::layout::DELTA16_GROUP_SIZE;
use crate::util::bytes::{FastBytesBuildHasher, lcp_len};
use crate::util::input::{ROW_BATCH_SIZE, RowSource};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{f64_to_usize, narrow};

/// One sampled row slot `(is_valid, bytes)` (NULL slots carry `&[]`).
pub(super) type SampleSlot<'a> = (bool, &'a [u8]);

/// Rows per contiguous sample chunk: matches `MINI_BLOCK_ROWS`, `PACKED_GROUP_SIZE`, and
/// `4 * DELTA16_GROUP_SIZE` 1:1 on the wire.
pub(super) const CHUNK_ROWS: usize = 64;
/// Minimum stratified chunk count for `row_count > EXACT_SMALL_BLOCK_ROWS_MAX` (always even).
const CHUNKS_MIN: usize = 2;
/// Maximum stratified chunk count (`128 * 64 = 8192` rows, always even).
const CHUNKS_MAX: usize = 128;
/// Row-count threshold below which small blocks inspect every row (exact when `<= SAMPLE_BYTES_MAX`,
/// byte-capped tiled otherwise).
const EXACT_SMALL_BLOCK_ROWS_MAX: usize = 512;
/// Hard byte budget on `Inspect` (`128 KiB`, L2-resident).
const SAMPLE_BYTES_MAX: usize = 128 * 1024;
/// Row length above which `Inspect` hashes/compares `(len, head, mid, tail)` instead of scanning
/// the full payload (e.g. `10 MiB` blobs).
const LONG_ROW_HASH_THRESHOLD: usize = 1024;
/// Slice length read from each of `(head, mid, tail)` for long-row hashing
/// (`3 * 128 = 384 B <= TRAINING_SAMPLE_CHUNK_BYTES_MAX`).
const LONG_ROW_HASH_SLICE: usize = 128;
/// Golden-ratio 64-bit multiplier for deterministic within-stratum jitter.
pub(super) const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;

const _: () = assert!(
    CHUNK_ROWS == MINI_BLOCK_ROWS
        && CHUNK_ROWS == PACKED_GROUP_SIZE
        && CHUNK_ROWS.is_multiple_of(DELTA16_GROUP_SIZE)
);
const _: () = assert!(CHUNKS_MIN.is_multiple_of(2) && CHUNKS_MAX.is_multiple_of(2));
// Chunk ids, per-row chunk incidence counts, and length histograms are `u16`.
const _: () = assert!(CHUNKS_MAX <= u16::MAX as usize);
const _: () = assert!(CHUNK_ROWS * CHUNKS_MAX <= u16::MAX as usize);
const _: () = assert!(LONG_ROW_HASH_SLICE * 3 <= TRAINING_SAMPLE_CHUNK_BYTES_MAX);
const _: () = assert!(LONG_ROW_HASH_SLICE * 3 <= LONG_ROW_HASH_THRESHOLD);

/// Fused 64-row stratified block sample feeding anchor-frame MDL selection and `Direct` radix
/// discovery in a single pass, preserving NULL-aligned `(bool, &[u8])` chunks end-to-end.
pub(super) struct AnchorSample<'a> {
    pub(super) radix: RadixSample<'a>,
    /// NULL-aligned sampled slots (`(is_valid, bytes)`) in 64-row chunk order.
    pub(super) sample_slots: Vec<SampleSlot<'a>>,
    /// Rows in the sampled block, including NULL rows.
    block_row_count: u32,
    /// Valid (non-null) rows in the sampled block.
    block_valid_count: u32,
    /// Exact total uncompressed byte volume of the block when known in `O(1)`.
    exact_total_raw_bytes: Option<u32>,
    /// Number of sampled rows (including NULL slots).
    pub(super) sampled_slots: u32,
    /// Number of valid (non-null) rows inside `sample_slots` (before any `radix` backfill); the
    /// row count `unique_rows` is drawn from. Not `radix.rows.len()`, which the backfill changes.
    pub(super) sampled_valid_count: u32,
    /// Per-slot byte lengths (0 for NULL slots) for accurate `row_out_offsets` MDL estimation.
    pub(super) slot_lens: Vec<u32>,
    pub(super) sampled_bytes: u32,
    pub(super) chunk_count: u32,
    /// Total 64-row groups in the population `sample_slots` was drawn from (`nonzero_groups` when
    /// bitmap-guided on sparse-NULL blocks, else `row_count.div_ceil(CHUNK_ROWS)`).
    population_chunks: u32,
    pub(super) constant_chunks: u32,
    /// Per-non-constant sampled chunk exception rate (fraction of rows differing from chunk mode)
    /// used to estimate `MiniBlockIds::Sparse` wire savings in MDL pre-filtering.
    pub(super) chunk_exception_rates: Vec<f32>,
    /// Distinct non-null sample rows in deterministic first-seen order (never iterated from
    /// `HashMap`).
    pub(super) unique_rows: Vec<&'a [u8]>,
    pub(super) unique_bytes: u32,
    /// Incidence counts across sampled chunks (Chao2 / Shen-Chao-Lin species accumulation).
    singleton_count: u32,
    doubleton_count: u32,
    singleton_bytes: u32,
    /// Candidate constant prefix (exact LCP across all non-empty valid sampled rows).
    pub(super) sample_const_prefix: &'a [u8],
    /// Length of `sample_const_prefix` when it clears the standard wire break-even threshold
    /// (`cp.len() >= 2 && est_nonempty * cp.len() > 4 + cp.len() + 16`), else `0`.
    pub(super) standard_cp_len: u32,
    /// Number of non-empty valid rows seen in the sample.
    pub(super) sampled_nonempty_count: u32,
    /// First-order Shannon entropy `H_0` (bits/byte) over post-`standard_cp_len` body bytes.
    pub(super) body_entropy_bits: f64,
    /// Distinct byte values observed in the post-`standard_cp_len` body byte histogram.
    pub(super) body_distinct_bytes: u32,
    /// Total post-`standard_cp_len` body bytes across valid sampled rows.
    pub(super) sampled_body_bytes: u32,
    /// Valid sampled rows with non-empty post-`standard_cp_len` body (`row.len() > standard_cp_len`).
    pub(super) sampled_nonempty_body_rows: u32,
    /// Exact post-`standard_cp_len` `Delta16` prefix bytes stripped across sampled 16-row groups.
    pub(super) delta16_saved_bytes: u32,
    /// Exact post-`standard_cp_len` `Delta16` suffix bytes remaining (`sampled_body_bytes - delta16_saved_bytes`).
    pub(super) delta16_body_bytes: u32,
    /// Valid sampled rows with `row.len() > standard_cp_len` whose post-`Delta16` suffix is empty
    /// (exact repeats of the previous non-empty row in the same 16-row group).
    pub(super) delta16_zero_suffix_rows: u32,
    /// Valid sampled rows with `plen > 0 && suffix_len > 0` (rows cut mid-string by `Delta16`,
    /// excluding group leaders and exact-duplicate zero-suffix rows).
    pub(super) delta16_split_rows: u32,
    /// Full-block scaled `IndexedPackedU32` wire bytes for post-`standard_cp_len` `Delta16`
    /// `prefix_lens`.
    pub(super) delta16_plen_wire_scaled: u64,
}

impl AnchorSample<'_> {
    /// True iff `tail_distinct_bytes()` admits a 4-bit or 6-bit Radix encoding (including PFOR
    /// exceptions when `valid_count >= PFOR_ROWS_DIVISOR`).
    #[inline]
    #[must_use]
    pub(super) fn tail_admits_radix(&self) -> bool {
        self.radix.tail_admits_radix(self.valid_count())
    }
    /// Rows in the sampled block, including NULL rows.
    pub(super) fn row_count(&self) -> usize {
        self.block_row_count as usize
    }

    /// Valid (non-null) rows in the sampled block.
    pub(super) fn valid_count(&self) -> usize {
        self.block_valid_count as usize
    }

    pub(super) fn has_nulls(&self) -> bool {
        self.block_valid_count < self.block_row_count
    }

    /// Number of 64-row groups in the sampled population (`nonzero_groups` when bitmap-guided on
    /// sparse-NULL blocks, else `row_count.div_ceil(CHUNK_ROWS)`).
    pub(super) fn active_group_count(&self) -> usize {
        (self.population_chunks as usize).min(self.row_count().div_ceil(CHUNK_ROWS))
    }

    /// Active valid-bearing 64-row groups for `target_row_count` (preserving sparse-NULL group
    /// counts when estimating the sampled block itself).
    #[inline]
    pub(super) fn active_groups_for(&self, target_row_count: usize) -> usize {
        if target_row_count == self.row_count() {
            self.active_group_count()
        } else {
            target_row_count.div_ceil(CHUNK_ROWS)
        }
    }

    /// Total row slots covered by active (valid-bearing) 64-row groups.
    pub(super) fn active_slot_count(&self) -> usize {
        self.active_group_count()
            .saturating_mul(CHUNK_ROWS)
            .min(self.row_count())
    }

    /// Estimated total uncompressed byte volume of the sampled block (exact when `RowSource`
    /// reports `total_raw_bytes` or the full block was inspected).
    pub(super) fn estimated_total_raw_bytes(&self) -> usize {
        if let Some(exact) = self.exact_total_raw_bytes {
            return exact as usize;
        }
        if self.sampled_valid_count == 0 {
            return 0;
        }
        let scale_valid = (self.block_valid_count as f64) / (self.sampled_valid_count as f64);
        scale_bytes(self.sampled_bytes as usize, scale_valid)
    }

    /// True iff `Inspect` visited every row of the block and knows the exact total raw byte count.
    #[inline]
    pub(super) fn is_full_block(&self) -> bool {
        (self.sampled_slots as usize) >= self.row_count() && self.exact_total_raw_bytes.is_some()
    }

    /// Estimated non-empty valid rows across the full block.
    #[inline]
    pub(super) fn estimated_nonempty_rows(&self) -> usize {
        scale_valid_count(
            self.sampled_nonempty_count,
            self.sampled_valid_count,
            self.valid_count(),
        )
    }

    /// Estimated valid rows with non-empty post-`standard_cp_len` body across the full block.
    #[inline]
    pub(super) fn estimated_nonempty_body_rows(&self) -> usize {
        scale_valid_count(
            self.sampled_nonempty_body_rows,
            self.sampled_valid_count,
            self.valid_count(),
        )
    }

    /// Estimated full-block `[4] ROW_LENS` (`IndexedPackedU32`) wire length.
    #[inline]
    pub(super) fn estimated_row_lens_wire(&self) -> usize {
        wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &self.slot_lens,
            self.row_count(),
            self.has_nulls(),
            self.active_group_count(),
        )
    }

    /// Estimated `MiniBlockIds` wire length for `target_row_count` rows and `distinct_estimate`
    /// IDs given sampled constant-chunk and Boyer-Moore sparse exception rates.
    pub(super) fn estimate_mini_block_ids_wire_for(
        &self,
        target_row_count: usize,
        distinct_estimate: usize,
        constant_chunks: u32,
        sampled_chunks: u32,
        exception_rates: &[f32],
    ) -> usize {
        let total_groups = target_row_count.div_ceil(CHUNK_ROWS);
        let active_groups = self.active_groups_for(target_row_count);
        let inactive_groups = total_groups - active_groups;
        let sampled_const_frac = f64::from(constant_chunks) / f64::from(sampled_chunks.max(1));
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
        wire_cost::estimate_mini_block_ids_wire(
            target_row_count,
            bit_width,
            constant_fraction,
            exception_rates,
        )
    }

    /// Estimated full-block `MiniBlockIds` wire length using sampled 64-row constant runs and
    /// Boyer-Moore sparse exception rates (capturing sorted runs and clustered NULLs).
    pub(super) fn estimate_whole_dict_ids_wire(&self, distinct_estimate: usize) -> usize {
        self.estimate_mini_block_ids_wire_for(
            self.row_count(),
            distinct_estimate,
            self.constant_chunks,
            self.chunk_count,
            &self.chunk_exception_rates,
        )
    }

    /// Estimated `IndexedPackedU32` `ROW_LENS` wire length for `WholeDictionary`'s embedded
    /// `dict_page` scaled to `est_distinct` unique entries.
    pub(super) fn estimate_unique_row_lens_wire(&self, est_distinct: usize) -> usize {
        let lens: Vec<u32> = self.unique_rows.iter().map(|r| narrow(r.len())).collect();
        wire_cost::estimate_indexed_packed_u32_slice_scaled(&lens, est_distinct)
    }

    /// Extrapolate full-block distinct value count and unique byte volume from chunk incidence
    /// counts using Chao2 + Shen-Chao-Lin (2004) species accumulation.
    ///
    /// Exact (`observed_unique`, `unique_bytes`) whenever the whole block was sampled
    /// (`sampled_slots == row_count`), immune to local sorted-run clustering (tracks cross-chunk
    /// incidence rather than raw row multiplicity), and naturally scales linearly when zero
    /// cross-chunk repeats exist (`doubleton_count == 0`).
    pub(super) fn extrapolate_whole_dictionary_cardinality(&self) -> (usize, usize) {
        let row_count = self.row_count();
        let valid_count = self.valid_count();
        let observed_unique = self.unique_rows.len();
        if self.sampled_slots as usize >= row_count
            || self.singleton_count == 0
            || self.chunk_count >= self.population_chunks
        {
            return (observed_unique, self.unique_bytes as usize);
        }

        let distinct_max = valid_count.max(observed_unique);
        let sampled_chunks = self.chunk_count as f64;
        let total_chunks = self.population_chunks as f64;
        let remaining_chunks = (total_chunks - sampled_chunks).max(0.0);
        let singletons = self.singleton_count as f64;
        let doubletons = self.doubleton_count as f64;

        let new_estimate = if self.doubleton_count == 0 {
            // Zero cross-chunk repeats (e.g. sorted or all-unique column): linear growth per chunk.
            (singletons / sampled_chunks) * remaining_chunks
        } else {
            // Do not clamp `unseen_upper_bound` to `distinct_max - observed_unique` before
            // computing `discovery_prob`: doing so forces `(1 - p)^remaining_chunks -> 1/e` on
            // high-cardinality blocks and artificially caps the estimate near `63.2% * N`. The
            // final sum is clamped to `distinct_max` below.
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
        let clamped_new = (distinct_estimate - observed_unique) as f64;
        let singleton_len_average = (self.singleton_bytes as f64) / singletons;
        let raw_est_ub = self.unique_bytes as usize
            + f64_to_usize((clamped_new * singleton_len_average).round());
        let unique_bytes_estimate = if let Some(exact_raw) = self.exact_total_raw_bytes {
            if self.sampled_bytes > 0 && self.sampled_valid_count > 0 {
                let sample_proj_raw = (self.sampled_bytes as f64) * (valid_count as f64)
                    / (self.sampled_valid_count as f64);
                let ret = (raw_est_ub as f64 / sample_proj_raw).clamp(0.0, 1.0);
                f64_to_usize(
                    ((exact_raw as f64) * ret)
                        .round()
                        .clamp(self.unique_bytes as f64, exact_raw as f64),
                )
            } else {
                raw_est_ub.min(exact_raw as usize)
            }
        } else {
            raw_est_ub
        };
        (distinct_estimate, unique_bytes_estimate)
    }
}

impl<'a> AnchorSample<'a> {
    /// Unified `Inspect` pass: collects full-block exact samples for small blocks
    /// (`N <= 512 && raw <= 128 KiB`), byte-capped tiled samples for small long-row blocks, or
    /// smooth `sqrt(N)` jittered 64-row stratified chunks (with bitmap-guided sparse-NULL
    /// discovery when `valid_count * 2 < N`).
    pub(super) fn collect(rows: &dyn RowSource<'a>) -> Self {
        let SampledChunks {
            slots: sample_slots,
            radix_rows,
            population_chunks,
            exact_total_raw_bytes,
        } = collect_aligned_chunks(rows);

        let sampled_valid_count = radix_rows.len();
        let slot_lens: Vec<u32> = sample_slots
            .iter()
            .map(|&(valid, row)| if valid { narrow(row.len()) } else { 0 })
            .collect();
        let chunk_count = sample_slots.len().div_ceil(CHUNK_ROWS);
        let (tally, incidence) =
            tally_sample_chunks(&sample_slots, sampled_valid_count, chunk_count);

        let valid_count = rows.len() - rows.null_count();
        let radix = build_radix_sample(rows, radix_rows, &tally.telemetry, valid_count);
        let sample_const_prefix = tally.const_prefix.unwrap_or(&[]);
        let standard_cp_len = resolve_standard_cp_len(
            sample_const_prefix,
            tally.nonempty_count,
            sampled_valid_count,
            valid_count,
        );
        let active_groups = (population_chunks as usize).min(rows.len().div_ceil(CHUNK_ROWS));
        let post = compute_post_prefix_stats(
            &sample_slots,
            standard_cp_len,
            rows.len(),
            valid_count < rows.len(),
            active_groups,
        );

        Self {
            radix,
            sampled_slots: narrow(sample_slots.len()),
            sample_slots,
            block_row_count: narrow(rows.len()),
            block_valid_count: narrow(valid_count),
            exact_total_raw_bytes,
            sampled_valid_count: narrow(sampled_valid_count),
            slot_lens,
            sampled_bytes: tally.sampled_bytes,
            chunk_count: narrow(chunk_count),
            population_chunks,
            constant_chunks: tally.constant_chunks,
            chunk_exception_rates: tally.chunk_exception_rates,
            unique_rows: tally.unique_rows,
            unique_bytes: tally.unique_bytes,
            singleton_count: incidence.singleton_count,
            doubleton_count: incidence.doubleton_count,
            singleton_bytes: incidence.singleton_bytes,
            sample_const_prefix,
            standard_cp_len: narrow(standard_cp_len),
            sampled_nonempty_count: tally.nonempty_count,
            body_entropy_bits: post.body_entropy_bits,
            body_distinct_bytes: post.body_distinct_bytes,
            sampled_body_bytes: post.sampled_body_bytes,
            sampled_nonempty_body_rows: post.sampled_nonempty_body_rows,
            delta16_saved_bytes: post.delta16_saved_bytes,
            delta16_body_bytes: post.delta16_body_bytes,
            delta16_zero_suffix_rows: post.delta16_zero_suffix_rows,
            delta16_split_rows: post.delta16_split_rows,
            delta16_plen_wire_scaled: post.delta16_plen_wire_scaled,
        }
    }
}

#[inline]
fn scale_valid_count(sampled_count: u32, sampled_valid: u32, block_valid: usize) -> usize {
    if sampled_valid == 0 {
        return 0;
    }
    f64_to_usize(((sampled_count as f64) * (block_valid as f64) / (sampled_valid as f64)).round())
        .min(block_valid)
}

/// Post-`standard_cp_len` body byte entropy and `Delta16` telemetry accumulated in a single pass
/// over the already-sampled L2-resident `sample_slots`.
struct PostPrefixStats {
    body_entropy_bits: f64,
    body_distinct_bytes: u32,
    sampled_body_bytes: u32,
    sampled_nonempty_body_rows: u32,
    delta16_saved_bytes: u32,
    delta16_body_bytes: u32,
    delta16_zero_suffix_rows: u32,
    delta16_split_rows: u32,
    delta16_plen_wire_scaled: u64,
}

#[inline]
fn shannon_entropy_bits(byte_counts: &[u32; 256], hist_total: usize) -> (f64, u32) {
    if hist_total == 0 {
        return (0.0, 0);
    }
    let inv_total = 1.0 / (hist_total as f64);
    let mut distinct = 0u32;
    let mut entropy = 0.0f64;
    for &count in byte_counts {
        if count > 0 {
            distinct += 1;
            let p = f64::from(count) * inv_total;
            entropy -= p * p.log2();
        }
    }
    (entropy, distinct)
}

fn compute_post_prefix_stats(
    sample_slots: &[SampleSlot<'_>],
    cp_len: usize,
    row_count: usize,
    has_nulls: bool,
    active_groups: usize,
) -> PostPrefixStats {
    let mut byte_counts = [0u32; 256];
    let mut hist_total = 0usize;
    let mut sampled_body_bytes = 0u32;
    let mut sampled_nonempty_body_rows = 0u32;
    let mut delta16_saved_bytes = 0u32;
    let mut delta16_body_bytes = 0u32;
    let mut delta16_zero_suffix_rows = 0u32;
    let mut delta16_split_rows = 0u32;
    let mut d16_plens = Vec::with_capacity(sample_slots.len());

    for group in sample_slots.chunks(DELTA16_GROUP_SIZE) {
        for_each_delta16_group_row_stripped(
            group.len(),
            cp_len,
            |i| group[i].0.then_some(group[i].1),
            |_, row_opt, plen| {
                d16_plens.push(narrow(plen));
                let Some(row) = row_opt else {
                    return;
                };
                if row.len() <= cp_len {
                    return;
                }
                let body = &row[cp_len..];
                let suffix_len = body.len() - plen;
                sampled_body_bytes += narrow::<u32, _>(body.len());
                sampled_nonempty_body_rows += 1;
                delta16_saved_bytes += narrow::<u32, _>(plen);
                delta16_body_bytes += narrow::<u32, _>(suffix_len);
                delta16_zero_suffix_rows += u32::from(suffix_len == 0);
                delta16_split_rows += u32::from(plen > 0 && suffix_len > 0);
                if hist_total < SAMPLE_BYTES_MAX {
                    let take = body
                        .len()
                        .min(TRAINING_SAMPLE_CHUNK_BYTES_MAX)
                        .min(SAMPLE_BYTES_MAX - hist_total);
                    for &b in &body[..take] {
                        byte_counts[usize::from(b)] += 1;
                    }
                    hist_total += take;
                }
            },
        );
    }

    let (body_entropy_bits, body_distinct_bytes) = shannon_entropy_bits(&byte_counts, hist_total);
    let delta16_plen_wire_scaled = if delta16_saved_bytes > 0 {
        wire_cost::estimate_indexed_packed_u32_slice_scaled_with_nulls(
            &d16_plens,
            row_count,
            has_nulls,
            active_groups,
        ) as u64
    } else {
        0
    };

    PostPrefixStats {
        body_entropy_bits,
        body_distinct_bytes,
        sampled_body_bytes,
        sampled_nonempty_body_rows,
        delta16_saved_bytes,
        delta16_body_bytes,
        delta16_zero_suffix_rows,
        delta16_split_rows,
        delta16_plen_wire_scaled,
    }
}

#[inline]
fn resolve_standard_cp_len(
    sample_const_prefix: &[u8],
    sampled_nonempty_count: u32,
    sampled_valid_count: usize,
    valid_count: usize,
) -> usize {
    let est_nonempty = scale_valid_count(
        sampled_nonempty_count,
        narrow(sampled_valid_count),
        valid_count,
    );
    let cp = sample_const_prefix.len();
    if cp >= 2 && est_nonempty.saturating_mul(cp) > 4 + cp + 16 {
        cp
    } else {
        0
    }
}

fn build_radix_sample<'a>(
    rows: &dyn RowSource<'a>,
    radix_rows: Vec<&'a [u8]>,
    telemetry: &RadixTelemetry,
    valid_count: usize,
) -> RadixSample<'a> {
    if rows.has_nulls() && radix_rows.len() < valid_count.min(64) {
        RadixSample::from_source(rows)
    } else {
        RadixSample::from_telemetry(
            radix_rows,
            telemetry.byte_mask,
            telemetry.tail_byte_mask,
            telemetry.length_histogram,
        )
    }
}

fn tally_sample_chunks<'a>(
    sample_slots: &[SampleSlot<'a>],
    sampled_valid_count: usize,
    chunk_count: usize,
) -> (AnchorSampleTally<'a>, ChunkIncidence) {
    let mut tally = AnchorSampleTally::new(sampled_valid_count, chunk_count);
    for (chunk_index, chunk) in sample_slots.chunks(CHUNK_ROWS).enumerate() {
        tally.add_chunk(chunk, narrow(chunk_index));
    }
    let incidence = tally.incidence();
    assert!(
        tally.unique_rows.len() <= sampled_valid_count,
        "distinct rows are drawn from the valid sample rows"
    );
    (tally, incidence)
}

/// Rows sampled by [`collect_aligned_chunks`].
struct SampledChunks<'a> {
    /// Every sampled row as `(is_valid, bytes)`; NULL rows carry empty bytes. The sampled chunks
    /// are `slots.chunks(CHUNK_ROWS)`: every chunk but the last holds exactly `CHUNK_ROWS` rows.
    slots: Vec<SampleSlot<'a>>,
    /// The valid rows of `slots`, in order.
    radix_rows: Vec<&'a [u8]>,
    /// Total 64-row groups in the population `slots` was drawn from (`nonzero_groups` when
    /// bitmap-guided on sparse-NULL blocks, else `row_count.div_ceil(CHUNK_ROWS)`).
    population_chunks: u32,
    /// Exact total raw bytes of the block when known in `O(1)`.
    exact_total_raw_bytes: Option<u32>,
}

/// Integer `ceil(sqrt(n))`.
#[inline]
fn isqrt_ceil(n: usize) -> usize {
    let root = n.isqrt();
    if root * root < n { root + 1 } else { root }
}

/// Clamp `value` into `[lo, hi]` and round down to an even integer (preserving `>= lo`).
#[inline]
fn even_clamp(value: usize, lo: usize, hi: usize) -> usize {
    assert!(
        lo.is_multiple_of(2),
        "even_clamp requires an even lower bound"
    );
    let hi_even = (hi & !1).max(lo);
    value.clamp(lo, hi_even) & !1
}

/// Smooth `sqrt(N)` chunk count capped to keep full 64-row chunks within [`SAMPLE_BYTES_MAX`].
pub(super) fn smooth_chunk_count(
    row_count: usize,
    valid_count: usize,
    total_raw_bytes: usize,
) -> usize {
    let avg_len = total_raw_bytes
        .div_ceil(valid_count.max(1))
        .clamp(1, TRAINING_SAMPLE_CHUNK_BYTES_MAX);
    // When bitmap-guided (`valid_count * 2 < row_count`), sampling draws from valid-bearing
    // 64-row groups rather than all `row_count / 64` groups, so scale `sqrt` by `valid_count`
    // to avoid over-sampling sparse-NULL blocks while keeping `total_groups` as the block cap.
    let effective_rows = if valid_count * 2 < row_count {
        valid_count
    } else {
        row_count
    };
    // Floor at `8` chunks (512 rows) before applying `budget_chunks` so sampling is continuous
    // across `EXACT_SMALL_BLOCK_ROWS_MAX = 512` (no 4x drop at 512 -> 513), while `budget_chunks`
    // still scales smoothly down to `CHUNKS_MIN = 2` on long rows.
    let sqrt_chunks = isqrt_ceil(effective_rows)
        .div_ceil(16)
        .max(EXACT_SMALL_BLOCK_ROWS_MAX / CHUNK_ROWS);
    let budget_chunks = SAMPLE_BYTES_MAX / (CHUNK_ROWS * avg_len);
    let total_groups = row_count / CHUNK_ROWS;
    even_clamp(
        sqrt_chunks.min(budget_chunks),
        CHUNKS_MIN,
        CHUNKS_MAX.min(total_groups),
    )
}

/// Deterministic starting row of stratified chunk `k` (`0..c_eff`) in a block of `row_count` rows.
#[inline]
pub(super) fn stratified_chunk_start(row_count: usize, c_eff: usize, k: usize) -> usize {
    let total_groups = row_count / CHUNK_ROWS;
    assert!(
        c_eff > 0 && c_eff <= total_groups && k < c_eff,
        "stratified chunk index and count must be in bounds"
    );
    let lo = (k * total_groups) / c_eff;
    let hi = ((k + 1) * total_groups) / c_eff;
    let width = hi - lo;
    let jitter = (((k as u64).wrapping_mul(GOLDEN_RATIO_64) >> 32) as usize) % width;
    (lo + jitter) * CHUNK_ROWS
}

/// Exact or `O(1)`-probed total uncompressed byte length of `rows`.
fn resolve_total_raw_bytes<'a>(rows: &dyn RowSource<'a>) -> (usize, Option<u32>) {
    if let Some(exact) = rows.total_raw_bytes() {
        return (exact as usize, Some(exact));
    }
    let n = rows.len();
    if n <= EXACT_SMALL_BLOCK_ROWS_MAX {
        let mut sum = 0usize;
        for idx in 0..n {
            if let Some(row) = rows.row_opt(idx) {
                sum += row.len();
            }
        }
        return (sum, Some(narrow(sum)));
    }
    let probes = 16usize;
    let mut valid = 0usize;
    let mut bytes = 0usize;
    for k in 0..probes {
        let idx = (k * (n - 1)) / (probes - 1);
        if let Some(row) = rows.row_opt(idx) {
            valid += 1;
            bytes += row.len();
        }
    }
    let valid_count = n - rows.null_count();
    let avg = bytes.checked_div(valid).unwrap_or(0);
    (avg.saturating_mul(valid_count), None)
}

impl<'a> SampledChunks<'a> {
    fn with_capacity(
        cap: usize,
        population_chunks: usize,
        exact_total_raw_bytes: Option<u32>,
    ) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
            radix_rows: Vec::with_capacity(cap),
            population_chunks: narrow(population_chunks),
            exact_total_raw_bytes,
        }
    }

    #[inline]
    fn push_range(&mut self, rows: &dyn RowSource<'a>, start: usize, end: usize) -> bool {
        let mut has_valid = false;
        let mut batch = [None; ROW_BATCH_SIZE];
        let mut pos = start;
        while pos < end {
            let chunk_len = (end - pos).min(ROW_BATCH_SIZE);
            let filled = rows.fill_batch(pos, &mut batch[..chunk_len]);
            for &row_opt in &batch[..filled] {
                if let Some(row) = row_opt {
                    has_valid = true;
                    self.slots.push((true, row));
                    self.radix_rows.push(row);
                } else {
                    self.slots.push((false, &[]));
                }
            }
            pos += filled;
        }
        has_valid
    }
}

/// Classify one non-empty chunk via Boyer-Moore majority vote: increments `*constant_chunks`
/// when every element equals the first, otherwise pushes the fraction differing from the
/// majority candidate into `exception_rates`.
pub(super) fn record_chunk_majority<T: Copy + Eq>(
    keys: impl ExactSizeIterator<Item = T> + Clone,
    constant_chunks: &mut u32,
    exception_rates: &mut Vec<f32>,
) {
    let len = keys.len();
    assert!(len > 0, "sampled chunk must be non-empty");
    let mut iter = keys.clone();
    let first = iter.next().expect("checked non-empty");
    let mut all_same = true;
    let mut majority = first;
    let mut balance = 1i32;
    for key in iter {
        if key != first {
            all_same = false;
        }
        if balance == 0 {
            majority = key;
            balance = 1;
        } else if key == majority {
            balance += 1;
        } else {
            balance -= 1;
        }
    }
    if all_same {
        *constant_chunks += 1;
    } else {
        let exc = keys.filter(|&k| k != majority).count();
        exception_rates.push((exc as f32) / (len as f32));
    }
}

#[inline]
fn group_has_valid<'a>(rows: &dyn RowSource<'a>, bitmap: Option<&[u8]>, group_idx: usize) -> bool {
    if bitmap.is_some() {
        return crate::util::bitmap::validity_word(bitmap, group_idx, rows.len()) != 0;
    }
    let start = group_idx * CHUNK_ROWS;
    (start..start + CHUNK_ROWS).any(|i| rows.row_opt(i).is_some())
}

/// Bitmap-guided sparse-NULL discovery: selects `min(c_eff, nonzero_groups)` uniformly across
/// valid-bearing 64-row mini-blocks so 99.9% clustered NULLs still hit 100% valid-bearing strata.
fn collect_bitmap_guided_chunks<'a>(
    rows: &dyn RowSource<'a>,
    c_eff: usize,
    exact_total_raw_bytes: Option<u32>,
) -> SampledChunks<'a> {
    let row_count = rows.len();
    let total_groups = row_count / CHUNK_ROWS;
    let bitmap = rows.validity_bitmap();
    let nonzero_groups = (0..total_groups)
        .filter(|&g| group_has_valid(rows, bitmap, g))
        .count();
    if nonzero_groups == 0 {
        // Every valid row lies in the final partial `< 64`-row tail.
        let tail_start = total_groups * CHUNK_ROWS;
        let mut out =
            SampledChunks::with_capacity(row_count - tail_start, 1, exact_total_raw_bytes);
        out.push_range(rows, tail_start, row_count);
        return out;
    }
    let k_target = c_eff.min(nonzero_groups);
    let mut out =
        SampledChunks::with_capacity(k_target * CHUNK_ROWS, nonzero_groups, exact_total_raw_bytes);
    let mut seen_nonzero = 0usize;
    let mut picked = 0usize;
    let mut next_pick = 0usize;
    for g in 0..total_groups {
        if !group_has_valid(rows, bitmap, g) {
            continue;
        }
        if seen_nonzero == next_pick {
            let start = g * CHUNK_ROWS;
            out.push_range(rows, start, start + CHUNK_ROWS);
            picked += 1;
            if picked >= k_target {
                break;
            }
            next_pick = (picked * nonzero_groups) / k_target;
        }
        seen_nonzero += 1;
    }
    out
}

/// Collect unified `Inspect` chunks aligned to `CHUNK_ROWS = 64`:
/// - `N <= 512 && raw <= 128 KiB`: full-block exact.
/// - `N <= 512 && raw > 128 KiB`: byte-capped small-block tiled inspect.
/// - `N > 512`: smooth `sqrt(N)` jittered 64-row strata, switching to bitmap-guided sparse-NULL
///   discovery when `valid_count * 2 < N` or the blind pass hits `< c_eff / 2` valid-bearing strata.
fn collect_aligned_chunks<'a>(rows: &dyn RowSource<'a>) -> SampledChunks<'a> {
    let row_count = rows.len();
    let valid_count = row_count - rows.null_count();
    let (total_raw_bytes, exact_total_raw_bytes) = resolve_total_raw_bytes(rows);
    let full_groups = row_count.div_ceil(CHUNK_ROWS);

    if row_count <= EXACT_SMALL_BLOCK_ROWS_MAX {
        let max_tiled_rows = SAMPLE_BYTES_MAX / TRAINING_SAMPLE_CHUNK_BYTES_MAX;
        if total_raw_bytes <= SAMPLE_BYTES_MAX || row_count <= max_tiled_rows {
            let mut out =
                SampledChunks::with_capacity(row_count, full_groups, exact_total_raw_bytes);
            out.push_range(rows, 0, row_count);
            return out;
        }
        let chunks_to_take = max_tiled_rows / CHUNK_ROWS;
        if rows.has_nulls() {
            return collect_bitmap_guided_chunks(rows, chunks_to_take, exact_total_raw_bytes);
        }
        let total_groups = row_count / CHUNK_ROWS;
        let mut out = SampledChunks::with_capacity(
            chunks_to_take * CHUNK_ROWS,
            full_groups,
            exact_total_raw_bytes,
        );
        for k in 0..chunks_to_take {
            let start = ((k * total_groups) / chunks_to_take) * CHUNK_ROWS;
            out.push_range(rows, start, start + CHUNK_ROWS);
        }
        return out;
    }
    if valid_count == 0 {
        let mut out = SampledChunks::with_capacity(CHUNK_ROWS, full_groups, exact_total_raw_bytes);
        out.push_range(rows, 0, CHUNK_ROWS);
        return out;
    }

    let c_eff = smooth_chunk_count(row_count, valid_count, total_raw_bytes);
    if valid_count * 2 < row_count {
        return collect_bitmap_guided_chunks(rows, c_eff, exact_total_raw_bytes);
    }

    let mut out = SampledChunks::with_capacity(
        c_eff * CHUNK_ROWS,
        row_count / CHUNK_ROWS,
        exact_total_raw_bytes,
    );
    let mut valid_bearing_chunks = 0usize;
    for k in 0..c_eff {
        let start = stratified_chunk_start(row_count, c_eff, k);
        if out.push_range(rows, start, start + CHUNK_ROWS) {
            valid_bearing_chunks += 1;
        }
    }
    if rows.has_nulls() && valid_bearing_chunks * 2 < c_eff {
        return collect_bitmap_guided_chunks(rows, c_eff, exact_total_raw_bytes);
    }
    assert!(
        !out.slots.is_empty(),
        "encode_source encodes empty blocks before sampling, so there is at least one row"
    );
    out
}

/// Hash/equality key for `Inspect` cardinality estimation: exact for rows `<= 1 KiB`, and
/// `O(1)` `(len, head, mid, tail)` (`<= 384 B`) for multi-KiB/MiB blobs so `Inspect` never hashes
/// 10 MiB payloads.
#[derive(Clone, Copy)]
struct SampleRowKey<'a>(&'a [u8]);

impl SampleRowKey<'_> {
    #[inline]
    fn long_slices(&self) -> (usize, &[u8], &[u8], &[u8]) {
        let len = self.0.len();
        let mid = (len - LONG_ROW_HASH_SLICE) / 2;
        (
            len,
            &self.0[..LONG_ROW_HASH_SLICE],
            &self.0[mid..mid + LONG_ROW_HASH_SLICE],
            &self.0[len - LONG_ROW_HASH_SLICE..],
        )
    }
}

impl PartialEq for SampleRowKey<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.0.len() != other.0.len() {
            return false;
        }
        if self.0.len() <= LONG_ROW_HASH_THRESHOLD {
            self.0 == other.0
        } else {
            self.long_slices() == other.long_slices()
        }
    }
}

impl Eq for SampleRowKey<'_> {}

impl Hash for SampleRowKey<'_> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.0.len() <= LONG_ROW_HASH_THRESHOLD {
            self.0.hash(state);
        } else {
            let (len, head, mid, tail) = self.long_slices();
            len.hash(state);
            head.hash(state);
            mid.hash(state);
            tail.hash(state);
        }
    }
}

/// Running statistics [`AnchorSample::collect`] accumulates chunk by chunk.
///
/// Byte totals fit `u32`: they sum distinct rows of one block, which holds at most
/// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX) bytes.
struct AnchorSampleTally<'a> {
    telemetry: RadixTelemetry,
    sampled_bytes: u32,
    /// Distinct row -> (last chunk id, chunk incidence count). Uses [`FastBytesBuildHasher`] and
    /// bounded `(len, head, mid, tail)` keys for rows `> 1 KiB`.
    unique_map: HashMap<SampleRowKey<'a>, (u16, u16), FastBytesBuildHasher>,
    /// Distinct rows in first-seen order (never iterated from `unique_map`).
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    incidence: ChunkIncidence,
    constant_chunks: u32,
    chunk_exception_rates: Vec<f32>,
    const_prefix: Option<&'a [u8]>,
    nonempty_count: u32,
}

/// Chunk-incidence counts of the distinct sample rows (Chao2 inputs).
#[derive(Clone, Copy)]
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
            telemetry: RadixTelemetry::new(),
            sampled_bytes: 0,
            unique_map: HashMap::with_capacity_and_hasher(valid_capacity, FastBytesBuildHasher),
            unique_rows: Vec::with_capacity(valid_capacity),
            unique_bytes: 0,
            incidence: ChunkIncidence {
                singleton_count: 0,
                doubleton_count: 0,
                singleton_bytes: 0,
            },
            constant_chunks: 0,
            chunk_exception_rates: Vec::with_capacity(chunk_capacity),
            const_prefix: None,
            nonempty_count: 0,
        }
    }

    /// Add one sampled chunk (`chunk_id` is its position among the sampled chunks).
    fn add_chunk(&mut self, chunk: &[SampleSlot<'a>], chunk_id: u16) {
        record_chunk_majority(
            chunk.iter().map(|&(_, row)| SampleRowKey(row)),
            &mut self.constant_chunks,
            &mut self.chunk_exception_rates,
        );
        for &(valid, row) in chunk {
            if valid {
                self.add_valid_row(row, chunk_id);
            }
        }
    }

    /// Add one valid row of chunk `chunk_id` to the byte, length, and distinct-row tallies.
    fn add_valid_row(&mut self, row: &'a [u8], chunk_id: u16) {
        let row_len: u32 = narrow(row.len());
        self.sampled_bytes += row_len;
        self.telemetry.record_row(
            row,
            TRAINING_SAMPLE_CHUNK_BYTES_MAX,
            RADIX64_DISTINCT_BYTES_MAX,
        );
        if !row.is_empty() {
            self.nonempty_count += 1;
            match self.const_prefix {
                None => self.const_prefix = Some(row),
                Some(cp) if !cp.is_empty() => {
                    let lcp = lcp_len(cp, row);
                    self.const_prefix = Some(&cp[..lcp]);
                }
                Some(_) => {}
            }
        }
        match self.unique_map.entry(SampleRowKey(row)) {
            Entry::Occupied(mut slot) => {
                let (last_chunk, count) = slot.get_mut();
                if *last_chunk != chunk_id {
                    *last_chunk = chunk_id;
                    *count += 1; // At most `CHUNKS_MAX` (128): cannot overflow `u16`.
                    if *count == 2 {
                        self.incidence.singleton_count -= 1;
                        self.incidence.singleton_bytes -= row_len;
                        self.incidence.doubleton_count += 1;
                    } else if *count == 3 {
                        self.incidence.doubleton_count -= 1;
                    }
                }
            }
            Entry::Vacant(slot) => {
                slot.insert((chunk_id, 1));
                self.unique_rows.push(row);
                self.unique_bytes += row_len;
                self.incidence.singleton_count += 1;
                self.incidence.singleton_bytes += row_len;
            }
        }
    }

    /// Count the distinct rows seen in exactly one and exactly two chunks.
    #[inline]
    fn incidence(&self) -> ChunkIncidence {
        self.incidence
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::input::SliceRows;

    #[test]
    fn chao2_high_cardinality_not_capped_at_one_minus_inv_e() {
        let row_count = 65_536usize;
        let mut h = GOLDEN_RATIO_64;
        let storage: Vec<[u8; 8]> = (0..row_count)
            .map(|_| {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let id = (h >> 32) % 250_000;
                id.to_le_bytes()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(<[u8; 8]>::as_slice).collect();
        let sample = AnchorSample::collect(&SliceRows::new(&refs, None).expect("rows"));
        assert_eq!(
            sample.chunk_count as usize,
            smooth_chunk_count(row_count, row_count, row_count * 8)
        );
        assert!(
            sample.doubleton_count > 0,
            "64-row stratified sample of 250k pool should observe at least one cross-chunk doubleton"
        );
        let (distinct_est, _) = sample.extrapolate_whole_dictionary_cardinality();
        assert!(
            distinct_est * 100 > row_count * 65,
            "expected >65% distinct estimate (above old 63.2% pre-clamp cap) for ~88% distinct column, got {distinct_est}/{row_count}"
        );
    }

    #[test]
    fn sparse_clustered_nulls_99_5_percent_discovers_valid_strata() {
        let row_count = 32_768usize;
        let valid_start = row_count - 160;
        let storage: Vec<Vec<u8>> = (0..row_count)
            .map(|i| {
                if i >= valid_start {
                    format!("https://sparse.example.com/item-{:04}", i - valid_start).into_bytes()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let mut validity = vec![0u8; row_count.div_ceil(8)];
        for i in valid_start..row_count {
            validity[i / 8] |= 1u8 << (i % 8);
        }
        let src = SliceRows::new(&refs, Some(&validity)).expect("rows");
        let sample = AnchorSample::collect(&src);

        assert!(
            sample.sampled_valid_count >= 128,
            "bitmap-guided inspect must discover valid strata in 99.5% clustered NULLs, got {}",
            sample.sampled_valid_count
        );
        assert!(
            sample
                .sample_slots
                .chunks(CHUNK_ROWS)
                .all(|chunk| chunk.iter().any(|&(valid, _)| valid)),
            "every sampled chunk in bitmap-guided mode must contain valid rows"
        );
    }

    #[test]
    fn ten_by_ten_mib_blobs_inspect_stays_bounded() {
        let blob_len = 10 * 1024 * 1024;
        let mut blob_a = vec![b'a'; blob_len];
        blob_a[0] = b'A';
        let mut blob_b = vec![b'a'; blob_len];
        blob_b[0] = b'B';
        let refs: Vec<&[u8]> = (0..10)
            .map(|i| {
                if i % 2 == 0 {
                    blob_a.as_slice()
                } else {
                    blob_b.as_slice()
                }
            })
            .collect();
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = AnchorSample::collect(&src);
        assert_eq!(sample.sampled_slots as usize, 10);
        assert_eq!(sample.unique_rows.len(), 2);
        assert_eq!(sample.estimated_total_raw_bytes(), 10 * blob_len);
    }

    #[test]
    fn extrapolate_whole_dictionary_unique_bytes_never_exceeds_exact_total_raw() {
        let row_count = 4_096usize;
        let owned: Vec<Vec<u8>> = (0..row_count)
            .map(|i| format!("unique-record-identifier-{i:06}-padding-xyz").into_bytes())
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("rows");
        let sample = AnchorSample::collect(&src);
        let (distinct_est, unique_bytes_est) = sample.extrapolate_whole_dictionary_cardinality();
        assert!(distinct_est <= sample.valid_count());
        assert!(
            unique_bytes_est <= sample.estimated_total_raw_bytes(),
            "unique_bytes_estimate ({unique_bytes_est}) exceeded exact total raw ({})",
            sample.estimated_total_raw_bytes()
        );
    }
}
