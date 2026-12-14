//! Unified 64-row stratified block inspection (`Inspect`), Chao2 cardinality extrapolation, and
//! byte-budgeted sample telemetry feeding Stage 1 anchor selection and Stage 2 radix discovery.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use super::anchor::for_each_delta16_group_row;
use crate::block::DELTA16_GROUP_SIZE;
use crate::codecs::mini_block::MINI_BLOCK_ROWS;
use crate::codecs::radix::{
    PFOR_ROWS_DIVISOR, RADIX64_DISTINCT_BYTES_MAX, RadixSample, RadixTelemetry,
};
use crate::config::TRAINING_SAMPLE_CHUNK_BYTES_MAX;
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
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
pub(in crate::block) struct AnchorSample<'a> {
    pub(in crate::block) radix: RadixSample<'a>,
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
    /// Exact `Delta16` telemetry over all aligned 16-row groups in the sample.
    pub(super) delta16_stripped_bytes: u32,
    pub(super) delta16_prefix_len_max: u32,
    /// Candidate constant prefix (exact LCP across all non-empty valid sampled rows).
    pub(in crate::block) sample_const_prefix: &'a [u8],
    /// Number of non-empty valid rows seen in the sample.
    pub(in crate::block) sampled_nonempty_count: u32,
}

impl AnchorSample<'_> {
    /// Distinct bytes across the last 8 bytes of non-empty sampled rows (prefix-invariant radix
    /// prefilter).
    #[inline]
    #[must_use]
    pub(in crate::block) fn tail_distinct_bytes(&self) -> u32 {
        self.radix.tail_distinct_bytes()
    }

    /// True iff `tail_distinct_bytes()` admits a 4-bit or 6-bit Radix encoding (including PFOR
    /// exceptions when `valid_count >= PFOR_ROWS_DIVISOR`).
    #[inline]
    #[must_use]
    pub(in crate::block) fn tail_admits_radix(&self) -> bool {
        let cap = if self.valid_count() < PFOR_ROWS_DIVISOR {
            64
        } else {
            RADIX64_DISTINCT_BYTES_MAX
        };
        self.tail_distinct_bytes() <= cap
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

    /// Total row slots covered by active (valid-bearing) 64-row groups.
    pub(super) fn active_slot_count(&self) -> usize {
        self.active_group_count()
            .saturating_mul(CHUNK_ROWS)
            .min(self.row_count())
    }

    /// Estimated total uncompressed byte volume of the sampled block (exact when `RowSource`
    /// reports `total_raw_bytes` or the full block was inspected).
    pub(in crate::block) fn estimated_total_raw_bytes(&self) -> usize {
        if let Some(exact) = self.exact_total_raw_bytes {
            return exact as usize;
        }
        if self.sampled_valid_count == 0 {
            return 0;
        }
        let scale_valid = (self.block_valid_count as f64) / (self.sampled_valid_count as f64);
        scale_bytes(self.sampled_bytes as usize, scale_valid)
    }
}

/// Unified `Inspect` pass: collects full-block exact samples for small blocks
/// (`N <= 512 && raw <= 128 KiB`), byte-capped tiled samples for small long-row blocks, or smooth
/// `sqrt(N)` jittered 64-row stratified chunks (with bitmap-guided sparse-NULL discovery when
/// `valid_count * 2 < N`).
pub(in crate::block) fn collect_anchor_sample<'a, R: RowSource<'a>>(rows: &R) -> AnchorSample<'a> {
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
    let mut tally = AnchorSampleTally::new(radix_rows.len(), chunk_count);
    for (chunk_index, chunk) in sample_slots.chunks(CHUNK_ROWS).enumerate() {
        tally.add_chunk(chunk, narrow(chunk_index));
    }
    let incidence = tally.incidence();
    assert!(
        tally.unique_rows.len() <= sampled_valid_count,
        "distinct rows are drawn from the valid sample rows"
    );

    // On very sparse-valid blocks (>90% NULLs), backfill `radix` from `RadixSample::from_source`
    // if the chunk sample still found too few valid rows.
    let valid_count = rows.len() - rows.null_count();
    let sample_short_of_valid_rows = radix_rows.len() < valid_count.min(64);
    let radix = if rows.has_nulls() && sample_short_of_valid_rows {
        RadixSample::from_source(rows)
    } else {
        RadixSample::from_telemetry(
            radix_rows,
            tally.telemetry.byte_mask,
            tally.telemetry.tail_byte_mask,
            tally.telemetry.length_histogram,
        )
    };

    AnchorSample {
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
        delta16_stripped_bytes: tally.delta16_stripped_bytes,
        delta16_prefix_len_max: tally.delta16_prefix_len_max,
        sample_const_prefix: tally.const_prefix.unwrap_or(&[]),
        sampled_nonempty_count: tally.nonempty_count,
    }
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
    let lo = (k * total_groups) / c_eff;
    let hi = ((k + 1) * total_groups) / c_eff;
    let width = hi - lo;
    let jitter = (((k as u64).wrapping_mul(GOLDEN_RATIO_64) >> 32) as usize) % width;
    (lo + jitter) * CHUNK_ROWS
}

/// Exact or `O(1)`-probed total uncompressed byte length of `rows`.
fn resolve_total_raw_bytes<'a, R: RowSource<'a>>(rows: &R) -> (usize, Option<u32>) {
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

#[inline]
fn push_chunk_range<'a, R: RowSource<'a>>(
    rows: &R,
    start: usize,
    end: usize,
    slots: &mut Vec<SampleSlot<'a>>,
    radix_rows: &mut Vec<&'a [u8]>,
) -> bool {
    let mut has_valid = false;
    for row_index in start..end {
        if let Some(row) = rows.row_opt(row_index) {
            has_valid = true;
            slots.push((true, row));
            radix_rows.push(row);
        } else {
            slots.push((false, &[]));
        }
    }
    has_valid
}

#[inline]
fn group_has_valid<'a, R: RowSource<'a>>(
    rows: &R,
    bitmap: Option<&[u8]>,
    group_idx: usize,
) -> bool {
    if bitmap.is_some() {
        return crate::util::bitmap::validity_word(bitmap, group_idx, rows.len()) != 0;
    }
    let start = group_idx * CHUNK_ROWS;
    (start..start + CHUNK_ROWS).any(|i| rows.row_opt(i).is_some())
}

/// Bitmap-guided sparse-NULL discovery: selects `min(c_eff, nonzero_groups)` uniformly across
/// valid-bearing 64-row mini-blocks so 99.9% clustered NULLs still hit 100% valid-bearing strata.
fn collect_bitmap_guided_chunks<'a, R: RowSource<'a>>(
    rows: &R,
    c_eff: usize,
    exact_total_raw_bytes: Option<u32>,
) -> SampledChunks<'a> {
    let row_count = rows.len();
    let total_groups = row_count / CHUNK_ROWS;
    let bitmap = rows.validity_bitmap();
    let mut nonzero_groups = 0usize;
    for g in 0..total_groups {
        if group_has_valid(rows, bitmap, g) {
            nonzero_groups += 1;
        }
    }
    if nonzero_groups == 0 {
        // Every valid row lies in the final partial `< 64`-row tail.
        let tail_start = total_groups * CHUNK_ROWS;
        let mut slots = Vec::with_capacity(row_count - tail_start);
        let mut radix_rows = Vec::with_capacity(row_count - tail_start);
        push_chunk_range(rows, tail_start, row_count, &mut slots, &mut radix_rows);
        return SampledChunks {
            slots,
            radix_rows,
            population_chunks: 1,
            exact_total_raw_bytes,
        };
    }
    let k_target = c_eff.min(nonzero_groups);
    let mut slots = Vec::with_capacity(k_target * CHUNK_ROWS);
    let mut radix_rows = Vec::with_capacity(k_target * CHUNK_ROWS);
    let mut seen_nonzero = 0usize;
    let mut picked = 0usize;
    let mut next_pick = 0usize;
    for g in 0..total_groups {
        if !group_has_valid(rows, bitmap, g) {
            continue;
        }
        if seen_nonzero == next_pick {
            let start = g * CHUNK_ROWS;
            push_chunk_range(rows, start, start + CHUNK_ROWS, &mut slots, &mut radix_rows);
            picked += 1;
            if picked >= k_target {
                break;
            }
            next_pick = (picked * nonzero_groups) / k_target;
        }
        seen_nonzero += 1;
    }
    SampledChunks {
        slots,
        radix_rows,
        population_chunks: narrow(nonzero_groups),
        exact_total_raw_bytes,
    }
}

/// Small-block inspect (`row_count <= 512`): full-block exact when `total_raw_bytes <= 128 KiB`,
/// or byte-capped tiled inspect (`<= 256` rows × `512 B` tile = `<= 128 KiB`) when long blobs
/// exceed `128 KiB`.
fn collect_small_block_chunks<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    exact_total_raw_bytes: Option<u32>,
) -> SampledChunks<'a> {
    let row_count = rows.len();
    let max_tiled_rows = SAMPLE_BYTES_MAX / TRAINING_SAMPLE_CHUNK_BYTES_MAX;
    if total_raw_bytes <= SAMPLE_BYTES_MAX || row_count <= max_tiled_rows {
        let mut slots = Vec::with_capacity(row_count);
        let mut radix_rows = Vec::with_capacity(row_count);
        push_chunk_range(rows, 0, row_count, &mut slots, &mut radix_rows);
        return SampledChunks {
            slots,
            radix_rows,
            population_chunks: narrow(row_count.div_ceil(CHUNK_ROWS)),
            exact_total_raw_bytes,
        };
    }
    let chunks_to_take = max_tiled_rows / CHUNK_ROWS;
    if rows.has_nulls() {
        return collect_bitmap_guided_chunks(rows, chunks_to_take, exact_total_raw_bytes);
    }
    let total_groups = row_count / CHUNK_ROWS;
    let mut slots = Vec::with_capacity(chunks_to_take * CHUNK_ROWS);
    let mut radix_rows = Vec::with_capacity(chunks_to_take * CHUNK_ROWS);
    for k in 0..chunks_to_take {
        let g = (k * total_groups) / chunks_to_take;
        let start = g * CHUNK_ROWS;
        push_chunk_range(rows, start, start + CHUNK_ROWS, &mut slots, &mut radix_rows);
    }
    SampledChunks {
        slots,
        radix_rows,
        population_chunks: narrow(row_count.div_ceil(CHUNK_ROWS)),
        exact_total_raw_bytes,
    }
}

/// Collect unified `Inspect` chunks aligned to `CHUNK_ROWS = 64`:
/// - `N <= 512 && raw <= 128 KiB`: full-block exact.
/// - `N <= 512 && raw > 128 KiB`: byte-capped small-block tiled inspect.
/// - `N > 512`: smooth `sqrt(N)` jittered 64-row strata, switching to bitmap-guided sparse-NULL
///   discovery when `valid_count * 2 < N` or the blind pass hits `< c_eff / 2` valid-bearing strata.
fn collect_aligned_chunks<'a, R: RowSource<'a>>(rows: &R) -> SampledChunks<'a> {
    let row_count = rows.len();
    let valid_count = row_count - rows.null_count();
    let (total_raw_bytes, exact_total_raw_bytes) = resolve_total_raw_bytes(rows);

    if row_count <= EXACT_SMALL_BLOCK_ROWS_MAX {
        return collect_small_block_chunks(rows, total_raw_bytes, exact_total_raw_bytes);
    }
    if valid_count == 0 {
        let mut slots = Vec::with_capacity(CHUNK_ROWS);
        let mut radix_rows = Vec::new();
        push_chunk_range(rows, 0, CHUNK_ROWS, &mut slots, &mut radix_rows);
        return SampledChunks {
            slots,
            radix_rows,
            population_chunks: narrow(row_count.div_ceil(CHUNK_ROWS)),
            exact_total_raw_bytes,
        };
    }

    let c_eff = smooth_chunk_count(row_count, valid_count, total_raw_bytes);
    if valid_count * 2 < row_count {
        return collect_bitmap_guided_chunks(rows, c_eff, exact_total_raw_bytes);
    }

    let total_groups = row_count / CHUNK_ROWS;
    let mut slots = Vec::with_capacity(c_eff * CHUNK_ROWS);
    let mut radix_rows = Vec::with_capacity(c_eff * CHUNK_ROWS);
    let mut valid_bearing_chunks = 0usize;
    for k in 0..c_eff {
        let start = stratified_chunk_start(row_count, c_eff, k);
        if push_chunk_range(rows, start, start + CHUNK_ROWS, &mut slots, &mut radix_rows) {
            valid_bearing_chunks += 1;
        }
    }
    if rows.has_nulls() && valid_bearing_chunks * 2 < c_eff {
        return collect_bitmap_guided_chunks(rows, c_eff, exact_total_raw_bytes);
    }
    assert!(
        !slots.is_empty(),
        "encode_source encodes empty blocks before sampling, so there is at least one row"
    );
    SampledChunks {
        slots,
        radix_rows,
        population_chunks: narrow(total_groups),
        exact_total_raw_bytes,
    }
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

/// Running statistics [`collect_anchor_sample`] accumulates chunk by chunk.
///
/// Byte totals fit `u32`: they sum distinct rows of one block, which holds at most
/// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX) bytes.
struct AnchorSampleTally<'a> {
    telemetry: RadixTelemetry,
    sampled_bytes: u32,
    /// Distinct row -> (last chunk id, chunk incidence count). Uses randomized SipHash and
    /// bounded `(len, head, mid, tail)` keys for rows `> 1 KiB`.
    unique_map: HashMap<SampleRowKey<'a>, (u16, u16)>,
    /// Distinct rows in first-seen order (never iterated from `unique_map`).
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    constant_chunks: u32,
    chunk_exception_rates: Vec<f32>,
    delta16_stripped_bytes: u32,
    delta16_prefix_len_max: u32,
    const_prefix: Option<&'a [u8]>,
    nonempty_count: u32,
}

/// Chunk-incidence counts of the distinct sample rows (Chao2 inputs).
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
            unique_map: HashMap::with_capacity(valid_capacity),
            unique_rows: Vec::with_capacity(valid_capacity),
            unique_bytes: 0,
            constant_chunks: 0,
            chunk_exception_rates: Vec::with_capacity(chunk_capacity),
            delta16_stripped_bytes: 0,
            delta16_prefix_len_max: 0,
            const_prefix: None,
            nonempty_count: 0,
        }
    }

    /// Add one sampled chunk (`chunk_id` is its position among the sampled chunks).
    fn add_chunk(&mut self, chunk: &[SampleSlot<'a>], chunk_id: u16) {
        assert!(
            !chunk.is_empty(),
            "collect_aligned_chunks never emits an empty chunk"
        );
        let first_key = SampleRowKey(chunk[0].1);
        let mut all_same = true;
        // Boyer-Moore majority vote over all slots (NULL slots vote for `&[]`).
        let mut majority = first_key;
        let mut majority_balance = 0i32;
        for &(valid, row) in chunk {
            let key = SampleRowKey(row);
            if key != first_key {
                all_same = false;
            }
            if majority_balance == 0 {
                majority = key;
                majority_balance = 1;
            } else if key == majority {
                majority_balance += 1;
            } else {
                majority_balance -= 1;
            }
            if valid {
                self.add_valid_row(row, chunk_id);
            }
        }
        if all_same {
            self.constant_chunks += 1;
        } else {
            let exception_count = chunk
                .iter()
                .filter(|&&(_, r)| SampleRowKey(r) != majority)
                .count();
            self.chunk_exception_rates
                .push((exception_count as f32) / (chunk.len() as f32));
        }
        self.add_delta16_chunk(chunk);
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
        let key = SampleRowKey(row);
        match self.unique_map.get_mut(&key) {
            Some(entry) => {
                if entry.0 != chunk_id {
                    entry.0 = chunk_id;
                    entry.1 += 1; // At most `CHUNKS_MAX` (128): cannot overflow `u16`.
                }
            }
            None => {
                self.unique_map.insert(key, (chunk_id, 1));
                self.unique_rows.push(row);
                self.unique_bytes += row_len;
            }
        }
    }

    /// Accumulate exact 16-row `Delta16` LCP telemetry for one aligned sample chunk.
    fn add_delta16_chunk(&mut self, chunk: &[SampleSlot<'_>]) {
        for group in chunk.chunks(DELTA16_GROUP_SIZE) {
            for_each_delta16_group_row(
                group.len(),
                |i| group[i].0.then_some(group[i].1),
                |_, _, prefix_len| {
                    let prefix_len_u32: u32 = narrow(prefix_len);
                    self.delta16_prefix_len_max = self.delta16_prefix_len_max.max(prefix_len_u32);
                    self.delta16_stripped_bytes += prefix_len_u32;
                },
            );
        }
    }

    /// Count the distinct rows seen in exactly one and exactly two chunks.
    fn incidence(&self) -> ChunkIncidence {
        let mut incidence = ChunkIncidence {
            singleton_count: 0,
            doubleton_count: 0,
            singleton_bytes: 0,
        };
        for &row in &self.unique_rows {
            let chunk_count = self.unique_map[&SampleRowKey(row)].1;
            assert!(
                chunk_count >= 1,
                "a distinct row was seen in at least one chunk"
            );
            if chunk_count == 1 {
                incidence.singleton_count += 1;
                incidence.singleton_bytes += narrow::<u32, _>(row.len());
            } else if chunk_count == 2 {
                incidence.doubleton_count += 1;
            } else {
                // Seen in three or more chunks: neither a singleton nor a doubleton.
            }
        }
        incidence
    }
}

/// Extrapolate full-block distinct value count and unique byte volume from chunk incidence counts
/// using Chao2 + Shen-Chao-Lin (2004) species accumulation.
///
/// Exact (`observed_unique`, `unique_bytes`) whenever the whole block was sampled
/// (`sampled_slots == row_count`), immune to local sorted-run clustering (tracks cross-chunk
/// incidence rather than raw row multiplicity), and naturally scales linearly when zero
/// cross-chunk repeats exist (`doubleton_count == 0`).
pub(super) fn extrapolate_whole_dictionary_cardinality(
    sample: &AnchorSample<'_>,
) -> (usize, usize) {
    let row_count = sample.row_count();
    let valid_count = sample.valid_count();
    let observed_unique = sample.unique_rows.len();
    if sample.sampled_slots as usize >= row_count
        || sample.singleton_count == 0
        || sample.chunk_count >= sample.population_chunks
    {
        return (observed_unique, sample.unique_bytes as usize);
    }

    let distinct_max = valid_count.max(observed_unique);
    let sampled_chunks = sample.chunk_count as f64;
    let total_chunks = sample.population_chunks as f64;
    let remaining_chunks = (total_chunks - sampled_chunks).max(0.0);
    let singletons = sample.singleton_count as f64;
    let doubletons = sample.doubleton_count as f64;

    let new_estimate = if sample.doubleton_count == 0 {
        // Zero cross-chunk repeats (e.g. sorted or all-unique column): linear growth per chunk.
        (singletons / sampled_chunks) * remaining_chunks
    } else {
        // Do not clamp `unseen_upper_bound` to `distinct_max - observed_unique` before computing
        // `discovery_prob`: doing so forces `(1 - p)^remaining_chunks -> 1/e` on high-cardinality
        // blocks and artificially caps the estimate near `63.2% * N`. The final sum is clamped to
        // `distinct_max` below.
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
    let singleton_len_average = (sample.singleton_bytes as f64) / singletons;
    let mut unique_bytes_estimate =
        sample.unique_bytes as usize + f64_to_usize((clamped_new * singleton_len_average).round());
    if let Some(exact_raw) = sample.exact_total_raw_bytes {
        unique_bytes_estimate = unique_bytes_estimate.min(exact_raw as usize);
    }
    (distinct_estimate, unique_bytes_estimate)
}

/// Extrapolate a sampled byte count to the full block: `bytes * scale`, rounded to the nearest
/// byte.
pub(super) fn scale_bytes(bytes: usize, scale: f64) -> usize {
    f64_to_usize(((bytes as f64) * scale).round())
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
        let sample = collect_anchor_sample(&SliceRows::new(&refs, None).expect("rows"));
        assert_eq!(
            sample.chunk_count as usize,
            smooth_chunk_count(row_count, row_count, row_count * 8)
        );
        assert!(
            sample.doubleton_count > 0,
            "64-row stratified sample of 250k pool should observe at least one cross-chunk doubleton"
        );
        let (distinct_est, _) = extrapolate_whole_dictionary_cardinality(&sample);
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
        let sample = collect_anchor_sample(&src);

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
        let sample = collect_anchor_sample(&src);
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
        let sample = collect_anchor_sample(&src);
        let (distinct_est, unique_bytes_est) = extrapolate_whole_dictionary_cardinality(&sample);
        assert!(distinct_est <= sample.valid_count());
        assert!(
            unique_bytes_est <= sample.estimated_total_raw_bytes(),
            "unique_bytes_estimate ({unique_bytes_est}) exceeded exact total raw ({})",
            sample.estimated_total_raw_bytes()
        );
    }
}
