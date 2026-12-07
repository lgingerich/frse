//! Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, LCP-interval prefix mining,
//! and holdout sample-based MDL anchor selection.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use super::residual::{
    SymbolChoice, select_symbol_table_scaled, try_encode_radix4, try_encode_radix64,
};
use super::{ANCHOR_TRAINING_BYTES_MIN, EncodeSettings};
use crate::block::{PREFIX_DICTIONARY_PREFIXES_MAX, ResidualData, STRIDE8_ROWS};
use crate::block::{PackedResidual, RadixResidual, SkeletonResidual};
use crate::codecs::mini_block::{MINI_BLOCK_ROWS, id_byte_width};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, RadixExceptions, RadixSample, discover_radix64_sample,
};
use crate::codecs::symbol::{SymbolEncoder, SymbolScratchSlot, SymbolTable};
use crate::util::bytes::{lcp_len, mask_popcount};
use crate::util::input::RowSource;
use crate::util::wire::{
    estimate_packed_u32_lens_scaled, estimate_packed_u32_range, estimate_packed_u32_slice_scaled,
    packed_u32_slice_wire_len,
};
use crate::util::{f64_to_usize, narrow, u64_to_usize};

// Fixed-size wire fields the MDL estimators count, named after the writer calls they mirror
// (`block/wire.rs`, `MiniBlockIds::write_wire`). Variable-size radix metadata (alphabets and
// skeletons) comes from the writers' own `WIRE_LEN` and `wire_len()`.
/// `u32` byte length the writer puts before each residual payload.
const PAYLOAD_LEN_BYTES: usize = size_of::<u32>();
/// `write_anchor_table` header: `u32` anchor count plus `u32` payload byte length.
const ANCHOR_TABLE_HEADER_BYTES: usize = 2 * size_of::<u32>();
/// Sparse `MiniBlockIds` fixed fields: `u8` bit width, `u32` group count, and the trailing `u32`
/// packed byte length (the 2-bit group-kind table is counted separately).
const SPARSE_MINI_IDS_HEADER_BYTES: usize = size_of::<u8>() + 2 * size_of::<u32>();
/// `u64` exception mask a sparse mini-block group writes after its base id.
const SPARSE_EXCEPTION_MASK_BYTES: usize = size_of::<u64>();

/// Owned `(SymbolTable, SymbolEncoder)` trained during full-block MDL probing that can be reused
/// directly by the final block encoder without re-training.
pub(super) type TrainedSymbol = (Arc<SymbolTable>, Box<SymbolEncoder>);

/// Selected anchor framing mode for a block.
pub(super) enum AnchorChoice<'a> {
    WholeDictionary,
    Stride8Prefix(Option<TrainedSymbol>),
    PrefixDictionary {
        prefixes: Vec<&'a [u8]>,
        trained_symbol: Option<TrainedSymbol>,
    },
    Direct(Option<TrainedSymbol>),
}

/// Fused contiguous-block sample (`<= 512` rows, aligned to 8-row `Stride8` groups) feeding both
/// anchor-frame MDL selection and `Direct` radix discovery in a single pass.
pub(super) struct AnchorSample<'a> {
    pub(super) radix: RadixSample<'a>,
    /// Rows in the sampled block, including NULL rows.
    block_row_count: u32,
    /// Valid (non-null) rows in the sampled block.
    block_valid_count: u32,
    /// Number of sampled rows (including NULL slots) so chunk scaling matches `row_count`.
    sampled_slots: u32,
    /// Number of valid (non-null) rows inside `sample_slots` (before any `radix` backfill); the
    /// row count `unique_rows` is drawn from. Not `radix.rows.len()`, which the backfill changes.
    sampled_valid_count: u32,
    /// Per-slot byte lengths (0 for NULL slots) for accurate `row_out_offsets` MDL estimation.
    slot_lens: Vec<u32>,
    sampled_bytes: u32,
    chunk_count: u32,
    constant_chunks: u32,
    /// Per-non-constant sampled chunk exception rate (fraction of rows differing from chunk mode)
    /// used to estimate `MiniBlockIds::Sparse` wire savings in MDL pre-filtering.
    chunk_exception_rates: Vec<f32>,
    /// Distinct non-null sample rows in deterministic first-seen order (never iterated from `HashMap`).
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    /// Incidence counts across sampled chunks (Chao2 / Shen-Chao-Lin species accumulation).
    singleton_count: u32,
    doubleton_count: u32,
    singleton_bytes: u32,
    /// Exact `Stride8Prefix` telemetry over all aligned 8-row groups in the sample.
    stride8_groups: u32,
    stride8_non_anchor_lcp: u32,
    stride8_prefix_len_max: u16,
}

impl AnchorSample<'_> {
    /// Rows in the sampled block, including NULL rows.
    fn row_count(&self) -> usize {
        self.block_row_count as usize
    }

    /// Valid (non-null) rows in the sampled block.
    fn valid_count(&self) -> usize {
        self.block_valid_count as usize
    }

    fn has_nulls(&self) -> bool {
        self.block_valid_count < self.block_row_count
    }
}

/// Rows sampled by [`collect_aligned_chunks`].
struct SampledChunks<'a> {
    /// Every sampled row as `(is_valid, bytes)`; NULL rows carry empty bytes.
    slots: Vec<(bool, &'a [u8])>,
    /// The valid rows of `slots`, in order.
    radix_rows: Vec<&'a [u8]>,
    /// Each chunk's index range into `slots`.
    chunk_bounds: Vec<Range<usize>>,
}

/// Collect up to `CHUNKS_MAX` contiguous `CHUNK_ROWS`-row chunks aligned to `Stride8Prefix` groups.
fn collect_aligned_chunks<'a, R: RowSource<'a>>(rows: &R) -> SampledChunks<'a> {
    const CHUNK_ROWS: usize = 32;
    const CHUNKS_MAX: usize = 16;
    const CHUNK_GROUPS: usize = CHUNK_ROWS / STRIDE8_ROWS;
    const _: () = assert!(CHUNK_ROWS.is_multiple_of(STRIDE8_ROWS));
    // Chunk ids and per-row chunk incidence counts are `u16` in `collect_anchor_sample`.
    const _: () = assert!(CHUNKS_MAX <= u16::MAX as usize);

    let row_count = rows.len();
    let sample_capacity = row_count.min(CHUNK_ROWS * CHUNKS_MAX);
    let mut sample_slots: Vec<(bool, &'a [u8])> = Vec::with_capacity(sample_capacity);
    let mut radix_rows: Vec<&'a [u8]> = Vec::with_capacity(sample_capacity);
    let mut chunk_bounds: Vec<Range<usize>> = Vec::with_capacity(CHUNKS_MAX);

    if row_count <= CHUNK_ROWS * CHUNKS_MAX {
        for row_index in 0..row_count {
            let valid = rows.is_valid(row_index);
            let row = if valid { rows.row(row_index) } else { &[] };
            sample_slots.push((valid, row));
            if valid {
                radix_rows.push(row);
            }
        }
        let mut chunk_start = 0usize;
        while chunk_start < row_count {
            let chunk_end = (chunk_start + CHUNK_ROWS).min(row_count);
            chunk_bounds.push(chunk_start..chunk_end);
            chunk_start = chunk_end;
        }
    } else {
        let start_group8_max = (row_count / STRIDE8_ROWS) - CHUNK_GROUPS;
        for chunk_index in 0..CHUNKS_MAX {
            let start = ((chunk_index * start_group8_max) / (CHUNKS_MAX - 1)) * STRIDE8_ROWS;
            let target_start = sample_slots.len();
            for row_index in start..start + CHUNK_ROWS {
                let valid = rows.is_valid(row_index);
                let row = if valid { rows.row(row_index) } else { &[] };
                sample_slots.push((valid, row));
                if valid {
                    radix_rows.push(row);
                }
            }
            chunk_bounds.push(target_start..target_start + CHUNK_ROWS);
        }
    }
    assert!(
        !chunk_bounds.is_empty(),
        "encode_source encodes empty blocks before sampling, so there is at least one row"
    );
    assert!(
        chunk_bounds.len() <= CHUNKS_MAX,
        "both branches emit at most CHUNKS_MAX chunks"
    );
    SampledChunks {
        slots: sample_slots,
        radix_rows,
        chunk_bounds,
    }
}

/// Accumulate exact 8-row `Stride8Prefix` LCP telemetry for one aligned sample chunk.
fn accumulate_stride8_chunk_stats(
    chunk: &[(bool, &[u8])],
    stride8_groups: &mut usize,
    stride8_non_anchor_lcp: &mut usize,
    stride8_prefix_len_max: &mut usize,
) {
    for group in chunk.chunks(STRIDE8_ROWS) {
        *stride8_groups += 1;
        let Some((_, anchor)) = group.iter().copied().find(|&(valid, _)| valid) else {
            continue;
        };
        // Stride8 prefix lengths are stored as `u16` (here and below). Clamping is lossless: a
        // shorter shared prefix is still a prefix, and the remaining bytes go to the residual.
        *stride8_prefix_len_max =
            (*stride8_prefix_len_max).max(anchor.len().min(usize::from(u16::MAX)));
        let mut seen_anchor = false;
        for &(valid, row) in group {
            if !valid {
                continue;
            }
            if !seen_anchor {
                seen_anchor = true;
                continue;
            }
            let prefix_len = lcp_len(anchor, row).min(usize::from(u16::MAX));
            *stride8_non_anchor_lcp += prefix_len;
            *stride8_prefix_len_max = (*stride8_prefix_len_max).max(prefix_len);
        }
    }
}

/// Collect up to `512` rows as `<= 16` contiguous 32-row chunks (each containing 4 exact aligned
/// 8-row `Stride8` groups), inspired by BtrBlocks/Vortex/DuckDB block-level sampling so both
/// local prefix correlation and constant mini-blocks are observed faithfully.
///
/// `NULL` rows are excluded from `radix` (so sparse-NULL structured columns still discover
/// `SkeletonNibble16`/`Nibble16`/`Radix64` cleanly) while preserving chunk alignment for
/// `Stride8Prefix` and `WholeDictionary` cardinality estimation.
pub(super) fn collect_anchor_sample<'a, R: RowSource<'a>>(rows: &R) -> AnchorSample<'a> {
    let SampledChunks {
        slots: sample_slots,
        radix_rows,
        chunk_bounds,
    } = collect_aligned_chunks(rows);

    let sampled_valid_count = radix_rows.len();
    let slot_lens: Vec<u32> = sample_slots
        .iter()
        .map(|&(valid, row)| if valid { narrow(row.len()) } else { 0 })
        .collect();
    let mut byte_mask = [0u64; 4];
    let mut length_histogram = [0u16; 65];
    let mut sampled_bytes = 0usize;

    // Map distinct row -> (last_chunk_id, chunk_incidence_count).
    let mut unique_map: HashMap<&'a [u8], (u16, u16)> = HashMap::with_capacity(radix_rows.len());
    let mut unique_rows: Vec<&'a [u8]> = Vec::with_capacity(radix_rows.len());
    let mut unique_bytes = 0usize;
    let mut constant_chunks = 0usize;
    let mut chunk_exception_rates: Vec<f32> = Vec::with_capacity(chunk_bounds.len());

    let mut stride8_groups = 0usize;
    let mut stride8_non_anchor_lcp = 0usize;
    let mut stride8_prefix_len_max = 0usize;

    for (chunk_index, chunk_range) in chunk_bounds.iter().enumerate() {
        let chunk = &sample_slots[chunk_range.clone()];
        let first_bytes = chunk[0].1;
        let mut all_same = true;
        let mut majority = first_bytes;
        let mut majority_balance = 0i32;
        let chunk_id: u16 = narrow(chunk_index);

        for &(valid, row) in chunk {
            if row != first_bytes {
                all_same = false;
            }
            if majority_balance == 0 {
                majority = row;
                majority_balance = 1;
            } else if row == majority {
                majority_balance += 1;
            } else {
                majority_balance -= 1;
            }
            if !valid {
                continue;
            }
            sampled_bytes += row.len();
            if row.len() <= 64 {
                length_histogram[row.len()] += 1;
            }
            for &byte in row {
                byte_mask[usize::from(byte >> 6)] |= 1u64 << (byte & 63);
            }
            match unique_map.get_mut(row) {
                Some(entry) => {
                    if entry.0 != chunk_id {
                        entry.0 = chunk_id;
                        entry.1 += 1; // At most `CHUNKS_MAX` (16): cannot overflow `u16`.
                    }
                }
                None => {
                    unique_map.insert(row, (chunk_id, 1));
                    unique_rows.push(row);
                    unique_bytes += row.len();
                }
            }
        }
        if all_same {
            constant_chunks += 1;
        } else {
            let exception_count = chunk.iter().filter(|&&(_, r)| r != majority).count();
            chunk_exception_rates.push((exception_count as f32) / (chunk.len() as f32));
        }
        accumulate_stride8_chunk_stats(
            chunk,
            &mut stride8_groups,
            &mut stride8_non_anchor_lcp,
            &mut stride8_prefix_len_max,
        );
    }

    // On very sparse-valid blocks (>90% NULLs), backfill `radix` from `RadixSample::from_source`
    // so structured radix columns (e.g. sparse UUIDs) are still discovered cleanly.
    let valid_count = rows.len() - rows.null_count();
    let radix = if rows.has_nulls() && valid_count > 0 && radix_rows.len() < valid_count.min(64) {
        RadixSample::from_source(rows)
    } else {
        RadixSample {
            rows: radix_rows,
            byte_mask,
            distinct_bytes: mask_popcount(byte_mask),
            length_histogram,
        }
    };

    let mut singleton_count = 0usize;
    let mut doubleton_count = 0usize;
    let mut singleton_bytes = 0usize;
    for &row in &unique_rows {
        let incidence = unique_map[row].1;
        if incidence == 1 {
            singleton_count += 1;
            singleton_bytes += row.len();
        } else if incidence == 2 {
            doubleton_count += 1;
        }
    }

    AnchorSample {
        radix,
        block_row_count: narrow(rows.len()),
        block_valid_count: narrow(valid_count),
        sampled_slots: narrow(sample_slots.len()),
        sampled_valid_count: narrow(sampled_valid_count),
        slot_lens,
        sampled_bytes: narrow(sampled_bytes),
        chunk_count: narrow(chunk_bounds.len()),
        constant_chunks: narrow(constant_chunks),
        chunk_exception_rates,
        unique_rows,
        unique_bytes: narrow(unique_bytes),
        singleton_count: narrow(singleton_count),
        doubleton_count: narrow(doubleton_count),
        singleton_bytes: narrow(singleton_bytes),
        stride8_groups: narrow(stride8_groups),
        stride8_non_anchor_lcp: narrow(stride8_non_anchor_lcp),
        // Clamped to `u16::MAX` in `accumulate_stride8_chunk_stats`.
        stride8_prefix_len_max: narrow(stride8_prefix_len_max),
    }
}

/// Extrapolate full-block distinct value count and unique byte volume from chunk incidence counts
/// using Chao2 + Shen-Chao-Lin (2004) species accumulation.
///
/// Exact (`observed_unique`, `unique_bytes`) whenever the whole block was sampled
/// (`sampled_slots == row_count`), immune to local sorted-run clustering (tracks cross-chunk
/// incidence rather than raw row multiplicity), and naturally scales linearly when zero
/// cross-chunk repeats exist (`doubleton_count == 0`).
fn extrapolate_whole_dictionary_cardinality(sample: &AnchorSample<'_>) -> (usize, usize) {
    let row_count = sample.row_count();
    let valid_count = sample.valid_count();
    let sampled_slots = sample.sampled_slots as usize;
    let observed_unique = sample.unique_rows.len();
    if sampled_slots >= row_count || sample.singleton_count == 0 {
        return (observed_unique, sample.unique_bytes as usize);
    }

    let distinct_max = valid_count.max(observed_unique);
    let sampled_chunks = sample.chunk_count as f64;
    let total_chunks = (row_count as f64) / 32.0;
    let remaining_chunks = (total_chunks - sampled_chunks).max(0.0);
    let singletons = sample.singleton_count as f64;
    let doubletons = sample.doubleton_count as f64;

    let new_estimate = if sample.doubleton_count == 0 {
        // Zero cross-chunk repeats (e.g. sorted or all-unique column): linear growth per chunk.
        (singletons / sampled_chunks) * remaining_chunks
    } else {
        let unseen_upper_bound = (((sampled_chunks - 1.0) / sampled_chunks)
            * (singletons * (singletons - 1.0))
            / (2.0 * (doubletons + 1.0)))
            .min((distinct_max - observed_unique) as f64);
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
    let singleton_len_average = (sample.singleton_bytes as f64) / singletons;
    let unique_bytes_estimate =
        sample.unique_bytes as usize + f64_to_usize((new_estimate * singleton_len_average).round());
    (distinct_estimate, unique_bytes_estimate)
}

/// Residual sample MDL estimate returned by [`estimate_framed_residuals_wire`].
struct ResidualEstimate<'s> {
    /// Estimated full-block residual wire bytes (block wire sizes can exceed 4 GiB).
    wire_len: u64,
    /// `true` iff the winning residual representation already pays for `symbol_table` on the wire.
    pays_symbol_table: bool,
    symbol: Option<SymbolChoice<'s>>,
}

/// Estimate full-block residual wire bytes from a sample (`<= 512` rows) across `Radix4`,
/// `Radix64`, `Symbol`, and `Raw`, matching [`FrseBlock::to_bytes`](crate::FrseBlock::to_bytes)
/// byte-for-byte. Scales by `context.eval_scale` to `context.row_count` rows.
fn estimate_framed_residuals_wire<'s>(
    residual_rows: &[&[u8]],
    extra_anchors: &[&[u8]],
    precomputed_sample: Option<&RadixSample<'_>>,
    context: &MdlProbeContext<'s>,
    mut scratch: Option<&mut SymbolScratchSlot>,
) -> ResidualEstimate<'s> {
    let row_count = context.row_count as usize;
    let scale = context.eval_scale;
    let total_sample_bytes: usize = residual_rows.iter().map(|row| row.len()).sum();
    if total_sample_bytes == 0 {
        return ResidualEstimate {
            wire_len: 0,
            pays_symbol_table: false,
            symbol: None,
        };
    }

    let owned_sample;
    let radix_sample = match precomputed_sample {
        Some(sample) => sample,
        None => {
            owned_sample = RadixSample::from_source(&residual_rows);
            &owned_sample
        }
    };

    // 1. Raw baseline (length prefix + raw residual payload).
    let mut best_wire = PAYLOAD_LEN_BYTES + scale_bytes(total_sample_bytes, scale);
    let mut best_pays_symbol = false;

    // 2. Radix4 (`SkeletonNibble16` / `Nibble16` + optional PFOR exceptions).
    // Mirrors `encode_direct` / `finish_prefix_frame`: when Radix4 succeeds, skip Radix64 and
    // Symbol training completely.
    if let Some(radix4) = try_encode_radix4(&residual_rows, radix_sample, total_sample_bytes) {
        let wire_estimate = match &radix4 {
            ResidualData::Radix(RadixResidual::SkeletonNibble16(SkeletonResidual {
                skeleton,
                offsets,
                exceptions,
                ..
            })) => {
                let meta_bytes = Alphabet16::WIRE_LEN + skeleton.wire_len();
                let payload_bytes = match offsets {
                    Some(row_offsets) => row_offsets[residual_rows.len()] as usize,
                    None => residual_rows.len() * usize::from(skeleton.variable_len()).div_ceil(2),
                };
                radix_wire_estimate(meta_bytes, payload_bytes, exceptions.as_deref(), scale)
            }
            ResidualData::Radix(RadixResidual::Nibble16(PackedResidual {
                offsets,
                exceptions,
                ..
            })) => {
                let meta_bytes = Alphabet16::WIRE_LEN;
                let payload_bytes = offsets[residual_rows.len()] as usize;
                radix_wire_estimate(meta_bytes, payload_bytes, exceptions.as_deref(), scale)
            }
            _ => usize::MAX,
        };
        if wire_estimate < best_wire {
            return ResidualEstimate {
                wire_len: wire_estimate as u64,
                pays_symbol_table: false,
                symbol: None,
            };
        }
    }

    // 3. Radix64 (`Alphabet64` + optional PFOR exceptions).
    // High-entropy Radix64 (Base64/ULID/JWT) short-circuits Symbol training just like
    // `encode_direct`.
    if let Some(candidate) = discover_radix64_sample(radix_sample) {
        let high_entropy = candidate.high_entropy;
        if let Some(ResidualData::Radix(RadixResidual::Radix64(PackedResidual {
            offsets,
            exceptions,
            ..
        }))) = try_encode_radix64(&residual_rows, total_sample_bytes, candidate)
        {
            let meta_bytes = Alphabet64::WIRE_LEN;
            let payload_bytes = offsets[residual_rows.len()] as usize;
            let wire_estimate =
                radix_wire_estimate(meta_bytes, payload_bytes, exceptions.as_deref(), scale);
            if wire_estimate < best_wire {
                if high_entropy {
                    return ResidualEstimate {
                        wire_len: wire_estimate as u64,
                        pays_symbol_table: false,
                        symbol: None,
                    };
                }
                best_wire = wire_estimate;
                best_pays_symbol = false;
            }
        }
    }

    // 4. Symbol (`U8` / `U12` zero-escape dictionary + compact token offsets + payload), scaled to
    //    the estimated full-block residual volume so U8/U12 dictionary overhead amortizes fairly.
    let target_residual_bytes = scale_bytes(total_sample_bytes, scale);
    let choice = select_symbol_table_scaled(
        &residual_rows,
        extra_anchors,
        target_residual_bytes,
        context.settings,
        scratch.as_deref_mut(),
    );
    if !choice.encoder().is_empty() {
        let mut offsets = Vec::with_capacity(residual_rows.len() + 1);
        let mut payload = Vec::with_capacity(total_sample_bytes / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(&residual_rows, &mut offsets, &mut payload, scratch);
        let sample_payload = choice
            .symbol_table()
            .payload_byte_len(offsets[residual_rows.len()] as usize);
        let symbol_table_wire = choice.wire_overhead();
        let offsets_wire = estimate_packed_u32_lens_scaled(&offsets, row_count);
        let symbol_estimate = symbol_table_wire
            + offsets_wire
            + PAYLOAD_LEN_BYTES
            + scale_bytes(sample_payload, scale);
        if symbol_estimate < best_wire {
            best_wire = symbol_estimate;
            best_pays_symbol = true;
        }
    }

    ResidualEstimate {
        wire_len: best_wire as u64,
        pays_symbol_table: best_pays_symbol,
        symbol: Some(choice),
    }
}

/// Full-block wire estimate of a sampled radix residual: its metadata (counted from the
/// writer), the payload length prefix, and the payload plus PFOR exceptions scaled by `scale`.
fn radix_wire_estimate(
    meta_bytes: usize,
    payload_bytes: usize,
    exceptions: Option<&RadixExceptions>,
    scale: f64,
) -> usize {
    let exception_bytes = exceptions.map_or(0, RadixExceptions::wire_len);
    meta_bytes + PAYLOAD_LEN_BYTES + scale_bytes(payload_bytes + exception_bytes, scale)
}

/// Estimate compressed wire bytes of an anchor payload (scaled by `anchor_scale`, `1.0` for
/// fixed dictionaries like `PrefixDictionary` or `scale` for `Stride8Prefix`), accounting for any
/// `SymbolTable` overhead not already paid by the residual stream.
fn estimate_anchor_payload_wire(
    anchor_slices: &[&[u8]],
    raw_sample_bytes: usize,
    anchor_scale: f64,
    residual_estimate: &ResidualEstimate<'_>,
    settings: EncodeSettings<'_>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> usize {
    let raw_full = scale_bytes(raw_sample_bytes, anchor_scale);
    if raw_sample_bytes == 0 {
        return 0;
    }

    let mut flat = Vec::with_capacity(raw_sample_bytes);
    for &anchor in anchor_slices {
        flat.extend_from_slice(anchor);
    }

    let owned_choice;
    let (choice, symbol_table_extra) = if let Some(ref existing) = residual_estimate.symbol {
        let extra = if residual_estimate.pays_symbol_table {
            0
        } else {
            existing.wire_overhead()
        };
        (existing, extra)
    } else if settings.seed.is_none() && raw_full < ANCHOR_TRAINING_BYTES_MIN {
        return raw_full;
    } else {
        owned_choice = select_symbol_table_scaled(&anchor_slices, &[], raw_full, settings, scratch);
        let extra = owned_choice.wire_overhead();
        (&owned_choice, extra)
    };

    if choice.symbol_table().symbol_count() > 0 && choice.encoder().covers_all_bytes(&flat) {
        let mut compressed = Vec::with_capacity(flat.len());
        choice.encoder().encode(&flat, &mut compressed);
        let compressed_full = symbol_table_extra + scale_bytes(compressed.len(), anchor_scale);
        compressed_full.min(raw_full)
    } else {
        raw_full
    }
}

/// Shared MDL probe context passed to per-mode candidate estimators.
struct MdlProbeContext<'a> {
    sample: &'a AnchorSample<'a>,
    eval_slice: &'a [&'a [u8]],
    row_count: u32,
    eval_scale: f64,
    /// Estimated full-block row-length wire bytes.
    row_lens_wire: u64,
    full_block_eval: bool,
    settings: EncodeSettings<'a>,
}

fn split_holdout_chunks<'a>(rows: &[&'a [u8]]) -> (Vec<&'a [u8]>, Vec<&'a [u8]>) {
    let mut mine_rows = Vec::with_capacity(rows.len() / 2);
    let mut eval_rows = Vec::with_capacity(96);
    let mut eval_bytes = 0usize;
    for (chunk_index, chunk) in rows.chunks(32).enumerate() {
        if chunk_index % 2 == 0 {
            mine_rows.extend_from_slice(chunk);
        } else {
            let take = if eval_bytes >= 6 * 1024 {
                8.min(chunk.len())
            } else {
                16.min(chunk.len())
            };
            for &row in &chunk[..take] {
                eval_bytes += row.len();
                eval_rows.push(row);
            }
        }
    }
    (mine_rows, eval_rows)
}

fn estimate_whole_dictionary_wire(
    context: &MdlProbeContext<'_>,
    prefilter: &WholeDictionaryPrefilter,
    scratch: Option<&mut SymbolScratchSlot>,
) -> usize {
    let WholeDictionaryPrefilter {
        distinct_estimate,
        unique_bytes_estimate,
        mini_ids_wire,
        ..
    } = *prefilter;
    let empty_residual = ResidualEstimate {
        wire_len: 0,
        pays_symbol_table: false,
        symbol: None,
    };

    // Sort the unique sample (`<= 512` refs) to conservatively estimate front-coding LCP savings
    // (sample LCP is a lower bound on full-dictionary LCP since denser dictionaries share longer
    // adjacent prefixes).
    let mut sorted_unique = context.sample.unique_rows.clone();
    sorted_unique.sort_unstable();
    let sample_distinct = sorted_unique.len();
    assert!(
        distinct_estimate >= sample_distinct,
        "the cardinality estimate is clamped to at least the observed distinct count"
    );
    // An empty sample has no adjacent pairs (saturating to 0 is the intended capacity).
    let mut sample_lcps = Vec::with_capacity(sample_distinct.saturating_sub(1));
    let mut sample_total_lcp = 0usize;
    for index in 1..sample_distinct {
        let shared = lcp_len(sorted_unique[index - 1], sorted_unique[index]);
        sample_lcps.push(narrow(shared));
        sample_total_lcp += shared;
    }
    let sample_lcp_wire = packed_u32_slice_wire_len(&sample_lcps);
    let use_front_coding = sample_distinct >= 2
        && (sample_total_lcp > sample_lcp_wire * 3
            || (unique_bytes_estimate < ANCHOR_TRAINING_BYTES_MIN
                && context.settings.seed.is_none()
                && sample_total_lcp > sample_lcp_wire));

    let (probe_rows, probe_bytes, target_payload_bytes, lcp_meta_wire) = if use_front_coding {
        assert!(
            sample_total_lcp <= context.sample.unique_bytes as usize,
            "each adjacent LCP is at most its row's length, and unique_bytes sums those lengths"
        );
        let sample_suffix_bytes = context.sample.unique_bytes as usize - sample_total_lcp;
        let suffix_bytes_estimate = if context.sample.unique_bytes > 0 {
            f64_to_usize(
                (((unique_bytes_estimate as f64) * (sample_suffix_bytes as f64))
                    / (context.sample.unique_bytes as f64))
                    .round(),
            )
        } else {
            0
        };
        // Probe about 128 rows; with fewer distinct rows, take every row (stride 1).
        let stride = (sample_distinct / 128).max(1);
        let mut suffixes = Vec::with_capacity(sample_distinct.min(128));
        let mut sampled_bytes = 0usize;
        for index in (0..sample_distinct).step_by(stride) {
            let suffix = if index == 0 {
                sorted_unique[0]
            } else {
                let shared = lcp_len(sorted_unique[index - 1], sorted_unique[index]);
                &sorted_unique[index][shared..]
            };
            suffixes.push(suffix);
            sampled_bytes += suffix.len();
            if suffixes.len() >= 128 || sampled_bytes >= 8 * 1024 {
                break;
            }
        }
        // `use_front_coding` needs `sample_distinct >= 2`, and
        // `distinct_estimate >= sample_distinct`.
        let lcp_wire_estimate =
            estimate_packed_u32_slice_scaled(&sample_lcps, distinct_estimate - 1);
        (
            suffixes,
            sampled_bytes,
            suffix_bytes_estimate,
            lcp_wire_estimate,
        )
    } else {
        // Probe about 128 rows; with fewer distinct rows, take every row (stride 1).
        let stride = (sample_distinct / 128).max(1);
        let mut rows_out = Vec::with_capacity(sample_distinct.min(128));
        let mut sampled_bytes = 0usize;
        for &row in sorted_unique.iter().step_by(stride) {
            rows_out.push(row);
            sampled_bytes += row.len();
            if rows_out.len() >= 128 || sampled_bytes >= 8 * 1024 {
                break;
            }
        }
        (rows_out, sampled_bytes, unique_bytes_estimate, 0)
    };

    let payload_scale = if probe_bytes > 0 {
        (target_payload_bytes as f64) / (probe_bytes as f64)
    } else {
        1.0
    };
    let anchor_payload_wire = estimate_anchor_payload_wire(
        &probe_rows,
        probe_bytes,
        payload_scale,
        &empty_residual,
        context.settings,
        scratch,
    );
    let sample_anchor_lens: Vec<u32> = sorted_unique
        .iter()
        .map(|anchor| narrow(anchor.len()))
        .collect();
    let anchor_lens_wire_estimate =
        estimate_packed_u32_slice_scaled(&sample_anchor_lens, distinct_estimate);
    let anchor_table_wire =
        ANCHOR_TABLE_HEADER_BYTES + anchor_lens_wire_estimate + lcp_meta_wire + anchor_payload_wire;
    anchor_table_wire + mini_ids_wire
}

fn estimate_stride8_wire(
    context: &MdlProbeContext<'_>,
    mut scratch: Option<&mut SymbolScratchSlot>,
) -> (usize, Option<TrainedSymbol>) {
    let eval_len = context.eval_slice.len();
    let mut anchors: Vec<&[u8]> = Vec::with_capacity(eval_len.div_ceil(STRIDE8_ROWS));
    let mut anchor_lens: Vec<u32> = Vec::with_capacity(eval_len.div_ceil(STRIDE8_ROWS));
    let mut prefix_lens: Vec<u32> = Vec::with_capacity(eval_len);
    let mut residuals: Vec<&[u8]> = Vec::with_capacity(eval_len);
    let mut anchor_bytes = 0usize;

    for group in context.eval_slice.chunks(STRIDE8_ROWS) {
        let anchor = group[0];
        anchors.push(anchor);
        anchor_lens.push(narrow(anchor.len()));
        anchor_bytes += anchor.len();
        // Stride8 prefix lengths are stored as `u16` (here and below). Clamping is lossless: a
        // shorter shared prefix is still a prefix, and the remaining bytes go to the residual.
        let anchor_prefix_len = anchor.len().min(usize::from(u16::MAX));
        prefix_lens.push(narrow(anchor_prefix_len));
        residuals.push(&anchor[anchor_prefix_len..]);
        for &row in &group[1..] {
            let prefix_len = lcp_len(anchor, row).min(usize::from(u16::MAX));
            prefix_lens.push(narrow(prefix_len));
            residuals.push(&row[prefix_len..]);
        }
    }

    let residual_estimate =
        estimate_framed_residuals_wire(&residuals, &anchors, None, context, scratch.as_deref_mut());
    let anchor_payload_wire = estimate_anchor_payload_wire(
        &anchors,
        anchor_bytes,
        context.eval_scale,
        &residual_estimate,
        context.settings,
        scratch,
    );
    let full_anchor_count = (context.row_count as usize).div_ceil(STRIDE8_ROWS);
    let anchor_table_wire = ANCHOR_TABLE_HEADER_BYTES
        + estimate_packed_u32_slice_scaled(&anchor_lens, full_anchor_count)
        + anchor_payload_wire;
    let prefix_lens_wire =
        estimate_packed_u32_slice_scaled(&prefix_lens, context.row_count as usize);
    let wire = u64_to_usize(context.row_lens_wire)
        + prefix_lens_wire
        + anchor_table_wire
        + u64_to_usize(residual_estimate.wire_len);
    let trained = if context.full_block_eval {
        residual_estimate
            .symbol
            .and_then(SymbolChoice::into_trained)
    } else {
        None
    };
    (wire, trained)
}

fn estimate_prefix_dictionary_wire(
    context: &MdlProbeContext<'_>,
    prefixes: &[&[u8]],
    mut scratch: Option<&mut SymbolScratchSlot>,
) -> (usize, Option<TrainedSymbol>) {
    let mut residuals: Vec<&[u8]> = Vec::with_capacity(context.eval_slice.len());
    for &row in context.eval_slice {
        let index = prefixes.partition_point(|&prefix| prefix <= row);
        if index > 0 && row.starts_with(prefixes[index - 1]) {
            residuals.push(&row[prefixes[index - 1].len()..]);
        } else {
            residuals.push(row);
        }
    }
    let prefix_dictionary_raw_bytes: usize = prefixes.iter().map(|prefix| prefix.len()).sum();
    // The longest of zero prefixes is 0 bytes (the identity for `max`).
    let anchor_len_max = prefixes
        .iter()
        .map(|prefix| prefix.len())
        .max()
        .unwrap_or(0);

    let residual_estimate =
        estimate_framed_residuals_wire(&residuals, prefixes, None, context, scratch.as_deref_mut());
    let anchor_payload_wire = estimate_anchor_payload_wire(
        prefixes,
        prefix_dictionary_raw_bytes,
        1.0,
        &residual_estimate,
        context.settings,
        scratch,
    );
    let anchor_table_wire = ANCHOR_TABLE_HEADER_BYTES
        + estimate_packed_u32_range(prefixes.len() + 1, 0..=narrow(anchor_len_max))
        + anchor_payload_wire;
    let wire = u64_to_usize(context.row_lens_wire)
        + context.row_count as usize
        + anchor_table_wire
        + u64_to_usize(residual_estimate.wire_len);
    let trained = if context.full_block_eval {
        residual_estimate
            .symbol
            .and_then(SymbolChoice::into_trained)
    } else {
        None
    };
    (wire, trained)
}

/// Extrapolated `WholeDictionary` size estimates for the encode-time pre-filters.
#[derive(Clone, Copy)]
struct WholeDictionaryPrefilter {
    /// Distinct values, counting the empty anchor NULL rows map to.
    distinct_estimate: usize,
    unique_bytes_estimate: usize,
    mini_ids_wire: usize,
    /// Decoded dictionary bytes plus mini-block id wire bytes.
    whole_dictionary_ram: usize,
}

fn estimate_whole_dictionary_prefilter(sample: &AnchorSample<'_>) -> WholeDictionaryPrefilter {
    let row_count = sample.row_count();
    let (distinct_raw_estimate, unique_bytes_estimate) =
        extrapolate_whole_dictionary_cardinality(sample);
    let distinct_estimate = distinct_raw_estimate + usize::from(sample.has_nulls());
    let group_count = row_count.div_ceil(MINI_BLOCK_ROWS);
    let constant_fraction = (sample.constant_chunks as f64) / (sample.chunk_count as f64);
    let bit_width = if distinct_estimate <= 1 {
        0usize
    } else {
        (distinct_estimate - 1).ilog2() as usize + 1
    };
    let id_bytes = id_byte_width(bit_width);
    let dense_group_bytes = (MINI_BLOCK_ROWS * bit_width).div_ceil(8);
    let nonconstant_bytes_average = if sample.chunk_exception_rates.is_empty() || bit_width == 0 {
        dense_group_bytes as f64
    } else {
        let mut sum_bytes = 0.0f64;
        for &exception_rate in &sample.chunk_exception_rates {
            let exception_count = f64_to_usize(
                ((MINI_BLOCK_ROWS as f64) * f64::from(exception_rate))
                    .round()
                    .clamp(1.0, (MINI_BLOCK_ROWS - 1) as f64),
            );
            let sparse_bytes =
                id_bytes + SPARSE_EXCEPTION_MASK_BYTES + (exception_count * bit_width).div_ceil(8);
            sum_bytes += dense_group_bytes.min(sparse_bytes) as f64;
        }
        sum_bytes / (sample.chunk_exception_rates.len() as f64)
    };
    // The group-kind table packs four 2-bit kinds per byte.
    let header_and_kinds = SPARSE_MINI_IDS_HEADER_BYTES + group_count.div_ceil(4);
    let mini_ids_wire = header_and_kinds
        + f64_to_usize(
            ((group_count as f64)
                * (constant_fraction * (id_bytes as f64)
                    + (1.0 - constant_fraction) * nonconstant_bytes_average))
                .round(),
        );
    WholeDictionaryPrefilter {
        distinct_estimate,
        unique_bytes_estimate,
        mini_ids_wire,
        whole_dictionary_ram: unique_bytes_estimate + mini_ids_wire,
    }
}

/// Whether [`select_anchor_mode`] may pick `WholeDictionary`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WholeDictionaryCandidate {
    Included,
    /// `WholeDictionary` already aborted mid-encode (cardinality or byte budget exceeded).
    Excluded,
}

pub(super) fn select_anchor_mode<'a>(
    sample: &AnchorSample<'a>,
    settings: EncodeSettings<'_>,
    mut scratch: Option<&mut SymbolScratchSlot>,
    whole_dictionary: WholeDictionaryCandidate,
) -> AnchorChoice<'a> {
    let row_count = sample.row_count();
    let valid_count = sample.valid_count();
    let has_nulls = sample.has_nulls();
    let allow_whole_dictionary = whole_dictionary == WholeDictionaryCandidate::Included;
    // The rows the MDL estimators mine and evaluate: the chunk sample's valid rows, or the
    // whole-block backfill on >90%-NULL blocks. `sample.sampled_valid_count` instead counts the
    // chunk rows that `unique_rows` is drawn from, and only pairs with it. The two differ after the
    // backfill and are not interchangeable.
    let sample_valid_len = sample.radix.rows.len();
    if row_count < 16 || sample_valid_len == 0 || valid_count == 0 {
        return AnchorChoice::Direct(None);
    }

    // `sampled_slots` is `min(row_count, 512)`, and `row_count >= 16` here.
    let scale_all = (row_count as f64) / (sample.sampled_slots as f64);
    let total_raw_estimate = scale_bytes(sample.sampled_bytes as usize, scale_all);
    if total_raw_estimate == 0 {
        return AnchorChoice::Direct(None);
    }

    // --- Exact zero-false-negative pre-filters ---
    let prefilter = estimate_whole_dictionary_prefilter(sample);

    // Fast-path WholeDictionary only when non-null values genuinely repeat
    // (`< sampled_valid_count`).
    if allow_whole_dictionary
        && sample.unique_rows.len() < sample.sampled_valid_count as usize
        && prefilter.whole_dictionary_ram * 4 <= total_raw_estimate
    {
        return AnchorChoice::WholeDictionary;
    }

    // Keep WholeDictionary in the MDL tournament whenever deduplication OR front-coding could beat
    // Direct/Symbol (including high-NULL columns where WholeDictionary avoids dual PackedU32 arrays).
    let whole_dictionary_viable = allow_whole_dictionary
        && sample.unique_rows.len() < sample.sampled_slots as usize
        && prefilter.distinct_estimate < row_count
        && (prefilter.whole_dictionary_ram * 100 <= total_raw_estimate * 65
            || prefilter.distinct_estimate * 2 <= row_count);
    let stride8_prefix_len_max = u32::from(sample.stride8_prefix_len_max);
    let stride8_sample_meta =
        estimate_packed_u32_range(sample.sampled_slots as usize, 0..=stride8_prefix_len_max)
            + sample.stride8_groups as usize * 4;
    let stride8_viable = sample.stride8_non_anchor_lcp as usize > stride8_sample_meta;

    let use_holdout = sample.chunk_count >= 4 && sample_valid_len >= 128;
    let (mine_rows, eval_rows) = if use_holdout {
        split_holdout_chunks(&sample.radix.rows)
    } else {
        (Vec::new(), Vec::new())
    };
    let (mine_slice, eval_slice): (&[&'a [u8]], &[&'a [u8]]) = if use_holdout {
        (&mine_rows, &eval_rows)
    } else {
        (&sample.radix.rows, &sample.radix.rows)
    };

    let prefix_dictionary_candidates = mine_frequent_prefixes(mine_slice, row_count);
    if !whole_dictionary_viable && !stride8_viable && prefix_dictionary_candidates.is_none() {
        return AnchorChoice::Direct(None);
    }

    assert!(
        !eval_slice.is_empty(),
        "the eval rows are the non-empty sample, or odd chunks of a >= 128-row holdout split"
    );
    let eval_scale = (valid_count as f64) / (eval_slice.len() as f64);
    let full_block_eval = !use_holdout && !has_nulls && sample_valid_len == row_count;
    let probe_config = if full_block_eval {
        *settings.config
    } else {
        // Lowering an in-range value toward a bound inside the range keeps it in range.
        settings
            .config
            .with_symbols_max(settings.config.symbols_max().min(1024))
            .and_then(|config| config.with_train_rounds(settings.config.train_rounds().min(3)))
            .expect("min(1024) and min(3) stay inside SYMBOLS_MAX_RANGE and TRAIN_ROUNDS_RANGE")
    };
    let probe_settings = EncodeSettings {
        config: &probe_config,
        seed: settings.seed,
    };
    let row_lens_wire = estimate_packed_u32_slice_scaled(&sample.slot_lens, row_count);
    let context = MdlProbeContext {
        sample,
        eval_slice,
        row_count: narrow(row_count),
        eval_scale,
        row_lens_wire: row_lens_wire as u64,
        full_block_eval,
        settings: probe_settings,
    };

    // --- Candidate 0: Direct ---
    let direct_estimate = estimate_framed_residuals_wire(
        eval_slice,
        &[],
        (!use_holdout).then_some(&sample.radix),
        &context,
        scratch.as_deref_mut(),
    );
    let direct_wire = row_lens_wire + u64_to_usize(direct_estimate.wire_len);
    let direct_trained = if full_block_eval {
        direct_estimate.symbol.and_then(SymbolChoice::into_trained)
    } else {
        None
    };

    let mut best_choice = AnchorChoice::Direct(direct_trained);
    let mut best_wire = direct_wire;
    let prefix_ceiling = (direct_wire * 95) / 100;

    // --- Candidate 1: WholeDictionary ---
    if whole_dictionary_viable {
        let whole_dictionary_wire =
            estimate_whole_dictionary_wire(&context, &prefilter, scratch.as_deref_mut());
        if whole_dictionary_wire < best_wire {
            best_wire = whole_dictionary_wire;
            best_choice = AnchorChoice::WholeDictionary;
        }
    }

    // --- Candidate 2: Stride8Prefix ---
    if stride8_viable {
        let (stride8_wire, trained) = estimate_stride8_wire(&context, scratch.as_deref_mut());
        if stride8_wire <= prefix_ceiling && stride8_wire < best_wire {
            best_wire = stride8_wire;
            best_choice = AnchorChoice::Stride8Prefix(trained);
        }
    }

    // --- Candidate 3: PrefixDictionary ---
    if let Some(prefixes) = prefix_dictionary_candidates {
        let (prefix_dictionary_wire, trained) =
            estimate_prefix_dictionary_wire(&context, &prefixes, scratch);
        if prefix_dictionary_wire <= prefix_ceiling && prefix_dictionary_wire < best_wire {
            best_choice = AnchorChoice::PrefixDictionary {
                prefixes,
                trained_symbol: trained,
            };
        }
    }

    best_choice
}

/// Shortest prefix [`mine_frequent_prefixes`] keeps.
const MINED_PREFIX_LEN_MIN: usize = 12;
/// Row-head bytes hashed by the mining pre-filter, read from every row at least
/// `MINED_PREFIX_LEN_MIN` long.
const MINED_PREFIX_HEAD_BYTES: usize = 4;
// The pre-filter reads `row[..MINED_PREFIX_HEAD_BYTES]`, and the candidate score computes
// `depth - 4`, from rows and depths at least `MINED_PREFIX_LEN_MIN` long.
const _: () = assert!(MINED_PREFIX_LEN_MIN >= MINED_PREFIX_HEAD_BYTES);
const _: () = assert!(MINED_PREFIX_LEN_MIN >= 4);

/// Mine up to [`PREFIX_DICTIONARY_PREFIXES_MAX`] prefix-free frequent prefixes
/// (`len >= MINED_PREFIX_LEN_MIN`) from the sample using exact LCP-interval mining on the sorted
/// sample. Includes an exact 4-byte prefix bucket pre-filter (zero false negatives) so
/// non-prefixed prose/JSON/random columns skip sorting in ~1 us.
fn mine_frequent_prefixes<'a>(sample: &[&'a [u8]], row_count: usize) -> Option<Vec<&'a [u8]>> {
    let sample_len = sample.len();
    if sample_len < 16 {
        return None;
    }
    let support_min = (sample_len / 64).max(4);
    let len_min = MINED_PREFIX_LEN_MIN;

    assert!(
        sample.len() <= usize::from(u16::MAX),
        "the mined sample is at most 512 rows, so u16 bucket counts cannot overflow"
    );
    let mut head_buckets = [0u16; 256];
    let mut any_frequent_head = false;
    for &row in sample {
        if row.len() >= len_min {
            let mut head = [0u8; MINED_PREFIX_HEAD_BYTES];
            head.copy_from_slice(&row[..MINED_PREFIX_HEAD_BYTES]);
            let key = u32::from_le_bytes(head);
            let slot = (key.wrapping_mul(0x9E37_79B1) >> 24) as usize;
            let next = head_buckets[slot] + 1;
            head_buckets[slot] = next;
            if usize::from(next) >= support_min {
                any_frequent_head = true;
            }
        }
    }
    if !any_frequent_head {
        return None;
    }

    let mut sorted = sample.to_vec();
    sorted.sort_unstable();

    let mut candidates: Vec<(&'a [u8], usize)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    for index in 0..sample_len {
        let next_lcp = if index + 1 < sample_len {
            lcp_len(sorted[index], sorted[index + 1]).min(256)
        } else {
            0
        };
        let mut start = index;
        // Bounded: each iteration pops one entry, and at most one entry is pushed per `index`, so
        // this loop runs at most `sample_len` times across the whole scan.
        while let Some(&(interval_start, depth)) = stack.last() {
            if depth <= next_lcp {
                break;
            }
            stack.pop();
            let count = index - interval_start + 1;
            if depth >= len_min && count >= support_min {
                // `depth >= MINED_PREFIX_LEN_MIN >= 4`, so the score cannot underflow.
                candidates.push((&sorted[interval_start][..depth], count * (depth - 4)));
            }
            start = interval_start;
        }
        if next_lcp >= len_min && stack.last().is_none_or(|&(_, depth)| depth < next_lcp) {
            stack.push((start, next_lcp));
        }
    }
    if candidates.is_empty() {
        return None;
    }

    candidates
        .sort_unstable_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(right.0)));
    let mut selected: Vec<&'a [u8]> = Vec::new();
    for (prefix, _) in candidates {
        if selected.len() >= PREFIX_DICTIONARY_PREFIXES_MAX {
            break;
        }
        if selected
            .iter()
            .any(|&existing| existing.starts_with(prefix) || prefix.starts_with(existing))
        {
            continue;
        }
        selected.push(prefix);
    }
    if selected.is_empty() {
        return None;
    }
    assert!(
        selected.len() <= PREFIX_DICTIONARY_PREFIXES_MAX,
        "the selection loop stops at the PrefixDictionary capacity"
    );
    selected.sort_unstable();

    let mut matched_bytes = 0usize;
    for &row in sample {
        let index = selected.partition_point(|&prefix| prefix <= row);
        if index > 0 && row.starts_with(selected[index - 1]) {
            matched_bytes += selected[index - 1].len();
        }
    }
    let prefix_dictionary_bytes: usize = selected.iter().map(|prefix| prefix.len()).sum();
    let matched_full_estimate =
        f64_to_usize((matched_bytes as f64) * (row_count as f64) / (sample_len as f64));
    if matched_full_estimate > prefix_dictionary_bytes + selected.len() * 4 + row_count {
        Some(selected)
    } else {
        None
    }
}

/// Extrapolate a sampled byte count to the full block: `bytes * scale`, rounded to the nearest
/// byte.
fn scale_bytes(bytes: usize, scale: f64) -> usize {
    f64_to_usize(((bytes as f64) * scale).round())
}
