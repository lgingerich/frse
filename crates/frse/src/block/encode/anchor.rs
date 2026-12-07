//! Stage 1 (cross-row anchor framing) block encoders:
//! - [`AnchorMode::WholeDictionary`](crate::AnchorMode::WholeDictionary): lexicographically sorted
//!   deduplicated dictionary with optional front-coding / symbol compression and 64-row mini-block IDs.
//! - [`AnchorMode::Stride8Prefix`](crate::AnchorMode::Stride8Prefix): 1-hop sorted prefix sharing.
//! - [`AnchorMode::PrefixDictionary`](crate::AnchorMode::PrefixDictionary): unsorted top-255 shared prefixes.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use super::residual::{
    ResidualFraming, SymbolChoice, encode_symbol_or_radix64_or_raw, select_symbol_table,
    try_encode_radix4, try_encode_radix64,
};
use super::select::TrainedSymbol;
use super::{ANCHOR_TRAINING_BYTES_MIN, EncodeSettings, OwnedRowSource, SEED_FINGERPRINT_BYTES};
use super::{assert_framed_totals, collect_row_offsets};
use crate::block::{
    AnchorTable, BlockData, FrseBlock, PREFIX_DICTIONARY_PREFIXES_MAX, PrefixFrame, PrefixIndex,
    ResidualData, STRIDE8_ROWS,
};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::codecs::radix::{Radix64Candidate, RadixSample, discover_radix64_sample};
use crate::codecs::symbol::{SymbolScratchSlot, SymbolTable};
use crate::config::{
    DECODE_BUFFER_PADDING, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX,
    WHOLE_DICTIONARY_DISTINCT_PERCENT_MAX, WHOLE_DICTIONARY_FALLBACK_ROWS_MIN,
};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::wire::{packed_u32_slice_wire_len, write_packed_u32_slice};
use crate::util::{narrow, shrink_if_oversized};

/// Zero-allocation `RowSource` view of `Stride8Prefix` residuals (`&rows.row(i)[prefix_lens[i]..]`).
struct Stride8Residuals<'b, R> {
    rows: &'b R,
    prefix_lens: &'b [u16],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for Stride8Residuals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn is_valid(&self, index: usize) -> bool {
        self.rows.is_valid(index)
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
        if !self.rows.is_valid(index) {
            return &[];
        }
        let row = self.rows.row(index);
        &row[usize::from(self.prefix_lens[index])..]
    }
}

/// Zero-allocation `RowSource` view of `PrefixDictionary` residuals.
struct PrefixDictionaryResiduals<'b, R> {
    rows: &'b R,
    row_anchors: &'b [u8],
    anchor_offsets: &'b [u32],
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for PrefixDictionaryResiduals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn is_valid(&self, index: usize) -> bool {
        self.rows.is_valid(index)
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
        if !self.rows.is_valid(index) {
            return &[];
        }
        let anchor_id = usize::from(self.row_anchors[index]);
        let prefix_len =
            (self.anchor_offsets[anchor_id + 1] - self.anchor_offsets[anchor_id]) as usize;
        &self.rows.row(index)[prefix_len..]
    }
}

/// Encoded residual stream plus the anchor-payload compression chosen alongside it.
struct PrefixFramePayload {
    residuals: ResidualData,
    anchors: AnchorCompression,
}

/// `Symbol`-compressed anchor payload, or all `None` when the raw anchors are smaller.
#[derive(Default)]
struct AnchorCompression {
    wire_compressed: Option<Vec<u8>>,
    symbol_table: Option<Arc<SymbolTable>>,
    /// Set when `symbol_table` is the caller's seed dictionary.
    seed_fingerprint: Option<u128>,
}

struct WholeDictionaryDedup {
    anchor_data: Vec<u8>,
    anchor_offsets: Vec<u32>,
    ids: Vec<u32>,
    total_raw: u32,
    anchor_len_max: u32,
}

/// Sort deduplicated `WholeDictionary` anchors in strict unsigned byte lexicographic order and
/// remap `ids` accordingly. Skips sorting/copying when the anchors are already strictly ascending.
fn sort_whole_dictionary_anchors(dedup: &mut WholeDictionaryDedup) {
    let distinct = dedup
        .anchor_offsets
        .len()
        .checked_sub(1)
        .expect("anchor_offsets is a prefix-sum array seeded with offsets[0]");
    if distinct <= 1 {
        return;
    }
    fn slice_at<'a>(data: &'a [u8], offsets: &[u32], id: usize) -> &'a [u8] {
        &data[offsets[id] as usize..offsets[id + 1] as usize]
    }
    let already_sorted = (1..distinct).all(|index| {
        slice_at(&dedup.anchor_data, &dedup.anchor_offsets, index - 1)
            < slice_at(&dedup.anchor_data, &dedup.anchor_offsets, index)
    });
    if already_sorted {
        return;
    }

    let mut order: Vec<u32> = (0..narrow::<u32, _>(distinct)).collect();
    order.sort_unstable_by(|&left_id, &right_id| {
        slice_at(&dedup.anchor_data, &dedup.anchor_offsets, left_id as usize).cmp(slice_at(
            &dedup.anchor_data,
            &dedup.anchor_offsets,
            right_id as usize,
        ))
    });

    let mut remap = vec![0u32; distinct];
    let mut sorted_data = Vec::with_capacity(dedup.anchor_data.len());
    let mut sorted_offsets = Vec::with_capacity(distinct + 1);
    sorted_offsets.push(0u32);
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id as usize] = narrow(new_id);
        sorted_data.extend_from_slice(slice_at(
            &dedup.anchor_data,
            &dedup.anchor_offsets,
            old_id as usize,
        ));
        sorted_offsets.push(narrow(sorted_data.len()));
    }
    for row_anchor_id in &mut dedup.ids {
        *row_anchor_id = remap[*row_anchor_id as usize];
    }
    dedup.anchor_data = sorted_data;
    dedup.anchor_offsets = sorted_offsets;
}

impl FrseBlock {
    fn deduplicate_whole_dictionary_rows<'a, R: RowSource<'a>>(
        rows: &R,
    ) -> Option<WholeDictionaryDedup> {
        let row_count = rows.len();
        let distinct_max = if row_count >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN {
            (row_count * WHOLE_DICTIONARY_DISTINCT_PERCENT_MAX) / 100
        } else {
            usize::MAX
        };
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(512);
        anchor_offsets.push(0u32);
        let mut seen_values: HashMap<&[u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(row_count);
        let mut total_raw = 0u32;
        let mut anchor_len_max = 0u32;
        let mut empty_anchor_id: Option<u32> = None;

        for row_index in 0..row_count {
            if !rows.is_valid(row_index) {
                let anchor_id = match empty_anchor_id {
                    Some(existing_id) => existing_id,
                    None => {
                        let resolved_id = if let Some(&existing_id) = seen_values.get(&b""[..]) {
                            existing_id
                        } else {
                            let next_distinct = anchor_offsets.len();
                            if next_distinct > distinct_max {
                                return None;
                            }
                            let new_id: u32 = narrow(next_distinct - 1);
                            anchor_offsets.push(narrow(anchor_data.len()));
                            seen_values.insert(&b""[..], new_id);
                            new_id
                        };
                        empty_anchor_id = Some(resolved_id);
                        resolved_id
                    }
                };
                ids.push(anchor_id);
                continue;
            }
            let row = rows.row(row_index);
            // The source checked every row and their total against the `u32` block byte limit.
            let row_len: u32 = narrow(row.len());
            total_raw += row_len;
            let anchor_id = if let Some(&existing_id) = seen_values.get(row) {
                existing_id
            } else {
                let next_distinct = anchor_offsets.len();
                if next_distinct > distinct_max
                    // Cannot overflow: both lengths are within the `u32` block byte limit.
                    || (next_distinct >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN
                        && anchor_data.len() + row.len() > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX)
                {
                    return None;
                }
                let new_id: u32 = narrow(next_distinct - 1);
                anchor_data.extend_from_slice(row);
                anchor_offsets.push(narrow(anchor_data.len()));
                anchor_len_max = anchor_len_max.max(row_len);
                seen_values.insert(row, new_id);
                if row.is_empty() {
                    empty_anchor_id = Some(new_id);
                }
                new_id
            };
            ids.push(anchor_id);
        }
        // `seen_values` drops on return, freeing dedup memory before MiniBlockIds / SymbolTable.
        Some(WholeDictionaryDedup {
            anchor_data,
            anchor_offsets,
            ids,
            total_raw,
            anchor_len_max,
        })
    }

    pub(super) fn encode_whole_dictionary<'a, R: OwnedRowSource<'a>>(
        rows: R,
        settings: EncodeSettings<'_>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Result<Self, R> {
        let row_count = rows.len();
        let Some(mut dedup) = Self::deduplicate_whole_dictionary_rows(&rows) else {
            return Err(rows);
        };
        sort_whole_dictionary_anchors(&mut dedup);
        let WholeDictionaryDedup {
            mut anchor_data,
            mut anchor_offsets,
            ids,
            total_raw,
            anchor_len_max,
        } = dedup;

        let distinct = anchor_offsets.len() - 1;
        let Some(mini_ids) = MiniBlockIds::encode(&ids, distinct) else {
            return Err(rows);
        };

        let group_count = mini_ids.group_count();
        let mut group_out_offsets = Vec::with_capacity(group_count + 1);
        group_out_offsets.push(0u32);
        let mut running_bytes = 0u32;
        for group_index in 0..group_count {
            let base_row = group_index * MINI_BLOCK_ROWS;
            let group_row_count = (row_count - base_row).min(MINI_BLOCK_ROWS);
            match mini_ids.group_kind(group_index) {
                GroupKind::Constant(constant_id) => {
                    let entry_len = anchor_offsets[constant_id as usize + 1]
                        - anchor_offsets[constant_id as usize];
                    running_bytes += entry_len * narrow::<u32, _>(group_row_count);
                }
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    let exception_count = exception_mask.count_ones() as usize;
                    let base_len =
                        anchor_offsets[base_id as usize + 1] - anchor_offsets[base_id as usize];
                    running_bytes += base_len * narrow::<u32, _>(group_row_count - exception_count);
                    let mut mask = exception_mask;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        let anchor_id = ids[base_row + lane] as usize;
                        running_bytes += anchor_offsets[anchor_id + 1] - anchor_offsets[anchor_id];
                        mask &= mask - 1;
                    }
                }
                GroupKind::Packed => {
                    for &anchor_id in &ids[base_row..base_row + group_row_count] {
                        running_bytes += anchor_offsets[anchor_id as usize + 1]
                            - anchor_offsets[anchor_id as usize];
                    }
                }
            }
            group_out_offsets.push(running_bytes);
        }
        assert_eq!(
            running_bytes, total_raw,
            "mini-block groups cover every row, and NULL rows map to the empty anchor"
        );
        drop(ids);

        let anchor_slices: Vec<&[u8]> = (0..distinct)
            .map(|anchor_id| {
                &anchor_data
                    [anchor_offsets[anchor_id] as usize..anchor_offsets[anchor_id + 1] as usize]
            })
            .collect();

        let compressed_anchors =
            compress_whole_dictionary_anchors(&anchor_data, &anchor_slices, settings, scratch);
        let mut wire_compressed = compressed_anchors.wire_compressed;
        let final_symbol_table = compressed_anchors.symbol_table;
        let final_seed_fingerprint = compressed_anchors.seed_fingerprint;
        let front_coded_lcp_wire = compressed_anchors.front_coded_lcp_wire;
        drop(anchor_slices);

        anchor_data.resize(anchor_data.len() + DECODE_BUFFER_PADDING as usize, 0);
        shrink_if_oversized(&mut anchor_data);
        shrink_if_oversized(&mut anchor_offsets);
        if let Some(ref mut compressed_buffer) = wire_compressed {
            shrink_if_oversized(compressed_buffer);
        }

        let anchors = AnchorTable {
            data: anchor_data,
            offsets: anchor_offsets,
            hashes: OnceLock::new(),
            wire_compressed,
            front_coded_lcp_wire,
            len_max: anchor_len_max,
        };

        let (validity, null_count) = rows.into_validity();
        assert!(
            null_count as usize <= row_count,
            "a block cannot hold more NULLs than rows"
        );
        let mut block = Self {
            row_count: narrow(row_count),
            total_raw_bytes: total_raw,
            validity,
            null_count,
            has_checksum: settings.config.checksum,
            zone_map: OnceLock::new(),
            symbol_table: final_symbol_table,
            external_seed_fingerprint: final_seed_fingerprint,
            data: BlockData::WholeDictionary {
                anchors,
                ids: mini_ids,
                group_out_offsets,
            },
            wire_len: 0,
        };
        block.wire_len = block.compute_wire_len();
        Ok(block)
    }

    pub(super) fn encode_stride8_prefix<'a, R: OwnedRowSource<'a>>(
        rows: R,
        settings: EncodeSettings<'_>,
        trained_symbol: Option<TrainedSymbol>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let row_count = rows.len();
        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        let anchor_count = row_count.div_ceil(STRIDE8_ROWS);
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(anchor_count + 1);
        anchor_offsets.push(0u32);
        let mut prefix_lens = Vec::with_capacity(row_count);
        let mut anchor_len_max = 0usize;
        let mut total_residual_bytes = 0usize;

        for group_index in 0..anchor_count {
            let base_row = group_index * STRIDE8_ROWS;
            let end = (base_row + STRIDE8_ROWS).min(row_count);
            let mut anchor: &[u8] = &[];
            for row_index in base_row..end {
                if rows.is_valid(row_index) {
                    anchor = rows.row(row_index);
                    break;
                }
            }
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(narrow(anchor_data.len()));
            anchor_len_max = anchor_len_max.max(anchor.len());

            for row_index in base_row..end {
                if !rows.is_valid(row_index) {
                    prefix_lens.push(0u16);
                    continue;
                }
                let row = rows.row(row_index);
                // Prefix lengths are stored as `u16`. Clamping is lossless: a shorter shared
                // prefix is still a prefix, and the remaining bytes go to the residual.
                let prefix_len = lcp_len(anchor, row).min(usize::from(u16::MAX));
                prefix_lens.push(narrow(prefix_len));
                total_residual_bytes += row.len() - prefix_len;
            }
        }

        let residual_view = Stride8Residuals {
            rows: &rows,
            prefix_lens: &prefix_lens,
        };
        let PrefixFramePayload {
            residuals: residual_data,
            anchors:
                AnchorCompression {
                    mut wire_compressed,
                    symbol_table: final_symbol_table,
                    seed_fingerprint: final_seed_fingerprint,
                },
        } = encode_prefix_frame_payload(
            AnchorBytes {
                data: &anchor_data,
                offsets: &anchor_offsets,
            },
            &residual_view,
            total_residual_bytes,
            settings,
            trained_symbol,
            scratch,
        );

        anchor_data.resize(anchor_data.len() + DECODE_BUFFER_PADDING as usize, 0);
        shrink_if_oversized(&mut anchor_data);
        if let Some(ref mut compressed_buffer) = wire_compressed {
            shrink_if_oversized(compressed_buffer);
        }
        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
                wire_compressed,
                front_coded_lcp_wire: None,
                len_max: narrow(anchor_len_max),
            },
            index: PrefixIndex::Stride8 { prefix_lens },
        };
        assert_framed_totals(&row_out_offsets, row_count, total_raw_bytes);
        let (validity, null_count) = rows.into_validity();
        assert!(
            null_count as usize <= row_count,
            "a block cannot hold more NULLs than rows"
        );
        let mut block = Self {
            row_count: narrow(row_count),
            total_raw_bytes: narrow(total_raw_bytes),
            validity,
            null_count,
            has_checksum: settings.config.checksum,
            zone_map: OnceLock::new(),
            symbol_table: final_symbol_table,
            external_seed_fingerprint: final_seed_fingerprint,
            data: BlockData::Framed {
                prefix: Some(prefix),
                row_out_offsets,
                residuals: residual_data,
            },
            wire_len: 0,
        };
        block.wire_len = block.compute_wire_len();
        block
    }

    pub(super) fn encode_prefix_dictionary<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sorted_prefixes: &[&[u8]],
        settings: EncodeSettings<'_>,
        trained_symbol: Option<TrainedSymbol>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let row_count = rows.len();
        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        let buckets = prefix_first_byte_buckets(sorted_prefixes);
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(sorted_prefixes.len() + 2);
        // Anchor 0 is always the empty prefix "" (eliminates any sentinel value).
        anchor_offsets.push(0u32);
        anchor_offsets.push(0u32);
        let mut anchor_len_max = 0usize;
        for &prefix in sorted_prefixes {
            anchor_data.extend_from_slice(prefix);
            anchor_offsets.push(narrow(anchor_data.len()));
            anchor_len_max = anchor_len_max.max(prefix.len());
        }

        let mut row_anchors = Vec::with_capacity(row_count);
        let mut total_residual_bytes = 0usize;
        for row_index in 0..row_count {
            if !rows.is_valid(row_index) {
                row_anchors.push(0u8);
                continue;
            }
            let row = rows.row(row_index);
            let mut matched: Option<(usize, &[u8])> = None;
            if let Some(&first_byte) = row.first() {
                let (bucket_start, bucket_end) = buckets[usize::from(first_byte)];
                let (bucket_start, bucket_end) =
                    (usize::from(bucket_start), usize::from(bucket_end));
                if bucket_start < bucket_end {
                    if bucket_end - bucket_start == 1 {
                        let prefix = sorted_prefixes[bucket_start];
                        if row.starts_with(prefix) {
                            matched = Some((bucket_start, prefix));
                        }
                    } else {
                        let bucket = &sorted_prefixes[bucket_start..bucket_end];
                        let position = bucket.partition_point(|&prefix| prefix <= row);
                        if position > 0 && row.starts_with(bucket[position - 1]) {
                            matched = Some((bucket_start + position - 1, bucket[position - 1]));
                        }
                    }
                }
            }
            if let Some((prefix_index, prefix)) = matched {
                row_anchors.push(narrow(prefix_index + 1));
                total_residual_bytes += row.len() - prefix.len();
            } else {
                row_anchors.push(0u8);
                total_residual_bytes += row.len();
            }
        }

        let residual_view = PrefixDictionaryResiduals {
            rows: &rows,
            row_anchors: &row_anchors,
            anchor_offsets: &anchor_offsets,
        };
        let PrefixFramePayload {
            residuals: residual_data,
            anchors:
                AnchorCompression {
                    mut wire_compressed,
                    symbol_table: final_symbol_table,
                    seed_fingerprint: final_seed_fingerprint,
                },
        } = encode_prefix_frame_payload(
            AnchorBytes {
                data: &anchor_data,
                offsets: &anchor_offsets,
            },
            &residual_view,
            total_residual_bytes,
            settings,
            trained_symbol,
            scratch,
        );

        anchor_data.resize(anchor_data.len() + DECODE_BUFFER_PADDING as usize, 0);
        shrink_if_oversized(&mut anchor_data);
        if let Some(ref mut compressed_buffer) = wire_compressed {
            shrink_if_oversized(compressed_buffer);
        }
        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
                wire_compressed,
                front_coded_lcp_wire: None,
                len_max: narrow(anchor_len_max),
            },
            index: PrefixIndex::Dictionary { row_anchors },
        };
        assert_framed_totals(&row_out_offsets, row_count, total_raw_bytes);
        let (validity, null_count) = rows.into_validity();
        assert!(
            null_count as usize <= row_count,
            "a block cannot hold more NULLs than rows"
        );
        let mut block = Self {
            row_count: narrow(row_count),
            total_raw_bytes: narrow(total_raw_bytes),
            validity,
            null_count,
            has_checksum: settings.config.checksum,
            zone_map: OnceLock::new(),
            symbol_table: final_symbol_table,
            external_seed_fingerprint: final_seed_fingerprint,
            data: BlockData::Framed {
                prefix: Some(prefix),
                row_out_offsets,
                residuals: residual_data,
            },
            wire_len: 0,
        };
        block.wire_len = block.compute_wire_len();
        block
    }
}

/// O(1) first-byte bucket table indexing `sorted_prefixes`: bucket `b` is the index range of the
/// prefixes starting with byte `b` (sorted prefixes sharing a first byte are contiguous).
fn prefix_first_byte_buckets(sorted_prefixes: &[&[u8]]) -> [(u8, u8); 256] {
    // The capacity keeps every bucket bound in `u8`.
    assert!(
        sorted_prefixes.len() <= PREFIX_DICTIONARY_PREFIXES_MAX,
        "mine_frequent_prefixes keeps at most PREFIX_DICTIONARY_PREFIXES_MAX prefixes"
    );
    assert!(
        sorted_prefixes.iter().all(|prefix| !prefix.is_empty()),
        "mined prefixes are at least MINED_PREFIX_LEN_MIN bytes; anchor 0 is the only empty one"
    );
    let mut buckets = [(0u8, 0u8); 256];
    let mut covered = 0usize;
    for bucket in sorted_prefixes.chunk_by(|left, right| left[0] == right[0]) {
        let end = covered + bucket.len();
        buckets[usize::from(bucket[0][0])] = (narrow(covered), narrow(end));
        covered = end;
    }
    assert_eq!(
        covered,
        sorted_prefixes.len(),
        "chunk_by covers every prefix"
    );
    buckets
}

/// Concatenated anchor bytes and their prefix-sum offsets (`offsets[0] == 0`; anchor `i` is
/// `data[offsets[i]..offsets[i + 1]]`).
#[derive(Clone, Copy)]
struct AnchorBytes<'a> {
    data: &'a [u8],
    offsets: &'a [u32],
}

/// Shared uniform residual coding + MDL-gated anchor-compression pipeline for both
/// `Stride8Prefix` and `PrefixDictionary`.
fn encode_prefix_frame_payload<'a, R: RowSource<'a>>(
    anchors: AnchorBytes<'a>,
    residuals: &R,
    total_residual_bytes: usize,
    settings: EncodeSettings<'_>,
    trained_symbol: Option<TrainedSymbol>,
    mut scratch: Option<&mut SymbolScratchSlot>,
) -> PrefixFramePayload {
    let AnchorBytes {
        data: anchor_data,
        offsets: anchor_offsets,
    } = anchors;
    let anchor_count = anchor_offsets.len() - 1;
    let anchor_slices: Vec<&[u8]> = (0..anchor_count)
        .map(|anchor_id| {
            &anchor_data[anchor_offsets[anchor_id] as usize..anchor_offsets[anchor_id + 1] as usize]
        })
        .collect();

    let residual_sample = if total_residual_bytes > 0 {
        Some(RadixSample::from_source(residuals))
    } else {
        None
    };

    let mut fast_residual: Option<ResidualData> = None;
    let mut deferred_radix64: Option<Radix64Candidate> = None;
    if total_residual_bytes == 0 {
        fast_residual = Some(ResidualData::Empty);
    } else if let Some(ref sample) = residual_sample {
        if let Some(radix4_residuals) = try_encode_radix4(residuals, sample, total_residual_bytes) {
            fast_residual = Some(radix4_residuals);
        } else if let Some(candidate) = discover_radix64_sample(sample) {
            if candidate.high_entropy {
                if let Some(radix64_residuals) =
                    try_encode_radix64(residuals, total_residual_bytes, candidate)
                {
                    fast_residual = Some(radix64_residuals);
                }
            } else {
                deferred_radix64 = Some(candidate);
            }
        }
    }

    if let Some(residual_data) = fast_residual {
        return PrefixFramePayload {
            residuals: residual_data,
            anchors: compress_anchors_standalone(anchor_data, &anchor_slices, settings, scratch),
        };
    }

    let choice = match trained_symbol {
        Some((symbol_table, encoder)) => SymbolChoice::Trained(symbol_table, encoder),
        None => select_symbol_table(residuals, &anchor_slices, settings, scratch.as_deref_mut()),
    };

    let residual_data = encode_symbol_or_radix64_or_raw(
        residuals,
        total_residual_bytes,
        &choice,
        deferred_radix64,
        ResidualFraming::Prefixed,
        scratch,
    );

    let residuals_use_symbol = matches!(residual_data, ResidualData::Symbol { .. });
    let anchor_symbol_table_cost = if residuals_use_symbol {
        0
    } else {
        choice.wire_overhead()
    };
    let wire_compressed = if choice.symbol_table().symbol_count > 0
        && !anchor_data.is_empty()
        && choice.encoder().covers_all_bytes(anchor_data)
    {
        let mut compressed = Vec::with_capacity(anchor_data.len());
        choice.encoder().encode(anchor_data, &mut compressed);
        if anchor_symbol_table_cost + compressed.len() < anchor_data.len() {
            shrink_if_oversized(&mut compressed);
            Some(compressed)
        } else {
            None
        }
    } else {
        None
    };

    let uses_symbol = wire_compressed.is_some() || residuals_use_symbol;
    let final_symbol_table = uses_symbol.then(|| choice.symbol_table_arc());
    let final_seed_fingerprint = if uses_symbol {
        choice.seed_fingerprint()
    } else {
        None
    };
    PrefixFramePayload {
        residuals: residual_data,
        anchors: AnchorCompression {
            wire_compressed,
            symbol_table: final_symbol_table,
            seed_fingerprint: final_seed_fingerprint,
        },
    }
}

/// Compress strictly sorted `WholeDictionary` anchors, applying wire-only front-coding
/// (`EXT_ANCHOR_FRONT_CODED`) before optional `SymbolTable` compression whenever adjacent shared
/// prefixes strictly reduce total wire bytes.
struct WholeDictionaryAnchorCompression {
    wire_compressed: Option<Vec<u8>>,
    symbol_table: Option<Arc<SymbolTable>>,
    seed_fingerprint: Option<u128>,
    front_coded_lcp_wire: Option<Vec<u8>>,
}

fn compress_whole_dictionary_anchors(
    anchor_data: &[u8],
    anchor_slices: &[&[u8]],
    settings: EncodeSettings<'_>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> WholeDictionaryAnchorCompression {
    let distinct = anchor_slices.len();
    if distinct < 2 || anchor_data.is_empty() {
        let AnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
        } = compress_anchors_standalone(anchor_data, anchor_slices, settings, scratch);
        return WholeDictionaryAnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
            front_coded_lcp_wire: None,
        };
    }

    let mut lcp_lens = Vec::with_capacity(distinct - 1);
    let mut total_lcp = 0usize;
    for index in 1..distinct {
        let shared = lcp_len(anchor_slices[index - 1], anchor_slices[index]);
        lcp_lens.push(narrow(shared));
        total_lcp += shared;
    }
    let lcp_wire_bytes = packed_u32_slice_wire_len(&lcp_lens);
    if total_lcp <= lcp_wire_bytes {
        let AnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
        } = compress_anchors_standalone(anchor_data, anchor_slices, settings, scratch);
        return WholeDictionaryAnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
            front_coded_lcp_wire: None,
        };
    }

    let encode_lcp_wire = |lens: &[u32]| {
        let mut buffer = Vec::with_capacity(lcp_wire_bytes);
        write_packed_u32_slice(lens, &mut buffer);
        buffer
    };

    let front_coded_raw_wire = lcp_wire_bytes + (anchor_data.len() - total_lcp);
    // When LCP removes >3x its own metadata overhead (or when `SymbolTable` won't run on tiny
    // unseeded tables), front-code first and optionally `Symbol`-compress the shorter suffixes.
    if total_lcp > lcp_wire_bytes * 3
        || (anchor_data.len() < ANCHOR_TRAINING_BYTES_MIN && settings.seed.is_none())
    {
        let mut suffix_data = Vec::with_capacity(anchor_data.len() - total_lcp);
        let mut suffix_slices = Vec::with_capacity(distinct);
        suffix_data.extend_from_slice(anchor_slices[0]);
        suffix_slices.push(anchor_slices[0]);
        for index in 1..distinct {
            let shared = lcp_lens[index - 1] as usize;
            let suffix = &anchor_slices[index][shared..];
            suffix_data.extend_from_slice(suffix);
            suffix_slices.push(suffix);
        }
        let AnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
        } = compress_anchors_standalone(&suffix_data, &suffix_slices, settings, scratch);
        return WholeDictionaryAnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
            front_coded_lcp_wire: Some(encode_lcp_wire(&lcp_lens)),
        };
    }

    // Marginal-LCP band (`1x < total_lcp / lcp_wire <= 3x`): try plain `Symbol` first so short
    // prefixes can fuse into multi-byte symbols; fall back to front-coded raw if plain `Symbol`
    // does not beat it.
    let AnchorCompression {
        wire_compressed,
        symbol_table,
        seed_fingerprint,
    } = compress_anchors_standalone(anchor_data, anchor_slices, settings, scratch);
    if let (Some(compressed), Some(table)) = (&wire_compressed, &symbol_table) {
        let symbol_table_overhead = if seed_fingerprint.is_some() {
            SEED_FINGERPRINT_BYTES
        } else {
            table.wire_len()
        };
        if symbol_table_overhead + compressed.len() < front_coded_raw_wire {
            return WholeDictionaryAnchorCompression {
                wire_compressed,
                symbol_table,
                seed_fingerprint,
                front_coded_lcp_wire: None,
            };
        }
    }
    WholeDictionaryAnchorCompression {
        wire_compressed: None,
        symbol_table: None,
        seed_fingerprint: None,
        front_coded_lcp_wire: Some(encode_lcp_wire(&lcp_lens)),
    }
}

/// Compress standalone `anchor_data` (used by `WholeDictionary` and by `PrefixFrame` blocks whose
/// residuals did not use `Symbol`), reusing `seed` if it covers `anchor_data` or training a
/// per-block dictionary only when `anchor_data` is large enough to amortize it.
fn compress_anchors_standalone(
    anchor_data: &[u8],
    anchor_slices: &[&[u8]],
    settings: EncodeSettings<'_>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> AnchorCompression {
    if anchor_data.is_empty() {
        return AnchorCompression::default();
    }
    if let Some(seed_dictionary) = settings.seed {
        let encoder = seed_dictionary.encoder();
        if seed_dictionary.symbol_table.symbol_count > 0 && encoder.covers_all_bytes(anchor_data) {
            let mut compressed = Vec::with_capacity(anchor_data.len());
            encoder.encode(anchor_data, &mut compressed);
            return if SEED_FINGERPRINT_BYTES + compressed.len() < anchor_data.len() {
                shrink_if_oversized(&mut compressed);
                AnchorCompression {
                    wire_compressed: Some(compressed),
                    symbol_table: Some(Arc::clone(&seed_dictionary.symbol_table)),
                    seed_fingerprint: Some(seed_dictionary.fingerprint()),
                }
            } else {
                AnchorCompression::default()
            };
        }
    }
    if anchor_data.len() < ANCHOR_TRAINING_BYTES_MIN {
        return AnchorCompression::default();
    }
    let (symbol_table, encoder) =
        SymbolTable::train_scaled(&anchor_slices, 0, settings.config, scratch);
    if symbol_table.symbol_count > 0 {
        let mut compressed = Vec::with_capacity(anchor_data.len());
        encoder.encode(anchor_data, &mut compressed);
        if symbol_table.wire_len() + compressed.len() < anchor_data.len() {
            shrink_if_oversized(&mut compressed);
            return AnchorCompression {
                wire_compressed: Some(compressed),
                symbol_table: Some(symbol_table),
                seed_fingerprint: None,
            };
        }
    }
    AnchorCompression::default()
}
