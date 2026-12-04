//! Block encoding pipeline: per-mode 1-hop anchor encoders (`WholeDictionary`, `Stride8Prefix`,
//! `PrefixDictionary`, `Direct`) and MDL-gated uniform residual coding (`SkeletonNibble16`, `Nibble16`,
//! `Radix64`, `Symbol`, `Raw`, `Empty`).
//!
//! Submodules:
//! - [`select`]: Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, prefix mining,
//!   and holdout sample-based MDL anchor selection.

mod select;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use select::{AnchorChoice, TrainedSymbol, collect_anchor_sample, select_anchor_mode};

use super::{AnchorTable, BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::codecs::radix::{
    Alphabet64, Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample,
    discover_radix64_sample, encode_with_pfor_exceptions, radix64_beats_ceiling,
    refine_radix64_alphabet,
};
use crate::codecs::symbol::{SeedDictionary, SymbolEncoder, SymbolScratchSlot, SymbolTable};
use crate::config::{
    CodecConfig, DECODE_BUFFER_PADDING, WHOLE_DICT_FALLBACK_MIN_ROWS, WHOLE_DICT_MAX_ANCHOR_BYTES,
    WHOLE_DICT_MAX_DISTINCT_PCT,
};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::shrink_if_oversized;
use crate::util::wire::{
    packed_u32_lens_wire_bytes, packed_u32_slice_wire_bytes, write_packed_u32_slice,
};

/// Selected symbol dictionary & encoder (either a borrowed external [`SeedDictionary`] or a
/// freshly trained per-block dictionary).
pub(super) enum SymbolChoice<'s> {
    Seed(&'s SeedDictionary),
    Trained(Arc<SymbolTable>, Box<SymbolEncoder>),
}

impl<'s> SymbolChoice<'s> {
    #[inline]
    pub(super) fn table(&self) -> &SymbolTable {
        match self {
            Self::Seed(seed) => &seed.table,
            Self::Trained(dict, _) => dict,
        }
    }

    #[inline]
    pub(super) fn table_arc(&self) -> Arc<SymbolTable> {
        match self {
            Self::Seed(seed) => Arc::clone(&seed.table),
            Self::Trained(dict, _) => Arc::clone(dict),
        }
    }

    #[inline]
    pub(super) fn encoder(&self) -> &SymbolEncoder {
        match self {
            Self::Seed(seed) => seed.encoder(),
            Self::Trained(_, encoder) => encoder,
        }
    }

    #[inline]
    pub(super) fn seed_fingerprint(&self) -> Option<u128> {
        match self {
            Self::Seed(seed) => Some(seed.fingerprint()),
            Self::Trained(_, _) => None,
        }
    }

    #[inline]
    pub(super) fn wire_overhead(&self) -> usize {
        match self {
            Self::Seed(_) => 16,
            Self::Trained(dict, _) => dict.wire_bytes(),
        }
    }

    #[inline]
    pub(super) fn into_trained(self) -> Option<TrainedSymbol> {
        match self {
            Self::Seed(_) => None,
            Self::Trained(dict, encoder) => Some((dict, encoder)),
        }
    }
}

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
    fn is_valid(&self, idx: usize) -> bool {
        self.rows.is_valid(idx)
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
    fn row(&self, idx: usize) -> &'b [u8] {
        if !self.rows.is_valid(idx) {
            return &[];
        }
        let row = self.rows.row(idx);
        &row[usize::from(self.prefix_lens[idx])..]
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
    fn is_valid(&self, idx: usize) -> bool {
        self.rows.is_valid(idx)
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
    fn row(&self, idx: usize) -> &'b [u8] {
        if !self.rows.is_valid(idx) {
            return &[];
        }
        let anchor_id = usize::from(self.row_anchors[idx]);
        let prefix_len =
            (self.anchor_offsets[anchor_id + 1] - self.anchor_offsets[anchor_id]) as usize;
        &self.rows.row(idx)[prefix_len..]
    }
}

/// Ownership helper to extract canonical validity bytes out of a validated `RowSource`.
pub(super) trait OwnedRowSource<'a>: RowSource<'a> + Sized {
    fn into_validity(self) -> (Option<Vec<u8>>, usize);
}

impl<'a> OwnedRowSource<'a> for crate::util::input::SliceRows<'a> {
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, usize) {
        self.take_validity()
    }
}

impl<'a, O: crate::util::input::ColumnOffset> OwnedRowSource<'a>
    for crate::util::input::FlatRows<'a, O>
{
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, usize) {
        self.take_validity()
    }
}

type PrefixFramePayload = (
    ResidualData,
    Option<Vec<u8>>,
    Option<Arc<SymbolTable>>,
    Option<u128>,
);

struct WholeDictionaryDedup {
    anchor_data: Vec<u8>,
    anchor_offsets: Vec<u32>,
    ids: Vec<u32>,
    total_raw: u32,
    max_anchor_len: usize,
}

/// Sort deduplicated `WholeDictionary` anchors in strict unsigned byte lexicographic order and
/// remap `ids` accordingly. Skips sorting/copying when the anchors are already strictly ascending.
fn sort_whole_dictionary_anchors(dedup: &mut WholeDictionaryDedup) {
    let distinct = dedup.anchor_offsets.len().saturating_sub(1);
    if distinct <= 1 {
        return;
    }
    fn slice_at<'a>(data: &'a [u8], offsets: &[u32], id: usize) -> &'a [u8] {
        &data[offsets[id] as usize..offsets[id + 1] as usize]
    }
    let already_sorted = (1..distinct).all(|idx| {
        slice_at(&dedup.anchor_data, &dedup.anchor_offsets, idx - 1)
            < slice_at(&dedup.anchor_data, &dedup.anchor_offsets, idx)
    });
    if already_sorted {
        return;
    }

    let mut order: Vec<u32> = (0..distinct as u32).collect();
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
        remap[old_id as usize] = new_id as u32;
        sorted_data.extend_from_slice(slice_at(
            &dedup.anchor_data,
            &dedup.anchor_offsets,
            old_id as usize,
        ));
        sorted_offsets.push(sorted_data.len() as u32);
    }
    for row_anchor_id in &mut dedup.ids {
        *row_anchor_id = remap[*row_anchor_id as usize];
    }
    dedup.anchor_data = sorted_data;
    dedup.anchor_offsets = sorted_offsets;
}

impl FrseBlock {
    pub(super) fn encode_source<'a, R: OwnedRowSource<'a>>(
        rows: R,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        mut scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        if num_rows == 0 {
            return Self::empty_block(config.checksum);
        }

        // All-NULL block: store compactly as `WholeDictionary` (1 constant `""` anchor -> 4B per 64 rows)
        // for `>= 16` rows, or `Direct + Empty` for tiny blocks.
        if rows.null_count() == num_rows {
            let rows = if num_rows >= 16 {
                match Self::encode_whole_dictionary(rows, config, seed, scratch) {
                    Ok(block) => return block,
                    Err(rows) => rows,
                }
            } else {
                rows
            };
            let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                total_raw_bytes,
                validity,
                null_count,
                config.checksum,
                row_out_offsets,
                ResidualData::Empty,
                None,
                None,
            );
        }

        let valid_rows = num_rows - rows.null_count();
        let sample = collect_anchor_sample(&rows);
        let choice = select_anchor_mode(
            &sample,
            num_rows,
            valid_rows,
            rows.has_nulls(),
            config,
            seed,
            scratch.as_deref_mut(),
            true,
        );
        let (rows, choice) = match choice {
            AnchorChoice::WholeDictionary => {
                match Self::encode_whole_dictionary(rows, config, seed, scratch.as_deref_mut()) {
                    Ok(block) => return block,
                    Err(rows) => {
                        // WholeDictionary aborted mid-encode (cardinality or byte budget exceeded);
                        // re-select among framed modes (`Stride8Prefix` / `PrefixDictionary` / `Direct`).
                        let fallback = select_anchor_mode(
                            &sample,
                            num_rows,
                            valid_rows,
                            rows.has_nulls(),
                            config,
                            seed,
                            scratch.as_deref_mut(),
                            false,
                        );
                        (rows, fallback)
                    }
                }
            }
            other => (rows, other),
        };

        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        match choice {
            AnchorChoice::Stride8Prefix(trained_symbol) => Self::encode_stride8_prefix(
                rows,
                row_out_offsets,
                total_raw_bytes,
                config,
                seed,
                trained_symbol,
                scratch,
            ),
            AnchorChoice::PrefixDictionary {
                prefixes,
                trained_symbol,
            } => Self::encode_prefix_dictionary(
                rows,
                &prefixes,
                row_out_offsets,
                total_raw_bytes,
                config,
                seed,
                trained_symbol,
                scratch,
            ),
            AnchorChoice::Direct(trained_symbol) => Self::encode_direct(
                rows,
                &sample.radix,
                row_out_offsets,
                total_raw_bytes,
                config,
                seed,
                trained_symbol,
                scratch,
            ),
            AnchorChoice::WholeDictionary => {
                unreachable!("WholeDictionary disabled on fallback selection")
            }
        }
    }

    fn empty_block(has_checksum: bool) -> Self {
        let mut block = Self {
            num_rows: 0,
            total_raw_bytes: 0,
            validity: None,
            null_count: 0,
            has_checksum,
            zone_map: OnceLock::new(),
            symbol_table: None,
            external_seed_fingerprint: None,
            data: BlockData::Framed {
                prefix: None,
                row_out_offsets: vec![0],
                residuals: ResidualData::Empty,
            },
            wire_bytes: 0,
        };
        block.wire_bytes = block.compute_wire_bytes();
        block
    }

    fn deduplicate_whole_dictionary_rows<'a, R: RowSource<'a>>(
        rows: &R,
    ) -> Option<WholeDictionaryDedup> {
        let num_rows = rows.len();
        let max_distinct = if num_rows >= WHOLE_DICT_FALLBACK_MIN_ROWS {
            (num_rows * WHOLE_DICT_MAX_DISTINCT_PCT) / 100
        } else {
            usize::MAX
        };
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(512);
        anchor_offsets.push(0u32);
        let mut seen_values: HashMap<&[u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(num_rows);
        let mut total_raw = 0u32;
        let mut max_anchor_len = 0usize;
        let mut empty_anchor_id: Option<u32> = None;

        for row_idx in 0..num_rows {
            if !rows.is_valid(row_idx) {
                let anchor_id = match empty_anchor_id {
                    Some(existing_id) => existing_id,
                    None => {
                        let resolved_id = if let Some(&existing_id) = seen_values.get(&b""[..]) {
                            existing_id
                        } else {
                            let next_distinct = anchor_offsets.len();
                            if next_distinct > max_distinct {
                                return None;
                            }
                            let new_id = (next_distinct - 1) as u32;
                            anchor_offsets.push(anchor_data.len() as u32);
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
            let row = rows.row(row_idx);
            total_raw += row.len() as u32;
            let anchor_id = if let Some(&existing_id) = seen_values.get(row) {
                existing_id
            } else {
                let next_distinct = anchor_offsets.len();
                if next_distinct > max_distinct
                    || (next_distinct >= WHOLE_DICT_FALLBACK_MIN_ROWS
                        && anchor_data.len().saturating_add(row.len())
                            > WHOLE_DICT_MAX_ANCHOR_BYTES)
                {
                    return None;
                }
                let new_id = (next_distinct - 1) as u32;
                anchor_data.extend_from_slice(row);
                anchor_offsets.push(anchor_data.len() as u32);
                max_anchor_len = max_anchor_len.max(row.len());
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
            max_anchor_len,
        })
    }

    fn encode_whole_dictionary<'a, R: OwnedRowSource<'a>>(
        rows: R,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Result<Self, R> {
        let num_rows = rows.len();
        let Some(mut dedup) = Self::deduplicate_whole_dictionary_rows(&rows) else {
            return Err(rows);
        };
        sort_whole_dictionary_anchors(&mut dedup);
        let WholeDictionaryDedup {
            mut anchor_data,
            mut anchor_offsets,
            ids,
            total_raw,
            max_anchor_len,
        } = dedup;

        let distinct = anchor_offsets.len() - 1;
        let Some(mini_ids) = MiniBlockIds::encode(&ids, distinct) else {
            return Err(rows);
        };

        let group_count = mini_ids.group_count();
        let mut group_out_offsets = Vec::with_capacity(group_count + 1);
        group_out_offsets.push(0u32);
        let mut running_bytes = 0u32;
        for group_idx in 0..group_count {
            let base = group_idx * MINI_BLOCK_ROWS;
            let count = (num_rows - base).min(MINI_BLOCK_ROWS);
            match mini_ids.group_kind(group_idx) {
                GroupKind::Constant(const_id) => {
                    let entry_len =
                        anchor_offsets[const_id as usize + 1] - anchor_offsets[const_id as usize];
                    running_bytes += entry_len * (count as u32);
                }
                GroupKind::Sparse { base_id, exc_mask } => {
                    let exc_count = exc_mask.count_ones() as usize;
                    let base_len =
                        anchor_offsets[base_id as usize + 1] - anchor_offsets[base_id as usize];
                    running_bytes += base_len * ((count - exc_count) as u32);
                    let mut mask = exc_mask;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        let anchor_id = ids[base + lane] as usize;
                        running_bytes += anchor_offsets[anchor_id + 1] - anchor_offsets[anchor_id];
                        mask &= mask - 1;
                    }
                }
                GroupKind::Packed => {
                    for &anchor_id in &ids[base..base + count] {
                        running_bytes += anchor_offsets[anchor_id as usize + 1]
                            - anchor_offsets[anchor_id as usize];
                    }
                }
            }
            group_out_offsets.push(running_bytes);
        }
        drop(ids);

        let anchor_slices: Vec<&[u8]> = (0..distinct)
            .map(|anchor_id| {
                &anchor_data
                    [anchor_offsets[anchor_id] as usize..anchor_offsets[anchor_id + 1] as usize]
            })
            .collect();

        let compressed_anchors =
            compress_whole_dictionary_anchors(&anchor_data, &anchor_slices, config, seed, scratch);
        let mut wire_compressed = compressed_anchors.wire_compressed;
        let final_dict = compressed_anchors.symbol_table;
        let final_seed_fingerprint = compressed_anchors.seed_fingerprint;
        let front_coded_lcp_wire = compressed_anchors.front_coded_lcp_wire;
        drop(anchor_slices);

        anchor_data.resize(anchor_data.len() + DECODE_BUFFER_PADDING, 0);
        shrink_if_oversized(&mut anchor_data);
        shrink_if_oversized(&mut anchor_offsets);
        if let Some(ref mut compressed_buf) = wire_compressed {
            shrink_if_oversized(compressed_buf);
        }

        let anchors = AnchorTable {
            data: anchor_data,
            offsets: anchor_offsets,
            hashes: OnceLock::new(),
            wire_compressed,
            front_coded_lcp_wire,
            max_len: max_anchor_len,
        };

        let (validity, null_count) = rows.into_validity();
        let mut block = Self {
            num_rows,
            total_raw_bytes: total_raw as usize,
            validity,
            null_count,
            has_checksum: config.checksum,
            zone_map: OnceLock::new(),
            symbol_table: final_dict,
            external_seed_fingerprint: final_seed_fingerprint,
            data: BlockData::WholeDictionary {
                anchors,
                ids: mini_ids,
                group_out_offsets,
            },
            wire_bytes: 0,
        };
        block.wire_bytes = block.compute_wire_bytes();
        Ok(block)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_stride8_prefix<'a, R: OwnedRowSource<'a>>(
        rows: R,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_symbol: Option<TrainedSymbol>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        let anchor_count = num_rows.div_ceil(8);
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(anchor_count + 1);
        anchor_offsets.push(0u32);
        let mut prefix_lens = Vec::with_capacity(num_rows);
        let mut max_anchor_len = 0usize;
        let mut total_residual_bytes = 0usize;

        for group_idx in 0..anchor_count {
            let base = group_idx * 8;
            let end = (base + 8).min(num_rows);
            let mut anchor: &[u8] = &[];
            for row_idx in base..end {
                if rows.is_valid(row_idx) {
                    anchor = rows.row(row_idx);
                    break;
                }
            }
            anchor_data.extend_from_slice(anchor);
            anchor_offsets.push(anchor_data.len() as u32);
            max_anchor_len = max_anchor_len.max(anchor.len());

            for row_idx in base..end {
                if !rows.is_valid(row_idx) {
                    prefix_lens.push(0u16);
                    continue;
                }
                let row = rows.row(row_idx);
                let prefix_len = lcp_len(anchor, row).min(usize::from(u16::MAX));
                prefix_lens.push(prefix_len as u16);
                total_residual_bytes += row.len() - prefix_len;
            }
        }

        let residual_view = Stride8Residuals {
            rows: &rows,
            prefix_lens: &prefix_lens,
        };
        let (residual_data, mut wire_compressed, final_dict, final_seed_fingerprint) =
            encode_prefix_frame_payload(
                &anchor_data,
                &anchor_offsets,
                &residual_view,
                total_residual_bytes,
                config,
                seed,
                trained_symbol,
                scratch,
            );

        anchor_data.resize(anchor_data.len() + DECODE_BUFFER_PADDING, 0);
        shrink_if_oversized(&mut anchor_data);
        if let Some(ref mut compressed_buf) = wire_compressed {
            shrink_if_oversized(compressed_buf);
        }
        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
                wire_compressed,
                front_coded_lcp_wire: None,
                max_len: max_anchor_len,
            },
            index: PrefixIndex::Stride8 { prefix_lens },
        };
        let (validity, null_count) = rows.into_validity();
        let mut block = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum: config.checksum,
            zone_map: OnceLock::new(),
            symbol_table: final_dict,
            external_seed_fingerprint: final_seed_fingerprint,
            data: BlockData::Framed {
                prefix: Some(prefix),
                row_out_offsets,
                residuals: residual_data,
            },
            wire_bytes: 0,
        };
        block.wire_bytes = block.compute_wire_bytes();
        block
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_prefix_dictionary<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sorted_prefixes: &[&[u8]],
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_symbol: Option<TrainedSymbol>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        let mut anchor_data = Vec::new();
        let mut anchor_offsets = Vec::with_capacity(sorted_prefixes.len() + 2);
        // Anchor 0 is always the empty prefix "" (eliminates any sentinel value).
        anchor_offsets.push(0u32);
        anchor_offsets.push(0u32);
        let mut max_anchor_len = 0usize;
        for &prefix in sorted_prefixes {
            anchor_data.extend_from_slice(prefix);
            anchor_offsets.push(anchor_data.len() as u32);
            max_anchor_len = max_anchor_len.max(prefix.len());
        }

        // O(1) first-byte bucket table indexing `sorted_prefixes` (`len <= 255`, all non-empty).
        let mut buckets = [(0u8, 0u8); 256];
        let mut idx = 0usize;
        while idx < sorted_prefixes.len() {
            let first_byte = sorted_prefixes[idx][0];
            let start = idx as u8;
            while idx < sorted_prefixes.len() && sorted_prefixes[idx][0] == first_byte {
                idx += 1;
            }
            buckets[usize::from(first_byte)] = (start, idx as u8);
        }

        let mut row_anchors = Vec::with_capacity(num_rows);
        let mut total_residual_bytes = 0usize;
        for row_idx in 0..num_rows {
            if !rows.is_valid(row_idx) {
                row_anchors.push(0u8);
                continue;
            }
            let row = rows.row(row_idx);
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
                        let pos = bucket.partition_point(|&prefix| prefix <= row);
                        if pos > 0 && row.starts_with(bucket[pos - 1]) {
                            matched = Some((bucket_start + pos - 1, bucket[pos - 1]));
                        }
                    }
                }
            }
            if let Some((prefix_idx, prefix)) = matched {
                row_anchors.push((prefix_idx + 1) as u8);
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
        let (residual_data, mut wire_compressed, final_dict, final_seed_fingerprint) =
            encode_prefix_frame_payload(
                &anchor_data,
                &anchor_offsets,
                &residual_view,
                total_residual_bytes,
                config,
                seed,
                trained_symbol,
                scratch,
            );

        anchor_data.resize(anchor_data.len() + DECODE_BUFFER_PADDING, 0);
        shrink_if_oversized(&mut anchor_data);
        if let Some(ref mut compressed_buf) = wire_compressed {
            shrink_if_oversized(compressed_buf);
        }
        let prefix = PrefixFrame {
            anchors: AnchorTable {
                data: anchor_data,
                offsets: anchor_offsets,
                hashes: OnceLock::new(),
                wire_compressed,
                front_coded_lcp_wire: None,
                max_len: max_anchor_len,
            },
            index: PrefixIndex::Dictionary { row_anchors },
        };
        let (validity, null_count) = rows.into_validity();
        let mut block = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum: config.checksum,
            zone_map: OnceLock::new(),
            symbol_table: final_dict,
            external_seed_fingerprint: final_seed_fingerprint,
            data: BlockData::Framed {
                prefix: Some(prefix),
                row_out_offsets,
                residuals: residual_data,
            },
            wire_bytes: 0,
        };
        block.wire_bytes = block.compute_wire_bytes();
        block
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_direct<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sample: &RadixSample<'_>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        config: &CodecConfig,
        seed: Option<&SeedDictionary>,
        trained_symbol: Option<TrainedSymbol>,
        mut scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        if total_raw_bytes == 0 {
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                0,
                validity,
                null_count,
                config.checksum,
                row_out_offsets,
                ResidualData::Empty,
                None,
                None,
            );
        }

        let mut deferred_radix64: Option<Radix64Candidate> = None;
        if let Some(radix4_residuals) = try_encode_radix4(&rows, sample, total_raw_bytes) {
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                total_raw_bytes,
                validity,
                null_count,
                config.checksum,
                row_out_offsets,
                radix4_residuals,
                None,
                None,
            );
        }
        if let Some(candidate) = discover_radix64_sample(sample) {
            if candidate.high_entropy {
                if let Some(radix64_residuals) =
                    try_encode_radix64(&rows, total_raw_bytes, candidate)
                {
                    let (validity, null_count) = rows.into_validity();
                    return Self::finish_direct(
                        num_rows,
                        total_raw_bytes,
                        validity,
                        null_count,
                        config.checksum,
                        row_out_offsets,
                        radix64_residuals,
                        None,
                        None,
                    );
                }
            } else {
                deferred_radix64 = Some(candidate);
            }
        }

        let choice = match trained_symbol {
            Some((dict, encoder)) => SymbolChoice::Trained(dict, encoder),
            None => select_symbol_table(&rows, &[], config, seed, scratch.as_deref_mut()),
        };
        let residual_data = encode_symbol_or_radix64_or_raw(
            &rows,
            total_raw_bytes,
            Some(&choice),
            deferred_radix64,
            choice.wire_overhead(),
            true,
            scratch,
        );
        let uses_sym = matches!(residual_data, ResidualData::Symbol { .. });
        let symbol_table = uses_sym.then(|| choice.table_arc());
        let seed_fingerprint = if uses_sym {
            choice.seed_fingerprint()
        } else {
            None
        };
        let (validity, null_count) = rows.into_validity();

        Self::finish_direct(
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            config.checksum,
            row_out_offsets,
            residual_data,
            symbol_table,
            seed_fingerprint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_direct(
        num_rows: usize,
        total_raw_bytes: usize,
        validity: Option<Vec<u8>>,
        null_count: usize,
        has_checksum: bool,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
        symbol_table: Option<Arc<SymbolTable>>,
        external_seed_fingerprint: Option<u128>,
    ) -> Self {
        let mut block = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum,
            zone_map: OnceLock::new(),
            symbol_table,
            external_seed_fingerprint,
            data: BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals,
            },
            wire_bytes: 0,
        };
        block.wire_bytes = block.compute_wire_bytes();
        block
    }
}

/// Shared uniform residual coding + MDL-gated anchor-compression pipeline for both
/// `Stride8Prefix` and `PrefixDictionary`.
#[allow(clippy::too_many_arguments)]
fn encode_prefix_frame_payload<'a, R: RowSource<'a>>(
    anchor_data: &'a [u8],
    anchor_offsets: &[u32],
    residuals: &R,
    total_residual_bytes: usize,
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
    trained_symbol: Option<TrainedSymbol>,
    mut scratch: Option<&mut SymbolScratchSlot>,
) -> PrefixFramePayload {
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
        let (wire_compressed, dict, seed_fingerprint) =
            compress_anchors_standalone(anchor_data, &anchor_slices, config, seed, scratch);
        return (residual_data, wire_compressed, dict, seed_fingerprint);
    }

    let choice = match trained_symbol {
        Some((dict, encoder)) => SymbolChoice::Trained(dict, encoder),
        None => select_symbol_table(
            residuals,
            &anchor_slices,
            config,
            seed,
            scratch.as_deref_mut(),
        ),
    };

    let residual_data = encode_symbol_or_radix64_or_raw(
        residuals,
        total_residual_bytes,
        Some(&choice),
        deferred_radix64,
        choice.wire_overhead(),
        false,
        scratch,
    );

    let residuals_use_sym = matches!(residual_data, ResidualData::Symbol { .. });
    let anchor_dict_cost = if residuals_use_sym {
        0
    } else {
        choice.wire_overhead()
    };
    let wire_compressed = if choice.table().symbol_count > 0
        && !anchor_data.is_empty()
        && choice.encoder().covers_all_bytes(anchor_data)
    {
        let mut compressed = Vec::with_capacity(anchor_data.len());
        choice.encoder().encode(anchor_data, &mut compressed);
        if anchor_dict_cost + compressed.len() < anchor_data.len() {
            shrink_if_oversized(&mut compressed);
            Some(compressed)
        } else {
            None
        }
    } else {
        None
    };

    let uses_sym = wire_compressed.is_some() || residuals_use_sym;
    let final_dict = uses_sym.then(|| choice.table_arc());
    let final_seed_fingerprint = if uses_sym {
        choice.seed_fingerprint()
    } else {
        None
    };
    (
        residual_data,
        wire_compressed,
        final_dict,
        final_seed_fingerprint,
    )
}

/// Compress strictly sorted `WholeDictionary` anchors, applying wire-only front-coding
/// (`EXT_ANCHOR_FRONT_CODED`) before optional `SymbolTable` compression whenever adjacent shared
/// prefixes strictly reduce total wire bytes.
struct WholeDictAnchorCompression {
    wire_compressed: Option<Vec<u8>>,
    symbol_table: Option<Arc<SymbolTable>>,
    seed_fingerprint: Option<u128>,
    front_coded_lcp_wire: Option<Vec<u8>>,
}

fn compress_whole_dictionary_anchors(
    anchor_data: &[u8],
    anchor_slices: &[&[u8]],
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> WholeDictAnchorCompression {
    let distinct = anchor_slices.len();
    if distinct < 2 || anchor_data.is_empty() {
        let (wire_compressed, symbol_table, seed_fingerprint) =
            compress_anchors_standalone(anchor_data, anchor_slices, config, seed, scratch);
        return WholeDictAnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
            front_coded_lcp_wire: None,
        };
    }

    let mut lcp_lens = Vec::with_capacity(distinct - 1);
    let mut total_lcp = 0usize;
    for idx in 1..distinct {
        let shared = lcp_len(anchor_slices[idx - 1], anchor_slices[idx]);
        lcp_lens.push(shared as u32);
        total_lcp += shared;
    }
    let lcp_wire_bytes = packed_u32_slice_wire_bytes(&lcp_lens);
    if total_lcp <= lcp_wire_bytes {
        let (wire_compressed, symbol_table, seed_fingerprint) =
            compress_anchors_standalone(anchor_data, anchor_slices, config, seed, scratch);
        return WholeDictAnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
            front_coded_lcp_wire: None,
        };
    }

    let encode_lcp_wire = |lens: &[u32]| {
        let mut buf = Vec::with_capacity(lcp_wire_bytes);
        write_packed_u32_slice(lens, &mut buf);
        buf
    };

    let front_coded_raw_wire = lcp_wire_bytes + (anchor_data.len() - total_lcp);
    // When LCP removes >3x its own metadata overhead (or when `SymbolTable` won't run on tiny
    // unseeded tables), front-code first and optionally `Symbol`-compress the shorter suffixes.
    if total_lcp > lcp_wire_bytes * 3 || (anchor_data.len() < 128 && seed.is_none()) {
        let mut suffix_data = Vec::with_capacity(anchor_data.len() - total_lcp);
        let mut suffix_slices = Vec::with_capacity(distinct);
        suffix_data.extend_from_slice(anchor_slices[0]);
        suffix_slices.push(anchor_slices[0]);
        for idx in 1..distinct {
            let shared = lcp_lens[idx - 1] as usize;
            let suffix = &anchor_slices[idx][shared..];
            suffix_data.extend_from_slice(suffix);
            suffix_slices.push(suffix);
        }
        let (wire_compressed, symbol_table, seed_fingerprint) =
            compress_anchors_standalone(&suffix_data, &suffix_slices, config, seed, scratch);
        return WholeDictAnchorCompression {
            wire_compressed,
            symbol_table,
            seed_fingerprint,
            front_coded_lcp_wire: Some(encode_lcp_wire(&lcp_lens)),
        };
    }

    // Marginal-LCP band (`1x < total_lcp / lcp_wire <= 3x`): try plain `Symbol` first so short
    // prefixes can fuse into multi-byte symbols; fall back to front-coded raw if plain `Symbol`
    // does not beat it.
    let (wire_compressed, symbol_table, seed_fingerprint) =
        compress_anchors_standalone(anchor_data, anchor_slices, config, seed, scratch);
    if let (Some(compressed), Some(table)) = (&wire_compressed, &symbol_table) {
        let dict_overhead = if seed_fingerprint.is_some() {
            16
        } else {
            table.wire_bytes()
        };
        if dict_overhead + compressed.len() < front_coded_raw_wire {
            return WholeDictAnchorCompression {
                wire_compressed,
                symbol_table,
                seed_fingerprint,
                front_coded_lcp_wire: None,
            };
        }
    }
    WholeDictAnchorCompression {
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
    config: &CodecConfig,
    seed: Option<&SeedDictionary>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> (Option<Vec<u8>>, Option<Arc<SymbolTable>>, Option<u128>) {
    if anchor_data.is_empty() {
        return (None, None, None);
    }
    if let Some(seed_dict) = seed {
        let encoder = seed_dict.encoder();
        if seed_dict.table.symbol_count > 0 && encoder.covers_all_bytes(anchor_data) {
            let mut compressed = Vec::with_capacity(anchor_data.len());
            encoder.encode(anchor_data, &mut compressed);
            return if 16 + compressed.len() < anchor_data.len() {
                shrink_if_oversized(&mut compressed);
                (
                    Some(compressed),
                    Some(Arc::clone(&seed_dict.table)),
                    Some(seed_dict.fingerprint()),
                )
            } else {
                (None, None, None)
            };
        }
    }
    if anchor_data.len() < 128 {
        return (None, None, None);
    }
    let (dict, encoder) = SymbolTable::train_scaled(&anchor_slices, 0, config, scratch);
    if dict.symbol_count > 0 {
        let mut compressed = Vec::with_capacity(anchor_data.len());
        encoder.encode(anchor_data, &mut compressed);
        if dict.wire_bytes() + compressed.len() < anchor_data.len() {
            shrink_if_oversized(&mut compressed);
            return (Some(compressed), Some(dict), None);
        }
    }
    (None, None, None)
}

fn collect_row_offsets<'a, R: RowSource<'a>>(rows: &R) -> (Vec<u32>, usize) {
    let mut row_out_offsets = Vec::with_capacity(rows.len() + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    for row_idx in 0..rows.len() {
        if rows.is_valid(row_idx) {
            running_offset += rows.row(row_idx).len() as u32;
        }
        row_out_offsets.push(running_offset);
    }
    (row_out_offsets, running_offset as usize)
}

fn select_symbol_table<'a, 's, R: RowSource<'a>>(
    residuals: &R,
    extra: &[&'a [u8]],
    config: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> SymbolChoice<'s> {
    select_symbol_table_scaled(residuals, extra, 0, config, seed, scratch)
}

pub(super) fn select_symbol_table_scaled<'a, 's, R: RowSource<'a>>(
    residuals: &R,
    extra: &[&'a [u8]],
    target_raw_bytes: usize,
    config: &CodecConfig,
    seed: Option<&'s SeedDictionary>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> SymbolChoice<'s> {
    if let Some(seed_dict) = seed {
        let encoder = seed_dict.encoder();
        let all_covered = encoder.covers_all_source(residuals)
            && extra.iter().all(|row| encoder.covers_all_bytes(row));
        if all_covered {
            return SymbolChoice::Seed(seed_dict);
        }
    }
    let (dict, encoder) = if extra.is_empty() {
        SymbolTable::train_scaled(residuals, target_raw_bytes, config, scratch)
    } else {
        SymbolTable::train_scaled_with_extra(residuals, extra, target_raw_bytes, config, scratch)
    };
    SymbolChoice::Trained(dict, Box::new(encoder))
}

/// Try uniform `SkeletonNibble16` or `Nibble16` encoding with optional PFOR sparse exceptions.
/// Returns `Some(ResidualData)` only when exceptions stay within budget (`<= 6.25%` valid rows
/// and `<= 10%` raw bytes) and total wire bytes strictly beat `Raw`.
pub(super) fn try_encode_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<ResidualData> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.var_len).div_ceil(2);
            let meta_bytes = 16 + 9 + skeleton.const_mask.count_ones() as usize;
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                valid_count * per_row,
                meta_bytes,
                total_raw_bytes,
                |row| skeleton.matches_row(row, &alphabet),
                |row, out| skeleton.encode(row, &alphabet, out),
            )?;
            let offsets_opt = (exceptions.is_some() || rows.has_nulls()).then_some(offsets);
            Some(ResidualData::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets: offsets_opt,
                payload,
                exceptions,
            })
        }
        Radix4Candidate::Nibble16 { alphabet } => {
            let mut nonempty_count = 0usize;
            for row_idx in 0..rows.len() {
                if rows.is_valid(row_idx) && !rows.row(row_idx).is_empty() {
                    nonempty_count += 1;
                }
            }
            if nonempty_count == 0 || total_raw_bytes < nonempty_count * 6 {
                return None;
            }
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                total_raw_bytes / 2,
                16,
                total_raw_bytes,
                |row| alphabet.covers(row),
                |row, out| alphabet.encode(row, out),
            )?;
            Some(ResidualData::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            })
        }
    }
}

/// Encode `rows` as uniform `Radix64` with a pre-refined [`Alphabet64`] alphabet.
fn encode_radix64_with_alphabet<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    est_payload: usize,
    ceiling_bytes: usize,
    alphabet: Box<Alphabet64>,
) -> Option<ResidualData> {
    let RadixEncoded {
        offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(
        rows,
        total_raw_bytes,
        est_payload,
        64,
        ceiling_bytes,
        |row| alphabet.covers(row),
        |row, out| alphabet.encode(row, out),
    )?;
    Some(ResidualData::Radix64 {
        alphabet,
        offsets,
        payload,
        exceptions,
    })
}

/// Encode `rows` as uniform `Radix64` (with optional PFOR sparse exceptions) when total wire
/// bytes (`payload + 64B alphabet + exceptions`) strictly beat `ceiling_bytes`.
pub(super) fn try_encode_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<ResidualData> {
    let mut est_payload = 0u64;
    let mut total_raw_bytes = 0usize;
    for row_idx in 0..rows.len() {
        if rows.is_valid(row_idx) {
            let row_len = rows.row(row_idx).len();
            total_raw_bytes += row_len;
            est_payload += ((row_len as u64) * 6).div_ceil(8);
        }
    }
    if est_payload.saturating_add(64) >= ceiling_bytes as u64 {
        return None;
    }
    let alphabet = refine_radix64_alphabet(candidate, rows);
    encode_radix64_with_alphabet(
        rows,
        total_raw_bytes,
        est_payload as usize,
        ceiling_bytes,
        alphabet,
    )
}

/// MDL residual selector across `Symbol`, deferred `Radix64`, and `Raw`.
fn encode_symbol_or_radix64_or_raw<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    sym: Option<&SymbolChoice<'_>>,
    radix64_candidate: Option<Radix64Candidate>,
    dict_wire_overhead: usize,
    is_direct: bool,
    scratch: Option<&mut SymbolScratchSlot>,
) -> ResidualData {
    let mut best_sym: Option<(usize, ResidualData)> = None;
    if let Some(choice) = sym
        && !choice.encoder().is_empty()
    {
        let mut offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_residual_bytes / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(residuals, &mut offsets, &mut payload, scratch);
        let offsets_wire = packed_u32_lens_wire_bytes(&offsets);
        let sym_wire = payload.len() + offsets_wire + dict_wire_overhead;
        if sym_wire < total_residual_bytes {
            payload.resize(payload.len() + 32, 0);
            shrink_if_oversized(&mut payload);
            best_sym = Some((
                sym_wire,
                ResidualData::Symbol {
                    dict: choice.table_arc(),
                    offsets,
                    payload,
                },
            ));
        }
    }

    let ceiling = best_sym
        .as_ref()
        .map_or(total_residual_bytes, |(sym_wire, _)| *sym_wire);
    if let Some(candidate) = radix64_candidate {
        // Check exact Radix64 wire cost with zero allocations so we can drop `best_sym` BEFORE
        // allocating the winning Radix64 buffers (avoiding holding both payloads simultaneously).
        let alphabet = refine_radix64_alphabet(candidate, residuals);
        if radix64_beats_ceiling(residuals, total_residual_bytes, ceiling, &alphabet) {
            drop(best_sym);
            let est_payload = ((total_residual_bytes as u64) * 6).div_ceil(8) as usize;
            if let Some(radix64_residuals) = encode_radix64_with_alphabet(
                residuals,
                total_residual_bytes,
                est_payload,
                ceiling,
                alphabet,
            ) {
                return radix64_residuals;
            }
            // Unreachable since `radix64_beats_ceiling` matches `encode_with_pfor_exceptions`,
            // but fall through cleanly to `Raw` if ever hit.
            best_sym = None;
        }
    }

    if let Some((_, sym_residuals)) = best_sym {
        return sym_residuals;
    }

    let mut payload = Vec::with_capacity(total_residual_bytes + 32);
    let offsets = if is_direct {
        for row_idx in 0..residuals.len() {
            if residuals.is_valid(row_idx) {
                payload.extend_from_slice(residuals.row(row_idx));
            }
        }
        None
    } else {
        let mut row_offsets = Vec::with_capacity(residuals.len() + 1);
        for row_idx in 0..residuals.len() {
            row_offsets.push(payload.len() as u32);
            if residuals.is_valid(row_idx) {
                payload.extend_from_slice(residuals.row(row_idx));
            }
        }
        row_offsets.push(payload.len() as u32);
        Some(row_offsets)
    };
    payload.resize(payload.len() + 32, 0);
    ResidualData::Raw { offsets, payload }
}
