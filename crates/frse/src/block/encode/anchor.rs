//! Stage 1 (cross-row anchor framing) block encoders:
//! - [`AnchorMode::WholeDictionary`](crate::AnchorMode::WholeDictionary): lexicographically sorted
//!   deduplicated dictionary with optional front-coding / symbol compression and 64-row mini-block
//!   IDs.
//! - [`AnchorMode::Stride8Prefix`](crate::AnchorMode::Stride8Prefix): 1-hop sorted prefix sharing.
//! - [`AnchorMode::PrefixDictionary`](crate::AnchorMode::PrefixDictionary): unsorted top-255 shared
//!   prefixes.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, OnceLock};

use super::assert_framed_totals;
use super::residual::{
    FastResidual, ResidualFraming, ResidualPlan, SymbolChoice, encode_fast_residual,
    encode_raw_residuals, encode_symbol_or_radix64_or_raw, select_symbol_table,
};
use super::{
    ANCHOR_TRAINING_BYTES_MIN, BlockContents, EncodeSettings, FRONT_CODING_SAVING_RATIO_MIN,
    OwnedRowSource, SEED_FINGERPRINT_BYTES,
};
use crate::block::{
    AnchorTable, AnchorWireState, BlockData, FrseBlock, PREFIX_DICTIONARY_PREFIXES_MAX,
    PrefixFrame, PrefixIndex, ResidualData, STRIDE8_ROWS, Sorted, Unsorted,
};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::codecs::symbol::{SymbolScratchSlot, SymbolTable};
use crate::config::{
    DECODE_BUFFER_PADDING, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX,
    WHOLE_DICTIONARY_DISTINCT_PERCENT_MAX, WHOLE_DICTIONARY_FALLBACK_ROWS_MIN,
};
use crate::util::bytes::lcp_len;
use crate::util::input::RowSource;
use crate::util::wire::{packed_u32_slice_wire_len, write_packed_u32_slice};
use crate::util::{narrow, shrink_if_oversized, u64_to_usize};

/// Zero-allocation `RowSource` view of `Stride8Prefix` residuals
/// (`&rows.row(i)[prefix_lens[i]..]`).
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
        Some(&row[usize::from(self.prefix_lens[index])..])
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
        let anchor_id = usize::from(self.row_anchors[index]);
        let prefix_len =
            (self.anchor_offsets[anchor_id + 1] - self.anchor_offsets[anchor_id]) as usize;
        Some(&row[prefix_len..])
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

struct WholeDictionaryDedup<'a> {
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    ids: Vec<u32>,
    total_raw: u32,
    anchor_len_max: u32,
}

struct SortedWholeDictionaryAnchors<'a> {
    anchor_data: Vec<u8>,
    anchor_offsets: Vec<u32>,
    anchor_slices: Vec<&'a [u8]>,
    ids: Vec<u32>,
    total_raw: u32,
    anchor_len_max: u32,
}

impl<'a> WholeDictionaryDedup<'a> {
    /// Sort deduplicated `WholeDictionary` anchors in strict unsigned byte lexicographic order,
    /// remap `ids`, and materialize `anchor_data` once with [`DECODE_BUFFER_PADDING`] spare
    /// capacity so `pad_anchor_buffers` appends padding in place without reallocating.
    fn sort_and_materialize(mut self) -> SortedWholeDictionaryAnchors<'a> {
        let distinct = self.unique_rows.len();
        let unique_bytes = self.unique_bytes as usize;
        let already_sorted = self.unique_rows.windows(2).all(|pair| pair[0] < pair[1]);

        let mut anchor_data = Vec::with_capacity(unique_bytes + DECODE_BUFFER_PADDING as usize);
        let mut anchor_offsets = Vec::with_capacity(distinct + 1);
        anchor_offsets.push(0u32);

        let anchor_slices = if already_sorted {
            for &slice in &self.unique_rows {
                anchor_data.extend_from_slice(slice);
                anchor_offsets.push(narrow(anchor_data.len()));
            }
            self.unique_rows
        } else {
            let mut order: Vec<u32> = (0..narrow::<u32, _>(distinct)).collect();
            order.sort_unstable_by(|&left_id, &right_id| {
                self.unique_rows[left_id as usize].cmp(self.unique_rows[right_id as usize])
            });

            let mut remap = vec![0u32; distinct];
            let mut sorted_slices = Vec::with_capacity(distinct);
            for (new_id, &old_id) in order.iter().enumerate() {
                remap[old_id as usize] = narrow(new_id);
                let slice = self.unique_rows[old_id as usize];
                sorted_slices.push(slice);
                anchor_data.extend_from_slice(slice);
                anchor_offsets.push(narrow(anchor_data.len()));
            }
            for row_anchor_id in &mut self.ids {
                *row_anchor_id = remap[*row_anchor_id as usize];
            }
            sorted_slices
        };

        assert_eq!(
            anchor_data.len(),
            unique_bytes,
            "materializing anchors copies every unique anchor byte once"
        );
        assert_eq!(
            anchor_offsets.len(),
            distinct + 1,
            "one offset per anchor plus the end"
        );

        SortedWholeDictionaryAnchors {
            anchor_data,
            anchor_offsets,
            anchor_slices,
            ids: self.ids,
            total_raw: self.total_raw,
            anchor_len_max: self.anchor_len_max,
        }
    }
}

/// Most distinct values a `WholeDictionary` block of `row_count` rows may hold before encode
/// falls back to another mode: no cap below `WHOLE_DICTIONARY_FALLBACK_ROWS_MIN` rows.
fn whole_dictionary_distinct_max(row_count: usize) -> usize {
    if row_count >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN {
        (row_count * WHOLE_DICTIONARY_DISTINCT_PERCENT_MAX) / 100
    } else {
        usize::MAX
    }
}

impl FrseBlock {
    fn deduplicate_whole_dictionary_rows<'a, R: RowSource<'a>>(
        rows: &R,
    ) -> Option<WholeDictionaryDedup<'a>> {
        let row_count = rows.len();
        let distinct_max = whole_dictionary_distinct_max(row_count);
        let mut unique_rows: Vec<&'a [u8]> = Vec::with_capacity(512);
        let mut unique_bytes = 0usize;
        let mut seen_values: HashMap<&'a [u8], u32> = HashMap::with_capacity(512);
        let mut ids = Vec::with_capacity(row_count);
        let mut total_raw = 0u32;
        let mut anchor_len_max = 0u32;
        let mut empty_anchor_id: Option<u32> = None;

        for row_index in 0..row_count {
            let Some(row) = rows.row_opt(row_index) else {
                let anchor_id = match empty_anchor_id {
                    Some(existing_id) => existing_id,
                    None => {
                        let resolved_id = match seen_values.entry(&b""[..]) {
                            Entry::Occupied(entry) => *entry.get(),
                            Entry::Vacant(entry) => {
                                let next_distinct = unique_rows.len() + 1;
                                if next_distinct > distinct_max {
                                    return None;
                                }
                                let new_id: u32 = narrow(unique_rows.len());
                                unique_rows.push(&b""[..]);
                                entry.insert(new_id);
                                new_id
                            }
                        };
                        empty_anchor_id = Some(resolved_id);
                        resolved_id
                    }
                };
                ids.push(anchor_id);
                continue;
            };
            // The source checked every row and their total against the `u32` block byte limit.
            let row_len: u32 = narrow(row.len());
            total_raw += row_len;
            let anchor_id = match seen_values.entry(row) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let next_distinct = unique_rows.len() + 1;
                    if next_distinct > distinct_max {
                        return None;
                    }
                    // Past the fallback threshold, also give up once the anchor bytes outgrow the
                    // cap. Cannot overflow: both lengths are within the `u32` block byte limit.
                    let next_unique_bytes = unique_bytes + row.len();
                    if next_distinct >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN
                        && next_unique_bytes > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX
                    {
                        return None;
                    }
                    let new_id: u32 = narrow(unique_rows.len());
                    unique_rows.push(row);
                    unique_bytes = next_unique_bytes;
                    anchor_len_max = anchor_len_max.max(row_len);
                    entry.insert(new_id);
                    if row.is_empty() {
                        empty_anchor_id = Some(new_id);
                    }
                    new_id
                }
            };
            ids.push(anchor_id);
        }
        // `seen_values` drops on return, freeing dedup memory before MiniBlockIds / SymbolTable.
        Some(WholeDictionaryDedup {
            unique_rows,
            unique_bytes: narrow(unique_bytes),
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
        let Some(dedup) = Self::deduplicate_whole_dictionary_rows(&rows) else {
            return Err(rows);
        };
        if dedup.total_raw == 0 {
            return Ok(Self::finish_zero_payload(rows, settings.config.checksum()));
        }
        let SortedWholeDictionaryAnchors {
            anchor_data,
            anchor_offsets,
            anchor_slices,
            ids,
            total_raw,
            anchor_len_max,
        } = dedup.sort_and_materialize();

        let distinct = anchor_offsets.len() - 1;
        assert_eq!(
            ids.len(),
            row_count,
            "every row, NULL or not, gets one anchor id"
        );
        assert!(
            distinct <= row_count,
            "each row adds at most one distinct anchor"
        );
        if row_count > 0 {
            assert!(distinct >= 1, "every row maps to an anchor, so one exists");
        }
        let Some(mini_ids) = MiniBlockIds::encode(&ids, distinct) else {
            return Err(rows);
        };
        let group_out_offsets =
            encode_whole_dictionary_group_offsets(&mini_ids, &ids, &anchor_offsets, row_count);
        assert_eq!(
            group_out_offsets.last().copied(),
            Some(total_raw),
            "mini-block groups cover every row, and NULL rows map to the empty anchor"
        );
        drop(ids);

        let WholeDictionaryAnchorCompression {
            compression,
            front_coded_lcp_wire,
        } = compress_whole_dictionary_anchors(&anchor_data, &anchor_slices, settings, scratch);
        drop(anchor_slices);

        let anchors = padded_sorted_anchor_table(
            AnchorBytesOwned {
                data: anchor_data,
                byte_offsets: anchor_offsets,
                len_max: anchor_len_max,
            },
            compression.wire_compressed,
            front_coded_lcp_wire,
        );
        Ok(Self::assemble(
            rows,
            settings.config.checksum(),
            BlockContents {
                total_raw_bytes: total_raw,
                symbol_table: compression.symbol_table,
                external_seed_fingerprint: compression.seed_fingerprint,
                external_whole_dict_fingerprint: None,
                data: BlockData::WholeDictionary {
                    anchors: crate::block::LazyAnchorTable::from_eager(anchors),
                    ids: mini_ids,
                    group_out_offsets: OnceLock::from(group_out_offsets),
                },
            },
        ))
    }

    pub(super) fn encode_stride8_prefix<'a, R: OwnedRowSource<'a>>(
        rows: R,
        settings: EncodeSettings<'_>,
        plan: ResidualPlan,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let row_count = rows.len();
        let Stride8Anchors {
            anchors,
            prefix_lens,
            row_out_offsets,
            total_raw_bytes,
            total_residual_bytes,
        } = encode_stride8_prefix_anchors(&rows);
        assert!(
            total_residual_bytes <= total_raw_bytes as u64,
            "a residual is a suffix of its row, so residuals never outgrow the rows"
        );

        let residual_view = Stride8Residuals {
            rows: &rows,
            prefix_lens: &prefix_lens,
        };
        let payload = encode_prefix_frame_payload(
            AnchorBytes {
                data: &anchors.data,
                byte_offsets: &anchors.byte_offsets,
            },
            &residual_view,
            u64_to_usize(total_residual_bytes),
            settings,
            plan,
            scratch,
        );
        let prefix = PrefixFrame {
            anchors: padded_unsorted_anchor_table(anchors, payload.anchors.wire_compressed),
            index: PrefixIndex::Stride8 { prefix_lens },
        };
        assert_framed_totals(&row_out_offsets, row_count, total_raw_bytes);
        Self::assemble(
            rows,
            settings.config.checksum(),
            BlockContents {
                total_raw_bytes: narrow(total_raw_bytes),
                symbol_table: payload.anchors.symbol_table,
                external_seed_fingerprint: payload.anchors.seed_fingerprint,
                external_whole_dict_fingerprint: None,
                data: BlockData::Framed {
                    prefix: Some(prefix),
                    row_out_offsets,
                    residuals: payload.residuals,
                },
            },
        )
    }

    pub(super) fn encode_prefix_dictionary<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sorted_prefixes: &[&[u8]],
        settings: EncodeSettings<'_>,
        plan: ResidualPlan,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let row_count = rows.len();
        let anchor_bytes_total: usize = sorted_prefixes.iter().map(|prefix| prefix.len()).sum();
        let mut anchor_data =
            Vec::with_capacity(anchor_bytes_total + DECODE_BUFFER_PADDING as usize);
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
        let PrefixDictRowAnchors {
            row_anchors,
            row_out_offsets,
            total_raw_bytes,
            total_residual_bytes,
        } = encode_prefix_dictionary_row_anchors(&rows, sorted_prefixes);
        assert!(
            total_residual_bytes <= total_raw_bytes,
            "a residual is a suffix of its row, so residuals never outgrow the rows"
        );
        assert_eq!(
            anchor_offsets.len(),
            sorted_prefixes.len() + 2,
            "anchor 0 is the empty prefix, followed by one anchor per mined prefix"
        );

        let residual_view = PrefixDictionaryResiduals {
            rows: &rows,
            row_anchors: &row_anchors,
            anchor_offsets: &anchor_offsets,
        };
        let payload = encode_prefix_frame_payload(
            AnchorBytes {
                data: &anchor_data,
                byte_offsets: &anchor_offsets,
            },
            &residual_view,
            total_residual_bytes,
            settings,
            plan,
            scratch,
        );
        let anchors = AnchorBytesOwned {
            data: anchor_data,
            byte_offsets: anchor_offsets,
            len_max: narrow(anchor_len_max),
        };
        let prefix = PrefixFrame {
            anchors: padded_unsorted_anchor_table(anchors, payload.anchors.wire_compressed),
            index: PrefixIndex::Dictionary { row_anchors },
        };
        assert_framed_totals(&row_out_offsets, row_count, total_raw_bytes);
        Self::assemble(
            rows,
            settings.config.checksum(),
            BlockContents {
                total_raw_bytes: narrow(total_raw_bytes),
                symbol_table: payload.anchors.symbol_table,
                external_seed_fingerprint: payload.anchors.seed_fingerprint,
                external_whole_dict_fingerprint: None,
                data: BlockData::Framed {
                    prefix: Some(prefix),
                    row_out_offsets,
                    residuals: payload.residuals,
                },
            },
        )
    }
}

/// Decoded output byte offset of each 64-row mini-block group (`group_count + 1` prefix sums):
/// the summed anchor lengths of the group's rows.
pub(in crate::block) fn encode_whole_dictionary_group_offsets(
    mini_ids: &MiniBlockIds,
    ids: &[u32],
    anchor_offsets: &[u32],
    row_count: usize,
) -> Vec<u32> {
    let anchor_len = |anchor_id: usize| anchor_offsets[anchor_id + 1] - anchor_offsets[anchor_id];
    let group_count = mini_ids.group_count();
    assert_eq!(
        group_count,
        row_count.div_ceil(MINI_BLOCK_ROWS),
        "mini-block ids hold one group per 64 rows"
    );
    let mut group_out_offsets = Vec::with_capacity(group_count + 1);
    group_out_offsets.push(0u32);
    let mut running_bytes = 0u32;
    for group_index in 0..group_count {
        let base_row = group_index * MINI_BLOCK_ROWS;
        let group_row_count = (row_count - base_row).min(MINI_BLOCK_ROWS);
        match mini_ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                running_bytes +=
                    anchor_len(constant_id as usize) * narrow::<u32, _>(group_row_count);
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let exception_count = exception_mask.count_ones() as usize;
                assert!(
                    exception_count < group_row_count,
                    "a sparse group's exceptions are a strict subset of its rows"
                );
                running_bytes += anchor_len(base_id as usize)
                    * narrow::<u32, _>(group_row_count - exception_count);
                let mut mask = exception_mask;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    running_bytes += anchor_len(ids[base_row + lane] as usize);
                    mask &= mask - 1;
                }
            }
            GroupKind::Packed => {
                for &anchor_id in &ids[base_row..base_row + group_row_count] {
                    running_bytes += anchor_len(anchor_id as usize);
                }
            }
        }
        group_out_offsets.push(running_bytes);
    }
    assert_eq!(
        group_out_offsets.len(),
        group_count + 1,
        "one output offset per group plus the end"
    );
    group_out_offsets
}

/// Owned concatenated anchor bytes, their prefix-sum offsets, and the longest anchor's length.
struct AnchorBytesOwned {
    data: Vec<u8>,
    byte_offsets: Vec<u32>,
    len_max: u32,
}

/// Pad anchor bytes with [`DECODE_BUFFER_PADDING`] for SIMD loads and release oversized capacity.
fn pad_anchor_buffers(
    anchors: AnchorBytesOwned,
    mut wire_compressed: Option<Vec<u8>>,
) -> (Vec<u8>, Vec<u32>, Option<Vec<u8>>, u32) {
    let AnchorBytesOwned {
        mut data,
        mut byte_offsets,
        len_max,
    } = anchors;
    assert_eq!(
        byte_offsets.last().map(|&end| end as usize),
        Some(data.len()),
        "anchor offsets end at the anchor byte total"
    );
    assert!(
        len_max as usize <= data.len(),
        "the longest anchor is part of the anchor bytes"
    );
    data.resize(data.len() + DECODE_BUFFER_PADDING as usize, 0);
    shrink_if_oversized(&mut data);
    shrink_if_oversized(&mut byte_offsets);
    if let Some(ref mut compressed_buffer) = wire_compressed {
        shrink_if_oversized(compressed_buffer);
    }
    (data, byte_offsets, wire_compressed, len_max)
}

/// Build an unsorted [`AnchorTable`] (`Stride8Prefix` / `PrefixDictionary`).
fn padded_unsorted_anchor_table(
    anchors: AnchorBytesOwned,
    wire_compressed: Option<Vec<u8>>,
) -> AnchorTable<Unsorted> {
    let (data, byte_offsets, wire_compressed, len_max) =
        pad_anchor_buffers(anchors, wire_compressed);
    let wire_state = match wire_compressed {
        Some(compressed) => AnchorWireState::Compressed(Some(compressed)),
        None => AnchorWireState::Raw,
    };
    AnchorTable::new_unsorted(data, byte_offsets, wire_state, len_max)
}

/// Build a strictly sorted [`AnchorTable`] (`WholeDictionary`).
fn padded_sorted_anchor_table(
    anchors: AnchorBytesOwned,
    wire_compressed: Option<Vec<u8>>,
    front_coded_lcp_wire: Option<Vec<u8>>,
) -> AnchorTable<Sorted> {
    let (data, byte_offsets, wire_compressed, len_max) =
        pad_anchor_buffers(anchors, wire_compressed);
    let wire_state = match front_coded_lcp_wire {
        Some(cached_lcp) => AnchorWireState::FrontCoded {
            wire_compressed: wire_compressed.is_some(),
            cached_lcp: Some(cached_lcp),
            cached_compressed: wire_compressed,
        },
        None => match wire_compressed {
            Some(compressed) => AnchorWireState::Compressed(Some(compressed)),
            None => AnchorWireState::Raw,
        },
    };
    AnchorTable::new_sorted(data, byte_offsets, wire_state, len_max)
}

/// [`encode_stride8_prefix_anchors`] result.
struct Stride8Anchors {
    /// One anchor per 8-row group: the group's first valid row (empty when all are NULL).
    anchors: AnchorBytesOwned,
    /// Per-row shared prefix length with the row's group anchor (0 for NULL rows).
    prefix_lens: Vec<u16>,
    /// Prefix-sum decoded row output offsets (`row_count + 1`).
    row_out_offsets: Vec<u32>,
    /// Total uncompressed row bytes (`row_out_offsets[row_count]`).
    total_raw_bytes: usize,
    /// Bytes left for the residuals after removing every row's shared prefix.
    total_residual_bytes: u64,
}

/// Pick each 8-row group's anchor, every row's shared prefix length with it, and fused
/// `row_out_offsets` in a single pass over `rows`.
fn encode_stride8_prefix_anchors<'a, R: RowSource<'a>>(rows: &R) -> Stride8Anchors {
    let row_count = rows.len();
    let anchor_count = row_count.div_ceil(STRIDE8_ROWS);
    let mut anchor_data = Vec::with_capacity(anchor_count * 16 + DECODE_BUFFER_PADDING as usize);
    let mut anchor_offsets = Vec::with_capacity(anchor_count + 1);
    anchor_offsets.push(0u32);
    let mut prefix_lens = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut anchor_len_max = 0usize;
    let mut total_residual_bytes = 0usize;

    for group_index in 0..anchor_count {
        let base_row = group_index * STRIDE8_ROWS;
        let end = (base_row + STRIDE8_ROWS).min(row_count);
        let (anchor_row_index, anchor): (Option<usize>, &[u8]) = match (base_row..end)
            .find_map(|row_index| rows.row_opt(row_index).map(|r| (row_index, r)))
        {
            Some((row_index, row)) => (Some(row_index), row),
            // An all-NULL 8-row group uses the empty anchor "".
            None => (None, &[]),
        };
        anchor_data.extend_from_slice(anchor);
        anchor_offsets.push(narrow(anchor_data.len()));
        anchor_len_max = anchor_len_max.max(anchor.len());

        for row_index in base_row..end {
            let Some(row) = (if anchor_row_index == Some(row_index) {
                Some(anchor)
            } else {
                rows.row_opt(row_index)
            }) else {
                prefix_lens.push(0u16);
                row_out_offsets.push(running_offset);
                continue;
            };
            running_offset += narrow::<u32, _>(row.len());
            row_out_offsets.push(running_offset);
            // Prefix lengths are stored as `u16`. Clamping is lossless: a shorter shared
            // prefix is still a prefix, and the remaining bytes go to the residual.
            let prefix_len = if anchor_row_index == Some(row_index) {
                anchor.len().min(usize::from(u16::MAX))
            } else {
                lcp_len(anchor, row).min(usize::from(u16::MAX))
            };
            prefix_lens.push(narrow(prefix_len));
            total_residual_bytes += row.len() - prefix_len;
        }
    }
    assert_eq!(prefix_lens.len(), row_count, "one prefix length per row");
    assert_eq!(
        anchor_offsets.len(),
        anchor_count + 1,
        "one anchor per 8-row group plus the end offset"
    );
    Stride8Anchors {
        anchors: AnchorBytesOwned {
            data: anchor_data,
            byte_offsets: anchor_offsets,
            len_max: narrow(anchor_len_max),
        },
        prefix_lens,
        row_out_offsets,
        total_raw_bytes: running_offset as usize,
        total_residual_bytes: total_residual_bytes as u64,
    }
}

/// [`encode_prefix_dictionary_row_anchors`] result.
struct PrefixDictRowAnchors {
    /// Per-row anchor id (`0` = no prefix or NULL, `i + 1` = `sorted_prefixes[i]`).
    row_anchors: Vec<u8>,
    /// Prefix-sum decoded row output offsets (`row_count + 1`).
    row_out_offsets: Vec<u32>,
    /// Total uncompressed row bytes (`row_out_offsets[row_count]`).
    total_raw_bytes: usize,
    /// Bytes left for the residuals after removing the matched prefixes.
    total_residual_bytes: usize,
}

/// Each row's `PrefixDictionary` anchor id (`0` = no prefix or NULL, `i + 1` =
/// `sorted_prefixes[i]`), fused `row_out_offsets`, and the residual bytes left after removing the
/// matched prefixes.
fn encode_prefix_dictionary_row_anchors<'a, R: RowSource<'a>>(
    rows: &R,
    sorted_prefixes: &[&[u8]],
) -> PrefixDictRowAnchors {
    let buckets = prefix_first_byte_buckets(sorted_prefixes);
    let row_count = rows.len();
    let mut row_anchors = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut total_residual_bytes = 0usize;
    for row_index in 0..row_count {
        let Some(row) = rows.row_opt(row_index) else {
            row_anchors.push(0u8);
            row_out_offsets.push(running_offset);
            continue;
        };
        running_offset += narrow::<u32, _>(row.len());
        row_out_offsets.push(running_offset);
        match encode_prefix_dictionary_match(row, sorted_prefixes, &buckets) {
            Some(prefix_index) => {
                row_anchors.push(narrow(prefix_index + 1));
                total_residual_bytes += row.len() - sorted_prefixes[prefix_index].len();
            }
            None => {
                row_anchors.push(0u8);
                total_residual_bytes += row.len();
            }
        }
    }
    assert_eq!(row_anchors.len(), row_count, "one anchor id per row");
    PrefixDictRowAnchors {
        row_anchors,
        row_out_offsets,
        total_raw_bytes: running_offset as usize,
        total_residual_bytes,
    }
}

/// Index of the longest prefix in `sorted_prefixes` that `row` starts with, looked up in the
/// row's first-byte bucket. The prefixes are prefix-free, so at most one matches.
fn encode_prefix_dictionary_match(
    row: &[u8],
    sorted_prefixes: &[&[u8]],
    buckets: &[(u8, u8); 256],
) -> Option<usize> {
    let &first_byte = row.first()?;
    let (start, end) = buckets[usize::from(first_byte)];
    let (bucket_start, bucket_end) = (usize::from(start), usize::from(end));
    if bucket_start >= bucket_end {
        return None;
    }
    if bucket_end - bucket_start == 1 {
        return row
            .starts_with(sorted_prefixes[bucket_start])
            .then_some(bucket_start);
    }
    let bucket = &sorted_prefixes[bucket_start..bucket_end];
    let position = bucket.partition_point(|&prefix| prefix <= row);
    (position > 0 && row.starts_with(bucket[position - 1])).then(|| bucket_start + position - 1)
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
    byte_offsets: &'a [u32],
}

impl<'a> RowSource<'a> for AnchorBytes<'a> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.byte_offsets.len() - 1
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
        let start = self.byte_offsets[index] as usize;
        let end = self.byte_offsets[index + 1] as usize;
        &self.data[start..end]
    }

    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        Some(self.row(index))
    }
}

/// Shared uniform residual coding + MDL-gated anchor-compression pipeline for both
/// `Stride8Prefix` and `PrefixDictionary`.
fn encode_prefix_frame_payload<'a, R: RowSource<'a>>(
    anchors: AnchorBytes<'a>,
    residuals: &R,
    total_residual_bytes: usize,
    settings: EncodeSettings<'_>,
    plan: ResidualPlan,
    mut scratch: Option<&mut SymbolScratchSlot>,
) -> PrefixFramePayload {
    let anchor_data = anchors.data;
    assert_eq!(
        anchors.byte_offsets[anchors.len()] as usize,
        anchor_data.len(),
        "anchor offsets end at the anchor byte total"
    );

    if total_residual_bytes == 0 {
        return PrefixFramePayload {
            residuals: ResidualData::Empty,
            anchors: compress_anchors_standalone(anchor_data, &anchors, settings, scratch),
        };
    }

    let (trained_symbol, deferred_radix64) = match plan {
        ResidualPlan::Raw => {
            return PrefixFramePayload {
                residuals: encode_raw_residuals(
                    residuals,
                    total_residual_bytes,
                    ResidualFraming::Prefixed,
                ),
                anchors: compress_anchors_standalone(anchor_data, &anchors, settings, scratch),
            };
        }
        ResidualPlan::Symbol => (None, None),
        ResidualPlan::Auto(trained_symbol) => {
            let deferred = if settings.config.allow_radix() {
                match encode_fast_residual(residuals, None, total_residual_bytes) {
                    FastResidual::Encoded(residual_data) => {
                        return PrefixFramePayload {
                            residuals: residual_data,
                            anchors: compress_anchors_standalone(
                                anchor_data,
                                &anchors,
                                settings,
                                scratch,
                            ),
                        };
                    }
                    FastResidual::Deferred(candidate) => candidate,
                }
            } else {
                None
            };
            (trained_symbol, deferred)
        }
    };

    let choice = match trained_symbol {
        Some((symbol_table, encoder)) => SymbolChoice::Trained(symbol_table, encoder),
        None => select_symbol_table(residuals, &anchors, settings, scratch.as_deref_mut()),
    };
    let residual_data = encode_symbol_or_radix64_or_raw(
        residuals,
        total_residual_bytes,
        &choice,
        deferred_radix64,
        ResidualFraming::Prefixed,
        scratch.as_deref_mut(),
    );
    let residuals_use_symbol = matches!(residual_data, ResidualData::Symbol { .. });
    PrefixFramePayload {
        residuals: residual_data,
        anchors: compress_anchors_with_choice(anchor_data, &choice, residuals_use_symbol, scratch),
    }
}

/// Compress `anchor_data` with `choice` when that beats the raw anchors, counting the table's wire
/// cost unless the residuals already pay it.
fn compress_anchors_with_choice(
    anchor_data: &[u8],
    choice: &SymbolChoice<'_>,
    residuals_use_symbol: bool,
    scratch: Option<&mut SymbolScratchSlot>,
) -> AnchorCompression {
    if residuals_use_symbol {
        assert!(
            choice.symbol_table().symbol_count() > 0,
            "the MDL selector codes Symbol residuals only with a non-empty table"
        );
    }
    let anchor_symbol_table_cost = if residuals_use_symbol {
        0
    } else {
        choice.wire_overhead()
    };
    let anything_to_code = choice.symbol_table().symbol_count() > 0 && !anchor_data.is_empty();
    let wire_compressed = if anything_to_code && choice.encoder().covers_all_bytes(anchor_data) {
        let mut compressed = Vec::with_capacity(anchor_data.len());
        choice
            .encoder()
            .encode_with_scratch(anchor_data, &mut compressed, scratch);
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
    AnchorCompression {
        wire_compressed,
        symbol_table: uses_symbol.then(|| choice.symbol_table_arc()),
        seed_fingerprint: if uses_symbol {
            choice.seed_fingerprint()
        } else {
            None
        },
    }
}

/// Compressed `WholeDictionary` anchors: the `Symbol` compression of the (possibly front-coded)
/// anchor bytes, plus the packed LCP lengths when front-coding (`EXT_ANCHOR_FRONT_CODED`) is on.
struct WholeDictionaryAnchorCompression {
    compression: AnchorCompression,
    front_coded_lcp_wire: Option<Vec<u8>>,
}

/// Compress strictly sorted `WholeDictionary` anchors, applying wire-only front-coding
/// (`EXT_ANCHOR_FRONT_CODED`) before optional `SymbolTable` compression whenever adjacent shared
/// prefixes strictly reduce total wire bytes.
fn compress_whole_dictionary_anchors(
    anchor_data: &[u8],
    anchor_slices: &[&[u8]],
    settings: EncodeSettings<'_>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> WholeDictionaryAnchorCompression {
    let standalone = |slot| WholeDictionaryAnchorCompression {
        compression: compress_anchors_standalone(anchor_data, &anchor_slices, settings, slot),
        front_coded_lcp_wire: None,
    };
    let distinct = anchor_slices.len();
    if distinct < 2 || anchor_data.is_empty() {
        return standalone(scratch);
    }

    let lcp_lens: Vec<u32> = anchor_slices
        .windows(2)
        .map(|pair| narrow(lcp_len(pair[0], pair[1])))
        .collect();
    let total_lcp: usize = lcp_lens.iter().map(|&lcp| lcp as usize).sum();
    let lcp_wire_bytes = packed_u32_slice_wire_len(&lcp_lens);
    if total_lcp <= lcp_wire_bytes {
        return standalone(scratch);
    }
    let encode_lcp_wire = |lens: &[u32]| {
        let mut buffer = Vec::with_capacity(lcp_wire_bytes);
        write_packed_u32_slice(lens, &mut buffer);
        buffer
    };

    // When `SymbolTable` won't run on tiny unseeded tables, front-coding always wins here without
    // allocating suffix buffers.
    let anchors_stay_raw = anchor_data.len() < ANCHOR_TRAINING_BYTES_MIN && settings.seed.is_none();
    if anchors_stay_raw {
        return WholeDictionaryAnchorCompression {
            compression: AnchorCompression::default(),
            front_coded_lcp_wire: Some(encode_lcp_wire(&lcp_lens)),
        };
    }

    // When LCP removes more than `FRONT_CODING_SAVING_RATIO_MIN` times its own metadata overhead,
    // front-code first and optionally `Symbol`-compress the shorter suffixes.
    if total_lcp > lcp_wire_bytes * FRONT_CODING_SAVING_RATIO_MIN {
        let compression = compress_front_coded_suffixes(
            anchor_slices,
            &lcp_lens,
            anchor_data.len() - total_lcp,
            settings,
            scratch,
        );
        return WholeDictionaryAnchorCompression {
            compression,
            front_coded_lcp_wire: Some(encode_lcp_wire(&lcp_lens)),
        };
    }

    // Marginal-LCP band (`1x < total_lcp / lcp_wire <= 3x`): try plain `Symbol` first so short
    // prefixes can fuse into multi-byte symbols; fall back to front-coded raw if plain `Symbol`
    // does not beat it.
    let front_coded_raw_wire = lcp_wire_bytes + (anchor_data.len() - total_lcp);
    let plain = standalone(scratch);
    if let (Some(compressed), Some(table)) = (
        &plain.compression.wire_compressed,
        &plain.compression.symbol_table,
    ) {
        let symbol_table_overhead = if plain.compression.seed_fingerprint.is_some() {
            SEED_FINGERPRINT_BYTES
        } else {
            table.wire_len()
        };
        if symbol_table_overhead + compressed.len() < front_coded_raw_wire {
            return plain;
        }
    }
    WholeDictionaryAnchorCompression {
        compression: AnchorCompression::default(),
        front_coded_lcp_wire: Some(encode_lcp_wire(&lcp_lens)),
    }
}

/// Materialize front-coded anchor suffixes and run standalone `Symbol` compression on them.
fn compress_front_coded_suffixes(
    anchor_slices: &[&[u8]],
    lcp_lens: &[u32],
    suffix_bytes: usize,
    settings: EncodeSettings<'_>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> AnchorCompression {
    let mut suffix_data = Vec::with_capacity(suffix_bytes);
    let suffix_slices: Vec<&[u8]> = anchor_slices
        .iter()
        .enumerate()
        .map(|(index, &anchor)| {
            let shared = index
                .checked_sub(1)
                .map_or(0, |prev| lcp_lens[prev] as usize);
            &anchor[shared..]
        })
        .collect();
    for &suffix in &suffix_slices {
        suffix_data.extend_from_slice(suffix);
    }
    compress_anchors_standalone(&suffix_data, &suffix_slices.as_slice(), settings, scratch)
}

/// Compress standalone `anchor_data` (used by `WholeDictionary` and by `PrefixFrame` blocks whose
/// residuals did not use `Symbol`), reusing `seed` if it covers `anchor_data` or training a
/// per-block dictionary only when `anchor_data` is large enough to amortize it.
fn compress_anchors_standalone<'a, R: RowSource<'a>>(
    anchor_data: &[u8],
    anchors: &R,
    settings: EncodeSettings<'_>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> AnchorCompression {
    if anchor_data.is_empty() {
        return AnchorCompression::default();
    }
    if let Some(seed_dictionary) = settings.seed
        && seed_dictionary.symbol_table.symbol_count() > 0
        && seed_dictionary.encoder().covers_all_bytes(anchor_data)
    {
        return compress_anchors_with_choice(
            anchor_data,
            &SymbolChoice::Seed(seed_dictionary),
            false,
            scratch,
        );
    }
    if anchor_data.len() < ANCHOR_TRAINING_BYTES_MIN {
        return AnchorCompression::default();
    }
    if settings.seed.is_none()
        && let Some(cached) = settings.cached_symbol
        && !cached.is_empty()
        && cached.covers_all_bytes(anchor_data)
    {
        return compress_anchors_with_choice(
            anchor_data,
            &SymbolChoice::Cached(cached),
            false,
            scratch,
        );
    }
    let mut scratch = scratch;
    let (symbol_table, encoder) =
        SymbolTable::train_scaled(anchors, 0, settings.config, scratch.as_deref_mut());
    compress_anchors_with_choice(
        anchor_data,
        &SymbolChoice::Trained(symbol_table, Box::new(encoder)),
        false,
        scratch,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CodecConfig;
    use crate::util::input::FlatRows;

    struct SyntheticLargeRows<'a> {
        backing: &'a [u8],
        distinct: usize,
        row_len: usize,
        row_count: usize,
    }

    impl<'a> RowSource<'a> for SyntheticLargeRows<'a> {
        fn len(&self) -> usize {
            self.row_count
        }
        fn has_nulls(&self) -> bool {
            false
        }
        fn null_count(&self) -> usize {
            0
        }
        fn row(&self, index: usize) -> &'a [u8] {
            let s = index % self.distinct;
            &self.backing[s..s + self.row_len]
        }
        fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
            Some(self.row(index))
        }
    }

    #[test]
    fn whole_dictionary_in_place_padding_roundtrip_and_anchor_cap_abort() {
        let rows: &[Option<&[u8]>] = &[
            Some(b"zebra"),
            None,
            Some(b"apple"),
            Some(b""),
            Some(b"zebra"),
            None,
            Some(b"\xff\x00"),
            Some(b"apple"),
        ];
        let (mut data, mut offsets, mut val) = (Vec::new(), vec![0u32], vec![0u8; 1]);
        for (i, r) in rows.iter().enumerate() {
            if let Some(b) = r {
                data.extend_from_slice(b);
                val[i / 8] |= 1u8 << (i % 8);
            }
            offsets.push(narrow(data.len()));
        }
        let src = FlatRows::new(&data, &offsets, Some(&val)).expect("valid");
        let sorted = FrseBlock::deduplicate_whole_dictionary_rows(&src)
            .expect("fits")
            .sort_and_materialize();
        assert!(sorted.anchor_slices.windows(2).all(|p| p[0] < p[1]));

        let (ptr, raw_len) = (sorted.anchor_data.as_ptr(), sorted.anchor_data.len());
        let (padded, _, _, _) = pad_anchor_buffers(
            AnchorBytesOwned {
                data: sorted.anchor_data,
                byte_offsets: sorted.anchor_offsets,
                len_max: sorted.anchor_len_max,
            },
            None,
        );
        assert_eq!(padded.as_ptr(), ptr, "must pad in place");
        assert_eq!(padded.len(), raw_len + DECODE_BUFFER_PADDING as usize);
        assert!(padded[raw_len..].iter().all(|&b| b == 0));

        let config = CodecConfig::default();
        let settings = EncodeSettings {
            config: &config,
            seed: None,
            cached_symbol: None,
        };
        let block = FrseBlock::encode_whole_dictionary(src, settings, None)
            .unwrap_or_else(|_| panic!("wd"));
        let (mut dec, mut off) = (Vec::new(), Vec::new());
        block.decode().all(&mut dec, &mut off);
        for (i, exp) in rows.iter().enumerate() {
            assert_eq!(block.is_valid(narrow(i)), Ok(exp.is_some()));
            assert_eq!(
                &dec[off[i] as usize..off[i + 1] as usize],
                exp.unwrap_or(&[])
            );
        }

        // Abort once unique anchor bytes exceed WHOLE_DICTIONARY_ANCHOR_BYTES_MAX.
        let distinct = WHOLE_DICTIONARY_FALLBACK_ROWS_MIN;
        let row_len = (WHOLE_DICTIONARY_ANCHOR_BYTES_MAX / distinct) + 1;
        let backing: Vec<u8> = (0..row_len + distinct)
            .map(|i| narrow(((i * 31) ^ (i >> 4)) & 0xFF))
            .collect();
        let big = SyntheticLargeRows {
            backing: &backing,
            distinct,
            row_len,
            row_count: distinct * 2,
        };
        assert!(FrseBlock::deduplicate_whole_dictionary_rows(&big).is_none());
    }

    #[test]
    fn explicit_codec_scratch_never_allocates_symbol_tls_on_anchor_paths() {
        use crate::block::{AnchorMode, CodecScratch, EncodeInput, EncodeOptions, FrseCodec};
        use crate::codecs::symbol::{SeedDictionary, has_symbol_train_thread_scratch};

        let sorted_urls: Vec<String> = (0..1024)
            .map(|i| {
                format!(
                    "org-{:03}.example.com/tenant-{:03}/service-{:03}/item-{:04}-payload-alpha-{:04}",
                    i / 16,
                    i / 8,
                    i / 4,
                    i,
                    i * 7
                )
            })
            .collect();
        let unsorted_urls: Vec<String> = (0..512)
            .map(|i| {
                let prefix = [
                    "https://cdn.example.net/assets/images/2026/",
                    "https://api.example.org/v1/telemetry/events/",
                    "https://storage.example.io/buckets/prod-us-east/",
                    "https://auth.example.com/oauth2/sessions/tokens/",
                ][i % 4];
                format!("{prefix}item-{i:05}-hash-{:08x}", i * 2_654_435_761usize)
            })
            .collect();
        let dict_entries: Vec<String> = (0..128)
            .map(|i| {
                format!(
                    "arn:aws:s3:::prod-analytics-warehouse-bucket-us-east-1/partition-{i:03}/data.parquet"
                )
            })
            .collect();
        let unsorted_refs_seed: Vec<&[u8]> = unsorted_urls.iter().map(String::as_bytes).collect();
        let seed = SeedDictionary::train(&unsorted_refs_seed, &CodecConfig::default());

        std::thread::spawn(move || {
            assert!(!has_symbol_train_thread_scratch());
            let codec = FrseCodec::default();
            let mut scratch = CodecScratch::new();
            let sorted_refs: Vec<&[u8]> = sorted_urls.iter().map(String::as_bytes).collect();
            let unsorted_refs: Vec<&[u8]> = unsorted_urls.iter().map(String::as_bytes).collect();
            let wd_refs: Vec<&[u8]> = (0..1024)
                .map(|i| dict_entries[i % dict_entries.len()].as_bytes())
                .collect();

            for (rows, expected, use_seed) in [
                (&sorted_refs, AnchorMode::Stride8Prefix, false),
                (&unsorted_refs, AnchorMode::PrefixDictionary, false),
                (&wd_refs, AnchorMode::WholeDictionary, false),
                (&unsorted_refs, AnchorMode::PrefixDictionary, true),
            ] {
                let mut opts = EncodeOptions::new().with_scratch(&mut scratch);
                if use_seed {
                    opts = opts.with_seed(&seed);
                }
                let block = codec
                    .encode_with(EncodeInput::slices(rows), opts)
                    .expect("encode");
                assert_eq!(block.anchor_mode(), expected);
                assert!(
                    !has_symbol_train_thread_scratch(),
                    "explicit CodecScratch leaked TLS SYM_SCRATCH on {expected:?} (seed={use_seed})"
                );
            }
        })
        .join()
        .expect("worker thread panicked");
    }
}
