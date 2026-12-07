//! Stage 1 (cross-row anchor framing) block encoders:
//! - [`AnchorMode::WholeDictionary`](crate::AnchorMode::WholeDictionary): lexicographically sorted
//!   deduplicated dictionary with optional front-coding / symbol compression and 64-row mini-block
//!   IDs.
//! - [`AnchorMode::Stride8Prefix`](crate::AnchorMode::Stride8Prefix): 1-hop sorted prefix sharing.
//! - [`AnchorMode::PrefixDictionary`](crate::AnchorMode::PrefixDictionary): unsorted top-255 shared
//!   prefixes.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use super::residual::{
    ResidualFraming, SymbolChoice, encode_symbol_or_radix64_or_raw, select_symbol_table,
    try_encode_radix4, try_encode_radix64,
};
use super::select::TrainedSymbol;
use super::{
    ANCHOR_TRAINING_BYTES_MIN, BlockContents, EncodeSettings, FRONT_CODING_SAVING_RATIO_MIN,
    OwnedRowSource, SEED_FINGERPRINT_BYTES,
};
use super::{assert_framed_totals, collect_row_offsets};
use crate::block::{
    AnchorTable, AnchorWireState, BlockData, FrseBlock, PREFIX_DICTIONARY_PREFIXES_MAX,
    PrefixFrame, PrefixIndex, ResidualData, STRIDE8_ROWS, Sorted, Unsorted,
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

struct WholeDictionaryDedup<S = Unsorted> {
    anchor_data: Vec<u8>,
    anchor_offsets: Vec<u32>,
    ids: Vec<u32>,
    total_raw: u32,
    anchor_len_max: u32,
    order: PhantomData<S>,
}

impl WholeDictionaryDedup<Unsorted> {
    /// Sort deduplicated `WholeDictionary` anchors in strict unsigned byte lexicographic order and
    /// remap `ids` accordingly. Skips sorting/copying when the anchors are already strictly
    /// ascending.
    fn sort(mut self) -> WholeDictionaryDedup<Sorted> {
        let distinct = self
            .anchor_offsets
            .len()
            .checked_sub(1)
            .expect("anchor_offsets is a prefix-sum array seeded with offsets[0]");
        fn slice_at<'a>(data: &'a [u8], byte_offsets: &[u32], id: usize) -> &'a [u8] {
            &data[byte_offsets[id] as usize..byte_offsets[id + 1] as usize]
        }
        let already_sorted = distinct <= 1
            || (1..distinct).all(|index| {
                slice_at(&self.anchor_data, &self.anchor_offsets, index - 1)
                    < slice_at(&self.anchor_data, &self.anchor_offsets, index)
            });
        if !already_sorted {
            let mut order: Vec<u32> = (0..narrow::<u32, _>(distinct)).collect();
            order.sort_unstable_by(|&left_id, &right_id| {
                slice_at(&self.anchor_data, &self.anchor_offsets, left_id as usize).cmp(slice_at(
                    &self.anchor_data,
                    &self.anchor_offsets,
                    right_id as usize,
                ))
            });

            let mut remap = vec![0u32; distinct];
            let mut sorted_data = Vec::with_capacity(self.anchor_data.len());
            let mut sorted_offsets = Vec::with_capacity(distinct + 1);
            sorted_offsets.push(0u32);
            for (new_id, &old_id) in order.iter().enumerate() {
                remap[old_id as usize] = narrow(new_id);
                sorted_data.extend_from_slice(slice_at(
                    &self.anchor_data,
                    &self.anchor_offsets,
                    old_id as usize,
                ));
                sorted_offsets.push(narrow(sorted_data.len()));
            }
            for row_anchor_id in &mut self.ids {
                *row_anchor_id = remap[*row_anchor_id as usize];
            }
            assert_eq!(
                sorted_data.len(),
                self.anchor_data.len(),
                "sorting permutes the anchors without adding or dropping bytes"
            );
            assert_eq!(
                sorted_offsets.len(),
                distinct + 1,
                "sorting keeps one offset per anchor plus the end"
            );
            self.anchor_data = sorted_data;
            self.anchor_offsets = sorted_offsets;
        }
        WholeDictionaryDedup {
            anchor_data: self.anchor_data,
            anchor_offsets: self.anchor_offsets,
            ids: self.ids,
            total_raw: self.total_raw,
            anchor_len_max: self.anchor_len_max,
            order: PhantomData,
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
    ) -> Option<WholeDictionaryDedup> {
        let row_count = rows.len();
        let distinct_max = whole_dictionary_distinct_max(row_count);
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
                if next_distinct > distinct_max {
                    return None;
                }
                // Past the fallback threshold, also give up once the anchor bytes outgrow the cap.
                // Cannot overflow: both lengths are within the `u32` block byte limit.
                let anchor_bytes_over_cap =
                    anchor_data.len() + row.len() > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX;
                if next_distinct >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN && anchor_bytes_over_cap {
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
            order: PhantomData,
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
        let WholeDictionaryDedup {
            anchor_data,
            anchor_offsets,
            ids,
            total_raw,
            anchor_len_max,
            order: PhantomData::<Sorted>,
        } = dedup.sort();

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

        let anchor_slices: Vec<&[u8]> = (0..distinct)
            .map(|anchor_id| {
                &anchor_data
                    [anchor_offsets[anchor_id] as usize..anchor_offsets[anchor_id + 1] as usize]
            })
            .collect();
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
                data: BlockData::WholeDictionary {
                    anchors,
                    ids: mini_ids,
                    group_out_offsets,
                },
            },
        ))
    }

    pub(super) fn encode_stride8_prefix<'a, R: OwnedRowSource<'a>>(
        rows: R,
        settings: EncodeSettings<'_>,
        trained_symbol: Option<TrainedSymbol>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let row_count = rows.len();
        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        let Stride8Anchors {
            anchors,
            prefix_lens,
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
            trained_symbol,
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
        trained_symbol: Option<TrainedSymbol>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let row_count = rows.len();
        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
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
        let (row_anchors, total_residual_bytes) =
            encode_prefix_dictionary_row_anchors(&rows, sorted_prefixes);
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
            trained_symbol,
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
fn encode_whole_dictionary_group_offsets(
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
    /// Bytes left for the residuals after removing every row's shared prefix.
    total_residual_bytes: u64,
}

/// Pick each 8-row group's anchor and every row's shared prefix length with it.
fn encode_stride8_prefix_anchors<'a, R: RowSource<'a>>(rows: &R) -> Stride8Anchors {
    let row_count = rows.len();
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
        let anchor: &[u8] = (base_row..end)
            .find(|&row_index| rows.is_valid(row_index))
            .map_or(&[], |row_index| rows.row(row_index));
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
        total_residual_bytes: total_residual_bytes as u64,
    }
}

/// Each row's `PrefixDictionary` anchor id (`0` = no prefix or NULL, `i + 1` =
/// `sorted_prefixes[i]`) and the residual bytes left after removing the matched prefixes.
fn encode_prefix_dictionary_row_anchors<'a, R: RowSource<'a>>(
    rows: &R,
    sorted_prefixes: &[&[u8]],
) -> (Vec<u8>, usize) {
    let buckets = prefix_first_byte_buckets(sorted_prefixes);
    let row_count = rows.len();
    let mut row_anchors = Vec::with_capacity(row_count);
    let mut total_residual_bytes = 0usize;
    for row_index in 0..row_count {
        if !rows.is_valid(row_index) {
            row_anchors.push(0u8);
            continue;
        }
        let row = rows.row(row_index);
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
    (row_anchors, total_residual_bytes)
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
        byte_offsets: anchor_offsets,
    } = anchors;
    let anchor_count = anchor_offsets.len() - 1;
    assert_eq!(
        anchor_offsets[anchor_count] as usize,
        anchor_data.len(),
        "anchor offsets end at the anchor byte total"
    );
    let anchor_slices: Vec<&[u8]> = (0..anchor_count)
        .map(|anchor_id| {
            &anchor_data[anchor_offsets[anchor_id] as usize..anchor_offsets[anchor_id + 1] as usize]
        })
        .collect();

    let deferred_radix64 =
        match encode_prefix_frame_payload_fast_residual(residuals, total_residual_bytes) {
            FastResidual::Encoded(residual_data) => {
                return PrefixFramePayload {
                    residuals: residual_data,
                    anchors: compress_anchors_standalone(
                        anchor_data,
                        &anchor_slices,
                        settings,
                        scratch,
                    ),
                };
            }
            FastResidual::Deferred(candidate) => candidate,
        };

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
    PrefixFramePayload {
        residuals: residual_data,
        anchors: encode_prefix_frame_payload_anchors(anchor_data, &choice, residuals_use_symbol),
    }
}

/// [`encode_prefix_frame_payload_fast_residual`] result.
enum FastResidual {
    /// Residuals encoded without symbol training (`Empty`, `Radix4`, or high-entropy `Radix64`).
    Encoded(ResidualData),
    /// Residuals still to encode, with a `Radix64` candidate to weigh against `Symbol`.
    Deferred(Option<Radix64Candidate>),
}

/// Encode the residuals right away when they are empty, fit `Radix4`, or are high-entropy
/// `Radix64` tokens; otherwise defer to `Symbol` training.
fn encode_prefix_frame_payload_fast_residual<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
) -> FastResidual {
    if total_residual_bytes == 0 {
        return FastResidual::Encoded(ResidualData::Empty);
    }
    let sample = RadixSample::from_source(residuals);
    if let Some(radix4_residuals) = try_encode_radix4(residuals, &sample, total_residual_bytes) {
        return FastResidual::Encoded(radix4_residuals);
    }
    let Some(candidate) = discover_radix64_sample(&sample) else {
        return FastResidual::Deferred(None);
    };
    if !candidate.high_entropy {
        return FastResidual::Deferred(Some(candidate));
    }
    match try_encode_radix64(residuals, total_residual_bytes, candidate) {
        Some(radix64_residuals) => FastResidual::Encoded(radix64_residuals),
        None => FastResidual::Deferred(None),
    }
}

/// Compress the anchors with the residuals' symbol table `choice` when that beats the raw
/// anchors, counting the table's wire cost unless the residuals already pay it.
fn encode_prefix_frame_payload_anchors(
    anchor_data: &[u8],
    choice: &SymbolChoice<'_>,
    residuals_use_symbol: bool,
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
        compression: compress_anchors_standalone(anchor_data, anchor_slices, settings, slot),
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

    // When LCP removes more than `FRONT_CODING_SAVING_RATIO_MIN` times its own metadata overhead
    // (or when `SymbolTable` won't run on tiny unseeded tables), front-code first and optionally
    // `Symbol`-compress the shorter suffixes.
    let anchors_stay_raw = anchor_data.len() < ANCHOR_TRAINING_BYTES_MIN && settings.seed.is_none();
    if anchors_stay_raw || total_lcp > lcp_wire_bytes * FRONT_CODING_SAVING_RATIO_MIN {
        let mut suffix_data = Vec::with_capacity(anchor_data.len() - total_lcp);
        let suffix_slices: Vec<&[u8]> = anchor_slices
            .iter()
            .enumerate()
            .map(|(index, &anchor)| {
                let shared = if index == 0 {
                    0
                } else {
                    lcp_lens[index - 1] as usize
                };
                &anchor[shared..]
            })
            .collect();
        for &suffix in &suffix_slices {
            suffix_data.extend_from_slice(suffix);
        }
        return WholeDictionaryAnchorCompression {
            compression: compress_anchors_standalone(
                &suffix_data,
                &suffix_slices,
                settings,
                scratch,
            ),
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
        if seed_dictionary.symbol_table.symbol_count() > 0 && encoder.covers_all_bytes(anchor_data)
        {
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
    if symbol_table.symbol_count() > 0 {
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
