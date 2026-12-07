//! Stage 1 `WholeDictionary` vectorized bitmap filters (64-row mini-block ID matching and hit
//! broadcasting).

use std::ops::Range;

use crate::block::AnchorTable;
use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds, group_row_count};
use crate::util::bitmap::{ActiveRows, word_tail_mask};
use crate::util::narrow;
use crate::util::scratch::{ANCHOR_FLAG_SCRATCH, with_scratch};

/// Active-row lanes of 64-row group `group_index`, which holds `count` rows: every row when no
/// selection mask or validity bitmap applies, else the mask word, with `None` for a group that has
/// no active row (so the caller skips it).
#[inline(always)]
fn group_active_bits(active_rows: ActiveRows<'_>, group_index: usize, count: usize) -> Option<u64> {
    if !active_rows.is_masked() {
        return Some(word_tail_mask(count));
    }
    let active = active_rows.word(group_index);
    (active != 0).then_some(active)
}

pub(super) fn filter_eq_whole_dictionary(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let Ok(target_index) = anchors.binary_search(needle) else {
        return;
    };
    filter_id_eq_whole_dictionary(ids, narrow(target_index), active_rows, output_bitmap);
}

/// Match every active `WholeDictionary` row whose dictionary ID is `target_id`.
fn filter_id_eq_whole_dictionary(
    ids: &MiniBlockIds,
    target_id: u32,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if ids.bit_width() == 8 {
        filter_id_eq_whole_dictionary_u8(ids, target_id, active_rows, output_bitmap);
    } else {
        filter_id_eq_whole_dictionary_wide(ids, target_id, active_rows, output_bitmap);
    }
}

/// [`filter_id_eq_whole_dictionary`] for 8-bit ids, compared 16 lanes at a time in place.
fn filter_id_eq_whole_dictionary_u8(
    ids: &MiniBlockIds,
    target_id: u32,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let row_count = active_rows.row_count();
    let target_u8 = u8::try_from(target_id)
        .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
    dispatch!(Level::new(), simd => {
        let target_vec = u8x16::splat(simd, target_u8);
        let group_count = ids.group_count();
        for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(group_count) {
            let count = group_row_count(row_count, group_index);
            let Some(active_bits) = group_active_bits(active_rows, group_index, count) else {
                continue;
            };
            match ids.group_kind(group_index) {
                GroupKind::Constant(constant_id) if constant_id == target_id => {
                    *out_word = active_bits;
                }
                GroupKind::Constant(_) => {}
                GroupKind::Packed if count == MINI_BLOCK_ROWS => {
                    let group_bytes = ids.packed_u8_group(group_index, MINI_BLOCK_ROWS);
                    *out_word =
                        packed_u8_group_eq_mask(simd, group_bytes, target_vec) & active_bits;
                }
                GroupKind::Sparse { base_id, exception_mask } => {
                    if base_id == target_id {
                        // Canonical invariant guarantees no exception equals `base_id`.
                        *out_word = active_bits & !exception_mask;
                    } else if (active_bits & exception_mask) != 0 {
                        let exception_count = exception_mask.count_ones() as usize;
                        let exception_bytes = ids.packed_u8_group(group_index, exception_count);
                        let mut bits = 0u64;
                        let mut mask = exception_mask;
                        let mut exception_index = 0usize;
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            if exception_bytes[exception_index] == target_u8 {
                                bits |= 1u64 << lane;
                            }
                            exception_index += 1;
                            mask &= mask - 1;
                        }
                        *out_word = bits & active_bits;
                    } else {
                        // Every active row holds `base_id`, so the word stays clear.
                    }
                }
                GroupKind::Packed => {
                    let mut bits = 0u64;
                    let packed = ids.packed_u8_group(group_index, count);
                    for (lane, &byte) in packed.iter().enumerate() {
                        if byte == target_u8 {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits & active_bits;
                }
            }
        }
    });
}

/// Bit `lane` set iff `group_bytes[lane] == target` for a full 64-row packed `u8` id group,
/// compared 16 lanes at a time.
#[inline(always)]
fn packed_u8_group_eq_mask<S: Simd>(simd: S, group_bytes: &[u8], target_vec: u8x16<S>) -> u64 {
    let mask0 = u8x16::from_slice(simd, &group_bytes[0..16])
        .simd_eq(target_vec)
        .to_bitmask()
        & 0xFFFF;
    let mask1 = u8x16::from_slice(simd, &group_bytes[16..32])
        .simd_eq(target_vec)
        .to_bitmask()
        & 0xFFFF;
    let mask2 = u8x16::from_slice(simd, &group_bytes[32..48])
        .simd_eq(target_vec)
        .to_bitmask()
        & 0xFFFF;
    let mask3 = u8x16::from_slice(simd, &group_bytes[48..64])
        .simd_eq(target_vec)
        .to_bitmask()
        & 0xFFFF;
    mask0 | (mask1 << 16) | (mask2 << 32) | (mask3 << 48)
}

/// [`filter_id_eq_whole_dictionary`] for ids wider than 8 bits, unpacked per group.
fn filter_id_eq_whole_dictionary_wide(
    ids: &MiniBlockIds,
    target_id: u32,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let row_count = active_rows.row_count();
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = group_row_count(row_count, group_index);
        let Some(active_bits) = group_active_bits(active_rows, group_index, count) else {
            continue;
        };
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) if constant_id == target_id => {
                *out_word = active_bits;
            }
            GroupKind::Constant(_) => {}
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                if base_id == target_id {
                    // Canonical invariant guarantees no exception equals `base_id`.
                    *out_word = active_bits & !exception_mask;
                } else if (active_bits & exception_mask) != 0 {
                    let exception_count = exception_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_index, exception_count, &mut group_ids);
                    let mut bits = 0u64;
                    let mut mask = exception_mask;
                    let mut exception_index = 0usize;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        if group_ids[exception_index] == target_id {
                            bits |= 1u64 << lane;
                        }
                        exception_index += 1;
                        mask &= mask - 1;
                    }
                    *out_word = bits & active_bits;
                } else {
                    // Every active row holds `base_id`, so the word stays clear.
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(group_index, count, &mut group_ids);
                let mut bits = 0u64;
                for (lane, &anchor_id) in group_ids.iter().take(count).enumerate() {
                    if anchor_id == target_id {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits & active_bits;
            }
        }
    }
}

/// Lanes of a sparse group that hold its base id, if `base_id` falls in `id_range` (every lane
/// outside `exception_mask`).
#[inline]
fn sparse_base_lanes_in_range(base_id: u32, exception_mask: u64, id_range: &Range<u32>) -> u64 {
    if id_range.contains(&base_id) {
        !exception_mask
    } else {
        0
    }
}

/// Lanes of sparse group `group_index` whose 8-bit exception id falls in `id_range` (read in
/// place from the packed bytes, without allocating a per-anchor hit table); 0 without decoding
/// when no exception lane is in `active_bits`.
#[inline]
fn sparse_exception_lanes_in_range_u8(
    ids: &MiniBlockIds,
    group_index: usize,
    exception_mask: u64,
    active_bits: u64,
    id_range: &Range<u32>,
) -> u64 {
    if (active_bits & exception_mask) == 0 {
        return 0;
    }
    let low_u8 = u8::try_from(id_range.start)
        .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
    let high_inclusive_u8 = u8::try_from(id_range.end - 1)
        .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
    let exception_count = exception_mask.count_ones() as usize;
    let exception_bytes = ids.packed_u8_group(group_index, exception_count);
    let mut lanes = 0u64;
    let mut mask = exception_mask;
    let mut exception_index = 0usize;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        let byte = exception_bytes[exception_index];
        if byte >= low_u8 && byte <= high_inclusive_u8 {
            lanes |= 1u64 << lane;
        }
        exception_index += 1;
        mask &= mask - 1;
    }
    lanes
}

/// Lanes of sparse group `group_index` whose exception id falls in `id_range`, unpacking the
/// exceptions into `group_ids`; 0 without decoding when no exception lane is in `active_bits`.
#[inline]
fn sparse_exception_lanes_in_range(
    ids: &MiniBlockIds,
    group_index: usize,
    exception_mask: u64,
    active_bits: u64,
    id_range: &Range<u32>,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u64 {
    if (active_bits & exception_mask) == 0 {
        return 0;
    }
    let exception_count = exception_mask.count_ones() as usize;
    ids.unpack_sparse_exceptions(group_index, exception_count, group_ids);
    let mut lanes = 0u64;
    let mut mask = exception_mask;
    let mut exception_index = 0usize;
    while mask != 0 {
        let lane = mask.trailing_zeros() as usize;
        let anchor_id = group_ids[exception_index];
        if id_range.contains(&anchor_id) {
            lanes |= 1u64 << lane;
        }
        exception_index += 1;
        mask &= mask - 1;
    }
    lanes
}

/// Match every active `WholeDictionary` row whose dictionary ID falls in `anchor_ids`.
pub(super) fn filter_id_range_whole_dictionary(
    ids: &MiniBlockIds,
    anchor_count: usize,
    anchor_ids: Range<usize>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if anchor_ids.is_empty() {
        return;
    }
    // Anchor-table partition points: both are at most `anchor_count`, a `u32` id count.
    let (low, high): (u32, u32) = (narrow(anchor_ids.start), narrow(anchor_ids.end));
    let id_range = low..high;
    if low == 0 && (high as usize) == anchor_count {
        active_rows.fill(output_bitmap);
        return;
    }
    if high - low == 1 {
        filter_id_eq_whole_dictionary(ids, low, active_rows, output_bitmap);
        return;
    }
    if ids.bit_width() == 8 {
        filter_id_range_whole_dictionary_u8(ids, id_range, active_rows, output_bitmap);
    } else {
        filter_id_range_whole_dictionary_wide(ids, id_range, active_rows, output_bitmap);
    }
}

/// [`filter_id_range_whole_dictionary`] for 8-bit ids, compared in place.
fn filter_id_range_whole_dictionary_u8(
    ids: &MiniBlockIds,
    id_range: Range<u32>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let (low, high) = (id_range.start, id_range.end);
    let row_count = active_rows.row_count();
    let low_u8 = u8::try_from(low)
        .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
    let high_inclusive_u8 = u8::try_from(high - 1)
        .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = group_row_count(row_count, group_index);
        let Some(active_bits) = group_active_bits(active_rows, group_index, count) else {
            continue;
        };
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) if constant_id >= low && constant_id < high => {
                *out_word = active_bits;
            }
            GroupKind::Constant(_) => {}
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let exception_lanes = sparse_exception_lanes_in_range_u8(
                    ids,
                    group_index,
                    exception_mask,
                    active_bits,
                    &id_range,
                );
                *out_word = (sparse_base_lanes_in_range(base_id, exception_mask, &id_range)
                    | exception_lanes)
                    & active_bits;
            }
            GroupKind::Packed => {
                let mut bits = 0u64;
                for (lane, &byte) in ids.packed_u8_group(group_index, count).iter().enumerate() {
                    if byte >= low_u8 && byte <= high_inclusive_u8 {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits & active_bits;
            }
        }
    }
}

/// [`filter_id_range_whole_dictionary`] for ids wider than 8 bits, unpacked per group.
fn filter_id_range_whole_dictionary_wide(
    ids: &MiniBlockIds,
    id_range: Range<u32>,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let (low, high) = (id_range.start, id_range.end);
    let row_count = active_rows.row_count();
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = group_row_count(row_count, group_index);
        let Some(active_bits) = group_active_bits(active_rows, group_index, count) else {
            continue;
        };
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) if constant_id >= low && constant_id < high => {
                *out_word = active_bits;
            }
            GroupKind::Constant(_) => {}
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let exception_lanes = sparse_exception_lanes_in_range(
                    ids,
                    group_index,
                    exception_mask,
                    active_bits,
                    &id_range,
                    &mut group_ids,
                );
                *out_word = (sparse_base_lanes_in_range(base_id, exception_mask, &id_range)
                    | exception_lanes)
                    & active_bits;
            }
            GroupKind::Packed => {
                ids.unpack_group(group_index, count, &mut group_ids);
                let mut bits = 0u64;
                for (lane, &anchor_id) in group_ids.iter().take(count).enumerate() {
                    if anchor_id >= low && anchor_id < high {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits & active_bits;
            }
        }
    }
}

/// Evaluate `predicate` once per distinct `WholeDictionary` anchor and broadcast to all 64-row
/// groups, masking with `selection_mask` and `validity`.
pub(super) fn broadcast_whole_dictionary_hits(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    with_scratch(&ANCHOR_FLAG_SCRATCH, |anchor_matches| {
        anchor_matches.clear();
        anchor_matches.extend(
            (0..anchors.count()).map(|anchor_index| predicate(anchors.slice(anchor_index))),
        );
        broadcast_anchor_matches(anchor_matches, ids, active_rows, output_bitmap);
    });
}

/// Broadcast per-anchor `anchor_matches` to all 64-row groups, masking with `active_rows`.
fn broadcast_anchor_matches(
    anchor_matches: &[bool],
    ids: &MiniBlockIds,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let row_count = active_rows.row_count();
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_index, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = group_row_count(row_count, group_index);
        let Some(active_bits) = group_active_bits(active_rows, group_index, count) else {
            continue;
        };
        match ids.group_kind(group_index) {
            GroupKind::Constant(constant_id) => {
                if anchor_matches[constant_id as usize] {
                    *out_word = active_bits;
                }
            }
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                let mut bits = if anchor_matches[base_id as usize] {
                    active_bits & !exception_mask
                } else {
                    0u64
                };
                if (active_bits & exception_mask) != 0 {
                    let exception_count = exception_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_index, exception_count, &mut group_ids);
                    let mut mask = exception_mask;
                    let mut exception_index = 0usize;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        if anchor_matches[group_ids[exception_index] as usize] {
                            bits |= 1u64 << lane;
                        }
                        exception_index += 1;
                        mask &= mask - 1;
                    }
                }
                *out_word = bits & active_bits;
            }
            GroupKind::Packed => {
                ids.unpack_group(group_index, count, &mut group_ids);
                let mut bits = 0u64;
                for (lane, &anchor_id) in group_ids.iter().take(count).enumerate() {
                    if anchor_matches[anchor_id as usize] {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits & active_bits;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::config::DECODE_BUFFER_PADDING;
    use crate::util::bitmap::init_bitmap;
    use std::sync::OnceLock;

    use super::*;

    fn build_anchor_table(count: usize) -> AnchorTable {
        let mut data = Vec::with_capacity(count * 8 + DECODE_BUFFER_PADDING as usize);
        let mut byte_offsets = Vec::with_capacity(count + 1);
        byte_offsets.push(0);
        let mut len_max = 0usize;
        for anchor_index in 0..count {
            let entry = format!("v{anchor_index:05}");
            len_max = len_max.max(entry.len());
            data.extend_from_slice(entry.as_bytes());
            byte_offsets.push(narrow(data.len()));
        }
        data.resize(data.len() + DECODE_BUFFER_PADDING as usize, 0);
        AnchorTable {
            data,
            byte_offsets,
            hashes: OnceLock::new(),
            wire_compressed: None,
            front_coded_lcp_wire: None,
            len_max: narrow(len_max),
        }
    }

    #[test]
    fn filter_eq_whole_dictionary_covers_bit_widths_0_through_16() {
        for bit_width in 0u8..=16 {
            let distinct = if bit_width == 0 {
                1usize
            } else {
                (1usize << (bit_width - 1)) + 1
            };
            let anchors = build_anchor_table(distinct);
            let last_id: u32 = narrow(distinct - 1);
            let mid_id: u32 = narrow(distinct / 2);

            // 165 rows: group 0 constant (64 rows), group 1 packed (64 rows), group 2 partial (37
            // rows).
            let mut row_ids = Vec::with_capacity(165);
            row_ids.extend(std::iter::repeat_n(0u32, 64));
            for row_offset in 0..101usize {
                let anchor_id = match row_offset % 5 {
                    0 => 0,
                    1 => last_id,
                    2 => mid_id,
                    _ => narrow::<u32, _>(row_offset % distinct),
                };
                row_ids.push(anchor_id);
            }
            let ids = MiniBlockIds::encode(&row_ids, distinct).unwrap();
            assert_eq!(
                ids.bit_width(),
                bit_width,
                "unexpected bit_width for distinct={distinct}"
            );

            let mut bitmap = Vec::new();
            for probe in [
                b"v00000".to_vec(),
                format!("v{mid_id:05}").into_bytes(),
                format!("v{last_id:05}").into_bytes(),
                b"__absent__".to_vec(),
            ] {
                init_bitmap(&mut bitmap, row_ids.len());
                filter_eq_whole_dictionary(
                    &anchors,
                    &ids,
                    &probe,
                    ActiveRows::new(
                        None,
                        None,
                        u32::try_from(row_ids.len()).expect("test sizes fit u32"),
                    )
                    .expect("no mask to reject"),
                    &mut bitmap,
                );
                for (row_index, &anchor_id) in row_ids.iter().enumerate() {
                    let expected = anchors.slice(anchor_id as usize) == probe.as_slice();
                    let actual = ((bitmap[row_index / 64] >> (row_index % 64)) & 1) != 0;
                    assert_eq!(
                        actual, expected,
                        "bit_width={bit_width} row={row_index} probe={probe:?}"
                    );
                }
                let used_tail_bits = row_ids.len() % 64;
                if used_tail_bits != 0 {
                    assert_eq!(
                        bitmap[bitmap.len() - 1] >> used_tail_bits,
                        0,
                        "bit_width={bit_width} dirty tail bits"
                    );
                }
            }
        }
    }
}
