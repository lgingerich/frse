//! Stage 1 `WholeDictionary` vectorized bitmap filters (64-row mini-block ID matching and hit
//! broadcasting).

use std::ops::Range;

use crate::block::AnchorTable;
use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::util::bitmap::{ActiveRows, word_tail_mask};
use crate::util::narrow;

pub(super) fn filter_eq_whole_dictionary(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let Ok(target_idx) = anchors.binary_search(needle) else {
        return;
    };
    filter_id_eq_whole_dictionary(ids, narrow(target_idx), active_rows, output_bitmap);
}

fn filter_id_eq_whole_dictionary(
    ids: &MiniBlockIds,
    target_id: u32,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let num_rows = active_rows.row_count();
    let masked = active_rows.is_masked();
    if ids.bit_width() == 8 {
        let target_u8 = u8::try_from(target_id)
            .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
        dispatch!(Level::new(), simd => {
            let target_vec = u8x16::splat(simd, target_u8);
            for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
                let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                let active_bits = if masked {
                    let active = active_rows.word(group_idx);
                    if active == 0 {
                        continue;
                    }
                    active
                } else {
                    word_tail_mask(count)
                };
                match ids.group_kind(group_idx) {
                    GroupKind::Constant(const_id) if const_id == target_id => {
                        *out_word = active_bits;
                    }
                    GroupKind::Constant(_) => {}
                    GroupKind::Packed if count == MINI_BLOCK_ROWS => {
                        let group_bytes = ids.packed_u8_group(group_idx, MINI_BLOCK_ROWS);
                        let mask0 = u8x16::from_slice(simd, &group_bytes[0..16]).simd_eq(target_vec).to_bitmask() & 0xFFFF;
                        let mask1 = u8x16::from_slice(simd, &group_bytes[16..32]).simd_eq(target_vec).to_bitmask() & 0xFFFF;
                        let mask2 = u8x16::from_slice(simd, &group_bytes[32..48]).simd_eq(target_vec).to_bitmask() & 0xFFFF;
                        let mask3 = u8x16::from_slice(simd, &group_bytes[48..64]).simd_eq(target_vec).to_bitmask() & 0xFFFF;
                        *out_word = (mask0 | (mask1 << 16) | (mask2 << 32) | (mask3 << 48)) & active_bits;
                    }
                    GroupKind::Sparse { base_id, exception_mask } => {
                        if base_id == target_id {
                            // Canonical invariant guarantees no exception equals `base_id`.
                            *out_word = active_bits & !exception_mask;
                        } else if (active_bits & exception_mask) != 0 {
                            let exc_count = exception_mask.count_ones() as usize;
                            let exc_bytes = ids.packed_u8_group(group_idx, exc_count);
                            let mut bits = 0u64;
                            let mut mask = exception_mask;
                            let mut exc_idx = 0usize;
                            while mask != 0 {
                                let lane = mask.trailing_zeros() as usize;
                                if exc_bytes[exc_idx] == target_u8 {
                                    bits |= 1u64 << lane;
                                }
                                exc_idx += 1;
                                mask &= mask - 1;
                            }
                            *out_word = bits & active_bits;
                        }
                    }
                    GroupKind::Packed => {
                        let mut bits = 0u64;
                        for (lane, &byte) in ids.packed_u8_group(group_idx, count).iter().enumerate() {
                            if byte == target_u8 {
                                bits |= 1u64 << lane;
                            }
                        }
                        *out_word = bits & active_bits;
                    }
                }
            }
        });
        return;
    }
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let active_bits = if masked {
            let active = active_rows.word(group_idx);
            if active == 0 {
                continue;
            }
            active
        } else {
            word_tail_mask(count)
        };
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) if const_id == target_id => {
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
                    let exc_count = exception_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_idx, exc_count, &mut group_ids);
                    let mut bits = 0u64;
                    let mut mask = exception_mask;
                    let mut exc_idx = 0usize;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        if group_ids[exc_idx] == target_id {
                            bits |= 1u64 << lane;
                        }
                        exc_idx += 1;
                        mask &= mask - 1;
                    }
                    *out_word = bits & active_bits;
                }
            }
            GroupKind::Packed => {
                ids.unpack_group(group_idx, count, &mut group_ids);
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

/// Match every active `WholeDictionary` row whose dictionary ID falls in `[lo, hi)` without
/// allocating a per-anchor hit table.
#[inline]
fn match_sparse_id_range_u8(
    ids: &MiniBlockIds,
    group_idx: usize,
    base_id: u32,
    exception_mask: u64,
    lo: u32,
    hi: u32,
    active_bits: u64,
) -> u64 {
    let mut bits = if base_id >= lo && base_id < hi {
        active_bits & !exception_mask
    } else {
        0u64
    };
    if (active_bits & exception_mask) != 0 {
        let lo_u8 = u8::try_from(lo)
            .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
        let hi_incl_u8 = u8::try_from(hi - 1)
            .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
        let exc_count = exception_mask.count_ones() as usize;
        let exc_bytes = ids.packed_u8_group(group_idx, exc_count);
        let mut mask = exception_mask;
        let mut exc_idx = 0usize;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            let byte = exc_bytes[exc_idx];
            if byte >= lo_u8 && byte <= hi_incl_u8 {
                bits |= 1u64 << lane;
            }
            exc_idx += 1;
            mask &= mask - 1;
        }
    }
    bits & active_bits
}

#[inline]
fn match_sparse_id_range_general(
    ids: &MiniBlockIds,
    group_idx: usize,
    base_id: u32,
    exception_mask: u64,
    id_range: Range<u32>,
    active_bits: u64,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u64 {
    let mut bits = if id_range.contains(&base_id) {
        active_bits & !exception_mask
    } else {
        0u64
    };
    if (active_bits & exception_mask) != 0 {
        let exc_count = exception_mask.count_ones() as usize;
        ids.unpack_sparse_exceptions(group_idx, exc_count, group_ids);
        let mut mask = exception_mask;
        let mut exc_idx = 0usize;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            let anchor_id = group_ids[exc_idx];
            if id_range.contains(&anchor_id) {
                bits |= 1u64 << lane;
            }
            exc_idx += 1;
            mask &= mask - 1;
        }
    }
    bits & active_bits
}

pub(super) fn filter_id_range_whole_dictionary(
    ids: &MiniBlockIds,
    anchor_count: usize,
    lo: usize,
    hi: usize,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    // Anchor-table partition points: both are at most `anchor_count`, a `u32` id count.
    let (lo, hi): (u32, u32) = (narrow(lo), narrow(hi));
    let num_rows = active_rows.row_count();
    if lo >= hi {
        return;
    }
    if lo == 0 && (hi as usize) == anchor_count {
        active_rows.fill(output_bitmap);
        return;
    }
    if hi - lo == 1 {
        filter_id_eq_whole_dictionary(ids, lo, active_rows, output_bitmap);
        return;
    }
    let masked = active_rows.is_masked();
    if ids.bit_width() == 8 {
        let lo_u8 = u8::try_from(lo)
            .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
        let hi_incl_u8 = u8::try_from(hi - 1)
            .expect("bit_width() == 8 means at most 256 anchors, so every id fits in u8");
        for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
            let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
            let active_bits = if masked {
                let active = active_rows.word(group_idx);
                if active == 0 {
                    continue;
                }
                active
            } else {
                word_tail_mask(count)
            };
            match ids.group_kind(group_idx) {
                GroupKind::Constant(const_id) if const_id >= lo && const_id < hi => {
                    *out_word = active_bits;
                }
                GroupKind::Constant(_) => {}
                GroupKind::Sparse {
                    base_id,
                    exception_mask,
                } => {
                    *out_word = match_sparse_id_range_u8(
                        ids,
                        group_idx,
                        base_id,
                        exception_mask,
                        lo,
                        hi,
                        active_bits,
                    );
                }
                GroupKind::Packed => {
                    let mut bits = 0u64;
                    for (lane, &byte) in ids.packed_u8_group(group_idx, count).iter().enumerate() {
                        if byte >= lo_u8 && byte <= hi_incl_u8 {
                            bits |= 1u64 << lane;
                        }
                    }
                    *out_word = bits & active_bits;
                }
            }
        }
        return;
    }
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let active_bits = if masked {
            let active = active_rows.word(group_idx);
            if active == 0 {
                continue;
            }
            active
        } else {
            word_tail_mask(count)
        };
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) if const_id >= lo && const_id < hi => {
                *out_word = active_bits;
            }
            GroupKind::Constant(_) => {}
            GroupKind::Sparse {
                base_id,
                exception_mask,
            } => {
                *out_word = match_sparse_id_range_general(
                    ids,
                    group_idx,
                    base_id,
                    exception_mask,
                    lo..hi,
                    active_bits,
                    &mut group_ids,
                );
            }
            GroupKind::Packed => {
                ids.unpack_group(group_idx, count, &mut group_ids);
                let mut bits = 0u64;
                for (lane, &anchor_id) in group_ids.iter().take(count).enumerate() {
                    if anchor_id >= lo && anchor_id < hi {
                        bits |= 1u64 << lane;
                    }
                }
                *out_word = bits & active_bits;
            }
        }
    }
}

/// Evaluate `predicate` once per distinct `WholeDictionary` anchor and broadcast to all 64-row groups,
/// masking with `selection_mask` and `validity`.
pub(super) fn broadcast_whole_dictionary_hits(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    let num_rows = active_rows.row_count();
    let mut anchor_matches = vec![false; anchors.count()];
    for (anchor_idx, slot) in anchor_matches.iter_mut().enumerate() {
        *slot = predicate(anchors.slice(anchor_idx));
    }
    let masked = active_rows.is_masked();
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let active_bits = if masked {
            let active = active_rows.word(group_idx);
            if active == 0 {
                continue;
            }
            active
        } else {
            word_tail_mask(count)
        };
        match ids.group_kind(group_idx) {
            GroupKind::Constant(const_id) => {
                if anchor_matches[const_id as usize] {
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
                    let exc_count = exception_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_idx, exc_count, &mut group_ids);
                    let mut mask = exception_mask;
                    let mut exc_idx = 0usize;
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        if anchor_matches[group_ids[exc_idx] as usize] {
                            bits |= 1u64 << lane;
                        }
                        exc_idx += 1;
                        mask &= mask - 1;
                    }
                }
                *out_word = bits & active_bits;
            }
            GroupKind::Packed => {
                ids.unpack_group(group_idx, count, &mut group_ids);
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
        let mut offsets = Vec::with_capacity(count + 1);
        offsets.push(0);
        let mut max_len = 0usize;
        for anchor_idx in 0..count {
            let entry = format!("v{anchor_idx:05}");
            max_len = max_len.max(entry.len());
            data.extend_from_slice(entry.as_bytes());
            offsets.push(data.len() as u32);
        }
        data.resize(data.len() + DECODE_BUFFER_PADDING as usize, 0);
        AnchorTable {
            data,
            offsets,
            hashes: OnceLock::new(),
            wire_compressed: None,
            front_coded_lcp_wire: None,
            max_len: max_len as u32,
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
            let last_id = (distinct - 1) as u32;
            let mid_id = (distinct / 2) as u32;

            // 165 rows: group 0 constant (64 rows), group 1 packed (64 rows), group 2 partial (37 rows).
            let mut row_ids = Vec::with_capacity(165);
            row_ids.extend(std::iter::repeat_n(0u32, 64));
            for row_offset in 0..101usize {
                let anchor_id = match row_offset % 5 {
                    0 => 0,
                    1 => last_id,
                    2 => mid_id,
                    _ => (row_offset as u32) % (distinct as u32),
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
                for (row_idx, &anchor_id) in row_ids.iter().enumerate() {
                    let expected = anchors.slice(anchor_id as usize) == probe.as_slice();
                    let actual = ((bitmap[row_idx / 64] >> (row_idx % 64)) & 1) != 0;
                    assert_eq!(
                        actual, expected,
                        "bit_width={bit_width} row={row_idx} probe={probe:?}"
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
