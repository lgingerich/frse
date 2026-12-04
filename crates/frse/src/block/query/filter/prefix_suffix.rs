//! Prefix and suffix bitmap filters (`starts_with`, `ends_with`).

use fearless_simd::{Level, dispatch};

use super::whole_dictionary::{broadcast_whole_dictionary_hits, filter_id_range_whole_dictionary};
use super::{for_each_active_row, patch_filter_exceptions};
use crate::block::{
    BlockData, FrseBlock, PrefixFrame, PrefixIndex, RadixResidual, ResidualData, raw_row_span,
    row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleSimdRegisters, RadixExceptions, SkeletonSimdRegisters,
    SkeletonTemplate,
};
use crate::codecs::symbol::{
    Verdict, scan_symbol_verdicts, symbol_early_exit_ends_with, symbol_early_exit_starts_with,
};
use crate::util::bitmap::{fill_active_bits, init_bitmap, is_row_active, set_bit};
use crate::util::bytes::{lcp_len, next_prefix_upper_bound};

impl FrseBlock {
    /// Vectorized compressed-domain prefix filter (`row.starts_with(prefix)`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_starts_with(
        &self,
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if prefix_needle.is_empty() {
            fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            let lo = anchors.partition_point(|anchor_slice| anchor_slice < prefix_needle);
            let hi = match next_prefix_upper_bound(prefix_needle) {
                Some(upper) => {
                    anchors.partition_point(|anchor_slice| anchor_slice < upper.as_slice())
                }
                None => anchors.count(),
            };
            filter_id_range_whole_dictionary(
                ids,
                self.num_rows,
                anchors.count(),
                lo as u32,
                hi as u32,
                selection_mask,
                validity,
                output_bitmap,
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if let Some(prefix_frame) = prefix {
            self.filter_starts_with_prefix(
                prefix_frame,
                row_out_offsets,
                prefix_needle,
                selection_mask,
                validity,
                output_bitmap,
            );
        } else {
            self.filter_starts_with_direct(
                row_out_offsets,
                residuals,
                prefix_needle,
                selection_mask,
                validity,
                output_bitmap,
            );
        }
    }

    fn filter_starts_with_prefix(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let mut row_buf = Vec::new();
        match &prefix_frame.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for group_idx in 0..prefix_frame.anchors.count() {
                    let base_row = group_idx * 8;
                    let end_row = (base_row + 8).min(self.num_rows);
                    let anchor_lcp = lcp_len(prefix_frame.anchors.slice(group_idx), prefix_needle);
                    for (row_offset, &prefix_len_u8) in
                        prefix_lens[base_row..end_row].iter().enumerate()
                    {
                        let row_idx = base_row + row_offset;
                        if !is_row_active(selection_mask, validity, row_idx) {
                            continue;
                        }
                        let prefix_len = usize::from(prefix_len_u8);
                        if anchor_lcp >= prefix_needle.len() && prefix_len >= prefix_needle.len() {
                            set_bit(output_bitmap, row_idx);
                        } else if anchor_lcp < prefix_len && anchor_lcp < prefix_needle.len() {
                            continue;
                        } else if self.starts_with_valid_buf(row_idx, prefix_needle, &mut row_buf) {
                            set_bit(output_bitmap, row_idx);
                        }
                    }
                }
            }
            PrefixIndex::Dictionary { row_anchors } => {
                let mut anchor_verdicts = [Verdict::Reject; 256];
                for (anchor_idx, slot) in anchor_verdicts
                    .iter_mut()
                    .take(prefix_frame.anchors.count())
                    .enumerate()
                {
                    let anchor_slice = prefix_frame.anchors.slice(anchor_idx);
                    *slot = if anchor_slice.len() >= prefix_needle.len() {
                        if anchor_slice.starts_with(prefix_needle) {
                            Verdict::Accept
                        } else {
                            Verdict::Reject
                        }
                    } else if prefix_needle.starts_with(anchor_slice) {
                        Verdict::Undecided
                    } else {
                        Verdict::Reject
                    };
                }
                let prefix_len = prefix_needle.len();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    match anchor_verdicts[usize::from(row_anchors[row_idx])] {
                        Verdict::Reject => {}
                        Verdict::Accept => set_bit(output_bitmap, row_idx),
                        Verdict::Undecided => {
                            if row_len(row_out_offsets, row_idx) >= prefix_len
                                && self.starts_with_valid_buf(row_idx, prefix_needle, &mut row_buf)
                            {
                                set_bit(output_bitmap, row_idx);
                            }
                        }
                    }
                });
            }
        }
    }

    fn filter_starts_with_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let prefix_len = prefix_needle.len();
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw { offsets, payload } => {
                let offsets_ref = offsets.as_deref();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if payload[payload_start..payload_end].starts_with(prefix_needle) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
            ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } => {
                let verdicts = dict.build_prefix_verdicts(prefix_needle);
                scan_symbol_verdicts(
                    dict,
                    &verdicts,
                    offsets,
                    payload,
                    self.num_rows,
                    selection_mask,
                    validity,
                    false,
                    output_bitmap,
                    |row_idx| (row_len(row_out_offsets, row_idx) < prefix_len).then_some(false),
                    |token_start, token_end| {
                        symbol_early_exit_starts_with(
                            dict,
                            payload,
                            token_start,
                            token_end,
                            prefix_needle,
                        )
                    },
                );
            }
            ResidualData::Radix(RadixResidual::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            }) => {
                if alphabet.covers(prefix_needle) {
                    let first_nibble = alphabet.inverse[usize::from(prefix_needle[0])];
                    let mut packed_prefix = Vec::with_capacity(prefix_len.div_ceil(2));
                    alphabet.encode(prefix_needle, &mut packed_prefix);
                    let full_bytes = prefix_len / 2;
                    for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                        let (payload_start, payload_end) =
                            (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                        if row_len(row_out_offsets, row_idx) < prefix_len
                            || payload_start == payload_end
                        {
                            return;
                        }
                        let compressed = &payload[payload_start..payload_end];
                        if (compressed[0] & 0x0F) == first_nibble
                            && compressed[..full_bytes] == packed_prefix[..full_bytes]
                            && (prefix_len & 1 == 0
                                || (compressed[full_bytes] & 0x0F)
                                    == (packed_prefix[full_bytes] & 0x0F))
                        {
                            set_bit(output_bitmap, row_idx);
                        }
                    });
                }
                patch_filter_exceptions(
                    exceptions.as_deref(),
                    selection_mask,
                    validity,
                    output_bitmap,
                    |raw| raw.starts_with(prefix_needle),
                );
            }
            ResidualData::Radix(RadixResidual::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            }) => {
                Self::filter_starts_with_direct_radix64(
                    alphabet,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    prefix_needle,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets,
                payload,
                exceptions,
            }) => {
                filter_starts_with_direct_skeleton(
                    alphabet,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    prefix_needle,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_starts_with_direct_radix64(
        alphabet: &Alphabet64,
        offsets: &[u32],
        payload: &[u8],
        exceptions: Option<&RadixExceptions>,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        num_rows: usize,
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let prefix_len = prefix_needle.len();
        if alphabet.covers(prefix_needle) {
            let first_digit = alphabet.inverse[usize::from(prefix_needle[0])];
            let full_bytes = (prefix_len / 4) * 3;
            let tail_start = prefix_len & !3;
            let mut packed_prefix =
                Vec::with_capacity(((prefix_len as u64) * 6).div_ceil(8) as usize);
            alphabet.encode(prefix_needle, &mut packed_prefix);
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let (payload_start, payload_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                if row_len(row_out_offsets, row_idx) < prefix_len || payload_start == payload_end {
                    return;
                }
                let compressed = &payload[payload_start..payload_end];
                if (compressed[0] & 0x3F) != first_digit
                    || compressed[..full_bytes] != packed_prefix[..full_bytes]
                {
                    return;
                }
                if (tail_start..prefix_len).all(|byte_idx| {
                    alphabet.byte_at(compressed, byte_idx) == prefix_needle[byte_idx]
                }) {
                    set_bit(output_bitmap, row_idx);
                }
            });
        }
        patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
            raw.starts_with(prefix_needle)
        });
    }

    /// Vectorized compressed-domain suffix filter (`row.ends_with(suffix)`) with last-token
    /// verdict pruning on `Direct + Sym`, alphabet rejection on radix blocks, optional
    /// selection-mask pushdown `selection_mask`, and SQL `NULL` exclusion.
    pub fn filter_ends_with(
        &self,
        suffix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if suffix_needle.is_empty() {
            fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows);
            return;
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            broadcast_whole_dictionary_hits(
                anchors,
                ids,
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
                |anchor_slice| anchor_slice.ends_with(suffix_needle),
            );
            return;
        }
        let BlockData::Framed {
            prefix,
            row_out_offsets,
            residuals,
        } = &self.data
        else {
            unreachable!()
        };
        if prefix.is_none()
            && filter_ends_with_direct(
                row_out_offsets,
                residuals,
                suffix_needle,
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
            )
        {
            return;
        }
        let suffix_len = suffix_needle.len();
        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
            if row_len(row_out_offsets, row_idx) >= suffix_len
                && self.ends_with_valid_buf(row_idx, suffix_needle, &mut row_buf)
            {
                set_bit(output_bitmap, row_idx);
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_starts_with_direct_skeleton(
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    prefix_needle: &[u8],
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let prefix_len = prefix_needle.len();
    let total_len = usize::from(skeleton.total_len);
    let normal_possible = prefix_len <= total_len
        && (0..prefix_len).all(|pos| {
            if ((skeleton.const_mask >> pos) & 1) != 0 {
                skeleton.template_bytes[pos] == prefix_needle[pos]
            } else {
                alphabet.inverse[usize::from(prefix_needle[pos])] != 255
            }
        });
    if normal_possible {
        let first_nibble = alphabet.inverse[usize::from(prefix_needle[0])];
        let first_is_var = (skeleton.const_mask & 1) == 0;
        let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
        let mut row_buf = [0u8; 64];
        dispatch!(Level::new(), simd => {
            let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
            let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let (payload_start, payload_end) =
                    skeleton_row_span(offsets, packed_var_len, row_idx);
                if payload_start == payload_end {
                    if packed_var_len == 0
                        && row_len(row_out_offsets, row_idx) == total_len
                        && exceptions.and_then(|exc_store| exc_store.get(row_idx)).is_none()
                    {
                        set_bit(output_bitmap, row_idx);
                    }
                    return;
                }
                if first_is_var && (payload[payload_start] & 0x0F) != first_nibble {
                    return;
                }
                skeleton.decode_row_simd(
                    simd,
                    &payload[payload_start..],
                    nibble_regs,
                    skeleton_regs,
                    alphabet,
                    &mut row_buf,
                );
                if row_buf[..prefix_len] == *prefix_needle {
                    set_bit(output_bitmap, row_idx);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        raw.starts_with(prefix_needle)
    });
}

fn skeleton_suffix_possible(
    skeleton: &SkeletonTemplate,
    alphabet: &Alphabet16,
    suffix_needle: &[u8],
) -> bool {
    let total_len = usize::from(skeleton.total_len);
    let suffix_len = suffix_needle.len();
    if suffix_len > total_len {
        return false;
    }
    let suffix_start = total_len - suffix_len;
    (0..suffix_len).all(|offset| {
        let pos = suffix_start + offset;
        if ((skeleton.const_mask >> pos) & 1) != 0 {
            skeleton.template_bytes[pos] == suffix_needle[offset]
        } else {
            alphabet.inverse[usize::from(suffix_needle[offset])] != 255
        }
    })
}

fn patch_ends_with_exceptions(
    exceptions: Option<&RadixExceptions>,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    suffix_needle: &[u8],
    output_bitmap: &mut [u64],
) {
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        raw.ends_with(suffix_needle)
    });
}

fn filter_ends_with_direct_skeleton(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    suffix_needle: &[u8],
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let ResidualData::Radix(RadixResidual::SkeletonNibble16 {
        alphabet,
        skeleton,
        offsets,
        payload,
        exceptions,
    }) = residuals
    else {
        return;
    };
    let suffix_len = suffix_needle.len();
    if skeleton_suffix_possible(skeleton, alphabet, suffix_needle) {
        let total_len = usize::from(skeleton.total_len);
        let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
        let offsets_ref = offsets.as_deref();
        let mut row_buf = [0u8; 64];
        dispatch!(Level::new(), simd => {
            let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
            let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let (payload_start, payload_end) =
                    skeleton_row_span(offsets_ref, packed_var_len, row_idx);
                if payload_start == payload_end {
                    if packed_var_len == 0
                        && row_len(row_out_offsets, row_idx) == total_len
                        && exceptions
                            .as_deref()
                            .and_then(|exc_store| exc_store.get(row_idx))
                            .is_none()
                    {
                        set_bit(output_bitmap, row_idx);
                    }
                    return;
                }
                skeleton.decode_row_simd(
                    simd,
                    &payload[payload_start..],
                    nibble_regs,
                    skeleton_regs,
                    alphabet,
                    &mut row_buf,
                );
                if row_buf[total_len - suffix_len..total_len] == *suffix_needle {
                    set_bit(output_bitmap, row_idx);
                }
            });
        });
    }
    patch_ends_with_exceptions(
        exceptions.as_deref(),
        selection_mask,
        validity,
        suffix_needle,
        output_bitmap,
    );
}

fn filter_ends_with_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    suffix_needle: &[u8],
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) -> bool {
    let suffix_len = suffix_needle.len();
    match residuals {
        ResidualData::Empty => true,
        ResidualData::Raw { offsets, payload } => {
            let offsets_ref = offsets.as_deref();
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let (payload_start, payload_end) =
                    raw_row_span(offsets_ref, row_out_offsets, row_idx);
                if payload[payload_start..payload_end].ends_with(suffix_needle) {
                    set_bit(output_bitmap, row_idx);
                }
            });
            true
        }
        ResidualData::Symbol {
            dict,
            offsets,
            payload,
        } => {
            let verdicts = dict.build_suffix_verdicts(suffix_needle);
            scan_symbol_verdicts(
                dict,
                &verdicts,
                offsets,
                payload,
                num_rows,
                selection_mask,
                validity,
                true,
                output_bitmap,
                |row_idx| (row_len(row_out_offsets, row_idx) < suffix_len).then_some(false),
                |token_start, token_end| {
                    symbol_early_exit_ends_with(
                        dict,
                        payload,
                        token_start,
                        token_end,
                        suffix_needle,
                    )
                },
            );
            true
        }
        ResidualData::Radix(RadixResidual::Nibble16 {
            alphabet,
            exceptions,
            ..
        }) if !alphabet.covers(suffix_needle) => {
            patch_ends_with_exceptions(
                exceptions.as_deref(),
                selection_mask,
                validity,
                suffix_needle,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::Radix64 {
            alphabet,
            exceptions,
            ..
        }) if !alphabet.covers(suffix_needle) => {
            patch_ends_with_exceptions(
                exceptions.as_deref(),
                selection_mask,
                validity,
                suffix_needle,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::SkeletonNibble16 { .. }) => {
            filter_ends_with_direct_skeleton(
                row_out_offsets,
                residuals,
                suffix_needle,
                num_rows,
                selection_mask,
                validity,
                output_bitmap,
            );
            true
        }
        _ => false,
    }
}
