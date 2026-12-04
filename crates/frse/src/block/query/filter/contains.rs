//! Compressed-domain substring search bitmap filter (`contains`).

use fearless_simd::{Level, dispatch};

use super::whole_dictionary::broadcast_whole_dictionary_hits;
use super::{for_each_active_row, patch_filter_exceptions};
use crate::block::query::{STACK_ROW_CAP, STACK_ROW_MAX};
use crate::block::{
    BlockData, FrseBlock, PrefixFrame, RadixResidual, ResidualData, raw_row_span, row_len,
    skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleNeedleSimd, NibbleSimdRegisters, Radix64SimdRegisters,
    RadixExceptions, SkeletonSimdRegisters, SkeletonTemplate, decode_radix64_simd,
    nibble16_compressed_contains_simd,
};
use crate::codecs::symbol::{SymbolWidth, filter_contains_direct_symbol};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bitmap::{fill_active_bits, init_bitmap, set_bit};
use crate::util::bytes::{find_substring_pos, slice_contains};

impl FrseBlock {
    /// Vectorized exact compressed-domain `CONTAINS(needle)` filter with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion:
    /// - `WholeDictionary`: anchor table pre-scan + 64-row mini-block broadcast.
    /// - `Symbol`: homomorphic compressed-symbol Shift-And NFA (`NfaFilter`) with 64-row
    ///   super-block monotonic skipping (`U8` and continuous `U12`).
    /// - `Nibble16` / `SkeletonNibble16` / `Radix64`: alphabet rejection + SIMD compressed scan
    ///   plus `O(|exceptions|)` PFOR patch scan.
    /// - 100% exact (zero false positives, zero false negatives, arbitrary needle).
    pub fn filter_contains(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if needle.is_empty() {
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
                |anchor_slice| slice_contains(anchor_slice, needle),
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
            self.filter_contains_prefix(
                prefix_frame,
                row_out_offsets,
                residuals,
                needle,
                selection_mask,
                validity,
                output_bitmap,
            );
        } else {
            filter_contains_direct(
                row_out_offsets,
                residuals,
                needle,
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_contains_prefix(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.len();
        let nfa = match residuals {
            ResidualData::Symbol { dict, .. } => Some(dict.build_nfa_filter(needle)),
            _ => None,
        };
        let tail_pattern = &needle[needle_len.saturating_sub(16)..];
        let anchor_count = prefix_frame.anchors.count();
        let mut anchor_states = Vec::with_capacity(anchor_count);
        let mut anchor_match_ends = Vec::with_capacity(anchor_count);
        let mut anchor_pattern_ends = Vec::with_capacity(anchor_count);
        for anchor_idx in 0..anchor_count {
            let anchor_slice = prefix_frame.anchors.slice(anchor_idx);
            anchor_states.push(
                nfa.as_ref()
                    .map_or(0, |nfa_filter| nfa_filter.eval_tail_state(anchor_slice)),
            );
            let match_end =
                find_substring_pos(anchor_slice, needle).map_or(usize::MAX, |pos| pos + needle_len);
            anchor_match_ends.push(match_end);
            let pattern_end = if tail_pattern.len() == needle_len {
                match_end
            } else {
                find_substring_pos(anchor_slice, tail_pattern)
                    .map_or(usize::MAX, |pos| pos + tail_pattern.len())
            };
            anchor_pattern_ends.push(pattern_end);
        }

        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
            let row_byte_len = row_len(row_out_offsets, row_idx);
            if row_byte_len < needle_len {
                return;
            }
            let anchor_id = prefix_frame.anchor_id(row_idx);
            let prefix_len = prefix_frame.prefix_len(row_idx);
            if anchor_match_ends[anchor_id] <= prefix_len {
                set_bit(output_bitmap, row_idx);
                return;
            }
            let prefix_has_pattern = anchor_pattern_ends[anchor_id] <= prefix_len;
            if let (
                ResidualData::Symbol {
                    dict,
                    offsets,
                    payload,
                },
                Some(nfa_filter),
            ) = (residuals, &nfa)
                && !prefix_has_pattern
            {
                let initial_state = if prefix_len == 0 {
                    0
                } else {
                    let anchor_offset = prefix_frame.anchors.offsets[anchor_id] as usize;
                    let anchor_full_len =
                        prefix_frame.anchors.offsets[anchor_id + 1] as usize - anchor_offset;
                    if prefix_len == anchor_full_len {
                        anchor_states[anchor_id]
                    } else {
                        nfa_filter.eval_tail_state(
                            &prefix_frame.anchors.data[anchor_offset..anchor_offset + prefix_len],
                        )
                    }
                };
                let (token_start, token_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                let matched = match dict.width {
                    SymbolWidth::U8 => {
                        nfa_filter.scan_u8(&payload[token_start..token_end], initial_state)
                    }
                    SymbolWidth::U12 => {
                        nfa_filter.scan_u12(payload, token_start, token_end, initial_state)
                    }
                };
                if !matched {
                    return;
                }
                if nfa_filter.is_exact() {
                    set_bit(output_bitmap, row_idx);
                    return;
                }
            }
            if self.with_decoded_valid_row_buf(row_idx, &mut row_buf, |decoded| {
                slice_contains(decoded, needle)
            }) {
                set_bit(output_bitmap, row_idx);
            }
        });
    }
}

fn filter_contains_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    needle: &[u8],
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let needle_len = needle.len();
    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw { offsets, payload } => {
            let offsets_ref = offsets.as_deref();
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                if row_len(row_out_offsets, row_idx) >= needle_len {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if slice_contains(&payload[payload_start..payload_end], needle) {
                        set_bit(output_bitmap, row_idx);
                    }
                }
            });
        }
        ResidualData::Symbol {
            dict,
            offsets,
            payload,
        } => {
            let nfa = dict.build_nfa_filter(needle);
            filter_contains_direct_symbol(
                dict,
                &nfa,
                row_out_offsets,
                offsets,
                payload,
                num_rows,
                needle,
                selection_mask,
                validity,
                output_bitmap,
            );
        }
        ResidualData::Radix(RadixResidual::Nibble16 {
            alphabet,
            offsets,
            payload,
            exceptions,
        }) => {
            if alphabet.covers(needle) {
                dispatch!(Level::new(), simd => {
                    let needle_simd = NibbleNeedleSimd::prepare(simd, needle, alphabet, true);
                    for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                        let row_byte_len = row_len(row_out_offsets, row_idx);
                        let (payload_start, payload_end) =
                            (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                        if row_byte_len < needle_len || payload_start == payload_end {
                            return;
                        }
                        if nibble16_compressed_contains_simd(
                            simd,
                            &payload[payload_start..payload_end],
                            row_byte_len,
                            needle,
                            alphabet,
                            needle_simd,
                        ) {
                            set_bit(output_bitmap, row_idx);
                        }
                    });
                });
            }
            patch_filter_exceptions(
                exceptions.as_deref(),
                selection_mask,
                validity,
                output_bitmap,
                |raw| slice_contains(raw, needle),
            );
        }
        ResidualData::Radix(RadixResidual::Radix64 {
            alphabet,
            offsets,
            payload,
            exceptions,
        }) => filter_contains_direct_radix64(
            alphabet,
            offsets,
            payload,
            exceptions.as_deref(),
            row_out_offsets,
            needle,
            num_rows,
            selection_mask,
            validity,
            output_bitmap,
        ),
        ResidualData::Radix(RadixResidual::SkeletonNibble16 {
            alphabet,
            skeleton,
            offsets,
            payload,
            exceptions,
        }) => {
            filter_contains_direct_skeleton(
                alphabet,
                skeleton,
                offsets.as_deref(),
                payload,
                exceptions.as_deref(),
                row_out_offsets,
                needle,
                num_rows,
                selection_mask,
                validity,
                output_bitmap,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_contains_direct_skeleton(
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    needle: &[u8],
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let needle_len = needle.len();
    let total_len = usize::from(skeleton.total_len);
    let possible = needle_len <= total_len
        && needle.iter().all(|&byte| {
            alphabet.inverse[usize::from(byte)] != 255 || skeleton.has_const_byte(byte)
        });
    if possible {
        let has_delim = needle.iter().any(|&byte| skeleton.has_const_byte(byte));
        let nibble_covered = alphabet.covers(needle);
        let mut row_buf = [0u8; 64];
        let var_len = usize::from(skeleton.var_len);
        let packed_var_len = var_len.div_ceil(2);
        dispatch!(Level::new(), simd => {
            let nibble_regs = NibbleSimdRegisters::load(simd, alphabet);
            let skeleton_regs = SkeletonSimdRegisters::load(simd, skeleton);
            let needle_simd = NibbleNeedleSimd::prepare(simd, needle, alphabet, nibble_covered);
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let (payload_start, payload_end) =
                    skeleton_row_span(offsets, packed_var_len, row_idx);
                if payload_start == payload_end {
                    if packed_var_len == 0
                        && row_len(row_out_offsets, row_idx) == total_len
                        && exceptions.and_then(|exc_store| exc_store.get(row_idx)).is_none()
                        && slice_contains(&skeleton.template_bytes[..total_len], needle)
                    {
                        set_bit(output_bitmap, row_idx);
                    }
                    return;
                }
                if !has_delim
                    && nibble_covered
                    && !nibble16_compressed_contains_simd(
                        simd,
                        &payload[payload_start..payload_end],
                        var_len,
                        needle,
                        alphabet,
                        needle_simd,
                    )
                {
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
                if slice_contains(&row_buf[..total_len], needle) {
                    set_bit(output_bitmap, row_idx);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        slice_contains(raw, needle)
    });
}

#[allow(clippy::too_many_arguments)]
fn filter_contains_direct_radix64(
    alphabet: &Alphabet64,
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    needle: &[u8],
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let needle_len = needle.len();
    if alphabet.covers(needle) {
        let mut heap_buf = Vec::new();
        let mut stack_buf = [0u8; STACK_ROW_CAP];
        dispatch!(Level::new(), simd => {
            let radix_regs = Radix64SimdRegisters::load(simd, alphabet);
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let row_byte_len = row_len(row_out_offsets, row_idx);
                let (payload_start, payload_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                if row_byte_len < needle_len || payload_start == payload_end {
                    return;
                }
                let dst: &mut [u8] = if row_byte_len <= STACK_ROW_MAX {
                    &mut stack_buf
                } else {
                    let needed_capacity = row_byte_len.saturating_add(DECODE_BUFFER_PADDING);
                    if heap_buf.len() < needed_capacity {
                        heap_buf.resize(needed_capacity, 0);
                    }
                    &mut heap_buf
                };
                decode_radix64_simd(
                    simd,
                    &payload[payload_start..],
                    payload_end - payload_start,
                    row_byte_len,
                    radix_regs,
                    alphabet,
                    dst,
                );
                if slice_contains(&dst[..row_byte_len], needle) {
                    set_bit(output_bitmap, row_idx);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        slice_contains(raw, needle)
    });
}
