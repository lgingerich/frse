//! Prefix and suffix bitmap filters (`starts_with`, `ends_with`).

use std::ops::Bound;

use fearless_simd::{Level, dispatch};

use super::patch_filter_exceptions;
use super::whole_dictionary::{broadcast_whole_dictionary_hits, filter_id_range_whole_dictionary};
use crate::block::query::prune::anchor_id_range;
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    STRIDE8_ROWS, SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NIBBLE_DIGIT_MASK, NO_DIGIT, NibbleSimdRegisters, RADIX64_DIGIT_MASK,
    RadixExceptions, SkeletonSimdRegisters, SkeletonTemplate,
};
use crate::codecs::symbol::{
    SymbolStream, TokenVerdicts, VERDICT_SCRATCH, scan_symbol_verdicts,
    symbol_early_exit_ends_with, symbol_early_exit_starts_with,
};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::{lcp_len, next_prefix_upper_bound};
use crate::util::scratch::{with_query_scratch, with_scratch};

impl FrseBlock {
    /// Vectorized compressed-domain prefix filter (`row.starts_with(prefix)`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_starts_with_impl(
        &self,
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if prefix_needle.is_empty() {
            active_rows.fill(output_bitmap);
            return Ok(());
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                let id_range = with_query_scratch(
                    |scratch| &scratch.bound,
                    |bound_buffer| {
                        let upper = next_prefix_upper_bound(prefix_needle, bound_buffer);
                        anchor_id_range(
                            anchors,
                            Bound::Included(prefix_needle),
                            upper.map_or(Bound::Unbounded, Bound::Excluded),
                        )
                    },
                );
                filter_id_range_whole_dictionary(
                    ids,
                    anchors.count(),
                    id_range,
                    active_rows,
                    output_bitmap,
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        if let Some(prefix_frame) = prefix {
            self.filter_starts_with_prefix(
                prefix_frame,
                row_out_offsets,
                prefix_needle,
                active_rows,
                output_bitmap,
            );
        } else {
            self.filter_starts_with_direct(
                row_out_offsets,
                residuals,
                prefix_needle,
                active_rows,
                output_bitmap,
            );
        }
        Ok(())
    }

    fn filter_starts_with_prefix(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        match &prefix_frame.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for group_index in 0..prefix_frame.anchors.count() {
                    let base_row = group_index * STRIDE8_ROWS;
                    let end_row = (base_row + STRIDE8_ROWS).min(self.row_count as usize);
                    let anchor_lcp =
                        lcp_len(prefix_frame.anchors.slice(group_index), prefix_needle);
                    let anchor_starts_with_needle = anchor_lcp == prefix_needle.len();
                    for (row_offset, &row_prefix_len) in
                        prefix_lens[base_row..end_row].iter().enumerate()
                    {
                        let row_index = base_row + row_offset;
                        if !active_rows.contains(row_index) {
                            continue;
                        }
                        let prefix_len = usize::from(row_prefix_len);
                        // The anchor alone decides a row whose shared prefix covers the whole
                        // needle (when the anchor starts with it) or the byte where anchor and
                        // needle first differ.
                        let anchor_decides = if anchor_starts_with_needle {
                            prefix_len >= prefix_needle.len()
                        } else {
                            prefix_len > anchor_lcp
                        };
                        let matched = if anchor_decides {
                            anchor_starts_with_needle
                        } else {
                            self.starts_with_valid(row_index, prefix_needle)
                        };
                        if matched {
                            set_bit(output_bitmap, row_index);
                        }
                    }
                }
            }
            PrefixIndex::Dictionary { row_anchors } => {
                let anchor_verdicts =
                    filter_starts_with_prefix_verdicts(prefix_frame, prefix_needle);
                let needle_len = prefix_needle.len();
                let row_count = active_rows.row_count();
                // Build each output word branch-free from the verdict bits, then resolve only
                // the undecided rows: the per-row loop has no data-dependent branch, so its
                // speed does not hinge on branch prediction or code layout (P4.08).
                for (word_index, row_anchor_word) in row_anchors[..row_count]
                    .chunks(BITMAP_WORD_BITS)
                    .enumerate()
                {
                    let mut accept = 0u64;
                    let mut undecided = 0u64;
                    for (bit, &anchor) in row_anchor_word.iter().enumerate() {
                        let verdict = anchor_verdicts[usize::from(anchor)];
                        accept |= u64::from(verdict & STARTS_WITH_ACCEPT) << bit;
                        undecided |= u64::from(verdict / STARTS_WITH_UNDECIDED) << bit;
                    }
                    let active = active_rows.word(word_index);
                    let mut bits = accept & active;
                    let mut pending = undecided & active;
                    let base_row = word_index * BITMAP_WORD_BITS;
                    while pending != 0 {
                        let bit = pending.trailing_zeros();
                        pending &= pending - 1;
                        let row_index = base_row + bit as usize;
                        if row_len(row_out_offsets, row_index) >= needle_len
                            && self.starts_with_valid(row_index, prefix_needle)
                        {
                            bits |= 1u64 << bit;
                        }
                    }
                    output_bitmap[word_index] = bits;
                }
            }
        }
    }

    fn filter_starts_with_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = prefix_needle.len();
        match residuals {
            ResidualData::Empty => {}
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let offsets_ref = byte_offsets.as_deref();
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_index);
                    if payload[payload_start..payload_end].starts_with(prefix_needle) {
                        set_bit(output_bitmap, row_index);
                    }
                });
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
                    let verdicts =
                        symbol_table.build_prefix_verdicts(prefix_needle, verdict_buffer);
                    scan_symbol_verdicts(
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        TokenVerdicts::first(verdicts),
                        active_rows,
                        output_bitmap,
                        |row_index| {
                            (row_len(row_out_offsets, row_index) < needle_len).then_some(false)
                        },
                        |tokens| {
                            symbol_early_exit_starts_with(
                                symbol_table,
                                payload,
                                tokens,
                                prefix_needle,
                            )
                        },
                    );
                });
            }
            ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
                filter_starts_with_direct_nibble16(
                    residual,
                    row_out_offsets,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::Radix64(residual)) => {
                Self::filter_starts_with_direct_radix64(
                    residual,
                    row_out_offsets,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
                filter_starts_with_direct_skeleton(
                    residual,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
            }
        }
    }

    /// `Direct` `Radix64` `starts_with`: compare the packed needle's whole 3-byte groups, then
    /// its tail digits. Out of line (as is the `Nibble16` version) so the thread-local scratch
    /// access stays out of `filter_starts_with`.
    #[inline(never)]
    fn filter_starts_with_direct_radix64(
        residual: &PackedResidual<Alphabet64>,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PackedResidual {
            alphabet,
            byte_offsets,
            payload,
            exceptions,
        } = residual;
        let alphabet = &**alphabet;
        let payload = payload.as_slice();
        let byte_offsets = byte_offsets.as_slice();
        let exceptions = exceptions.as_deref();
        let needle_len = prefix_needle.len();
        if alphabet.covers(prefix_needle) {
            let first_digit = alphabet.inverse()[usize::from(prefix_needle[0])];
            // Floor: whole 4-digit groups pack into 3 bytes; the tail is compared separately.
            let full_bytes = (needle_len / 4) * 3;
            let tail_start = needle_len & !3;
            with_query_scratch(
                |scratch| &scratch.packed_needle,
                |packed_prefix| {
                    packed_prefix.clear();
                    alphabet.encode(prefix_needle, packed_prefix);
                    active_rows.for_each(|row_index| {
                        let (payload_start, payload_end) = (
                            byte_offsets[row_index] as usize,
                            byte_offsets[row_index + 1] as usize,
                        );
                        if row_len(row_out_offsets, row_index) < needle_len
                            || payload_start == payload_end
                        {
                            return;
                        }
                        let compressed = &payload[payload_start..payload_end];
                        if (compressed[0] & RADIX64_DIGIT_MASK) != first_digit
                            || compressed[..full_bytes] != packed_prefix[..full_bytes]
                        {
                            return;
                        }
                        if (tail_start..needle_len).all(|byte_index| {
                            alphabet.byte_at(compressed, byte_index) == prefix_needle[byte_index]
                        }) {
                            set_bit(output_bitmap, row_index);
                        }
                    });
                },
            );
        }
        patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
            raw.starts_with(prefix_needle)
        });
    }

    /// Vectorized compressed-domain suffix filter (`row.ends_with(suffix)`) with last-token
    /// verdict pruning on `Direct + Symbol`, alphabet rejection on radix blocks, optional
    /// selection-mask pushdown `selection_mask`, and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_ends_with_impl(
        &self,
        suffix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if suffix_needle.is_empty() {
            active_rows.fill(output_bitmap);
            return Ok(());
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    active_rows,
                    output_bitmap,
                    |anchor_slice| anchor_slice.ends_with(suffix_needle),
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        if prefix.is_none() {
            let handled = filter_ends_with_direct(
                row_out_offsets,
                residuals,
                suffix_needle,
                active_rows,
                output_bitmap,
            );
            if handled {
                return Ok(());
            }
        }
        let suffix_len = suffix_needle.len();
        active_rows.for_each(|row_index| {
            if row_len(row_out_offsets, row_index) >= suffix_len
                && self.ends_with_valid(row_index, suffix_needle)
            {
                set_bit(output_bitmap, row_index);
            }
        });
        Ok(())
    }
}

fn filter_starts_with_direct_skeleton(
    residual: &SkeletonResidual,
    prefix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let payload = payload.as_slice();
    let byte_offsets = byte_offsets.as_deref();
    let exceptions = exceptions.as_deref();
    let needle_len = prefix_needle.len();
    let total_len = usize::from(skeleton.total_len());
    let normal_possible = needle_len <= total_len
        && (0..needle_len).all(|position| {
            if ((skeleton.constant_mask() >> position) & 1) != 0 {
                skeleton.template_bytes()[position] == prefix_needle[position]
            } else {
                alphabet.inverse()[usize::from(prefix_needle[position])] != NO_DIGIT
            }
        });
    if normal_possible {
        let first_nibble = alphabet.inverse()[usize::from(prefix_needle[0])];
        let first_is_variable = (skeleton.constant_mask() & 1) == 0;
        let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
        let mut row_buffer = [0u8; 64];
        assert!(
            usize::from(skeleton.total_len()) <= row_buffer.len(),
            "skeleton rows are at most 64 bytes, so one stack buffer holds a decoded row"
        );
        dispatch!(Level::new(), simd => {
            let nibble_registers = NibbleSimdRegisters::load(simd, alphabet);
            let skeleton_registers = SkeletonSimdRegisters::load(simd, skeleton);
            active_rows.for_each(|row_index| {
                let (payload_start, payload_end) =
                    skeleton_row_span(byte_offsets, packed_variable_len, row_index);
                // No packed bytes: a NULL row, or an exception patched afterwards. Every other
                // skeleton row packs (`SkeletonTemplate::from_parts` keeps a variable position).
                if payload_start == payload_end {
                    return;
                }
                if first_is_variable
                    && (payload[payload_start] & NIBBLE_DIGIT_MASK) != first_nibble
                {
                    return;
                }
                skeleton.decode_row_simd(
                    simd,
                    &payload[payload_start..],
                    nibble_registers,
                    skeleton_registers,
                    &mut row_buffer,
                );
                if row_buffer[..needle_len] == *prefix_needle {
                    set_bit(output_bitmap, row_index);
                }
            });
        });
    }
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        raw.starts_with(prefix_needle)
    });
}

fn skeleton_suffix_possible(
    skeleton: &SkeletonTemplate,
    alphabet: &Alphabet16,
    suffix_needle: &[u8],
) -> bool {
    let total_len = usize::from(skeleton.total_len());
    let suffix_len = suffix_needle.len();
    if suffix_len > total_len {
        return false;
    }
    let suffix_start = total_len - suffix_len;
    (0..suffix_len).all(|offset| {
        let position = suffix_start + offset;
        if ((skeleton.constant_mask() >> position) & 1) != 0 {
            skeleton.template_bytes()[position] == suffix_needle[offset]
        } else {
            alphabet.inverse()[usize::from(suffix_needle[offset])] != NO_DIGIT
        }
    })
}

fn patch_ends_with_exceptions(
    exceptions: Option<&RadixExceptions>,
    active_rows: ActiveRows<'_>,
    suffix_needle: &[u8],
    output_bitmap: &mut [u64],
) {
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        raw.ends_with(suffix_needle)
    });
}

fn filter_ends_with_direct_skeleton(
    residual: &SkeletonResidual,
    suffix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SkeletonResidual {
        alphabet,
        skeleton,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let suffix_len = suffix_needle.len();
    if skeleton_suffix_possible(skeleton, alphabet, suffix_needle) {
        let total_len = usize::from(skeleton.total_len());
        let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
        let offsets_ref = byte_offsets.as_deref();
        let mut row_buffer = [0u8; 64];
        assert!(
            usize::from(skeleton.total_len()) <= row_buffer.len(),
            "skeleton rows are at most 64 bytes, so one stack buffer holds a decoded row"
        );
        dispatch!(Level::new(), simd => {
            let nibble_registers = NibbleSimdRegisters::load(simd, alphabet);
            let skeleton_registers = SkeletonSimdRegisters::load(simd, skeleton);
            active_rows.for_each(|row_index| {
                let (payload_start, payload_end) =
                    skeleton_row_span(offsets_ref, packed_variable_len, row_index);
                // No packed bytes: a NULL row, or an exception patched afterwards. Every other
                // skeleton row packs (`SkeletonTemplate::from_parts` keeps a variable position).
                if payload_start == payload_end {
                    return;
                }
                skeleton.decode_row_simd(
                    simd,
                    &payload[payload_start..],
                    nibble_registers,
                    skeleton_registers,
                    &mut row_buffer,
                );
                if row_buffer[total_len - suffix_len..total_len] == *suffix_needle {
                    set_bit(output_bitmap, row_index);
                }
            });
        });
    }
    patch_ends_with_exceptions(
        exceptions.as_deref(),
        active_rows,
        suffix_needle,
        output_bitmap,
    );
}

fn filter_ends_with_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    suffix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) -> bool {
    let suffix_len = suffix_needle.len();
    match residuals {
        ResidualData::Empty => true,
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let offsets_ref = byte_offsets.as_deref();
            active_rows.for_each(|row_index| {
                let (payload_start, payload_end) =
                    raw_row_span(offsets_ref, row_out_offsets, row_index);
                if payload[payload_start..payload_end].ends_with(suffix_needle) {
                    set_bit(output_bitmap, row_index);
                }
            });
            true
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
                let verdicts = symbol_table.build_suffix_verdicts(suffix_needle, verdict_buffer);
                scan_symbol_verdicts(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    TokenVerdicts::last(verdicts),
                    active_rows,
                    output_bitmap,
                    |row_index| (row_len(row_out_offsets, row_index) < suffix_len).then_some(false),
                    |tokens| {
                        symbol_early_exit_ends_with(symbol_table, payload, tokens, suffix_needle)
                    },
                );
            });
            true
        }
        ResidualData::Radix(RadixResidual::Nibble16(PackedResidual {
            alphabet,
            exceptions,
            ..
        })) if !alphabet.covers(suffix_needle) => {
            patch_ends_with_exceptions(
                exceptions.as_deref(),
                active_rows,
                suffix_needle,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::Radix64(PackedResidual {
            alphabet,
            exceptions,
            ..
        })) if !alphabet.covers(suffix_needle) => {
            patch_ends_with_exceptions(
                exceptions.as_deref(),
                active_rows,
                suffix_needle,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
            filter_ends_with_direct_skeleton(residual, suffix_needle, active_rows, output_bitmap);
            true
        }
        _ => false,
    }
}

/// [`filter_starts_with_prefix_verdicts`] bit: every row of the anchor matches.
const STARTS_WITH_ACCEPT: u8 = 1;
/// [`filter_starts_with_prefix_verdicts`] bit: the needle extends past the anchor, so the row
/// decides.
const STARTS_WITH_UNDECIDED: u8 = 2;

/// Per-anchor `starts_with` verdict bits of a `PrefixDictionary` frame: `STARTS_WITH_ACCEPT`,
/// `STARTS_WITH_UNDECIDED`, or 0 (no row of the anchor matches).
fn filter_starts_with_prefix_verdicts(
    prefix_frame: &PrefixFrame,
    prefix_needle: &[u8],
) -> [u8; 256] {
    let mut anchor_verdicts = [0u8; 256];
    assert!(
        prefix_frame.anchors.count() <= anchor_verdicts.len(),
        "a PrefixDictionary row stores its anchor id in one byte"
    );
    for (anchor_index, slot) in anchor_verdicts
        .iter_mut()
        .take(prefix_frame.anchors.count())
        .enumerate()
    {
        let anchor_slice = prefix_frame.anchors.slice(anchor_index);
        *slot = if anchor_slice.len() >= prefix_needle.len() {
            if anchor_slice.starts_with(prefix_needle) {
                STARTS_WITH_ACCEPT
            } else {
                0
            }
        } else if prefix_needle.starts_with(anchor_slice) {
            STARTS_WITH_UNDECIDED
        } else {
            0
        };
    }
    anchor_verdicts
}

/// `Direct` `Nibble16` `starts_with`: compare the packed needle against each row's packed bytes
/// (the first nibble, the full bytes, then an odd needle's trailing half byte).
#[inline(never)]
fn filter_starts_with_direct_nibble16(
    residual: &PackedResidual<Alphabet16>,
    row_out_offsets: &[u32],
    prefix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        alphabet,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let needle_len = prefix_needle.len();
    if alphabet.covers(prefix_needle) {
        let first_nibble = alphabet.inverse()[usize::from(prefix_needle[0])];
        // Floor: an odd prefix ends in a half byte, compared separately.
        let full_bytes = needle_len / 2;
        with_query_scratch(
            |scratch| &scratch.packed_needle,
            |packed_prefix| {
                packed_prefix.clear();
                alphabet.encode(prefix_needle, packed_prefix);
                active_rows.for_each(|row_index| {
                    let (payload_start, payload_end) = (
                        byte_offsets[row_index] as usize,
                        byte_offsets[row_index + 1] as usize,
                    );
                    if row_len(row_out_offsets, row_index) < needle_len
                        || payload_start == payload_end
                    {
                        return;
                    }
                    let compressed = &payload[payload_start..payload_end];
                    // Deliberate short-circuit: the first nibble rejects most rows before the
                    // whole-byte compare, and an odd needle then checks its last nibble.
                    if (compressed[0] & NIBBLE_DIGIT_MASK) == first_nibble
                        && compressed[..full_bytes] == packed_prefix[..full_bytes]
                        && (needle_len & 1 == 0
                            || (compressed[full_bytes] & NIBBLE_DIGIT_MASK)
                                == (packed_prefix[full_bytes] & NIBBLE_DIGIT_MASK))
                    {
                        set_bit(output_bitmap, row_index);
                    }
                });
            },
        );
    }
    patch_filter_exceptions(exceptions.as_deref(), active_rows, output_bitmap, |raw| {
        raw.starts_with(prefix_needle)
    });
}
