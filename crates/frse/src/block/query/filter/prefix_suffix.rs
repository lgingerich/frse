//! Prefix and suffix bitmap filters (`starts_with`, `ends_with`).

use std::ops::Bound;

use super::whole_dictionary::{broadcast_whole_dictionary_hits, filter_id_range_whole_dictionary};
use super::{PrefixFramed, patch_filter_exceptions};
use crate::block::query::prune::anchor_id_range;
use crate::block::{
    BlockData, FrseBlock, PackedResidual, PrefixFrame, PrefixIndex, RadixResidual, ResidualData,
    SkeletonResidual, raw_row_span, row_len, skeleton_row_span,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NIBBLE_DIGIT_MASK, RADIX64_DIGIT_MASK, RadixExceptions,
};
use crate::codecs::symbol::{
    SymbolStream, TokenVerdicts, VERDICT_SCRATCH, scan_symbol_verdicts,
    symbol_early_exit_ends_with, symbol_early_exit_ends_with_ignore_ascii_case,
    symbol_early_exit_starts_with, symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::errors::FrseError;
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::{ascii_starts_with_ignore_case, lcp_len, next_prefix_upper_bound};
use crate::util::scratch::{with_query_scratch, with_scratch};

impl FrseBlock {
    /// Vectorized compressed-domain prefix filter (`row.starts_with(prefix)`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_starts_with_impl(
        &self,
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
        if prefix_needle.is_empty() {
            active_rows.fill(output_bitmap);
            return Ok(());
        }
        if let Some((value_min, value_max)) = self.cached_zone_map_bounds()
            && (value_max < prefix_needle
                || (value_min > prefix_needle && !value_min.starts_with(prefix_needle)))
        {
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
            self.filter_starts_with_prefix::<false>(
                PrefixFramed {
                    prefix: prefix_frame,
                    row_out_offsets,
                    residuals,
                },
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

    pub(super) fn filter_starts_with_prefix<const IGNORE_ASCII_CASE: bool>(
        &self,
        framed: PrefixFramed<'_>,
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        match &framed.prefix.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                self.filter_starts_with_stride8::<IGNORE_ASCII_CASE>(
                    framed,
                    prefix_lens,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
            }
            PrefixIndex::Dictionary { row_anchors } => {
                self.filter_starts_with_prefix_dictionary::<IGNORE_ASCII_CASE>(
                    framed,
                    row_anchors,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
            }
        }
    }

    fn filter_starts_with_stride8<const IGNORE_ASCII_CASE: bool>(
        &self,
        framed: PrefixFramed<'_>,
        prefix_lens: &[u16],
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PrefixFramed {
            prefix: prefix_frame,
            row_out_offsets,
            residuals,
        } = framed;
        super::scan_stride8_groups(
            prefix_frame,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor_slice| {
                let anchor_lcp = if IGNORE_ASCII_CASE {
                    anchor_slice
                        .iter()
                        .zip(prefix_needle.iter())
                        .take_while(|&(a, b)| a.eq_ignore_ascii_case(b))
                        .count()
                } else {
                    lcp_len(anchor_slice, prefix_needle)
                };
                (anchor_lcp, anchor_lcp == prefix_needle.len())
            },
            |&mut (anchor_lcp, anchor_starts_with_needle), row_index, prefix_len| {
                let anchor_decides = if anchor_starts_with_needle {
                    prefix_len >= prefix_needle.len()
                } else {
                    prefix_len > anchor_lcp
                };
                if anchor_decides {
                    anchor_starts_with_needle
                } else {
                    row_len(row_out_offsets, row_index) >= prefix_needle.len()
                        && self.residual_starts_with_inner::<IGNORE_ASCII_CASE>(
                            residuals,
                            row_out_offsets,
                            row_index,
                            prefix_len,
                            &prefix_needle[prefix_len..],
                        )
                }
            },
        );
    }

    fn filter_starts_with_prefix_dictionary<const IGNORE_ASCII_CASE: bool>(
        &self,
        framed: PrefixFramed<'_>,
        row_anchors: &[u8],
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let PrefixFramed {
            prefix: prefix_frame,
            row_out_offsets,
            residuals,
        } = framed;
        let anchor_verdicts =
            filter_starts_with_prefix_verdicts::<IGNORE_ASCII_CASE>(prefix_frame, prefix_needle);
        if anchor_verdicts[..prefix_frame.anchors.count()]
            .iter()
            .all(|&verdict| verdict == 0)
        {
            return;
        }
        let needle_len = prefix_needle.len();
        let row_count = active_rows.row_count();
        // Build each output word branch-free from the verdict bits, then resolve only
        // the undecided rows: the per-row loop has no data-dependent branch, so its
        // speed does not hinge on branch prediction or code layout (P4.08).
        for (word_index, row_anchor_word) in row_anchors[..row_count]
            .chunks(BITMAP_WORD_BITS)
            .enumerate()
        {
            let active = active_rows.word(word_index);
            if active == 0 {
                continue;
            }
            let mut accept = 0u64;
            let mut undecided = 0u64;
            for (bit, &anchor) in row_anchor_word.iter().enumerate() {
                let verdict = anchor_verdicts[usize::from(anchor)];
                accept |= u64::from(verdict & STARTS_WITH_ACCEPT) << bit;
                undecided |= u64::from(verdict / STARTS_WITH_UNDECIDED) << bit;
            }
            let mut bits = accept & active;
            let mut pending = undecided & active;
            let base_row = word_index * BITMAP_WORD_BITS;
            while pending != 0 {
                let bit = pending.trailing_zeros();
                pending &= pending - 1;
                let row_index = base_row + bit as usize;
                if row_len(row_out_offsets, row_index) >= needle_len {
                    let prefix_len = prefix_frame
                        .anchors
                        .len_of(usize::from(row_anchors[row_index]));
                    if self.residual_starts_with_inner::<IGNORE_ASCII_CASE>(
                        residuals,
                        row_out_offsets,
                        row_index,
                        prefix_len,
                        &prefix_needle[prefix_len..],
                    ) {
                        bits |= 1u64 << bit;
                    }
                }
            }
            output_bitmap[word_index] = bits;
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
                filter_starts_with_direct_symbol::<false>(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    row_out_offsets,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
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
    /// [`FrseError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_ends_with_impl(
        &self,
        suffix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), FrseError> {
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
                    anchors.get(),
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
        match prefix {
            None => {
                filter_ends_with_direct(
                    row_out_offsets,
                    residuals,
                    suffix_needle,
                    active_rows,
                    output_bitmap,
                );
                return Ok(());
            }
            Some(prefix_frame) => {
                if let ResidualData::Symbol {
                    symbol_table,
                    token_offsets,
                    payload,
                } = residuals
                {
                    self.filter_ends_with_prefix_symbol(
                        PrefixFramed {
                            prefix: prefix_frame,
                            row_out_offsets,
                            residuals,
                        },
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        suffix_needle,
                        active_rows,
                        output_bitmap,
                    );
                    return Ok(());
                }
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

    /// `PrefixFrame + Symbol` `ends_with`: rows whose residual covers `suffix_needle` use
    /// last-token verdicts (skipping them entirely when all verdicts reject); rows whose suffix
    /// spans into the prefix fall back to `ends_with_valid`.
    fn filter_ends_with_prefix_symbol(
        &self,
        framed: PrefixFramed<'_>,
        stream: SymbolStream<'_>,
        suffix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        self.filter_ends_with_prefix_symbol_inner::<false>(
            (framed.prefix, framed.row_out_offsets),
            stream,
            suffix_needle,
            active_rows,
            output_bitmap,
        );
    }

    /// Unified `PrefixFrame + Symbol` suffix filter for both exact and ASCII case-insensitive
    /// matching (`const IGNORE_ASCII_CASE: bool`), sharing `all_verdicts_rejected` short-circuit
    /// and batched `scan_symbol_verdicts`.
    pub(super) fn filter_ends_with_prefix_symbol_inner<const IGNORE_ASCII_CASE: bool>(
        &self,
        (prefix_frame, row_out_offsets): (&PrefixFrame, &[u32]),
        stream: SymbolStream<'_>,
        suffix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        let SymbolStream {
            symbol_table,
            payload,
            ..
        } = stream;
        let suffix_len = suffix_needle.len();
        let boundary_matches = |row_index: usize| {
            if IGNORE_ASCII_CASE {
                self.with_decoded_valid_row(row_index, |decoded| {
                    crate::util::bytes::ascii_ends_with_ignore_case(decoded, suffix_needle)
                })
            } else {
                self.ends_with_valid(row_index, suffix_needle)
            }
        };
        with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
            let verdicts = if IGNORE_ASCII_CASE {
                symbol_table.build_suffix_ignore_ascii_case_verdicts(suffix_needle, verdict_buffer)
            } else {
                symbol_table.build_suffix_verdicts(suffix_needle, verdict_buffer)
            };
            if symbol_table.all_verdicts_rejected(verdicts) {
                // No row with `residual_len >= suffix_len` can match; only rows whose suffix
                // reaches into the prefix can still match.
                active_rows.filter_into(output_bitmap, |row_index| {
                    let total_len = row_len(row_out_offsets, row_index);
                    total_len >= suffix_len
                        && total_len - prefix_frame.prefix_len(row_index) < suffix_len
                        && boundary_matches(row_index)
                });
                return;
            }
            scan_symbol_verdicts(
                stream,
                TokenVerdicts::last(verdicts),
                active_rows,
                output_bitmap,
                |row_index| {
                    let total_len = row_len(row_out_offsets, row_index);
                    if total_len < suffix_len {
                        Some(false)
                    } else if total_len - prefix_frame.prefix_len(row_index) < suffix_len {
                        Some(boundary_matches(row_index))
                    } else {
                        None
                    }
                },
                |tokens| {
                    if IGNORE_ASCII_CASE {
                        crate::codecs::symbol::symbol_early_exit_ends_with_ignore_ascii_case(
                            symbol_table,
                            payload,
                            tokens,
                            suffix_needle,
                        )
                    } else {
                        symbol_early_exit_ends_with(symbol_table, payload, tokens, suffix_needle)
                    }
                },
            );
        });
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
    if skeleton.matches_prefix(prefix_needle, alphabet) {
        let packed_variable_len = usize::from(skeleton.variable_len()).div_ceil(2);
        let mut packed_var = [0u8; 32];
        let mut var_count = 0usize;
        for (position, &byte) in prefix_needle.iter().enumerate() {
            if ((skeleton.constant_mask() >> position) & 1) == 0 {
                let digit = alphabet.inverse()[usize::from(byte)];
                if (var_count & 1) == 0 {
                    packed_var[var_count >> 1] = digit;
                } else {
                    packed_var[var_count >> 1] |= digit << 4;
                }
                var_count += 1;
            }
        }
        if var_count == 0 {
            fill_skeleton_non_exceptions(
                byte_offsets,
                packed_variable_len,
                active_rows,
                output_bitmap,
            );
        } else {
            let first_nibble = packed_var[0] & NIBBLE_DIGIT_MASK;
            let full_bytes = var_count / 2;
            let has_odd_tail = (var_count & 1) != 0;
            let tail_nibble = if has_odd_tail {
                packed_var[full_bytes] & NIBBLE_DIGIT_MASK
            } else {
                0
            };
            active_rows.for_each(|row_index| {
                let (payload_start, payload_end) =
                    skeleton_row_span(byte_offsets, packed_variable_len, row_index);
                // No packed bytes: a NULL row, or an exception patched afterwards. Every other
                // skeleton row packs (`SkeletonTemplate::from_parts` keeps a variable position).
                if payload_start == payload_end {
                    return;
                }
                let compressed = &payload[payload_start..payload_end];
                if (compressed[0] & NIBBLE_DIGIT_MASK) == first_nibble
                    && compressed[..full_bytes] == packed_var[..full_bytes]
                    && (!has_odd_tail
                        || (compressed[full_bytes] & NIBBLE_DIGIT_MASK) == tail_nibble)
                {
                    set_bit(output_bitmap, row_index);
                }
            });
        }
    }
    patch_filter_exceptions(exceptions, active_rows, output_bitmap, |raw| {
        raw.starts_with(prefix_needle)
    });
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

fn fill_skeleton_non_exceptions(
    byte_offsets: Option<&[u32]>,
    packed_variable_len: usize,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    if byte_offsets.is_none() {
        active_rows.fill(output_bitmap);
    } else {
        active_rows.for_each(|row_index| {
            let (payload_start, payload_end) =
                skeleton_row_span(byte_offsets, packed_variable_len, row_index);
            if payload_start < payload_end {
                set_bit(output_bitmap, row_index);
            }
        });
    }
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
    let alphabet = &**alphabet;
    let skeleton = &**skeleton;
    let byte_offsets = byte_offsets.as_deref();
    if skeleton.matches_suffix(suffix_needle, alphabet) {
        let total_len = usize::from(skeleton.total_len());
        let variable_len = usize::from(skeleton.variable_len());
        let packed_variable_len = variable_len.div_ceil(2);
        let suffix_start = total_len - suffix_needle.len();
        let mut var_digits = [0u8; 64];
        let mut var_count = 0usize;
        for (offset, &byte) in suffix_needle.iter().enumerate() {
            let position = suffix_start + offset;
            if ((skeleton.constant_mask() >> position) & 1) == 0 {
                var_digits[var_count] = alphabet.inverse()[usize::from(byte)];
                var_count += 1;
            }
        }
        if var_count == 0 {
            fill_skeleton_non_exceptions(
                byte_offsets,
                packed_variable_len,
                active_rows,
                output_bitmap,
            );
        } else {
            scan_skeleton_suffix_nibbles(
                payload,
                byte_offsets,
                variable_len,
                &var_digits[..var_count],
                active_rows,
                output_bitmap,
            );
        }
    }
    patch_ends_with_exceptions(
        exceptions.as_deref(),
        active_rows,
        suffix_needle,
        output_bitmap,
    );
}

fn scan_skeleton_suffix_nibbles(
    payload: &[u8],
    byte_offsets: Option<&[u32]>,
    variable_len: usize,
    var_digits: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let packed_variable_len = variable_len.div_ceil(2);
    let start_nibble = variable_len - var_digits.len();
    let odd_start = (start_nibble & 1) != 0;
    let lead_byte_index = start_nibble >> 1;
    let lead_high_nibble = var_digits[0];
    let aligned_start_byte = lead_byte_index + usize::from(odd_start);
    let tail_digits = &var_digits[usize::from(odd_start)..];
    let mut packed_tail = [0u8; 32];
    for (index, &digit) in tail_digits.iter().enumerate() {
        if (index & 1) == 0 {
            packed_tail[index >> 1] = digit;
        } else {
            packed_tail[index >> 1] |= digit << 4;
        }
    }
    let packed_tail = &packed_tail[..tail_digits.len().div_ceil(2)];
    let last_nibble_byte = (variable_len - 1) >> 1;
    let last_nibble_shift = ((variable_len - 1) & 1) * 4;
    let expected_last_nibble = var_digits[var_digits.len() - 1];
    active_rows.for_each(|row_index| {
        let (payload_start, payload_end) =
            skeleton_row_span(byte_offsets, packed_variable_len, row_index);
        // No packed bytes: a NULL row, or an exception patched afterwards. Every other
        // skeleton row packs (`SkeletonTemplate::from_parts` keeps a variable position).
        if payload_start == payload_end {
            return;
        }
        let compressed = &payload[payload_start..payload_end];
        if ((compressed[last_nibble_byte] >> last_nibble_shift) & NIBBLE_DIGIT_MASK)
            != expected_last_nibble
        {
            return;
        }
        if (!odd_start || (compressed[lead_byte_index] >> 4) == lead_high_nibble)
            && compressed[aligned_start_byte..packed_variable_len] == *packed_tail
        {
            set_bit(output_bitmap, row_index);
        }
    });
}

pub(super) fn filter_starts_with_direct_symbol<const IGNORE_ASCII_CASE: bool>(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    prefix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    let needle_len = prefix_needle.len();
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        let verdicts = if IGNORE_ASCII_CASE {
            symbol_table.build_prefix_ignore_ascii_case_verdicts(prefix_needle, verdict_buffer)
        } else {
            symbol_table.build_prefix_verdicts(prefix_needle, verdict_buffer)
        };
        if symbol_table.all_verdicts_rejected(verdicts) {
            return;
        }
        scan_symbol_verdicts(
            stream,
            TokenVerdicts::first(verdicts),
            active_rows,
            output_bitmap,
            |row_index| (row_len(row_out_offsets, row_index) < needle_len).then_some(false),
            |tokens| {
                if IGNORE_ASCII_CASE {
                    symbol_early_exit_starts_with_ignore_ascii_case(
                        symbol_table,
                        payload,
                        tokens,
                        prefix_needle,
                    )
                } else {
                    symbol_early_exit_starts_with(symbol_table, payload, tokens, prefix_needle)
                }
            },
        );
    });
}

pub(super) fn filter_ends_with_direct_symbol<const IGNORE_ASCII_CASE: bool>(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    suffix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    let suffix_len = suffix_needle.len();
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        let verdicts = if IGNORE_ASCII_CASE {
            symbol_table.build_suffix_ignore_ascii_case_verdicts(suffix_needle, verdict_buffer)
        } else {
            symbol_table.build_suffix_verdicts(suffix_needle, verdict_buffer)
        };
        if symbol_table.all_verdicts_rejected(verdicts) {
            return;
        }
        scan_symbol_verdicts(
            stream,
            TokenVerdicts::last(verdicts),
            active_rows,
            output_bitmap,
            |row_index| (row_len(row_out_offsets, row_index) < suffix_len).then_some(false),
            |tokens| {
                if IGNORE_ASCII_CASE {
                    symbol_early_exit_ends_with_ignore_ascii_case(
                        symbol_table,
                        payload,
                        tokens,
                        suffix_needle,
                    )
                } else {
                    symbol_early_exit_ends_with(symbol_table, payload, tokens, suffix_needle)
                }
            },
        );
    });
}

fn filter_ends_with_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    suffix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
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
                if payload[payload_start..payload_end].ends_with(suffix_needle) {
                    set_bit(output_bitmap, row_index);
                }
            });
        }
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            filter_ends_with_direct_symbol::<false>(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                suffix_needle,
                active_rows,
                output_bitmap,
            );
        }
        ResidualData::Radix(RadixResidual::Nibble16(residual)) => {
            filter_ends_with_direct_nibble16(
                residual,
                row_out_offsets,
                suffix_needle,
                active_rows,
                output_bitmap,
            );
        }
        ResidualData::Radix(RadixResidual::Radix64(residual)) => {
            filter_ends_with_direct_radix64(
                residual,
                row_out_offsets,
                suffix_needle,
                active_rows,
                output_bitmap,
            );
        }
        ResidualData::Radix(RadixResidual::SkeletonNibble16(residual)) => {
            filter_ends_with_direct_skeleton(residual, suffix_needle, active_rows, output_bitmap);
        }
    }
}

/// `Direct` `Nibble16` `ends_with`: reject by the last nibble in `O(1)`, then compare packed
/// tail bytes (handling both even and odd suffix start offsets).
#[inline(never)]
fn filter_ends_with_direct_nibble16(
    residual: &PackedResidual<Alphabet16>,
    row_out_offsets: &[u32],
    suffix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        alphabet,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let suffix_len = suffix_needle.len();
    if alphabet.covers(suffix_needle) {
        let last_nibble = alphabet.inverse()[usize::from(suffix_needle[suffix_len - 1])];
        if suffix_len == 1 {
            filter_ends_with_direct_nibble16_single(
                residual,
                row_out_offsets,
                last_nibble,
                active_rows,
                output_bitmap,
            );
        } else {
            let first_nibble = alphabet.inverse()[usize::from(suffix_needle[0])];
            with_query_scratch(
                |scratch| &scratch.packed_needle,
                |packed_scratch| {
                    packed_scratch.clear();
                    // Pack both alignments back-to-back: `[..even_len]` for even `start_char`,
                    // `[even_len..]` for odd `start_char` (after checking `first_nibble` in the
                    // high nibble of `start_char >> 1`).
                    alphabet.encode(suffix_needle, packed_scratch);
                    let even_len = packed_scratch.len();
                    alphabet.encode(&suffix_needle[1..], packed_scratch);
                    let (packed_even, packed_odd) = packed_scratch.split_at(even_len);
                    active_rows.for_each(|row_index| {
                        let (payload_start, payload_end) = (
                            byte_offsets[row_index] as usize,
                            byte_offsets[row_index + 1] as usize,
                        );
                        let row_byte_len = row_len(row_out_offsets, row_index);
                        if row_byte_len < suffix_len || payload_start == payload_end {
                            return;
                        }
                        let compressed = &payload[payload_start..payload_end];
                        let last_char = row_byte_len - 1;
                        let row_last_nibble = (compressed[last_char >> 1] >> ((last_char & 1) * 4))
                            & NIBBLE_DIGIT_MASK;
                        if row_last_nibble != last_nibble {
                            return;
                        }
                        let start_char = row_byte_len - suffix_len;
                        let start_byte = start_char >> 1;
                        let matched = if (start_char & 1) == 0 {
                            compressed[start_byte..] == *packed_even
                        } else {
                            (compressed[start_byte] >> 4) == first_nibble
                                && compressed[start_byte + 1..] == *packed_odd
                        };
                        if matched {
                            set_bit(output_bitmap, row_index);
                        }
                    });
                },
            );
        }
    }
    patch_ends_with_exceptions(
        exceptions.as_deref(),
        active_rows,
        suffix_needle,
        output_bitmap,
    );
}

fn filter_ends_with_direct_nibble16_single(
    residual: &PackedResidual<Alphabet16>,
    row_out_offsets: &[u32],
    last_nibble: u8,
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        byte_offsets,
        payload,
        ..
    } = residual;
    active_rows.for_each(|row_index| {
        let (payload_start, payload_end) = (
            byte_offsets[row_index] as usize,
            byte_offsets[row_index + 1] as usize,
        );
        let row_byte_len = row_len(row_out_offsets, row_index);
        if row_byte_len == 0 || payload_start == payload_end {
            return;
        }
        let last_char = row_byte_len - 1;
        let nibble = (payload[payload_start + (last_char >> 1)] >> ((last_char & 1) * 4))
            & NIBBLE_DIGIT_MASK;
        if nibble == last_nibble {
            set_bit(output_bitmap, row_index);
        }
    });
}

/// `Direct` `Radix64` `ends_with`: reject by the last packed 6-bit digit in `O(1)`, then compare
/// the remaining tail digits in reverse order.
fn filter_ends_with_direct_radix64(
    residual: &PackedResidual<Alphabet64>,
    row_out_offsets: &[u32],
    suffix_needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let PackedResidual {
        alphabet,
        byte_offsets,
        payload,
        exceptions,
    } = residual;
    let suffix_len = suffix_needle.len();
    if alphabet.covers(suffix_needle) {
        let last_byte = suffix_needle[suffix_len - 1];
        let init_suffix = &suffix_needle[..suffix_len - 1];
        active_rows.for_each(|row_index| {
            let (payload_start, payload_end) = (
                byte_offsets[row_index] as usize,
                byte_offsets[row_index + 1] as usize,
            );
            let row_byte_len = row_len(row_out_offsets, row_index);
            if row_byte_len < suffix_len || payload_start == payload_end {
                return;
            }
            let compressed = &payload[payload_start..payload_end];
            if alphabet.byte_at(compressed, row_byte_len - 1) != last_byte {
                return;
            }
            let start_char = row_byte_len - suffix_len;
            if init_suffix
                .iter()
                .enumerate()
                .rev()
                .all(|(offset, &byte)| alphabet.byte_at(compressed, start_char + offset) == byte)
            {
                set_bit(output_bitmap, row_index);
            }
        });
    }
    patch_ends_with_exceptions(
        exceptions.as_deref(),
        active_rows,
        suffix_needle,
        output_bitmap,
    );
}

/// [`filter_starts_with_prefix_verdicts`] bit: every row of the anchor matches.
const STARTS_WITH_ACCEPT: u8 = 1;
/// [`filter_starts_with_prefix_verdicts`] bit: the needle extends past the anchor, so the row
/// decides.
const STARTS_WITH_UNDECIDED: u8 = 2;

/// Per-anchor `starts_with` verdict bits of a `PrefixDictionary` frame: `STARTS_WITH_ACCEPT`,
/// `STARTS_WITH_UNDECIDED`, or 0 (no row of the anchor matches).
fn filter_starts_with_prefix_verdicts<const IGNORE_ASCII_CASE: bool>(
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
            let matches = if IGNORE_ASCII_CASE {
                ascii_starts_with_ignore_case(anchor_slice, prefix_needle)
            } else {
                anchor_slice.starts_with(prefix_needle)
            };
            if matches { STARTS_WITH_ACCEPT } else { 0 }
        } else {
            let matches = if IGNORE_ASCII_CASE {
                ascii_starts_with_ignore_case(prefix_needle, anchor_slice)
            } else {
                prefix_needle.starts_with(anchor_slice)
            };
            if matches { STARTS_WITH_UNDECIDED } else { 0 }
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
