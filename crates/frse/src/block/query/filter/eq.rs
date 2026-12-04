//! Equality, inequality, and set membership filters (`=`, `!=`, `IN`).

use std::cell::Cell;
use std::collections::HashSet;

use super::whole_dictionary::{broadcast_whole_dictionary_hits, filter_eq_whole_dictionary};
use super::{for_each_active_row, patch_filter_exceptions};
use crate::block::query::{STACK_ROW_CAP, STACK_ROW_MAX};
use crate::block::{
    BlockData, FrseBlock, PrefixFrame, PrefixIndex, RadixResidual, ResidualData, raw_row_span,
    row_len, skeleton_row_span,
};
use crate::codecs::radix::{Alphabet16, RadixExceptions, SkeletonTemplate};
use crate::codecs::symbol::{Verdict, scan_symbol_verdicts, symbol_early_exit_eq};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bitmap::{init_bitmap, invert_within_active, set_bit};

/// Maximum needle count for linear `IN` membership probing before building a `HashSet`.
const LINEAR_IN_MAX: usize = 8;

/// Zero-allocation linear probe for tiny `IN` lists, switching to `HashSet` above `LINEAR_IN_MAX`.
enum NeedleLookup<'a> {
    Linear(&'a [&'a [u8]]),
    Hash(HashSet<&'a [u8]>),
}

impl<'a> NeedleLookup<'a> {
    #[inline]
    fn new(needles: &'a [&'a [u8]]) -> Self {
        if needles.len() <= LINEAR_IN_MAX {
            Self::Linear(needles)
        } else {
            Self::Hash(needles.iter().copied().collect())
        }
    }

    #[inline]
    fn contains(&self, value: &[u8]) -> bool {
        match self {
            Self::Linear(slice) => slice.contains(&value),
            Self::Hash(set) => set.contains(value),
        }
    }
}

impl FrseBlock {
    /// Vectorized compressed-domain equality filter (`row == needle`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_eq(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            filter_eq_whole_dictionary(
                anchors,
                ids,
                self.num_rows,
                needle,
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
            if let PrefixIndex::Dictionary { row_anchors } = &prefix_frame.index {
                self.filter_eq_prefix_dictionary(
                    prefix_frame,
                    row_anchors,
                    row_out_offsets,
                    residuals,
                    needle,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
                return;
            }
        } else if self.filter_eq_direct(
            row_out_offsets,
            residuals,
            needle,
            selection_mask,
            validity,
            output_bitmap,
        ) {
            return;
        }
        let needle_len = needle.len();
        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
            if row_len(row_out_offsets, row_idx) == needle_len
                && self.eq_valid_buf(row_idx, needle, &mut row_buf)
            {
                set_bit(output_bitmap, row_idx);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_eq_prefix_dictionary(
        &self,
        prefix_frame: &PrefixFrame,
        row_anchors: &[u8],
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let needle_len = needle.len();
        let no_residuals = matches!(residuals, ResidualData::Empty);
        let mut anchor_verdicts = [Verdict::Reject; 256];
        for (anchor_idx, slot) in anchor_verdicts
            .iter_mut()
            .take(prefix_frame.anchors.count())
            .enumerate()
        {
            let anchor_slice = prefix_frame.anchors.slice(anchor_idx);
            *slot = if !needle.starts_with(anchor_slice) {
                Verdict::Reject
            } else if anchor_slice.len() == needle_len {
                Verdict::Accept
            } else if no_residuals {
                Verdict::Reject
            } else {
                Verdict::Undecided
            };
        }
        let mut row_buf = Vec::new();
        for_each_active_row(
            selection_mask,
            validity,
            self.num_rows,
            |row_idx| match anchor_verdicts[usize::from(row_anchors[row_idx])] {
                Verdict::Reject => {}
                Verdict::Accept => {
                    if row_len(row_out_offsets, row_idx) == needle_len {
                        set_bit(output_bitmap, row_idx);
                    }
                }
                Verdict::Undecided => {
                    if row_len(row_out_offsets, row_idx) == needle_len
                        && self.eq_valid_buf(row_idx, needle, &mut row_buf)
                    {
                        set_bit(output_bitmap, row_idx);
                    }
                }
            },
        );
    }

    /// Compressed-domain `Direct` equality fast paths (`Symbol`, `SkeletonNibble16`, `Nibble16`,
    /// `Radix64`). Returns `true` if handled, `false` to fall back to generic active scan.
    fn filter_eq_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let needle_len = needle.len();
        match residuals {
            ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } => {
                if needle_len == 0 {
                    for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                        if row_len(row_out_offsets, row_idx) == 0 {
                            set_bit(output_bitmap, row_idx);
                        }
                    });
                    return true;
                }
                let verdicts = dict.build_eq_verdicts(needle);
                if verdicts[..dict.symbol_count]
                    .iter()
                    .all(|&verdict| verdict == Verdict::Reject)
                {
                    return true;
                }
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
                    |row_idx| (row_len(row_out_offsets, row_idx) != needle_len).then_some(false),
                    |token_start, token_end| {
                        symbol_early_exit_eq(dict, payload, token_start, token_end, needle)
                    },
                );
                true
            }
            ResidualData::Radix(RadixResidual::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets,
                payload,
                exceptions,
            }) => {
                filter_eq_direct_skeleton(
                    alphabet,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    needle,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
                true
            }
            ResidualData::Radix(RadixResidual::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            }) => {
                let packed = alphabet.covers(needle).then(|| {
                    let mut packed_buf = Vec::with_capacity(needle_len.div_ceil(2));
                    if needle_len > 0 {
                        alphabet.encode(needle, &mut packed_buf);
                    }
                    packed_buf
                });
                filter_eq_direct_packed(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    needle,
                    packed.as_deref(),
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
                true
            }
            ResidualData::Radix(RadixResidual::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            }) => {
                let packed = alphabet.covers(needle).then(|| {
                    let mut packed_buf =
                        Vec::with_capacity(((needle_len as u64) * 6).div_ceil(8) as usize);
                    if needle_len > 0 {
                        alphabet.encode(needle, &mut packed_buf);
                    }
                    packed_buf
                });
                filter_eq_direct_packed(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    needle,
                    packed.as_deref(),
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
                true
            }
            _ => false,
        }
    }

    /// Vectorized compressed-domain inequality filter (`row != needle`) with SQL three-valued
    /// `NULL` semantics (`NULL != needle` evaluates to `false`).
    pub fn filter_ne(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_eq(needle, selection_mask, output_bitmap);
        if self.num_rows > 0 {
            invert_within_active(
                output_bitmap,
                selection_mask,
                self.validity.as_deref(),
                self.num_rows,
            );
        }
    }

    /// Vectorized compressed-domain set-membership filter (`row IN needles`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_in(
        &self,
        needles: &[&[u8]],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows)
            || needles.is_empty()
            || self.valid_count() == 0
        {
            return;
        }
        if needles.len() == 1 {
            self.filter_eq(needles[0], selection_mask, output_bitmap);
            return;
        }
        let validity = self.validity.as_deref();
        let lookup = NeedleLookup::new(needles);
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            broadcast_whole_dictionary_hits(
                anchors,
                ids,
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
                |anchor_slice| lookup.contains(anchor_slice),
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

        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut has_empty = false;
        for &needle in needles {
            if needle.is_empty() {
                has_empty = true;
            }
            min_len = min_len.min(needle.len());
            max_len = max_len.max(needle.len());
        }

        if prefix.is_none()
            && let ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } = residuals
        {
            Self::filter_in_direct_symbol(
                dict,
                offsets,
                payload,
                row_out_offsets,
                needles,
                &lookup,
                (min_len, max_len, has_empty),
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
            );
            return;
        }

        if prefix.is_none()
            && let ResidualData::Raw { offsets, payload } = residuals
        {
            let offsets_ref = offsets.as_deref();
            for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                let row_byte_len = row_len(row_out_offsets, row_idx);
                if row_byte_len >= min_len && row_byte_len <= max_len {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if lookup.contains(&payload[payload_start..payload_end]) {
                        set_bit(output_bitmap, row_idx);
                    }
                }
            });
            return;
        }

        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
            let row_byte_len = row_len(row_out_offsets, row_idx);
            if row_byte_len < min_len || row_byte_len > max_len {
                return;
            }
            if row_byte_len == 0 {
                if has_empty {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            if self.with_decoded_valid_row_buf(row_idx, &mut row_buf, |decoded| {
                lookup.contains(decoded)
            }) {
                set_bit(output_bitmap, row_idx);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_in_direct_symbol(
        dict: &crate::codecs::symbol::SymbolTable,
        offsets: &[u32],
        payload: &[u8],
        row_out_offsets: &[u32],
        needles: &[&[u8]],
        lookup: &NeedleLookup<'_>,
        bounds: (usize, usize, bool),
        num_rows: usize,
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let (min_len, max_len, has_empty) = bounds;
        let verdicts = dict.build_in_verdicts(needles);
        let current_row_len = Cell::new(0usize);
        let mut heap_buf = Vec::new();
        scan_symbol_verdicts(
            dict,
            &verdicts,
            offsets,
            payload,
            num_rows,
            selection_mask,
            validity,
            false,
            output_bitmap,
            |row_idx| {
                let row_byte_len = row_len(row_out_offsets, row_idx);
                if row_byte_len == 0 {
                    Some(has_empty)
                } else if row_byte_len < min_len || row_byte_len > max_len {
                    Some(false)
                } else {
                    current_row_len.set(row_byte_len);
                    None
                }
            },
            |token_start, token_end| {
                let row_byte_len = current_row_len.get();
                if row_byte_len <= STACK_ROW_MAX {
                    let mut stack_buf = [0u8; STACK_ROW_CAP];
                    let decoded_len = dict.decode_random_access_tokens(
                        payload,
                        token_start,
                        token_end,
                        &mut stack_buf,
                    );
                    lookup.contains(&stack_buf[..decoded_len])
                } else {
                    let needed_capacity = row_byte_len.saturating_add(DECODE_BUFFER_PADDING);
                    if heap_buf.len() < needed_capacity {
                        heap_buf.resize(needed_capacity, 0);
                    }
                    let decoded_len = dict.decode_random_access_tokens(
                        payload,
                        token_start,
                        token_end,
                        &mut heap_buf,
                    );
                    lookup.contains(&heap_buf[..decoded_len])
                }
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_eq_direct_packed(
    row_out_offsets: &[u32],
    offsets: &[u32],
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    needle: &[u8],
    packed: Option<&[u8]>,
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    if let Some(packed_needle) = packed {
        let needle_len = needle.len();
        if needle_len == 0 {
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                if row_len(row_out_offsets, row_idx) == 0 {
                    set_bit(output_bitmap, row_idx);
                }
            });
        } else {
            for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
                let (payload_start, payload_end) =
                    (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
                if row_len(row_out_offsets, row_idx) == needle_len
                    && payload_start < payload_end
                    && &payload[payload_start..payload_end] == packed_needle
                {
                    set_bit(output_bitmap, row_idx);
                }
            });
        }
    }
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        raw == needle
    });
}

#[allow(clippy::too_many_arguments)]
fn filter_eq_direct_skeleton(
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
    if skeleton.matches_row(needle, alphabet) {
        let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
        let total_len = usize::from(skeleton.total_len);
        let mut packed = Vec::with_capacity(packed_var_len);
        skeleton.encode(needle, alphabet, &mut packed);
        for_each_active_row(selection_mask, validity, num_rows, |row_idx| {
            let (payload_start, payload_end) = skeleton_row_span(offsets, packed_var_len, row_idx);
            if payload_start < payload_end {
                if &payload[payload_start..payload_end] == packed.as_slice() {
                    set_bit(output_bitmap, row_idx);
                }
            } else if packed_var_len == 0
                && row_len(row_out_offsets, row_idx) == total_len
                && exceptions
                    .and_then(|exc_store| exc_store.get(row_idx))
                    .is_none()
            {
                set_bit(output_bitmap, row_idx);
            }
        });
    }
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        raw == needle
    });
}
