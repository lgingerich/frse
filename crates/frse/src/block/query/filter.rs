//! Vectorized compressed-domain bitmap filters with active selection-mask pushdown (`selection_mask`)
//! and SQL three-valued `NULL` semantics across all SQL operators and pluggable collations.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::HashSet;

use fearless_simd::{Level, dispatch, prelude::*, u8x16};

use super::super::{
    AnchorTable, BlockData, Collation, CompareOp, FrseBlock, PrefixFrame, PrefixIndex,
    ResidualData, raw_row_span, row_len, skeleton_row_span,
};
use super::{STACK_ROW_CAP, STACK_ROW_MAX};
use crate::codecs::mini_block::{GroupKind, MINI_BLOCK_ROWS, MiniBlockIds};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NibbleNeedleSimd, NibbleSimdRegisters, Radix64SimdRegisters,
    RadixExceptions, SkeletonSimdRegisters, SkeletonTemplate, decode_radix64_simd,
    nibble16_compressed_contains_simd,
};
use crate::codecs::symbol::{
    SymbolWidth, Verdict, filter_contains_direct_symbol,
    filter_contains_direct_symbol_ignore_ascii_case, scan_symbol_verdicts,
    symbol_early_exit_compare, symbol_early_exit_ends_with,
    symbol_early_exit_ends_with_ignore_ascii_case, symbol_early_exit_eq,
    symbol_early_exit_eq_ignore_ascii_case, symbol_early_exit_starts_with,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bitmap::{
    BITMAP_WORD_BITS, active_word, clear_bit, fill_active_bits, init_bitmap, invert_within_active,
    is_row_active, set_bit, validity_word, word_tail_mask,
};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case, find_substring_pos, lcp_len, next_prefix_upper_bound,
    slice_contains,
};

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

/// Iterate every active (`selection_mask == 1 && validity == 1`) row index with 64-row word skipping.
#[inline(always)]
fn for_each_active_row(
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    num_rows: usize,
    mut callback: impl FnMut(usize),
) {
    if selection_mask.is_none() && validity.is_none() {
        for row_idx in 0..num_rows {
            callback(row_idx);
        }
        return;
    }
    let word_count = num_rows.div_ceil(BITMAP_WORD_BITS);
    for word_idx in 0..word_count {
        let mut active = active_word(selection_mask, validity, word_idx, num_rows);
        let base_row = word_idx * BITMAP_WORD_BITS;
        while active != 0 {
            let bit = active.trailing_zeros() as usize;
            active &= active - 1;
            callback(base_row + bit);
        }
    }
}

/// Evaluate `predicate` over active PFOR sparse radix exception rows (`O(|exceptions|)`, zero cost
/// when `None`).
#[inline]
fn patch_filter_exceptions(
    exceptions: Option<&RadixExceptions>,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    if let Some(exc_store) = exceptions {
        for (row_idx, raw) in exc_store.iter() {
            if is_row_active(selection_mask, validity, row_idx) && predicate(raw) {
                set_bit(output_bitmap, row_idx);
            }
        }
    }
}

/// Check whether cached block zone-map bounds `(min_val, max_val)` decisively resolve
/// `row <op> bound`.
#[inline]
fn zone_map_compare_verdict(
    op: CompareOp,
    bound: &[u8],
    min_val: &[u8],
    max_val: &[u8],
) -> Verdict {
    match op {
        CompareOp::Lt => {
            if min_val >= bound {
                Verdict::Reject
            } else if max_val < bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Le => {
            if min_val > bound {
                Verdict::Reject
            } else if max_val <= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Gt => {
            if max_val <= bound {
                Verdict::Reject
            } else if min_val > bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Ge => {
            if max_val < bound {
                Verdict::Reject
            } else if min_val >= bound {
                Verdict::Accept
            } else {
                Verdict::Undecided
            }
        }
        CompareOp::Eq | CompareOp::Ne => Verdict::Undecided,
    }
}

impl FrseBlock {
    // ============================================================================================
    // NULL PREDICATES (`IS NULL` / `IS NOT NULL`)
    // ============================================================================================

    /// Vectorized `IS NULL` filter respecting optional selection-mask pushdown `selection_mask`.
    pub fn filter_is_null(&self, selection_mask: Option<&[u64]>, output_bitmap: &mut Vec<u64>) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.null_count == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        let word_count = self.num_rows.div_ceil(BITMAP_WORD_BITS);
        for (word_idx, out_word) in output_bitmap.iter_mut().enumerate().take(word_count) {
            let count = (self.num_rows - word_idx * BITMAP_WORD_BITS).min(BITMAP_WORD_BITS);
            let mask = selection_mask.map_or(u64::MAX, |mask_words| {
                mask_words.get(word_idx).copied().unwrap_or(0)
            });
            let valid_word = validity_word(validity, word_idx, self.num_rows);
            *out_word = mask & !valid_word & word_tail_mask(count);
        }
    }

    /// Vectorized `IS NOT NULL` filter respecting optional selection-mask pushdown `selection_mask`.
    pub fn filter_is_not_null(&self, selection_mask: Option<&[u64]>, output_bitmap: &mut Vec<u64>) {
        if !init_bitmap(output_bitmap, self.num_rows) {
            return;
        }
        fill_active_bits(
            output_bitmap,
            selection_mask,
            self.validity.as_deref(),
            self.num_rows,
        );
    }

    // ============================================================================================
    // EQUALITY & INEQUALITY (`=` / `!=` / `IN`)
    // ============================================================================================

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
            ResidualData::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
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
            ResidualData::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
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
            ResidualData::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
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

    // ============================================================================================
    // PREFIX & SUFFIX (`STARTS WITH` / `ENDS WITH`)
    // ============================================================================================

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
            ResidualData::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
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
            ResidualData::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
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
            ResidualData::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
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

    // ============================================================================================
    // LEXICOGRAPHIC RANGE OPERATORS (`<`, `<=`, `>`, `>=`, `BETWEEN`)
    // ============================================================================================

    /// Vectorized compressed-domain range filter (`row < bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_lt(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Lt, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row <= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_le(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Le, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row > bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_gt(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Gt, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain range filter (`row >= bound`) with optional selection-mask
    /// pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_ge(
        &self,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_compare_inner(CompareOp::Ge, bound, selection_mask, output_bitmap);
    }

    /// Vectorized compressed-domain interval filter (`lower <=/< row <=/< upper`) with optional
    /// selection-mask pushdown `selection_mask` and SQL `NULL` exclusion.
    pub fn filter_between(
        &self,
        lower: &[u8],
        upper: &[u8],
        inclusive_lower: bool,
        inclusive_upper: bool,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        match lower.cmp(upper) {
            Ordering::Greater => return,
            Ordering::Equal => {
                if inclusive_lower && inclusive_upper {
                    self.filter_eq(lower, selection_mask, output_bitmap);
                }
                return;
            }
            Ordering::Less => {}
        }
        // O(1) zone-map reject if bounds are already cached or wire-loaded.
        if let Some((min_val, max_val)) = self.cached_zone_map_bounds() {
            if max_val < lower || (!inclusive_lower && max_val == lower) {
                return;
            }
            if min_val > upper || (!inclusive_upper && min_val == upper) {
                return;
            }
        }
        let validity = self.validity.as_deref();
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            let lo = anchors.partition_point(|anchor_slice| {
                if inclusive_lower {
                    anchor_slice < lower
                } else {
                    anchor_slice <= lower
                }
            });
            let hi = anchors.partition_point(|anchor_slice| {
                if inclusive_upper {
                    anchor_slice <= upper
                } else {
                    anchor_slice < upper
                }
            });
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
        let mut lower_mask = Vec::new();
        if inclusive_lower {
            self.filter_ge(lower, selection_mask, &mut lower_mask);
        } else {
            self.filter_gt(lower, selection_mask, &mut lower_mask);
        }
        if inclusive_upper {
            self.filter_le(upper, Some(&lower_mask), output_bitmap);
        } else {
            self.filter_lt(upper, Some(&lower_mask), output_bitmap);
        }
    }

    /// Unified compressed-domain range engine powering `filter_lt`, `filter_le`, `filter_gt`,
    /// and `filter_ge`.
    fn filter_compare_inner(
        &self,
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        if bound.is_empty() {
            match op {
                CompareOp::Lt => {}
                CompareOp::Le | CompareOp::Eq => self.filter_eq(b"", selection_mask, output_bitmap),
                CompareOp::Ge => {
                    fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows)
                }
                CompareOp::Gt | CompareOp::Ne => self.filter_ne(b"", selection_mask, output_bitmap),
            }
            return;
        }
        if let Some((min_val, max_val)) = self.cached_zone_map_bounds() {
            match zone_map_compare_verdict(op, bound, min_val, max_val) {
                Verdict::Reject => return,
                Verdict::Accept => {
                    fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows);
                    return;
                }
                Verdict::Undecided => {}
            }
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            let (lo, hi) = match op {
                CompareOp::Lt => (
                    0,
                    anchors.partition_point(|anchor_slice| anchor_slice < bound),
                ),
                CompareOp::Le => (
                    0,
                    anchors.partition_point(|anchor_slice| anchor_slice <= bound),
                ),
                CompareOp::Gt => (
                    anchors.partition_point(|anchor_slice| anchor_slice <= bound),
                    anchors.count(),
                ),
                CompareOp::Ge => (
                    anchors.partition_point(|anchor_slice| anchor_slice < bound),
                    anchors.count(),
                ),
                CompareOp::Eq => match anchors.binary_search(bound) {
                    Ok(idx) => (idx, idx + 1),
                    Err(_) => (0, 0),
                },
                CompareOp::Ne => {
                    self.filter_ne(bound, selection_mask, output_bitmap);
                    return;
                }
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
            self.filter_compare_prefix(
                prefix_frame,
                row_out_offsets,
                op,
                bound,
                selection_mask,
                validity,
                output_bitmap,
            );
        } else {
            self.filter_compare_direct(
                row_out_offsets,
                residuals,
                op,
                bound,
                selection_mask,
                validity,
                output_bitmap,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_compare_prefix(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let mut row_buf = Vec::new();
        match &prefix_frame.index {
            PrefixIndex::Stride8 { prefix_lens } => {
                for group_idx in 0..prefix_frame.anchors.count() {
                    let anchor_slice = prefix_frame.anchors.slice(group_idx);
                    let anchor_lcp = lcp_len(anchor_slice, bound);
                    let base_row = group_idx * 8;
                    let end_row = (base_row + 8).min(self.num_rows);
                    for (row_offset, &prefix_len_u8) in
                        prefix_lens[base_row..end_row].iter().enumerate()
                    {
                        let row_idx = base_row + row_offset;
                        if !is_row_active(selection_mask, validity, row_idx) {
                            continue;
                        }
                        let prefix_len = usize::from(prefix_len_u8);
                        let matched = if anchor_lcp < anchor_slice.len() && anchor_lcp < bound.len()
                        {
                            if prefix_len > anchor_lcp {
                                op.matches(anchor_slice[anchor_lcp].cmp(&bound[anchor_lcp]))
                            } else if row_len(row_out_offsets, row_idx) == prefix_len {
                                op.matches(Ordering::Less)
                            } else {
                                op.matches(self.compare_bound_valid_buffer(
                                    row_idx,
                                    bound,
                                    &mut row_buf,
                                ))
                            }
                        } else if anchor_lcp == bound.len() && prefix_len >= bound.len() {
                            op.matches(row_len(row_out_offsets, row_idx).cmp(&bound.len()))
                        } else if row_len(row_out_offsets, row_idx) == prefix_len {
                            op.matches(Ordering::Less)
                        } else {
                            op.matches(self.compare_bound_valid_buffer(
                                row_idx,
                                bound,
                                &mut row_buf,
                            ))
                        };
                        if matched {
                            set_bit(output_bitmap, row_idx);
                        }
                    }
                }
            }
            PrefixIndex::Dictionary { row_anchors } => {
                // 0 = Reject, 1 = Accept, 2 = Undecided, 3 = CheckLenEqBound (for Le/Gt when anchor == bound).
                let mut anchor_verdicts = [2u8; 256];
                for (anchor_idx, slot) in anchor_verdicts
                    .iter_mut()
                    .take(prefix_frame.anchors.count())
                    .enumerate()
                {
                    let anchor_slice = prefix_frame.anchors.slice(anchor_idx);
                    let common_len = anchor_slice.len().min(bound.len());
                    *slot = match anchor_slice[..common_len].cmp(&bound[..common_len]) {
                        Ordering::Less => u8::from(op.matches(Ordering::Less)),
                        Ordering::Greater => u8::from(op.matches(Ordering::Greater)),
                        Ordering::Equal if anchor_slice.len() > bound.len() => {
                            u8::from(op.matches(Ordering::Greater))
                        }
                        Ordering::Equal if anchor_slice.len() == bound.len() => match op {
                            CompareOp::Lt => 0,
                            CompareOp::Ge => 1,
                            CompareOp::Le | CompareOp::Gt => 3,
                            CompareOp::Eq | CompareOp::Ne => 2,
                        },
                        Ordering::Equal => 2,
                    };
                }
                let bound_len = bound.len();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    match anchor_verdicts[usize::from(row_anchors[row_idx])] {
                        0 => {}
                        1 => set_bit(output_bitmap, row_idx),
                        3 => {
                            if op.matches(row_len(row_out_offsets, row_idx).cmp(&bound_len)) {
                                set_bit(output_bitmap, row_idx);
                            }
                        }
                        _ => {
                            if op.matches(self.compare_bound_valid_buffer(
                                row_idx,
                                bound,
                                &mut row_buf,
                            )) {
                                set_bit(output_bitmap, row_idx);
                            }
                        }
                    }
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_compare_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
    ) {
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        match residuals {
            ResidualData::Empty => {
                if less_matches {
                    fill_active_bits(output_bitmap, selection_mask, validity, self.num_rows);
                }
            }
            ResidualData::Raw { offsets, payload } => {
                let offsets_ref = offsets.as_deref();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if op.matches(payload[payload_start..payload_end].cmp(bound)) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
            ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } => {
                let verdicts = match op {
                    CompareOp::Lt => dict.build_lt_verdicts(bound),
                    CompareOp::Le => dict.build_le_verdicts(bound),
                    CompareOp::Gt => dict.build_gt_verdicts(bound),
                    CompareOp::Ge => dict.build_ge_verdicts(bound),
                    CompareOp::Eq | CompareOp::Ne => unreachable!(),
                };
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
                    |row_idx| (row_len(row_out_offsets, row_idx) == 0).then_some(less_matches),
                    |token_start, token_end| {
                        op.matches(symbol_early_exit_compare(
                            dict,
                            payload,
                            token_start,
                            token_end,
                            bound,
                        ))
                    },
                );
            }
            ResidualData::Nibble16 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    op,
                    bound,
                    selection_mask,
                    validity,
                    output_bitmap,
                    |first_packed_byte| alphabet.table[usize::from(first_packed_byte & 0x0F)],
                );
            }
            ResidualData::Radix64 {
                alphabet,
                offsets,
                payload,
                exceptions,
            } => {
                self.filter_compare_direct_radix_first_byte(
                    row_out_offsets,
                    offsets,
                    payload,
                    exceptions.as_deref(),
                    op,
                    bound,
                    selection_mask,
                    validity,
                    output_bitmap,
                    |first_packed_byte| alphabet.table[usize::from(first_packed_byte & 0x3F)],
                );
            }
            ResidualData::SkeletonNibble16 {
                alphabet,
                skeleton,
                offsets,
                payload,
                exceptions,
            } => {
                filter_compare_direct_skeleton(
                    alphabet,
                    skeleton,
                    offsets.as_deref(),
                    payload,
                    exceptions.as_deref(),
                    row_out_offsets,
                    op,
                    bound,
                    less_matches,
                    greater_matches,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn filter_compare_direct_radix_first_byte(
        &self,
        row_out_offsets: &[u32],
        offsets: &[u32],
        payload: &[u8],
        exceptions: Option<&RadixExceptions>,
        op: CompareOp,
        bound: &[u8],
        selection_mask: Option<&[u64]>,
        validity: Option<&[u8]>,
        output_bitmap: &mut [u64],
        first_byte: impl Fn(u8) -> u8,
    ) {
        let first_bound_byte = bound[0];
        let less_matches = op.matches(Ordering::Less);
        let greater_matches = op.matches(Ordering::Greater);
        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
            if row_len(row_out_offsets, row_idx) == 0 {
                if less_matches {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            let (payload_start, payload_end) =
                (offsets[row_idx] as usize, offsets[row_idx + 1] as usize);
            if payload_start == payload_end {
                return;
            }
            let matched = match first_byte(payload[payload_start]).cmp(&first_bound_byte) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => {
                    op.matches(self.compare_bound_valid_buffer(row_idx, bound, &mut row_buf))
                }
            };
            if matched {
                set_bit(output_bitmap, row_idx);
            }
        });
        patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
            op.matches(raw.cmp(bound))
        });
    }

    // ============================================================================================
    // SUBSTRING (`CONTAINS`)
    // ============================================================================================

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

    // ============================================================================================
    // CASE-INSENSITIVE, COLLATION & GENERIC PREDICATE FILTERS
    // ============================================================================================

    /// Vectorized ASCII case-insensitive equality filter (`ILIKE` exact match) with compressed
    /// `WholeDictionary` and `Direct + Sym` acceleration, selection-mask pushdown, and SQL `NULL`
    /// exclusion.
    pub fn filter_eq_ignore_ascii_case(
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
            broadcast_whole_dictionary_hits(
                anchors,
                ids,
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
                |anchor_slice| ascii_eq_ignore_case(anchor_slice, needle),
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
        let needle_len = needle.len();
        if prefix.is_none()
            && let ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } = residuals
        {
            if needle_len == 0 {
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    if row_len(row_out_offsets, row_idx) == 0 {
                        set_bit(output_bitmap, row_idx);
                    }
                });
                return;
            }
            let verdicts = dict.build_eq_ignore_ascii_case_verdicts(needle);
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
                    symbol_early_exit_eq_ignore_ascii_case(
                        dict,
                        payload,
                        token_start,
                        token_end,
                        needle,
                    )
                },
            );
            return;
        }
        if prefix.is_none()
            && let ResidualData::Raw { offsets, payload } = residuals
        {
            let offsets_ref = offsets.as_deref();
            for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                if row_len(row_out_offsets, row_idx) == needle_len {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if ascii_eq_ignore_case(&payload[payload_start..payload_end], needle) {
                        set_bit(output_bitmap, row_idx);
                    }
                }
            });
            return;
        }
        let mut row_buf = Vec::new();
        for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
            if row_len(row_out_offsets, row_idx) != needle_len {
                return;
            }
            if needle_len == 0 {
                set_bit(output_bitmap, row_idx);
                return;
            }
            if self.with_decoded_valid_row_buf(row_idx, &mut row_buf, |decoded| {
                ascii_eq_ignore_case(decoded, needle)
            }) {
                set_bit(output_bitmap, row_idx);
            }
        });
    }

    /// Vectorized ASCII case-insensitive prefix filter (`ILIKE 'prefix%'`) with compressed
    /// `WholeDictionary`, `PrefixDictionary`, and `Direct + Sym` acceleration.
    pub fn filter_starts_with_ignore_ascii_case(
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
            broadcast_whole_dictionary_hits(
                anchors,
                ids,
                self.num_rows,
                selection_mask,
                validity,
                output_bitmap,
                |anchor_slice| ascii_starts_with_ignore_case(anchor_slice, prefix_needle),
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
        let prefix_len = prefix_needle.len();
        if prefix.is_none()
            && let ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } = residuals
        {
            let verdicts = dict.build_prefix_ignore_ascii_case_verdicts(prefix_needle);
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
                    symbol_early_exit_starts_with_ignore_ascii_case(
                        dict,
                        payload,
                        token_start,
                        token_end,
                        prefix_needle,
                    )
                },
            );
            return;
        }
        self.filter_predicate(
            |row| ascii_starts_with_ignore_case(row, prefix_needle),
            selection_mask,
            output_bitmap,
        );
    }

    /// Vectorized ASCII case-insensitive suffix filter (`ILIKE '%suffix'`) with compressed
    /// `WholeDictionary` and `Direct + Sym` backward-token acceleration.
    pub fn filter_ends_with_ignore_ascii_case(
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
                |anchor_slice| ascii_ends_with_ignore_case(anchor_slice, suffix_needle),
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
        let suffix_len = suffix_needle.len();
        if prefix.is_none()
            && let ResidualData::Symbol {
                dict,
                offsets,
                payload,
            } = residuals
        {
            let verdicts = dict.build_suffix_ignore_ascii_case_verdicts(suffix_needle);
            scan_symbol_verdicts(
                dict,
                &verdicts,
                offsets,
                payload,
                self.num_rows,
                selection_mask,
                validity,
                true,
                output_bitmap,
                |row_idx| (row_len(row_out_offsets, row_idx) < suffix_len).then_some(false),
                |token_start, token_end| {
                    symbol_early_exit_ends_with_ignore_ascii_case(
                        dict,
                        payload,
                        token_start,
                        token_end,
                        suffix_needle,
                    )
                },
            );
            return;
        }
        self.filter_predicate(
            |row| ascii_ends_with_ignore_case(row, suffix_needle),
            selection_mask,
            output_bitmap,
        );
    }

    /// Vectorized ASCII case-insensitive substring filter (`ILIKE '%needle%'`) with compressed
    /// `WholeDictionary` and `Direct + Sym` Shift-And NFA acceleration.
    pub fn filter_contains_ignore_ascii_case(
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
                |anchor_slice| ascii_contains_ignore_case(anchor_slice, needle),
            );
            return;
        }
        if let BlockData::Framed {
            prefix: None,
            row_out_offsets,
            residuals:
                ResidualData::Symbol {
                    dict,
                    offsets,
                    payload,
                },
        } = &self.data
        {
            let nfa = dict.build_nfa_filter_ignore_ascii_case(needle);
            filter_contains_direct_symbol_ignore_ascii_case(
                dict,
                &nfa,
                row_out_offsets,
                offsets,
                payload,
                self.num_rows,
                needle,
                selection_mask,
                validity,
                output_bitmap,
            );
            return;
        }
        self.filter_predicate(
            |row| ascii_contains_ignore_case(row, needle),
            selection_mask,
            output_bitmap,
        );
    }

    /// Vectorized comparison filter evaluated under a caller-supplied [`Collation`] (e.g.
    /// [`BinaryCollation`](super::super::BinaryCollation),
    /// [`AsciiCaseInsensitiveCollation`](super::super::AsciiCaseInsensitiveCollation), or a
    /// locale-aware ICU/SQL collation).
    ///
    /// On `WholeDictionary`, evaluates the collation **once per distinct dictionary entry** and
    /// broadcasts across all rows. Respects `selection_mask` and SQL three-valued `NULL` semantics.
    pub fn filter_with_collation<C: Collation>(
        &self,
        operator: CompareOp,
        bound: &[u8],
        collation: &C,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) {
        self.filter_predicate(
            |row| match operator {
                CompareOp::Eq => collation.eq(row, bound),
                CompareOp::Ne => !collation.eq(row, bound),
                _ => operator.matches(collation.compare(row, bound)),
            },
            selection_mask,
            output_bitmap,
        );
    }

    /// Evaluate an arbitrary predicate `predicate(&[u8]) -> bool` over all active non-null rows
    /// with `WholeDictionary` dictionary-level evaluation and `Direct + Raw` zero-copy slicing.
    pub fn filter_predicate<F>(
        &self,
        mut predicate: F,
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) where
        F: FnMut(&[u8]) -> bool,
    {
        if !init_bitmap(output_bitmap, self.num_rows) || self.valid_count() == 0 {
            return;
        }
        let validity = self.validity.as_deref();
        match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    self.num_rows,
                    selection_mask,
                    validity,
                    output_bitmap,
                    predicate,
                );
            }
            BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals: ResidualData::Raw { offsets, payload },
            } => {
                let offsets_ref = offsets.as_deref();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_idx);
                    if predicate(&payload[payload_start..payload_end]) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
            BlockData::Framed {
                row_out_offsets, ..
            } => {
                let mut row_buf = Vec::new();
                for_each_active_row(selection_mask, validity, self.num_rows, |row_idx| {
                    let row_byte_len = row_len(row_out_offsets, row_idx);
                    if row_byte_len == 0 {
                        if predicate(b"") {
                            set_bit(output_bitmap, row_idx);
                        }
                        return;
                    }
                    if self.with_decoded_valid_row_buf(row_idx, &mut row_buf, |decoded| {
                        predicate(decoded)
                    }) {
                        set_bit(output_bitmap, row_idx);
                    }
                });
            }
        }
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
    let ResidualData::SkeletonNibble16 {
        alphabet,
        skeleton,
        offsets,
        payload,
        exceptions,
    } = residuals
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
        ResidualData::Nibble16 {
            alphabet,
            exceptions,
            ..
        } if !alphabet.covers(suffix_needle) => {
            patch_ends_with_exceptions(
                exceptions.as_deref(),
                selection_mask,
                validity,
                suffix_needle,
                output_bitmap,
            );
            true
        }
        ResidualData::Radix64 {
            alphabet,
            exceptions,
            ..
        } if !alphabet.covers(suffix_needle) => {
            patch_ends_with_exceptions(
                exceptions.as_deref(),
                selection_mask,
                validity,
                suffix_needle,
                output_bitmap,
            );
            true
        }
        ResidualData::SkeletonNibble16 { .. } => {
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

#[allow(clippy::too_many_arguments)]
fn filter_compare_direct_skeleton(
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
    offsets: Option<&[u32]>,
    payload: &[u8],
    exceptions: Option<&RadixExceptions>,
    row_out_offsets: &[u32],
    op: CompareOp,
    bound: &[u8],
    less_matches: bool,
    greater_matches: bool,
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let first_bound_byte = bound[0];
    let first_is_const = (skeleton.const_mask & 1) != 0;
    let const_first_byte = skeleton.template_bytes[0];
    if first_is_const && const_first_byte != first_bound_byte {
        if op.matches(const_first_byte.cmp(&first_bound_byte)) {
            fill_active_bits(output_bitmap, selection_mask, validity, num_rows);
            if let Some(exc_store) = exceptions {
                for (row_idx, raw) in exc_store.iter() {
                    if is_row_active(selection_mask, validity, row_idx)
                        && !op.matches(raw.cmp(bound))
                    {
                        clear_bit(output_bitmap, row_idx);
                    }
                }
            }
        } else {
            patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
                op.matches(raw.cmp(bound))
            });
        }
        return;
    }
    let mut row_buf = [0u8; 64];
    let total_len = usize::from(skeleton.total_len);
    let packed_var_len = usize::from(skeleton.var_len).div_ceil(2);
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
                    && op.matches(skeleton.template_bytes[..total_len].cmp(bound))
                {
                    set_bit(output_bitmap, row_idx);
                }
                return;
            }
            let first_row_byte = if first_is_const {
                const_first_byte
            } else {
                alphabet.table[usize::from(payload[payload_start] & 0x0F)]
            };
            let matched = match first_row_byte.cmp(&first_bound_byte) {
                Ordering::Less => less_matches,
                Ordering::Greater => greater_matches,
                Ordering::Equal => {
                    skeleton.decode_row_simd(
                        simd,
                        &payload[payload_start..],
                        nibble_regs,
                        skeleton_regs,
                        alphabet,
                        &mut row_buf,
                    );
                    op.matches(row_buf[..total_len].cmp(bound))
                }
            };
            if matched {
                set_bit(output_bitmap, row_idx);
            }
        });
    });
    patch_filter_exceptions(exceptions, selection_mask, validity, output_bitmap, |raw| {
        op.matches(raw.cmp(bound))
    });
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
        ResidualData::Nibble16 {
            alphabet,
            offsets,
            payload,
            exceptions,
        } => {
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
        ResidualData::Radix64 {
            alphabet,
            offsets,
            payload,
            exceptions,
        } => filter_contains_direct_radix64(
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
        ResidualData::SkeletonNibble16 {
            alphabet,
            skeleton,
            offsets,
            payload,
            exceptions,
        } => {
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

fn filter_eq_whole_dictionary(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    needle: &[u8],
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let Ok(target_idx) = anchors.binary_search(needle) else {
        return;
    };
    filter_id_eq_whole_dictionary(
        ids,
        num_rows,
        target_idx as u32,
        selection_mask,
        validity,
        output_bitmap,
    );
}

fn filter_id_eq_whole_dictionary(
    ids: &MiniBlockIds,
    num_rows: usize,
    target_id: u32,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    let masked = selection_mask.is_some() || validity.is_some();
    if ids.bit_width() == 8 {
        let target_u8 = target_id as u8;
        dispatch!(Level::new(), simd => {
            let target_vec = u8x16::splat(simd, target_u8);
            for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
                let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
                let active_bits = if masked {
                    let active = active_word(selection_mask, validity, group_idx, num_rows);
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
                        let mask0 = u64::from(u8x16::from_slice(simd, &group_bytes[0..16]).simd_eq(target_vec).to_bitmask() as u16);
                        let mask1 = u64::from(u8x16::from_slice(simd, &group_bytes[16..32]).simd_eq(target_vec).to_bitmask() as u16);
                        let mask2 = u64::from(u8x16::from_slice(simd, &group_bytes[32..48]).simd_eq(target_vec).to_bitmask() as u16);
                        let mask3 = u64::from(u8x16::from_slice(simd, &group_bytes[48..64]).simd_eq(target_vec).to_bitmask() as u16);
                        *out_word = (mask0 | (mask1 << 16) | (mask2 << 32) | (mask3 << 48)) & active_bits;
                    }
                    GroupKind::Sparse { base_id, exc_mask } => {
                        if base_id == target_id {
                            // Canonical invariant guarantees no exception equals `base_id`.
                            *out_word = active_bits & !exc_mask;
                        } else if (active_bits & exc_mask) != 0 {
                            let exc_count = exc_mask.count_ones() as usize;
                            let exc_bytes = ids.packed_u8_group(group_idx, exc_count);
                            let mut bits = 0u64;
                            let mut mask = exc_mask;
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
            let active = active_word(selection_mask, validity, group_idx, num_rows);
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
            GroupKind::Sparse { base_id, exc_mask } => {
                if base_id == target_id {
                    // Canonical invariant guarantees no exception equals `base_id`.
                    *out_word = active_bits & !exc_mask;
                } else if (active_bits & exc_mask) != 0 {
                    let exc_count = exc_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_idx, exc_count, &mut group_ids);
                    let mut bits = 0u64;
                    let mut mask = exc_mask;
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
    exc_mask: u64,
    lo: u32,
    hi: u32,
    active_bits: u64,
) -> u64 {
    let mut bits = if base_id >= lo && base_id < hi {
        active_bits & !exc_mask
    } else {
        0u64
    };
    if (active_bits & exc_mask) != 0 {
        let lo_u8 = lo as u8;
        let hi_incl_u8 = (hi - 1) as u8;
        let exc_count = exc_mask.count_ones() as usize;
        let exc_bytes = ids.packed_u8_group(group_idx, exc_count);
        let mut mask = exc_mask;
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
#[allow(clippy::too_many_arguments)]
fn match_sparse_id_range_general(
    ids: &MiniBlockIds,
    group_idx: usize,
    base_id: u32,
    exc_mask: u64,
    lo: u32,
    hi: u32,
    active_bits: u64,
    group_ids: &mut [u32; MINI_BLOCK_ROWS],
) -> u64 {
    let mut bits = if base_id >= lo && base_id < hi {
        active_bits & !exc_mask
    } else {
        0u64
    };
    if (active_bits & exc_mask) != 0 {
        let exc_count = exc_mask.count_ones() as usize;
        ids.unpack_sparse_exceptions(group_idx, exc_count, group_ids);
        let mut mask = exc_mask;
        let mut exc_idx = 0usize;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            let anchor_id = group_ids[exc_idx];
            if anchor_id >= lo && anchor_id < hi {
                bits |= 1u64 << lane;
            }
            exc_idx += 1;
            mask &= mask - 1;
        }
    }
    bits & active_bits
}

#[allow(clippy::too_many_arguments)]
fn filter_id_range_whole_dictionary(
    ids: &MiniBlockIds,
    num_rows: usize,
    anchor_count: usize,
    lo: u32,
    hi: u32,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
) {
    if lo >= hi {
        return;
    }
    if lo == 0 && (hi as usize) == anchor_count {
        fill_active_bits(output_bitmap, selection_mask, validity, num_rows);
        return;
    }
    if hi - lo == 1 {
        filter_id_eq_whole_dictionary(ids, num_rows, lo, selection_mask, validity, output_bitmap);
        return;
    }
    let masked = selection_mask.is_some() || validity.is_some();
    if ids.bit_width() == 8 {
        let lo_u8 = lo as u8;
        let hi_incl_u8 = (hi - 1) as u8;
        for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
            let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
            let active_bits = if masked {
                let active = active_word(selection_mask, validity, group_idx, num_rows);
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
                GroupKind::Sparse { base_id, exc_mask } => {
                    *out_word = match_sparse_id_range_u8(
                        ids,
                        group_idx,
                        base_id,
                        exc_mask,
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
            let active = active_word(selection_mask, validity, group_idx, num_rows);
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
            GroupKind::Sparse { base_id, exc_mask } => {
                *out_word = match_sparse_id_range_general(
                    ids,
                    group_idx,
                    base_id,
                    exc_mask,
                    lo,
                    hi,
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
fn broadcast_whole_dictionary_hits(
    anchors: &AnchorTable,
    ids: &MiniBlockIds,
    num_rows: usize,
    selection_mask: Option<&[u64]>,
    validity: Option<&[u8]>,
    output_bitmap: &mut [u64],
    mut predicate: impl FnMut(&[u8]) -> bool,
) {
    let mut anchor_matches = vec![false; anchors.count()];
    for (anchor_idx, slot) in anchor_matches.iter_mut().enumerate() {
        *slot = predicate(anchors.slice(anchor_idx));
    }
    let masked = selection_mask.is_some() || validity.is_some();
    let mut group_ids = [0u32; MINI_BLOCK_ROWS];
    for (group_idx, out_word) in output_bitmap.iter_mut().enumerate().take(ids.group_count()) {
        let count = (num_rows - group_idx * MINI_BLOCK_ROWS).min(MINI_BLOCK_ROWS);
        let active_bits = if masked {
            let active = active_word(selection_mask, validity, group_idx, num_rows);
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
            GroupKind::Sparse { base_id, exc_mask } => {
                let mut bits = if anchor_matches[base_id as usize] {
                    active_bits & !exc_mask
                } else {
                    0u64
                };
                if (active_bits & exc_mask) != 0 {
                    let exc_count = exc_mask.count_ones() as usize;
                    ids.unpack_sparse_exceptions(group_idx, exc_count, &mut group_ids);
                    let mut mask = exc_mask;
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

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;

    fn build_anchor_table(count: usize) -> AnchorTable {
        let mut data = Vec::with_capacity(count * 8 + DECODE_BUFFER_PADDING);
        let mut offsets = Vec::with_capacity(count + 1);
        offsets.push(0);
        let mut max_len = 0usize;
        for anchor_idx in 0..count {
            let entry = format!("v{anchor_idx:05}");
            max_len = max_len.max(entry.len());
            data.extend_from_slice(entry.as_bytes());
            offsets.push(data.len() as u32);
        }
        data.resize(data.len() + DECODE_BUFFER_PADDING, 0);
        AnchorTable {
            data,
            offsets,
            hashes: OnceLock::new(),
            wire_compressed: None,
            front_coded_lcp_wire: None,
            max_len,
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
                    row_ids.len(),
                    &probe,
                    None,
                    None,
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
