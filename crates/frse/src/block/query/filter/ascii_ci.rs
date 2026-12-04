//! ASCII case-insensitive bitmap filters (`eq`, `starts_with`, `ends_with`, `contains`).

use super::for_each_active_row;
use super::whole_dictionary::broadcast_whole_dictionary_hits;
use crate::block::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::symbol::{
    filter_contains_direct_symbol_ignore_ascii_case, scan_symbol_verdicts,
    symbol_early_exit_ends_with_ignore_ascii_case, symbol_early_exit_eq_ignore_ascii_case,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::util::bitmap::{fill_active_bits, init_bitmap, set_bit};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case,
};

impl FrseBlock {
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
}
