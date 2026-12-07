//! ASCII case-insensitive bitmap filters (`eq`, `starts_with`, `ends_with`, `contains`).

use super::whole_dictionary::broadcast_whole_dictionary_hits;
use crate::block::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::symbol::{
    SymbolStream, filter_contains_direct_symbol_ignore_ascii_case, scan_symbol_verdicts,
    symbol_early_exit_ends_with_ignore_ascii_case, symbol_early_exit_eq_ignore_ascii_case,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::errors::RowError;
use crate::util::bitmap::{init_bitmap, set_bit};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case,
};

impl FrseBlock {
    /// Vectorized ASCII case-insensitive equality filter (`ILIKE` exact match) with compressed
    /// `WholeDictionary` and `Direct + Symbol` acceleration, selection-mask pushdown, and SQL
    /// `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub fn filter_eq_ignore_ascii_case(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.row_count as usize) || self.valid_count() == 0 {
            return Ok(());
        }
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    active_rows,
                    output_bitmap,
                    |anchor_slice| ascii_eq_ignore_case(anchor_slice, needle),
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        let needle_len = needle.len();
        if prefix.is_none()
            && let ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } = residuals
        {
            if needle_len == 0 {
                active_rows.for_each(|row_index| {
                    if row_len(row_out_offsets, row_index) == 0 {
                        set_bit(output_bitmap, row_index);
                    }
                });
                return Ok(());
            }
            let verdicts = symbol_table.build_eq_ignore_ascii_case_verdicts(needle);
            scan_symbol_verdicts(
                SymbolStream::new(symbol_table, token_offsets, payload),
                &verdicts,
                active_rows,
                false,
                output_bitmap,
                |row_index| (row_len(row_out_offsets, row_index) != needle_len).then_some(false),
                |token_start, token_end| {
                    symbol_early_exit_eq_ignore_ascii_case(
                        symbol_table,
                        payload,
                        token_start,
                        token_end,
                        needle,
                    )
                },
            );
            return Ok(());
        }
        if prefix.is_none()
            && let ResidualData::Raw { offsets, payload } = residuals
        {
            let offsets_ref = offsets.as_deref();
            active_rows.for_each(|row_index| {
                if row_len(row_out_offsets, row_index) == needle_len {
                    let (payload_start, payload_end) =
                        raw_row_span(offsets_ref, row_out_offsets, row_index);
                    if ascii_eq_ignore_case(&payload[payload_start..payload_end], needle) {
                        set_bit(output_bitmap, row_index);
                    }
                }
            });
            return Ok(());
        }
        let mut row_buffer = Vec::new();
        active_rows.for_each(|row_index| {
            if row_len(row_out_offsets, row_index) != needle_len {
                return;
            }
            if needle_len == 0 {
                set_bit(output_bitmap, row_index);
                return;
            }
            if self.with_decoded_valid_row_buffer(row_index, &mut row_buffer, |decoded| {
                ascii_eq_ignore_case(decoded, needle)
            }) {
                set_bit(output_bitmap, row_index);
            }
        });
        Ok(())
    }

    /// Vectorized ASCII case-insensitive prefix filter (`ILIKE 'prefix%'`) with compressed
    /// `WholeDictionary`, `PrefixDictionary`, and `Direct + Symbol` acceleration.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub fn filter_starts_with_ignore_ascii_case(
        &self,
        prefix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.row_count as usize) || self.valid_count() == 0 {
            return Ok(());
        }
        if prefix_needle.is_empty() {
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
                    |anchor_slice| ascii_starts_with_ignore_case(anchor_slice, prefix_needle),
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        let prefix_len = prefix_needle.len();
        if prefix.is_none()
            && let ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } = residuals
        {
            let verdicts = symbol_table.build_prefix_ignore_ascii_case_verdicts(prefix_needle);
            scan_symbol_verdicts(
                SymbolStream::new(symbol_table, token_offsets, payload),
                &verdicts,
                active_rows,
                false,
                output_bitmap,
                |row_index| (row_len(row_out_offsets, row_index) < prefix_len).then_some(false),
                |token_start, token_end| {
                    symbol_early_exit_starts_with_ignore_ascii_case(
                        symbol_table,
                        payload,
                        token_start,
                        token_end,
                        prefix_needle,
                    )
                },
            );
            return Ok(());
        }
        self.filter_predicate(
            |row| ascii_starts_with_ignore_case(row, prefix_needle),
            selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized ASCII case-insensitive suffix filter (`ILIKE '%suffix'`) with compressed
    /// `WholeDictionary` and `Direct + Symbol` backward-token acceleration.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub fn filter_ends_with_ignore_ascii_case(
        &self,
        suffix_needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.row_count as usize) || self.valid_count() == 0 {
            return Ok(());
        }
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
                    |anchor_slice| ascii_ends_with_ignore_case(anchor_slice, suffix_needle),
                );
                return Ok(());
            }
            BlockData::Framed {
                prefix,
                row_out_offsets,
                residuals,
            } => (prefix, row_out_offsets, residuals),
        };
        let suffix_len = suffix_needle.len();
        if prefix.is_none()
            && let ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } = residuals
        {
            let verdicts = symbol_table.build_suffix_ignore_ascii_case_verdicts(suffix_needle);
            scan_symbol_verdicts(
                SymbolStream::new(symbol_table, token_offsets, payload),
                &verdicts,
                active_rows,
                true,
                output_bitmap,
                |row_index| (row_len(row_out_offsets, row_index) < suffix_len).then_some(false),
                |token_start, token_end| {
                    symbol_early_exit_ends_with_ignore_ascii_case(
                        symbol_table,
                        payload,
                        token_start,
                        token_end,
                        suffix_needle,
                    )
                },
            );
            return Ok(());
        }
        self.filter_predicate(
            |row| ascii_ends_with_ignore_case(row, suffix_needle),
            selection_mask,
            output_bitmap,
        )
    }

    /// Vectorized ASCII case-insensitive substring filter (`ILIKE '%needle%'`) with compressed
    /// `WholeDictionary` and `Direct + Symbol` Shift-And NFA acceleration.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub fn filter_contains_ignore_ascii_case(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let active_rows = self.active_rows(selection_mask)?;
        if !init_bitmap(output_bitmap, self.row_count as usize) || self.valid_count() == 0 {
            return Ok(());
        }
        if needle.is_empty() {
            active_rows.fill(output_bitmap);
            return Ok(());
        }
        if let BlockData::WholeDictionary { anchors, ids, .. } = &self.data {
            broadcast_whole_dictionary_hits(
                anchors,
                ids,
                active_rows,
                output_bitmap,
                |anchor_slice| ascii_contains_ignore_case(anchor_slice, needle),
            );
            return Ok(());
        }
        if let BlockData::Framed {
            prefix: None,
            row_out_offsets,
            residuals:
                ResidualData::Symbol {
                    symbol_table,
                    token_offsets: offsets,
                    payload,
                },
        } = &self.data
        {
            let nfa = symbol_table.build_nfa_filter_ignore_ascii_case(needle);
            filter_contains_direct_symbol_ignore_ascii_case(
                SymbolStream::new(symbol_table, offsets, payload),
                &nfa,
                row_out_offsets,
                needle,
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        self.filter_predicate(
            |row| ascii_contains_ignore_case(row, needle),
            selection_mask,
            output_bitmap,
        )
    }
}
