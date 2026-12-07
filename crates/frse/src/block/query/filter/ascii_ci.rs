//! ASCII case-insensitive bitmap filters (`eq`, `starts_with`, `ends_with`, `contains`).

use super::whole_dictionary::broadcast_whole_dictionary_hits;
use crate::block::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::symbol::{
    SymbolStream, TokenVerdicts, VERDICT_SCRATCH, filter_contains_direct_symbol_ignore_ascii_case,
    scan_symbol_verdicts, symbol_early_exit_ends_with_ignore_ascii_case,
    symbol_early_exit_eq_ignore_ascii_case, symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, set_bit};
use crate::util::bytes::{
    ascii_contains_ignore_case, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case,
};
use crate::util::scratch::{with_query_scratch, with_scratch};

impl FrseBlock {
    /// Vectorized ASCII case-insensitive equality filter (`ILIKE` exact match) with compressed
    /// `WholeDictionary` and `Direct + Symbol` acceleration, selection-mask pushdown, and SQL
    /// `NULL` exclusion.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_eq_ignore_ascii_case_impl(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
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
            filter_eq_ignore_ascii_case_symbol(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                needle,
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        if prefix.is_none()
            && let ResidualData::Raw {
                byte_offsets,
                payload,
            } = residuals
        {
            let offsets_ref = byte_offsets.as_deref();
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
        active_rows.for_each(|row_index| {
            if row_len(row_out_offsets, row_index) != needle_len {
                return;
            }
            if needle_len == 0 {
                set_bit(output_bitmap, row_index);
                return;
            }
            if self
                .with_decoded_valid_row(row_index, |decoded| ascii_eq_ignore_case(decoded, needle))
            {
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
    pub(in crate::block) fn filter_starts_with_ignore_ascii_case_impl(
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
            with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
                let verdicts = symbol_table
                    .build_prefix_ignore_ascii_case_verdicts(prefix_needle, verdict_buffer);
                scan_symbol_verdicts(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    TokenVerdicts::first(verdicts),
                    active_rows,
                    output_bitmap,
                    |row_index| (row_len(row_out_offsets, row_index) < prefix_len).then_some(false),
                    |tokens| {
                        symbol_early_exit_starts_with_ignore_ascii_case(
                            symbol_table,
                            payload,
                            tokens,
                            prefix_needle,
                        )
                    },
                );
            });
            return Ok(());
        }
        self.filter_predicate_rows(active_rows, output_bitmap, |row| {
            ascii_starts_with_ignore_case(row, prefix_needle)
        });
        Ok(())
    }

    /// Vectorized ASCII case-insensitive suffix filter (`ILIKE '%suffix'`) with compressed
    /// `WholeDictionary` and `Direct + Symbol` backward-token acceleration.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_ends_with_ignore_ascii_case_impl(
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
            with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
                let verdicts = symbol_table
                    .build_suffix_ignore_ascii_case_verdicts(suffix_needle, verdict_buffer);
                scan_symbol_verdicts(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    TokenVerdicts::last(verdicts),
                    active_rows,
                    output_bitmap,
                    |row_index| (row_len(row_out_offsets, row_index) < suffix_len).then_some(false),
                    |tokens| {
                        symbol_early_exit_ends_with_ignore_ascii_case(
                            symbol_table,
                            payload,
                            tokens,
                            suffix_needle,
                        )
                    },
                );
            });
            return Ok(());
        }
        self.filter_predicate_rows(active_rows, output_bitmap, |row| {
            ascii_ends_with_ignore_case(row, suffix_needle)
        });
        Ok(())
    }

    /// Vectorized ASCII case-insensitive substring filter (`ILIKE '%needle%'`) with compressed
    /// `WholeDictionary` and `Direct + Symbol` Shift-And NFA acceleration.
    ///
    /// # Errors
    ///
    /// [`RowError::BufferTooSmall`] if `selection_mask` has fewer than `ceil(row_count / 64)`
    /// words.
    pub(in crate::block) fn filter_contains_ignore_ascii_case_impl(
        &self,
        needle: &[u8],
        selection_mask: Option<&[u64]>,
        output_bitmap: &mut Vec<u64>,
    ) -> Result<(), RowError> {
        let Some(active_rows) = self.begin_filter(selection_mask, output_bitmap)? else {
            return Ok(());
        };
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
                    token_offsets,
                    payload,
                },
        } = &self.data
        {
            with_query_scratch(
                |scratch| &scratch.nfa_mask,
                |nfa_masks| {
                    filter_contains_direct_symbol_ignore_ascii_case(
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        &symbol_table.build_nfa_filter_ignore_ascii_case(needle, nfa_masks),
                        row_out_offsets,
                        needle,
                        active_rows,
                        output_bitmap,
                    );
                },
            );
            return Ok(());
        }
        self.filter_predicate_rows(active_rows, output_bitmap, |row| {
            ascii_contains_ignore_case(row, needle)
        });
        Ok(())
    }
}

/// `Direct` `Symbol` case-insensitive equality: per-symbol first-token verdicts, then an
/// early-exit token compare for undecided rows of the needle's length.
fn filter_eq_ignore_ascii_case_symbol(
    stream: SymbolStream<'_>,
    row_out_offsets: &[u32],
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) {
    let SymbolStream {
        symbol_table,
        payload,
        ..
    } = stream;
    let needle_len = needle.len();
    if needle_len == 0 {
        active_rows.for_each(|row_index| {
            if row_len(row_out_offsets, row_index) == 0 {
                set_bit(output_bitmap, row_index);
            }
        });
        return;
    }
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        let verdicts = symbol_table.build_eq_ignore_ascii_case_verdicts(needle, verdict_buffer);
        scan_symbol_verdicts(
            stream,
            TokenVerdicts::first(verdicts),
            active_rows,
            output_bitmap,
            |row_index| (row_len(row_out_offsets, row_index) != needle_len).then_some(false),
            |tokens| symbol_early_exit_eq_ignore_ascii_case(symbol_table, payload, tokens, needle),
        );
    });
}
