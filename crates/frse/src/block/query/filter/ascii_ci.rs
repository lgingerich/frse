//! ASCII case-insensitive bitmap filters (`eq`, `starts_with`, `ends_with`, `contains`).

use super::contains::FramedRows;
use super::whole_dictionary::broadcast_whole_dictionary_hits;
use crate::block::{
    BlockData, FrseBlock, PrefixFrame, PrefixIndex, ResidualData, ResidualMode, raw_row_span,
    row_len,
};
use crate::codecs::symbol::{
    SymbolStream, TokenVerdicts, VERDICT_SCRATCH, Verdict,
    filter_contains_direct_symbol_ignore_ascii_case, scan_symbol_verdicts,
    symbol_early_exit_ends_with_ignore_ascii_case, symbol_early_exit_eq_ignore_ascii_case,
    symbol_early_exit_starts_with_ignore_ascii_case,
};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, BITMAP_WORD_BITS, set_bit};
use crate::util::bytes::{
    PreparedAsciiCiNeedle, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case,
};
use crate::util::scratch::{with_query_scratch, with_scratch};

impl FrseBlock {
    /// Vectorized ASCII case-insensitive equality filter (`ILIKE` exact match) with compressed
    /// `WholeDictionary`, `PrefixDictionary`, and `Direct + Symbol` acceleration, selection-mask
    /// pushdown, and SQL `NULL` exclusion.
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
        if let Some(prefix_frame) = prefix
            && (self.filter_eq_ignore_ascii_case_prefix_dictionary(
                prefix_frame,
                row_out_offsets,
                needle,
                active_rows,
                output_bitmap,
            ) || self.filter_eq_ignore_ascii_case_stride8(
                prefix_frame,
                row_out_offsets,
                needle,
                active_rows,
                output_bitmap,
            ))
        {
            return Ok(());
        }
        if prefix.is_none()
            && filter_eq_ignore_ascii_case_direct(
                row_out_offsets,
                residuals,
                needle,
                active_rows,
                output_bitmap,
            )
        {
            return Ok(());
        }
        if prefix.is_none() && matches!(residuals, ResidualData::Empty) {
            if needle.is_empty() {
                active_rows.fill(output_bitmap);
            }
            return Ok(());
        }
        let needle_len = needle.len();
        active_rows.filter_into(output_bitmap, |row_index| {
            if row_len(row_out_offsets, row_index) != needle_len {
                return false;
            }
            if needle_len == 0 {
                return true;
            }
            self.with_decoded_valid_row(row_index, |decoded| ascii_eq_ignore_case(decoded, needle))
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
        if let Some(prefix_frame) = prefix
            && self.filter_starts_with_ignore_ascii_case_prefix_dictionary(
                prefix_frame,
                row_out_offsets,
                prefix_needle,
                active_rows,
                output_bitmap,
            )
        {
            return Ok(());
        }
        if prefix.is_none()
            && let ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } = residuals
        {
            filter_starts_with_ignore_ascii_case_symbol(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                prefix_needle,
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        if prefix.is_none() && matches!(residuals, ResidualData::Empty) {
            // `prefix_needle` is non-empty here, so no empty row can start with it.
            return Ok(());
        }
        if let Some(prefix_frame) = prefix
            && self.filter_starts_with_ignore_ascii_case_stride8(
                prefix_frame,
                row_out_offsets,
                prefix_needle,
                active_rows,
                output_bitmap,
            )
        {
            return Ok(());
        }
        self.filter_predicate_rows(active_rows, prefix_len, output_bitmap, |row| {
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
        if let ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } = residuals
        {
            if let Some(prefix_frame) = prefix {
                self.filter_ends_with_prefix_symbol_inner::<true>(
                    (prefix_frame, row_out_offsets),
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    suffix_needle,
                    active_rows,
                    output_bitmap,
                );
                return Ok(());
            }
            with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
                let verdicts = symbol_table
                    .build_suffix_ignore_ascii_case_verdicts(suffix_needle, verdict_buffer);
                if symbol_table.all_verdicts_rejected(verdicts) {
                    return;
                }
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
        self.filter_predicate_rows(active_rows, suffix_len, output_bitmap, |row| {
            ascii_ends_with_ignore_case(row, suffix_needle)
        });
        Ok(())
    }

    /// Vectorized ASCII case-insensitive substring filter (`ILIKE '%needle%'`) with compressed
    /// `WholeDictionary`, `PrefixFrame`, and `Direct + Symbol` Shift-And NFA acceleration.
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
        let prepared_needle = PreparedAsciiCiNeedle::new(needle);
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                broadcast_whole_dictionary_hits(
                    anchors,
                    ids,
                    active_rows,
                    output_bitmap,
                    |anchor_slice| prepared_needle.contains(anchor_slice),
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
            self.filter_contains_prefix(
                prefix_frame,
                FramedRows {
                    row_out_offsets,
                    residuals,
                },
                prepared_needle,
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        if let ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } = residuals
        {
            with_query_scratch(
                |scratch| &scratch.nfa_mask,
                |nfa_masks| {
                    filter_contains_direct_symbol_ignore_ascii_case(
                        SymbolStream::new(symbol_table, token_offsets, payload),
                        &symbol_table.build_nfa_filter_ignore_ascii_case(needle, nfa_masks),
                        row_out_offsets,
                        prepared_needle,
                        active_rows,
                        output_bitmap,
                    );
                },
            );
            return Ok(());
        }
        self.filter_predicate_rows(active_rows, needle.len(), output_bitmap, |row| {
            prepared_needle.contains(row)
        });
        Ok(())
    }

    fn filter_eq_ignore_ascii_case_stride8(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let PrefixIndex::Stride8 { prefix_lens } = &prefix_frame.index else {
            return false;
        };
        let BlockData::Framed { residuals, .. } = &self.data else {
            unreachable!("Stride8Prefix filter only runs on Framed blocks");
        };
        super::scan_stride8_groups(
            prefix_frame,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor| {
                anchor
                    .iter()
                    .zip(needle.iter())
                    .take_while(|&(a, b)| a.eq_ignore_ascii_case(b))
                    .count()
            },
            |&mut shared_ci, row_index, p_len| {
                row_len(row_out_offsets, row_index) == needle.len()
                    && p_len <= shared_ci
                    && self.ascii_ci_residual_eq(
                        residuals,
                        row_out_offsets,
                        row_index,
                        needle,
                        p_len,
                    )
            },
        );
        true
    }

    fn filter_starts_with_ignore_ascii_case_stride8(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let PrefixIndex::Stride8 { prefix_lens } = &prefix_frame.index else {
            return false;
        };
        let needle_len = prefix_needle.len();
        let BlockData::Framed { residuals, .. } = &self.data else {
            unreachable!("Stride8Prefix filter only runs on Framed blocks");
        };
        super::scan_stride8_groups(
            prefix_frame,
            prefix_lens,
            active_rows,
            output_bitmap,
            |anchor| {
                anchor
                    .iter()
                    .zip(prefix_needle.iter())
                    .take_while(|&(a, b)| a.eq_ignore_ascii_case(b))
                    .count()
            },
            |&mut shared_ci, row_index, p_len| {
                if p_len > shared_ci && shared_ci < needle_len {
                    return false;
                }
                p_len >= needle_len
                    || (row_len(row_out_offsets, row_index) >= needle_len
                        && self.ascii_ci_residual_starts_with(
                            residuals,
                            row_out_offsets,
                            row_index,
                            prefix_needle,
                            p_len,
                        ))
            },
        );
        true
    }

    /// `PrefixDictionary` ASCII case-insensitive equality using a 256-entry anchor verdict table.
    /// Returns `true` if `prefix_frame` is a `PrefixDictionary`, `false` otherwise.
    fn filter_eq_ignore_ascii_case_prefix_dictionary(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let PrefixIndex::Dictionary { row_anchors } = &prefix_frame.index else {
            return false;
        };
        let anchors = &prefix_frame.anchors;
        let no_residuals = self.residual_mode() == ResidualMode::Empty;
        let mut anchor_verdicts = [Verdict::Reject; 256];
        assert!(
            anchors.count() <= anchor_verdicts.len(),
            "a PrefixDictionary row stores its anchor id in one byte"
        );
        let mut any_possible = false;
        for (anchor_index, slot) in anchor_verdicts.iter_mut().take(anchors.count()).enumerate() {
            let anchor_slice = anchors.slice(anchor_index);
            *slot = if anchor_slice.len() > needle.len()
                || !ascii_starts_with_ignore_case(needle, anchor_slice)
            {
                Verdict::Reject
            } else if anchor_slice.len() == needle.len() {
                any_possible = true;
                Verdict::Accept
            } else if no_residuals {
                Verdict::Reject
            } else {
                any_possible = true;
                Verdict::Undecided
            };
        }
        if !any_possible {
            return true;
        }
        let needle_len = needle.len();
        let residuals = match &self.data {
            BlockData::Framed { residuals, .. } => residuals,
            BlockData::WholeDictionary { .. } => {
                unreachable!("PrefixDictionary filter only runs on Framed blocks")
            }
        };
        active_rows.filter_into(output_bitmap, |row_index| {
            let anchor_id = usize::from(row_anchors[row_index]);
            match anchor_verdicts[anchor_id] {
                Verdict::Reject => false,
                Verdict::Accept => row_len(row_out_offsets, row_index) == needle_len,
                Verdict::Undecided => {
                    row_len(row_out_offsets, row_index) == needle_len
                        && self.ascii_ci_residual_eq(
                            residuals,
                            row_out_offsets,
                            row_index,
                            needle,
                            anchors.len_of(anchor_id),
                        )
                }
            }
        });
        true
    }

    #[inline]
    fn ascii_ci_residual_eq(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_index: usize,
        needle: &[u8],
        prefix_len: usize,
    ) -> bool {
        let tail = &needle[prefix_len..];
        match residuals {
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => symbol_early_exit_eq_ignore_ascii_case(
                symbol_table,
                payload,
                token_offsets[row_index] as usize..token_offsets[row_index + 1] as usize,
                tail,
            ),
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (start, end) =
                    crate::block::raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_index);
                ascii_eq_ignore_case(&payload[start..end], tail)
            }
            _ => self
                .with_decoded_valid_row(row_index, |decoded| ascii_eq_ignore_case(decoded, needle)),
        }
    }

    /// `PrefixDictionary` ASCII case-insensitive prefix filter using a 256-entry anchor verdict
    /// table. Returns `true` if `prefix_frame` is a `PrefixDictionary`, `false` otherwise.
    fn filter_starts_with_ignore_ascii_case_prefix_dictionary(
        &self,
        prefix_frame: &PrefixFrame,
        row_out_offsets: &[u32],
        prefix_needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) -> bool {
        let PrefixIndex::Dictionary { row_anchors } = &prefix_frame.index else {
            return false;
        };
        let anchors = &prefix_frame.anchors;
        let prefix_len = prefix_needle.len();
        let Some(anchor_verdicts) =
            build_prefix_dict_starts_with_ci_verdicts(anchors, prefix_needle)
        else {
            return true;
        };
        let residuals = match &self.data {
            BlockData::Framed { residuals, .. } => residuals,
            BlockData::WholeDictionary { .. } => {
                unreachable!("PrefixDictionary filter only runs on Framed blocks")
            }
        };
        let row_count = active_rows.row_count();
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
                accept |= u64::from(verdict == Verdict::Accept) << bit;
                undecided |= u64::from(verdict == Verdict::Undecided) << bit;
            }
            let mut bits = accept & active;
            let mut pending = undecided & active;
            let base_row = word_index * BITMAP_WORD_BITS;
            while pending != 0 {
                let bit = pending.trailing_zeros();
                pending &= pending - 1;
                let row_index = base_row + bit as usize;
                if row_len(row_out_offsets, row_index) < prefix_len {
                    continue;
                }
                let anchor_id = usize::from(row_anchors[row_index]);
                if self.ascii_ci_residual_starts_with(
                    residuals,
                    row_out_offsets,
                    row_index,
                    prefix_needle,
                    anchors.len_of(anchor_id),
                ) {
                    bits |= 1u64 << bit;
                }
            }
            output_bitmap[word_index] = bits;
        }
        true
    }

    #[inline]
    fn ascii_ci_residual_starts_with(
        &self,
        residuals: &ResidualData,
        row_out_offsets: &[u32],
        row_index: usize,
        prefix_needle: &[u8],
        anchor_len: usize,
    ) -> bool {
        let tail = &prefix_needle[anchor_len..];
        match residuals {
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => symbol_early_exit_starts_with_ignore_ascii_case(
                symbol_table,
                payload,
                token_offsets[row_index] as usize..token_offsets[row_index + 1] as usize,
                tail,
            ),
            ResidualData::Raw {
                byte_offsets,
                payload,
            } => {
                let (start, end) =
                    crate::block::raw_row_span(byte_offsets.as_deref(), row_out_offsets, row_index);
                ascii_starts_with_ignore_case(&payload[start..end], tail)
            }
            _ => self.with_decoded_valid_row(row_index, |decoded| {
                ascii_starts_with_ignore_case(decoded, prefix_needle)
            }),
        }
    }
}

fn build_prefix_dict_starts_with_ci_verdicts(
    anchors: &crate::block::AnchorTable<crate::block::Unsorted>,
    prefix_needle: &[u8],
) -> Option<[Verdict; 256]> {
    let prefix_len = prefix_needle.len();
    let mut anchor_verdicts = [Verdict::Reject; 256];
    assert!(
        anchors.count() <= anchor_verdicts.len(),
        "a PrefixDictionary row stores its anchor id in one byte"
    );
    let mut any_possible = false;
    for (anchor_index, slot) in anchor_verdicts.iter_mut().take(anchors.count()).enumerate() {
        let anchor_slice = anchors.slice(anchor_index);
        *slot = if anchor_slice.len() >= prefix_len {
            if ascii_starts_with_ignore_case(anchor_slice, prefix_needle) {
                any_possible = true;
                Verdict::Accept
            } else {
                Verdict::Reject
            }
        } else if ascii_starts_with_ignore_case(prefix_needle, anchor_slice) {
            any_possible = true;
            Verdict::Undecided
        } else {
            Verdict::Reject
        };
    }
    any_possible.then_some(anchor_verdicts)
}

/// `Direct` ASCII case-insensitive equality fast paths (`Symbol` and `Raw`). Returns `true` if
/// handled, `false` to fall back to generic row decoding.
fn filter_eq_ignore_ascii_case_direct(
    row_out_offsets: &[u32],
    residuals: &ResidualData,
    needle: &[u8],
    active_rows: ActiveRows<'_>,
    output_bitmap: &mut [u64],
) -> bool {
    match residuals {
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => {
            filter_eq_ignore_ascii_case_symbol(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                needle,
                active_rows,
                output_bitmap,
            );
            true
        }
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => {
            let needle_len = needle.len();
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
            true
        }
        _ => false,
    }
}

/// `Direct` `Symbol` case-insensitive prefix filter: per-symbol first-token verdicts with
/// early-exit token compare for undecided rows.
fn filter_starts_with_ignore_ascii_case_symbol(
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
    let prefix_len = prefix_needle.len();
    with_scratch(&VERDICT_SCRATCH, |verdict_buffer| {
        let verdicts =
            symbol_table.build_prefix_ignore_ascii_case_verdicts(prefix_needle, verdict_buffer);
        if symbol_table.all_verdicts_rejected(verdicts) {
            return;
        }
        scan_symbol_verdicts(
            stream,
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
        if symbol_table.all_verdicts_rejected(verdicts) {
            return;
        }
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

#[cfg(test)]
mod tests {
    use crate::{AnchorMode, EncodeInput, EncodeOptions, FrseCodec};

    #[test]
    fn prefix_dictionary_ascii_ci_empty_exact_prefix_and_oversize_needles() {
        let prefixes = [
            "https://Alpha.Example.Com/v1/users/",
            "https://Beta.Example.Com/v2/orders/",
        ];
        let rows: Vec<Option<Vec<u8>>> = (0..160usize)
            .map(|i| match i {
                _ if i % 17 == 0 => None,
                _ if i % 23 == 0 => Some(prefixes[i % 2].as_bytes().to_vec()),
                _ if i % 29 == 0 => Some(Vec::new()),
                _ => Some(format!("{}item-{i:04}/Detail", prefixes[i % 2]).into_bytes()),
            })
            .collect();
        let mut val = vec![0u8; rows.len().div_ceil(8)];
        let slices: Vec<&[u8]> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| match r {
                Some(b) => {
                    val[i / 8] |= 1u8 << (i % 8);
                    b.as_slice()
                }
                None => b"",
            })
            .collect();
        let block = FrseCodec::default()
            .encode_with(
                EncodeInput::slices(&slices).with_validity(&val),
                EncodeOptions::new(),
            )
            .expect("encode");
        assert_eq!(block.anchor_mode(), AnchorMode::PrefixDictionary);

        let expect = |pred: &dyn Fn(&[u8]) -> bool| -> Vec<u64> {
            let mut out = vec![0u64; rows.len().div_ceil(64)];
            for (i, r) in rows.iter().enumerate() {
                if r.as_deref().is_some_and(pred) {
                    out[i / 64] |= 1u64 << (i % 64);
                }
            }
            out
        };
        let ci = block.filter().ignore_ascii_case();
        let long = b"https://alpha.example.com/v1/users/longer-than-every-row-in-block-123456";
        let mut bm = Vec::new();
        for n in [b"".as_slice(), b"HTTPS://ALPHA.EXAMPLE.COM/V1/USERS/", long] {
            ci.eq(n, &mut bm).unwrap();
            assert_eq!(bm, expect(&|r| r.eq_ignore_ascii_case(n)));
            ci.starts_with(n, &mut bm).unwrap();
            assert_eq!(
                bm,
                expect(&|r| r.len() >= n.len() && r[..n.len()].eq_ignore_ascii_case(n))
            );
            ci.ends_with(n, &mut bm).unwrap();
            assert_eq!(
                bm,
                expect(&|r| r.len() >= n.len() && r[r.len() - n.len()..].eq_ignore_ascii_case(n))
            );
            ci.contains(n, &mut bm).unwrap();
            assert_eq!(
                bm,
                expect(&|r| n.is_empty() || r.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n)))
            );
        }
    }

    #[test]
    fn prefix_symbol_ascii_ci_contains_modes_boundaries_nulls_and_mask() {
        let mask = [0xAAAA_5555_AAAA_5555u64, 0x0F0F_F0F0_3333_CCCC, 0xFFFF];
        let mut bm = Vec::new();
        for expected_anchor in [AnchorMode::PrefixDictionary, AnchorMode::Stride8Prefix] {
            let rows: Vec<Option<Vec<u8>>> = (0..160usize)
                .map(|i| {
                    (i % 19 != 0).then(|| {
                        let p = match expected_anchor {
                            AnchorMode::PrefixDictionary if i % 2 == 0 => {
                                "https://Alpha.Example.Com/v1/users/".to_owned()
                            }
                            AnchorMode::PrefixDictionary => {
                                "https://Beta.Example.Com/v2/orders/".to_owned()
                            }
                            _ => format!("https://service-{:02}.Example.Com/path/v1/", i / 8),
                        };
                        format!("{p}Item-{i:04}/Detail-Token-{}", i % 13).into_bytes()
                    })
                })
                .collect();
            let mut val = vec![0u8; rows.len().div_ceil(8)];
            let slices: Vec<&[u8]> = rows
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    r.as_deref().map_or(b"".as_slice(), |b| {
                        val[i / 8] |= 1u8 << (i % 8);
                        b
                    })
                })
                .collect();
            let block = FrseCodec::default()
                .encode_with(
                    EncodeInput::slices(&slices).with_validity(&val),
                    EncodeOptions::new(),
                )
                .expect("encode");
            assert_eq!(block.anchor_mode(), expected_anchor);
            assert_eq!(block.residual_mode(), crate::ResidualMode::Symbol);
            // Prefix hit, boundary hits (short and >16B), residual hit, and miss.
            for needle in [
                b"EXAMPLE.COM".as_slice(),
                b"V1/ITEM-001",
                b"USERS/ITEM-0002",
                b"example.com/v1/users/item-0004/detail",
                b"DETAIL-TOKEN-5",
                b"NO-SUCH-NEEDLE",
            ] {
                for sel in [None, Some(mask.as_slice())] {
                    let f = block.filter().with_optional_selection_mask(sel);
                    f.ignore_ascii_case().contains(needle, &mut bm).expect("ci");
                    let mut exp = vec![0u64; rows.len().div_ceil(64)];
                    for (i, r) in rows.iter().enumerate() {
                        let ok = sel.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
                        if ok
                            && r.as_deref().is_some_and(|b| {
                                b.windows(needle.len())
                                    .any(|w| w.eq_ignore_ascii_case(needle))
                            })
                        {
                            exp[i / 64] |= 1u64 << (i % 64);
                        }
                    }
                    assert_eq!(bm, exp, "mode={expected_anchor:?} needle={needle:?}");
                }
            }
        }
    }
}
