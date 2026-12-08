//! ASCII case-insensitive bitmap filters (`eq`, `starts_with`, `ends_with`, `contains`).

use super::contains::FramedRows;
use super::prefix_suffix::{filter_ends_with_direct_symbol, filter_starts_with_direct_symbol};
use super::whole_dictionary::{broadcast_whole_dictionary_hits, filter_contains_whole_dictionary};
use crate::block::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::symbol::{SymbolStream, filter_contains_direct_symbol_ignore_ascii_case};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, set_bit};
use crate::util::bytes::{
    PreparedAsciiCiNeedle, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case,
};
use crate::util::scratch::with_query_scratch;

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
        if let Some(prefix_frame) = prefix {
            self.filter_eq_prefix::<true>(
                super::PrefixFramed {
                    prefix: prefix_frame,
                    row_out_offsets,
                    residuals,
                },
                needle,
                active_rows,
                output_bitmap,
            );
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
        if let Some(prefix_frame) = prefix {
            self.filter_starts_with_prefix::<true>(
                super::PrefixFramed {
                    prefix: prefix_frame,
                    row_out_offsets,
                    residuals,
                },
                prefix_needle,
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        match residuals {
            ResidualData::Empty => {
                // `prefix_needle` is non-empty here, so no empty row can start with it.
                return Ok(());
            }
            ResidualData::Symbol {
                symbol_table,
                token_offsets,
                payload,
            } => {
                filter_starts_with_direct_symbol::<true>(
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    row_out_offsets,
                    prefix_needle,
                    active_rows,
                    output_bitmap,
                );
                return Ok(());
            }
            _ => {}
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
            filter_ends_with_direct_symbol::<true>(
                SymbolStream::new(symbol_table, token_offsets, payload),
                row_out_offsets,
                suffix_needle,
                active_rows,
                output_bitmap,
            );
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
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                filter_contains_whole_dictionary::<true>(
                    anchors,
                    ids,
                    needle,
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
        let prepared_needle = PreparedAsciiCiNeedle::new(needle);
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
            if !symbol_table.might_contain_bytes_ignore_ascii_case(needle) {
                return Ok(());
            }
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
            super::eq::filter_eq_direct_symbol::<true>(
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
