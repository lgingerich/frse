//! ASCII case-insensitive bitmap filters (`eq`, `starts_with`, `ends_with`, `contains`).

use super::contains::FramedRows;
use super::patch_filter_exceptions;
use super::prefix_suffix::{filter_ends_with_direct_symbol, filter_starts_with_direct_symbol};
use super::whole_dictionary::{
    broadcast_whole_dictionary_hits, filter_contains_whole_dictionary,
    filter_id_eq_whole_dictionary,
};
use crate::block::{BlockData, FrseBlock, ResidualData, raw_row_span, row_len};
use crate::codecs::symbol::{SymbolStream, filter_contains_direct_symbol_ignore_ascii_case};
use crate::errors::RowError;
use crate::util::bitmap::{ActiveRows, set_bit};
use crate::util::bytes::{
    PreparedAsciiCiNeedle, ascii_ends_with_ignore_case, ascii_eq_ignore_case,
    ascii_starts_with_ignore_case,
};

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
                if needle.is_empty() {
                    if anchors.first_anchor_is_empty() {
                        filter_id_eq_whole_dictionary(ids, 0, active_rows, output_bitmap);
                    }
                    return Ok(());
                }
                broadcast_whole_dictionary_hits(
                    anchors.get(),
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
        self.filter_framed_rows(
            row_out_offsets,
            active_rows,
            output_bitmap,
            |len| len == needle_len,
            |decoded| ascii_eq_ignore_case(decoded, needle),
        );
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
                    anchors.get(),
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
            ResidualData::Radix(radix)
                if !radix.might_start_with_ignore_ascii_case(prefix_needle) =>
            {
                patch_filter_exceptions(radix.exceptions(), active_rows, output_bitmap, |raw| {
                    ascii_starts_with_ignore_case(raw, prefix_needle)
                });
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
                    anchors.get(),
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
        if prefix.is_none()
            && let ResidualData::Radix(radix) = residuals
            && !radix.might_end_with_ignore_ascii_case(suffix_needle)
        {
            patch_filter_exceptions(radix.exceptions(), active_rows, output_bitmap, |raw| {
                ascii_ends_with_ignore_case(raw, suffix_needle)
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
        let (prefix, row_out_offsets, residuals) = match &self.data {
            BlockData::WholeDictionary { anchors, ids, .. } => {
                filter_contains_whole_dictionary::<true>(
                    anchors.get(),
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
        if let Some(prefix_frame) = prefix {
            self.filter_contains_prefix(
                prefix_frame,
                FramedRows {
                    row_out_offsets,
                    residuals,
                },
                PreparedAsciiCiNeedle::new(needle),
                active_rows,
                output_bitmap,
            );
            return Ok(());
        }
        self.filter_contains_ignore_ascii_case_direct(
            row_out_offsets,
            residuals,
            needle,
            active_rows,
            output_bitmap,
        );
        Ok(())
    }

    fn filter_contains_ignore_ascii_case_direct(
        &self,
        row_out_offsets: &[u32],
        residuals: &ResidualData,
        needle: &[u8],
        active_rows: ActiveRows<'_>,
        output_bitmap: &mut [u64],
    ) {
        if let ResidualData::Radix(radix) = residuals
            && !radix.covers_ignore_ascii_case(needle)
        {
            if let Some(exceptions) = radix.exceptions() {
                let prepared_needle = PreparedAsciiCiNeedle::new(needle);
                patch_filter_exceptions(Some(exceptions), active_rows, output_bitmap, |raw| {
                    prepared_needle.contains(raw)
                });
            }
            return;
        }
        let prepared_needle = PreparedAsciiCiNeedle::new(needle);
        if let ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } = residuals
        {
            self.filter_contains_direct_symbol_or_sparse(
                (
                    SymbolStream::new(symbol_table, token_offsets, payload),
                    row_out_offsets,
                ),
                prepared_needle,
                active_rows,
                output_bitmap,
                filter_contains_direct_symbol_ignore_ascii_case,
            );
            return;
        }
        self.filter_predicate_rows(active_rows, needle.len(), output_bitmap, |row| {
            prepared_needle.contains(row)
        });
    }
}

/// `Direct` ASCII case-insensitive equality fast paths (`Symbol`, `Raw`, and `Radix` pruning). Returns `true` if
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
        ResidualData::Radix(radix) if !radix.might_eq_ignore_ascii_case(needle) => {
            patch_filter_exceptions(radix.exceptions(), active_rows, output_bitmap, |raw| {
                ascii_eq_ignore_case(raw, needle)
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
                    let mut f = block.filter();
                    if let Some(m) = sel {
                        f = f.with_selection_mask(m);
                    }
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

    fn verify_ascii_ci_all_ops(
        block: &crate::FrseBlock,
        rows: &[Option<Vec<u8>>],
        needles: &[&[u8]],
        masks: &[Option<&[u64]>],
    ) {
        let mut bm = Vec::new();
        let expect = |sel: Option<&[u64]>, pred: &dyn Fn(&[u8]) -> bool| -> Vec<u64> {
            let mut out = vec![0u64; rows.len().div_ceil(64)];
            for (i, r) in rows.iter().enumerate() {
                let ok = sel.is_none_or(|m| (m[i / 64] >> (i % 64)) & 1 != 0);
                if ok && r.as_deref().is_some_and(pred) {
                    out[i / 64] |= 1u64 << (i % 64);
                }
            }
            out
        };
        for &sel in masks {
            let mut f = block.filter();
            if let Some(m) = sel {
                f = f.with_selection_mask(m);
            }
            let ci = f.ignore_ascii_case();
            for &n in needles {
                ci.eq(n, &mut bm).unwrap();
                assert_eq!(
                    bm,
                    expect(sel, &|r| r.eq_ignore_ascii_case(n)),
                    "eq needle={n:?} sel={}",
                    sel.is_some()
                );
                ci.starts_with(n, &mut bm).unwrap();
                assert_eq!(
                    bm,
                    expect(sel, &|r| r.len() >= n.len()
                        && r[..n.len()].eq_ignore_ascii_case(n)),
                    "starts_with needle={n:?} sel={}",
                    sel.is_some()
                );
                ci.ends_with(n, &mut bm).unwrap();
                assert_eq!(
                    bm,
                    expect(sel, &|r| r.len() >= n.len()
                        && r[r.len() - n.len()..].eq_ignore_ascii_case(n)),
                    "ends_with needle={n:?} sel={}",
                    sel.is_some()
                );
                ci.contains(n, &mut bm).unwrap();
                assert_eq!(
                    bm,
                    expect(sel, &|r| n.is_empty()
                        || r.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))),
                    "contains needle={n:?} sel={}",
                    sel.is_some()
                );
            }
        }
    }

    fn encode_optional_rows(rows: &[Option<Vec<u8>>]) -> crate::FrseBlock {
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
        FrseCodec::default()
            .encode_with(
                EncodeInput::slices(&slices).with_validity(&val),
                EncodeOptions::new(),
            )
            .expect("encode")
    }

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    const TEST_MASK: [u64; 4] = [
        0xAAAA_5555_AAAA_5555,
        0x0F0F_F0F0_3333_CCCC,
        0x5555_AAAA_00FF_FF00,
        0xFFFF_0000_F0F0_0F0F,
    ];

    #[test]
    fn direct_nibble16_ascii_ci_pruning_and_exceptions() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let masks = [None, Some(TEST_MASK.as_slice())];
        for with_exceptions in [false, true] {
            let mut rng = 0x1111_2222_3333_4444u64;
            let mut hex_rows: Vec<Option<Vec<u8>>> = (0..256usize)
                .map(|i| {
                    if i % 23 == 0 {
                        return None;
                    }
                    let len = 18 + (xorshift(&mut rng) % 15) as usize;
                    let mut s: Vec<u8> = (0..len)
                        .map(|_| HEX[(xorshift(&mut rng) & 0xF) as usize])
                        .collect();
                    if i == 5 {
                        s = b"0123456789abcdef012345".to_vec();
                    }
                    Some(s)
                })
                .collect();
            if with_exceptions {
                hex_rows[10] = Some(b"xyz_exception_row".to_vec());
                hex_rows[42] = Some(b"prefix_XYZ_suffix".to_vec());
            }
            let hex_block = encode_optional_rows(&hex_rows);
            assert_eq!(hex_block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(hex_block.residual_mode(), crate::ResidualMode::Nibble16);
            verify_ascii_ci_all_ops(
                &hex_block,
                &hex_rows,
                &[
                    b"",
                    b"xyz",
                    b"XYZ",
                    b"XYZ_EXCEPTION_ROW",
                    b"SUFFIX",
                    b"ABCDEF",
                    b"0123456789ABCDEF012345",
                    b"012345",
                ],
                &masks,
            );
        }
    }

    #[test]
    fn direct_radix64_ascii_ci_pruning_and_exceptions() {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let masks = [None, Some(TEST_MASK.as_slice())];
        for with_exceptions in [false, true] {
            let mut rng = 0x5555_6666_7777_8888u64;
            let mut b64_rows: Vec<Option<Vec<u8>>> = (0..256usize)
                .map(|i| {
                    if i % 29 == 0 {
                        return None;
                    }
                    let len = 20 + (xorshift(&mut rng) % 17) as usize;
                    let mut s: Vec<u8> = (0..len)
                        .map(|_| B64[(xorshift(&mut rng) & 0x3F) as usize])
                        .collect();
                    if i == 7 {
                        s = b"AbCdEfGhIjKlMnOpQrStUv".to_vec();
                    }
                    Some(s)
                })
                .collect();
            if with_exceptions {
                b64_rows[12] = Some(b"!@#_xyz_exception".to_vec());
                b64_rows[77] = Some(b"tail_!@#".to_vec());
            }
            let b64_block = encode_optional_rows(&b64_rows);
            assert_eq!(b64_block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(b64_block.residual_mode(), crate::ResidualMode::Radix64);
            verify_ascii_ci_all_ops(
                &b64_block,
                &b64_rows,
                &[
                    b"",
                    b"!@#",
                    b"!@#_XYZ_EXCEPTION",
                    b"TAIL_!@#",
                    b"abcdefgh",
                    b"abcdefghijklmnopqrstuv",
                    b"qrstuv",
                ],
                &masks,
            );
        }
    }

    #[test]
    fn direct_skeleton_nibble16_ascii_ci_pruning_and_exceptions() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let masks = [None, Some(TEST_MASK.as_slice())];
        for with_exceptions in [false, true] {
            let mut rng = 0x9999_aaaa_bbbb_ccccu64;
            let mut uuid_rows: Vec<Option<Vec<u8>>> = (0..256usize)
                .map(|i| {
                    if i % 31 == 0 {
                        return None;
                    }
                    if i == 3 {
                        return Some(b"01234567-89ab-cdef-0123-456789abcdef".to_vec());
                    }
                    let mut s = [0u8; 36];
                    let mut pos = 0;
                    for _ in 0..32 {
                        if matches!(pos, 8 | 13 | 18 | 23) {
                            s[pos] = b'-';
                            pos += 1;
                        }
                        s[pos] = HEX[(xorshift(&mut rng) & 0xF) as usize];
                        pos += 1;
                    }
                    Some(s.to_vec())
                })
                .collect();
            if with_exceptions {
                uuid_rows[15] = Some(b"xyz".to_vec());
                uuid_rows[88] = Some(b"01234567-89ab-XYZ-short".to_vec());
                uuid_rows[129] = Some(b"01234567-89ab-cdef-0123-456789abcdef-extra-long".to_vec());
            }
            let uuid_block = encode_optional_rows(&uuid_rows);
            assert_eq!(uuid_block.anchor_mode(), AnchorMode::Direct);
            assert_eq!(
                uuid_block.residual_mode(),
                crate::ResidualMode::SkeletonNibble16
            );
            verify_ascii_ci_all_ops(
                &uuid_block,
                &uuid_rows,
                &[
                    b"",
                    b"xyz",
                    b"XYZ",
                    b"01234567-89AB-CDEF-0123-456789ABCDEF",
                    b"01234567-89AB",
                    b"456789ABCDEF",
                    b"89AB-CDEF",
                    b"01234567-89AB-CDEF-0123-456789ABCDEF-EXTRA-LONG",
                    b"short",
                    b"0123456789ab",
                ],
                &masks,
            );
        }
    }
}
