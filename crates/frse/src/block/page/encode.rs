//! Direct encode-to-wire (`FrseCodec::encode` / `FrseCodec::encode_with`) emitting the
//! 80-byte directory-indexed `FRSE` (`version = 1`) wire format directly into [`FrseBuf<Vec<u8>>`].

use std::sync::Arc;

use super::FrseBuf;
use crate::block::anchor_view::{
    build_front_coded16_groups, write_flat_anchors_from_offsets,
    write_front_coded_symbol16_anchors, write_front_coded16_from_groups, write_symbol_flat_anchors,
};
use crate::block::encode::anchor::{
    PrefixDictRowAnchors, PrefixDictionaryResiduals, SortedWholeDictionaryAnchors, Stride8Anchors,
    Stride8Residuals, deduplicate_whole_dictionary_rows, encode_prefix_dictionary_row_anchors,
    encode_stride8_prefix_anchors,
};
use crate::block::encode::residual::{
    FastResidual, ResidualFraming, SymbolChoice, encode_fast_residual,
    encode_symbol_or_radix64_or_raw, select_symbol_table,
};
use crate::block::encode::select::{
    AnchorChoice, FramedChoice, TrainedSymbol, WholeDictionaryCandidate, collect_anchor_sample,
    select_anchor_mode,
};
use crate::block::encode::{OwnedRowSource, collect_row_offsets, effective_block_config};
use crate::block::layout::{
    BlockHeader, FLAG_ALL_ASCII, FLAG_ALL_NULL, FLAG_ANCHOR_FRONT_CODED, FLAG_ANCHOR_SYMBOL,
    FLAG_HAS_CHECKSUM, FLAG_HAS_EXCEPTIONS, FLAG_HAS_NULLS, SLOT_ANCHOR_TABLE, SLOT_AUX_IDS,
    SLOT_EXCEPTIONS, SLOT_RADIX_META, SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_SYMBOL_TABLE,
    SLOT_VALIDITY, ValidatedLayout, WireBlockBuilder,
};
use crate::block::{
    AnchorMode, EncodeInput, EncodeSource, FrseCodec, PackedResidual, RadixResidual, ResidualData,
    ResidualMode, SkeletonResidual,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::SymbolEncoder;
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::indexed_packed::{write_indexed_packed_u32, write_indexed_packed_u32_lens};
use crate::util::input::{FlatRows, OffsetSlice, RowSource, SliceRows, ViewRows};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

impl FrseCodec {
    /// Encode a non-nullable slice of string rows using this codec's configuration into a
    /// zero-copy [`FrseBuf<Vec<u8>>`].
    ///
    /// For nullable inputs, flat-buffer offset arrays, or 16-byte German-string views, use
    /// [`Self::encode_with`].
    ///
    /// # Errors
    /// Returns [`FrseError::LimitExceeded`] if `rows.len()` exceeds
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or valid uncompressed bytes exceed
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode(&self, rows: &[&[u8]]) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        self.encode_with(EncodeInput::slices(rows))
    }

    /// Encode `input` (slices, flat offset buffer, or 16-byte German-string views, with optional
    /// SQL `NULL` validity bitmap) directly into a zero-copy [`FrseBuf<Vec<u8>>`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets are negative, non-monotonic, or out of
    /// bounds of `data`, if any valid out-of-line view references an out-of-bounds buffer or range,
    /// or if `validity` is shorter than `ceil(row_count / 8)` bytes; returns
    /// [`FrseError::LimitExceeded`] if block dimensions exceed
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode_with(&self, input: EncodeInput<'_>) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        match input.source {
            EncodeSource::Slices(rows) => {
                let rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                encode_with_validity_policy(rows_source, &self.config)
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    encode_with_validity_policy(rows_source, &self.config)
                }
                OffsetSlice::U32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    encode_with_validity_policy(rows_source, &self.config)
                }
                OffsetSlice::I64(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    encode_with_validity_policy(rows_source, &self.config)
                }
            },
            EncodeSource::Views { views, buffers } => {
                let rows_source =
                    ViewRows::new_at(views, buffers, input.validity, input.validity_bit_offset)?;
                encode_with_validity_policy(rows_source, &self.config)
            }
        }
    }
}

/// Adapter that materializes `NULL` rows as empty slices (`&[]`) and omits `[0] VALIDITY` from
/// the wire block when [`CodecConfig::store_validity`] is `false`.
struct ExternalValidityRows<R>(R);

impl<'a, R: RowSource<'a>> RowSource<'a> for ExternalValidityRows<R> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn has_nulls(&self) -> bool {
        false
    }

    #[inline(always)]
    fn null_count(&self) -> usize {
        0
    }

    #[inline(always)]
    fn row(&self, index: usize) -> &'a [u8] {
        self.0.row(index)
    }

    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
        Some(self.0.row(index))
    }

    #[inline]
    fn collect_row_offsets(&self) -> (Vec<u32>, usize) {
        self.0.collect_row_offsets()
    }

    #[inline]
    fn all_ascii(&self) -> bool {
        self.0.all_ascii()
    }
}

impl<'a, R: OwnedRowSource<'a>> OwnedRowSource<'a> for ExternalValidityRows<R> {
    #[inline(always)]
    fn into_validity(self) -> (Option<Vec<u8>>, u32) {
        (None, 0)
    }
}

fn encode_with_validity_policy<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    if !config.store_validity() && rows.has_nulls() {
        encode_source_to_buf(ExternalValidityRows(rows), config)
    } else {
        encode_source_to_buf(rows, config)
    }
}

fn encode_source_to_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let row_count = rows.len();
    if rows.null_count() == row_count {
        return finish_zero_payload_buf(rows, config.checksum());
    }

    let sample = collect_anchor_sample(&rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let (rows, choice) = match select_anchor_mode(
        &sample,
        &effective_config,
        WholeDictionaryCandidate::Included,
    ) {
        AnchorChoice::WholeDictionary { fallback } => {
            match encode_whole_dictionary_buf(rows, &effective_config) {
                Ok(buf) => return buf,
                Err(rows) => {
                    let framed = match fallback {
                        Some(framed) => framed,
                        None => match select_anchor_mode(
                            &sample,
                            &effective_config,
                            WholeDictionaryCandidate::Excluded,
                        ) {
                            AnchorChoice::Framed(framed) => framed,
                            AnchorChoice::WholeDictionary { .. } => {
                                unreachable!("WholeDictionary disabled on fallback selection")
                            }
                        },
                    };
                    (rows, framed)
                }
            }
        }
        AnchorChoice::Framed(framed) => (rows, framed),
    };

    match choice {
        FramedChoice::Stride8Prefix(trained_symbol) => {
            encode_stride8_prefix_buf(rows, &effective_config, trained_symbol)
        }
        FramedChoice::PrefixDictionary {
            prefixes,
            trained_symbol,
        } => encode_prefix_dictionary_buf(rows, &prefixes, &effective_config, trained_symbol),
        FramedChoice::Direct(trained_symbol) => {
            encode_direct_buf(rows, Some(&sample.radix), &effective_config, trained_symbol)
        }
    }
}

fn finish_zero_payload_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    has_checksum: bool,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let row_count = rows.len();
    let (validity, null_count) = rows.into_validity();
    let all_null = row_count > 0 && null_count as usize == row_count;
    let has_nulls = null_count > 0;
    let mut flags = FLAG_ALL_ASCII;
    if has_nulls {
        flags |= FLAG_HAS_NULLS;
    }
    if all_null {
        flags |= FLAG_ALL_NULL;
    }
    if has_checksum {
        flags |= FLAG_HAS_CHECKSUM;
    }
    let mut builder = WireBlockBuilder::new(96);
    if has_nulls
        && !all_null
        && let Some(bitmap) = validity.as_deref()
    {
        builder.push_section(SLOT_VALIDITY, bitmap)?;
    }
    if row_count > 0 {
        let mut row_lens_wire = Vec::with_capacity(5);
        let row_out_offsets = vec![0u32; row_count + 1];
        write_indexed_packed_u32_lens(&row_out_offsets, &mut row_lens_wire);
        builder.push_section(SLOT_ROW_LENS, &row_lens_wire)?;
    }
    let header = BlockHeader::new(
        AnchorMode::Direct,
        ResidualMode::Empty,
        flags,
        narrow(row_count),
        0,
    );
    finish_buf(builder, header)
}

fn encode_whole_dictionary_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
) -> Result<Result<FrseBuf<Vec<u8>>, FrseError>, R> {
    let row_count = rows.len();
    let Some(dedup) = deduplicate_whole_dictionary_rows(&rows) else {
        return Err(rows);
    };
    if dedup.total_raw == 0 {
        return Ok(finish_zero_payload_buf(rows, config.checksum()));
    }
    let SortedWholeDictionaryAnchors {
        anchor_data,
        anchor_offsets,
        ids,
        total_raw,
    } = dedup.sort_and_materialize();
    let distinct = anchor_offsets.len() - 1;
    let Some(mini_ids) = MiniBlockIds::encode(&ids, distinct) else {
        return Err(rows);
    };
    drop(ids);

    let all_ascii = rows.all_ascii();
    let (validity, null_count) = rows.into_validity();
    let mut flags = base_flags(null_count, row_count, all_ascii, config.checksum());

    let (anchor_flags, anchor_wire, sym_table_wire) =
        select_whole_dict_anchor_wire(&anchor_offsets, &anchor_data, config);
    flags |= anchor_flags;
    let mut ids_wire = Vec::new();
    mini_ids.write_indexed_wire(&mut ids_wire);

    let sym_len = sym_table_wire.as_ref().map_or(0, Vec::len);
    let mut builder = WireBlockBuilder::new(96 + sym_len + anchor_wire.len() + ids_wire.len());
    if let Some(bitmap) = validity.as_deref()
        && null_count > 0
        && (null_count as usize) < row_count
        && let Err(err) = builder.push_section(SLOT_VALIDITY, bitmap)
    {
        return Ok(Err(err));
    }
    if let Some(sym_wire) = sym_table_wire.as_deref()
        && let Err(err) = builder.push_section(SLOT_SYMBOL_TABLE, sym_wire)
    {
        return Ok(Err(err));
    }
    if let Err(err) = builder.push_section(SLOT_ANCHOR_TABLE, &anchor_wire) {
        return Ok(Err(err));
    }
    if let Err(err) = builder.push_section(SLOT_AUX_IDS, &ids_wire) {
        return Ok(Err(err));
    }
    let header = BlockHeader::new(
        AnchorMode::WholeDictionary,
        ResidualMode::Empty,
        flags,
        narrow(row_count),
        total_raw,
    );
    Ok(finish_buf(builder, header))
}

const COMPACT_ANCHOR_MIN_BYTES: usize = 512;
const COMPACT_WHOLE_DICT_MIN_ENTRIES: usize = 16;

fn select_whole_dict_symbol_candidate(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    fc_group_offsets: &[u32],
    fc_payload: &[u8],
    config: &CodecConfig,
) -> Option<(u16, Vec<u8>, Vec<u8>, usize)> {
    let distinct = anchor_offsets.len() - 1;
    let empty: &[&[u8]] = &[];
    let mut best: Option<(u16, Vec<u8>, Vec<u8>, usize)> = None;

    if let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0) {
        let choice = select_symbol_table(&flat_rows, &empty, config);
        if !choice.encoder().is_empty() {
            let mut tok_offsets = Vec::with_capacity(distinct + 1);
            let mut sym_stream = Vec::new();
            choice
                .encoder()
                .encode_rows_uniform(&flat_rows, &mut tok_offsets, &mut sym_stream);
            let mut sym_table_wire = Vec::new();
            choice.symbol_table().write_wire(&mut sym_table_wire);
            let mut sym_flat_wire = Vec::new();
            write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_flat_wire);
            let total = sym_flat_wire.len() + config.amortize_fixed_bytes(sym_table_wire.len());
            best = Some((FLAG_ANCHOR_SYMBOL, sym_flat_wire, sym_table_wire, total));
        }
    }

    if let Ok(fc_rows) = FlatRows::new_at(fc_payload, fc_group_offsets, None, 0) {
        let fc_choice = select_symbol_table(&fc_rows, &empty, config);
        if !fc_choice.encoder().is_empty() {
            let mut fc_tok_offsets = Vec::with_capacity(fc_group_offsets.len());
            let mut fc_sym_stream = Vec::new();
            fc_choice.encoder().encode_rows_uniform(
                &fc_rows,
                &mut fc_tok_offsets,
                &mut fc_sym_stream,
            );
            let mut fc_sym_table_wire = Vec::new();
            fc_choice.symbol_table().write_wire(&mut fc_sym_table_wire);
            let mut fc_sym_wire = Vec::new();
            write_front_coded_symbol16_anchors(
                narrow(distinct),
                narrow(anchor_data.len()),
                fc_group_offsets,
                &fc_tok_offsets,
                &fc_sym_stream,
                &mut fc_sym_wire,
            );
            let total = fc_sym_wire.len() + config.amortize_fixed_bytes(fc_sym_table_wire.len());
            // Require FrontCodedSymbol16 to save at least 10% over SymbolFlat to justify
            // two-stage front-code splicing overhead when SymbolFlat is within 10%.
            if best.as_ref().is_none_or(|b| total * 100 <= b.3 * 90) {
                best = Some((
                    FLAG_ANCHOR_FRONT_CODED | FLAG_ANCHOR_SYMBOL,
                    fc_sym_wire,
                    fc_sym_table_wire,
                    total,
                ));
            }
        }
    }
    best
}

fn select_whole_dict_anchor_wire(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    config: &CodecConfig,
) -> (u16, Vec<u8>, Option<Vec<u8>>) {
    let distinct = anchor_offsets.len() - 1;
    let flat_size = 4 + anchor_offsets.len() * 4 + anchor_data.len();

    if anchor_data.len() < COMPACT_ANCHOR_MIN_BYTES || distinct < COMPACT_WHOLE_DICT_MIN_ENTRIES {
        let mut flat_wire = Vec::with_capacity(flat_size);
        write_flat_anchors_from_offsets(anchor_offsets, anchor_data, &mut flat_wire);
        return (0, flat_wire, None);
    }

    let (fc_group_offsets, fc_payload) = build_front_coded16_groups(anchor_offsets, anchor_data);
    let fc_size = 4 + fc_group_offsets.len() * 4 + fc_payload.len();
    let fc_qualifies = fc_size * 100 <= flat_size * 88;
    let best_sym = select_whole_dict_symbol_candidate(
        anchor_offsets,
        anchor_data,
        &fc_group_offsets,
        &fc_payload,
        config,
    );

    if fc_qualifies {
        if let Some((sym_flags, sym_wire, sym_table_wire, sym_total)) = best_sym
            && sym_total * 100 <= fc_size * 92
        {
            return (sym_flags, sym_wire, Some(sym_table_wire));
        }
        let mut fc_wire = Vec::with_capacity(fc_size);
        write_front_coded16_from_groups(
            narrow(distinct),
            &fc_group_offsets,
            &fc_payload,
            &mut fc_wire,
        );
        return (FLAG_ANCHOR_FRONT_CODED, fc_wire, None);
    }

    if let Some((sym_flags, sym_wire, sym_table_wire, sym_total)) = best_sym
        && sym_total * 100 <= flat_size * 88
    {
        return (sym_flags, sym_wire, Some(sym_table_wire));
    }

    let mut flat_wire = Vec::with_capacity(flat_size);
    write_flat_anchors_from_offsets(anchor_offsets, anchor_data, &mut flat_wire);
    (0, flat_wire, None)
}

fn select_stride8_anchor_wire(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    residuals: &ResidualData,
    config: &CodecConfig,
) -> (u16, Vec<u8>, Option<Vec<u8>>) {
    let flat_size = 4 + anchor_offsets.len() * 4 + anchor_data.len();
    if anchor_data.len() >= COMPACT_ANCHOR_MIN_BYTES
        && let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0)
    {
        match residuals {
            ResidualData::Symbol { symbol_table, .. } => {
                let encoder = SymbolEncoder::from_symbol_table(Arc::clone(symbol_table));
                if !encoder.is_empty() && encoder.covers_all_bytes(anchor_data) {
                    let mut tok_offsets = Vec::with_capacity(anchor_offsets.len());
                    let mut sym_stream = Vec::new();
                    encoder.encode_rows_uniform(&flat_rows, &mut tok_offsets, &mut sym_stream);
                    let mut sym_wire = Vec::new();
                    write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_wire);
                    if sym_wire.len() * 100 <= flat_size * 88 {
                        // Symbol table is shared with ResidualData::Symbol (do not emit twice).
                        return (FLAG_ANCHOR_SYMBOL, sym_wire, None);
                    }
                }
            }
            _ => {
                let empty: &[&[u8]] = &[];
                let choice = select_symbol_table(&flat_rows, &empty, config);
                if !choice.encoder().is_empty() {
                    let mut tok_offsets = Vec::with_capacity(anchor_offsets.len());
                    let mut sym_stream = Vec::new();
                    choice.encoder().encode_rows_uniform(
                        &flat_rows,
                        &mut tok_offsets,
                        &mut sym_stream,
                    );
                    let mut sym_table_wire = Vec::new();
                    choice.symbol_table().write_wire(&mut sym_table_wire);
                    let mut sym_wire = Vec::new();
                    write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_wire);
                    let total = sym_wire.len() + config.amortize_fixed_bytes(sym_table_wire.len());
                    if total * 100 <= flat_size * 88 {
                        return (FLAG_ANCHOR_SYMBOL, sym_wire, Some(sym_table_wire));
                    }
                }
            }
        }
    }
    let mut flat_wire = Vec::with_capacity(flat_size);
    write_flat_anchors_from_offsets(anchor_offsets, anchor_data, &mut flat_wire);
    (0, flat_wire, None)
}

fn encode_stride8_prefix_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let Stride8Anchors {
        anchors,
        prefix_lens,
        row_out_offsets,
        total_raw_bytes,
        total_residual_bytes,
    } = encode_stride8_prefix_anchors(&rows);

    let residual_view = Stride8Residuals {
        rows: &rows,
        prefix_lens: &prefix_lens,
    };
    let anchor_rows = (anchors.data.len() >= COMPACT_ANCHOR_MIN_BYTES)
        .then(|| FlatRows::new_at(&anchors.data, &anchors.byte_offsets, None, 0).ok())
        .flatten();
    let trained_symbol = trained_symbol
        .filter(|(_, enc)| anchor_rows.is_none() || enc.covers_all_bytes(&anchors.data));
    let residuals = if let Some(ref anchor_src) = anchor_rows {
        encode_framed_residuals(
            &residual_view,
            anchor_src,
            None,
            u64_to_usize(total_residual_bytes),
            config,
            trained_symbol,
            ResidualFraming::Prefixed,
        )
    } else {
        let empty: &[&[u8]] = &[];
        encode_framed_residuals(
            &residual_view,
            &empty,
            None,
            u64_to_usize(total_residual_bytes),
            config,
            trained_symbol,
            ResidualFraming::Prefixed,
        )
    };

    let (anchor_flags, anchor_wire, anchor_sym_table_wire) =
        select_stride8_anchor_wire(&anchors.byte_offsets, &anchors.data, &residuals, config);
    let prefix_lens_u32: Vec<u32> = prefix_lens.iter().map(|&v| u32::from(v)).collect();
    let mut prefix_lens_wire = Vec::new();
    write_indexed_packed_u32(&prefix_lens_u32, &mut prefix_lens_wire);

    emit_framed_buf(
        rows,
        AnchorMode::Stride8Prefix,
        anchor_flags,
        anchor_sym_table_wire.as_deref(),
        Some((&anchor_wire, &prefix_lens_wire)),
        &row_out_offsets,
        total_raw_bytes,
        u64_to_usize(total_residual_bytes),
        &residuals,
        config.checksum(),
    )
}

fn encode_prefix_dictionary_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    sorted_prefixes: &[&[u8]],
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let anchor_bytes_total: usize = sorted_prefixes.iter().map(|p| p.len()).sum();
    let mut anchor_data = Vec::with_capacity(anchor_bytes_total);
    let mut anchor_offsets = Vec::with_capacity(sorted_prefixes.len() + 2);
    anchor_offsets.push(0u32);
    anchor_offsets.push(0u32);
    for &prefix in sorted_prefixes {
        anchor_data.extend_from_slice(prefix);
        anchor_offsets.push(narrow(anchor_data.len()));
    }

    let PrefixDictRowAnchors {
        row_anchors,
        row_out_offsets,
        total_raw_bytes,
        total_residual_bytes,
    } = encode_prefix_dictionary_row_anchors(&rows, sorted_prefixes);

    let residual_view = PrefixDictionaryResiduals {
        rows: &rows,
        row_anchors: &row_anchors,
        anchor_offsets: &anchor_offsets,
    };
    let empty: &[&[u8]] = &[];
    let residuals = encode_framed_residuals(
        &residual_view,
        &empty,
        None,
        total_residual_bytes,
        config,
        trained_symbol,
        ResidualFraming::Prefixed,
    );

    let mut anchor_wire = Vec::with_capacity(4 + anchor_offsets.len() * 4 + anchor_data.len());
    write_flat_anchors_from_offsets(&anchor_offsets, &anchor_data, &mut anchor_wire);

    emit_framed_buf(
        rows,
        AnchorMode::PrefixDictionary,
        0,
        None,
        Some((&anchor_wire, &row_anchors)),
        &row_out_offsets,
        total_raw_bytes,
        total_residual_bytes,
        &residuals,
        config.checksum(),
    )
}

fn encode_direct_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    sample: Option<&RadixSample<'_>>,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
    if total_raw_bytes == 0 {
        return finish_zero_payload_buf(rows, config.checksum());
    }
    let empty: &[&[u8]] = &[];
    let residuals = encode_framed_residuals(
        &rows,
        &empty,
        sample,
        total_raw_bytes,
        config,
        trained_symbol,
        ResidualFraming::Direct,
    );
    emit_framed_buf(
        rows,
        AnchorMode::Direct,
        0,
        None,
        None,
        &row_out_offsets,
        total_raw_bytes,
        total_raw_bytes,
        &residuals,
        config.checksum(),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Stage 2 residual encoder sharing sample, extra anchors, and config"
)]
fn encode_framed_residuals<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    sample: Option<&RadixSample<'_>>,
    total_residual_bytes: usize,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    framing: ResidualFraming,
) -> ResidualData {
    if total_residual_bytes == 0 {
        return ResidualData::Empty;
    }
    let deferred_radix64 = if config.allow_radix() {
        match encode_fast_residual(residuals, sample, total_residual_bytes) {
            FastResidual::Encoded(res) => return res,
            FastResidual::Deferred(candidate) => candidate,
        }
    } else {
        None
    };
    let choice = match trained_symbol {
        Some((table, encoder)) => SymbolChoice::Trained(table, encoder),
        None => select_symbol_table(residuals, extra, config),
    };
    encode_symbol_or_radix64_or_raw(
        residuals,
        total_residual_bytes,
        &choice,
        deferred_radix64,
        framing,
        config,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-to-wire framed emitter"
)]
fn emit_framed_buf<'a, R: OwnedRowSource<'a>>(
    rows: R,
    anchor_mode: AnchorMode,
    anchor_flags: u16,
    anchor_sym_table_wire: Option<&[u8]>,
    prefix_sections: Option<(&[u8], &[u8])>,
    row_out_offsets: &[u32],
    total_raw_bytes: usize,
    total_residual_bytes: usize,
    residuals: &ResidualData,
    has_checksum: bool,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let row_count = rows.len();
    let all_ascii = rows.all_ascii();
    let (validity, null_count) = rows.into_validity();
    let mut flags = base_flags(null_count, row_count, all_ascii, has_checksum) | anchor_flags;

    let residual_mode = match residuals {
        ResidualData::Empty => ResidualMode::Empty,
        ResidualData::Raw { .. } => ResidualMode::Raw,
        ResidualData::Symbol { .. } => ResidualMode::Symbol,
        ResidualData::Radix(radix) => {
            if radix.exceptions().is_some() {
                flags |= FLAG_HAS_EXCEPTIONS;
            }
            radix.mode()
        }
    };

    let mut builder = WireBlockBuilder::new(
        128 + total_residual_bytes + anchor_sym_table_wire.map_or(0, <[u8]>::len),
    );
    if let Some(bitmap) = validity.as_deref()
        && null_count > 0
        && (null_count as usize) < row_count
    {
        builder.push_section(SLOT_VALIDITY, bitmap)?;
    }

    if let Some(sym_wire) = anchor_sym_table_wire {
        builder.push_section(SLOT_SYMBOL_TABLE, sym_wire)?;
    }

    if let Some((anchors_wire, aux_wire)) = prefix_sections {
        builder.push_section(SLOT_ANCHOR_TABLE, anchors_wire)?;
        builder.push_section(SLOT_AUX_IDS, aux_wire)?;
    }

    if row_count > 0 {
        let mut row_lens_wire = Vec::new();
        write_indexed_packed_u32_lens(row_out_offsets, &mut row_lens_wire);
        builder.push_section(SLOT_ROW_LENS, &row_lens_wire)?;
    }

    match residuals {
        ResidualData::Empty => {}
        ResidualData::Raw {
            byte_offsets,
            payload,
        } => emit_raw_section(
            &mut builder,
            anchor_mode,
            byte_offsets.as_deref(),
            payload,
            row_count,
            total_residual_bytes,
        )?,
        ResidualData::Symbol {
            symbol_table,
            token_offsets,
            payload,
        } => emit_symbol_sections(&mut builder, symbol_table, token_offsets, payload)?,
        ResidualData::Radix(radix) => emit_radix_sections(&mut builder, radix, row_count)?,
    }

    let header = BlockHeader::new(
        anchor_mode,
        residual_mode,
        flags,
        narrow(row_count),
        narrow(total_raw_bytes),
    );
    finish_buf(builder, header)
}

fn emit_symbol_sections(
    builder: &mut WireBlockBuilder,
    symbol_table: &crate::codecs::symbol::SymbolTable,
    token_offsets: &[u32],
    payload: &[u8],
) -> Result<(), FrseError> {
    let mut sym_wire = Vec::new();
    symbol_table.write_wire(&mut sym_wire);
    builder.push_section(SLOT_SYMBOL_TABLE, &sym_wire)?;

    let mut tok_wire = Vec::new();
    write_indexed_packed_u32_lens(token_offsets, &mut tok_wire);
    let total_tokens = *token_offsets.last().unwrap_or(&0) as usize;
    let stream_bytes = symbol_table.payload_byte_len(total_tokens);
    let mut res_wire = Vec::with_capacity(4 + tok_wire.len() + stream_bytes);
    res_wire.extend_from_slice(&narrow::<u32, _>(tok_wire.len()).to_le_bytes());
    res_wire.extend_from_slice(&tok_wire);
    res_wire.extend_from_slice(&payload[..stream_bytes]);
    builder.push_section(SLOT_RESIDUALS, &res_wire)
}

fn emit_raw_section(
    builder: &mut WireBlockBuilder,
    anchor_mode: AnchorMode,
    byte_offsets: Option<&[u32]>,
    payload: &[u8],
    row_count: usize,
    total_residual_bytes: usize,
) -> Result<(), FrseError> {
    if anchor_mode == AnchorMode::PrefixDictionary {
        let offs = byte_offsets.expect("PrefixDictionary Raw always carries row byte_offsets");
        let group_count = row_count.div_ceil(PACKED_GROUP_SIZE);
        let mut res_wire =
            Vec::with_capacity(group_count * size_of::<u32>() + total_residual_bytes);
        for g in 0..group_count {
            res_wire.extend_from_slice(&offs[g * PACKED_GROUP_SIZE].to_le_bytes());
        }
        res_wire.extend_from_slice(&payload[..total_residual_bytes]);
        builder.push_section(SLOT_RESIDUALS, &res_wire)
    } else {
        builder.push_section(SLOT_RESIDUALS, &payload[..total_residual_bytes])
    }
}

fn emit_radix_sections(
    builder: &mut WireBlockBuilder,
    radix: &RadixResidual,
    row_count: usize,
) -> Result<(), FrseError> {
    let mut meta_wire = Vec::new();
    let mut exc_wire = Vec::new();
    let group_count = row_count.div_ceil(PACKED_GROUP_SIZE);
    let mut res_wire = Vec::new();
    match radix {
        RadixResidual::Nibble16(PackedResidual {
            alphabet,
            byte_offsets,
            payload,
            exceptions,
        }) => {
            alphabet.write_wire(&mut meta_wire);
            if let Some(ex) = exceptions {
                ex.write_wire(&mut exc_wire);
            }
            push_radix_payload(byte_offsets, payload, row_count, group_count, &mut res_wire);
        }
        RadixResidual::Radix64(PackedResidual {
            alphabet,
            byte_offsets,
            payload,
            exceptions,
        }) => {
            alphabet.write_wire(&mut meta_wire);
            if let Some(ex) = exceptions {
                ex.write_wire(&mut exc_wire);
            }
            push_radix_payload(byte_offsets, payload, row_count, group_count, &mut res_wire);
        }
        RadixResidual::SkeletonNibble16(SkeletonResidual {
            alphabet,
            skeleton,
            byte_offsets,
            payload,
            exceptions,
        }) => {
            alphabet.write_wire(&mut meta_wire);
            skeleton.write_wire(&mut meta_wire);
            if let Some(ex) = exceptions {
                ex.write_wire(&mut exc_wire);
            }
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            let wire_len = match byte_offsets {
                Some(offs) => offs[row_count] as usize,
                None => row_count * per_row,
            };
            res_wire.reserve(group_count * 4 + wire_len);
            for g in 0..group_count {
                let off = match byte_offsets {
                    Some(offs) => offs[g * PACKED_GROUP_SIZE],
                    None => narrow(g * PACKED_GROUP_SIZE * per_row),
                };
                res_wire.extend_from_slice(&off.to_le_bytes());
            }
            res_wire.extend_from_slice(&payload[..wire_len]);
        }
    }
    builder.push_section(SLOT_RADIX_META, &meta_wire)?;
    if !exc_wire.is_empty() {
        builder.push_section(SLOT_EXCEPTIONS, &exc_wire)?;
    }
    builder.push_section(SLOT_RESIDUALS, &res_wire)
}

fn push_radix_payload(
    byte_offsets: &[u32],
    payload: &[u8],
    row_count: usize,
    group_count: usize,
    res_wire: &mut Vec<u8>,
) {
    let wire_len = byte_offsets[row_count] as usize;
    res_wire.reserve(group_count * 4 + wire_len);
    for g in 0..group_count {
        res_wire.extend_from_slice(&byte_offsets[g * PACKED_GROUP_SIZE].to_le_bytes());
    }
    res_wire.extend_from_slice(&payload[..wire_len]);
}

#[inline]
fn base_flags(null_count: u32, row_count: usize, all_ascii: bool, has_checksum: bool) -> u16 {
    let mut flags = 0u16;
    if null_count > 0 {
        flags |= FLAG_HAS_NULLS;
        if null_count as usize == row_count {
            flags |= FLAG_ALL_NULL;
        }
    }
    if all_ascii {
        flags |= FLAG_ALL_ASCII;
    }
    if has_checksum {
        flags |= FLAG_HAS_CHECKSUM;
    }
    flags
}

fn finish_buf(
    builder: WireBlockBuilder,
    header: BlockHeader,
) -> Result<FrseBuf<Vec<u8>>, FrseError> {
    let wire = builder.finish(header)?;
    let layout = ValidatedLayout::parse(&wire)?;
    Ok(FrseBuf::from_validated(wire, layout))
}
