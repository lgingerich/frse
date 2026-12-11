//! Direct encode-to-wire ([`FrseEncoder`], [`FrseCodec::encode`], [`FrseCodec::encode_with`])
//! emitting the 80-byte directory-indexed `FRSE` (`version = 1`) wire format directly into
//! [`FrseBuf<Vec<u8>>`] or a caller-owned `Vec<u8>`.

use std::sync::Arc;

use super::{FrseBuf, FrsePage};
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
    FastResidual, ResidualFraming, encode_fast_residual, encode_symbol_or_radix64_or_raw,
    select_symbol_table,
};
use crate::block::encode::select::{
    AnchorChoice, FramedChoice, ModeEstimate, TrainedSymbol, WholeDictionaryCandidate,
    collect_anchor_sample, estimate_anchor_mode, select_anchor_mode,
};
use crate::block::encode::{
    COMPACT_ANCHOR_MIN_BYTES, OwnedRowSource, collect_row_offsets, effective_block_config,
};
use crate::block::layout::{
    BlockHeader, CHECKSUM_BYTES, FLAG_ALL_ASCII, FLAG_ALL_NULL, FLAG_ANCHOR_FRONT_CODED,
    FLAG_ANCHOR_SYMBOL, FLAG_HAS_CHECKSUM, FLAG_HAS_EXCEPTIONS, FLAG_HAS_NULLS,
    HEADER_AND_DIR_BYTES, SLOT_ANCHOR_TABLE, SLOT_AUX_IDS, SLOT_EXCEPTIONS, SLOT_RADIX_META,
    SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_SYMBOL_TABLE, SLOT_VALIDITY, ValidatedLayout,
    WireBlockBuilder,
};
use crate::block::wire_cost;
use crate::block::{
    AnchorMode, EncodeInput, EncodeSource, FrseCodec, PackedResidual, RadixResidual, ResidualData,
    ResidualMode, SkeletonResidual,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::{EncodeScratch, SymbolEncoder};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::indexed_packed::{write_indexed_packed_u32, write_indexed_packed_u32_lens};
use crate::util::input::{FlatRows, OffsetSlice, RowSource, SliceRows, ViewRows};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, shrink_if_oversized, u64_to_usize};

/// Estimated wire size and winning stage modes returned by [`FrseEncoder::estimate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizeEstimate {
    estimated_bytes: u64,
    anchor_mode: AnchorMode,
    residual_mode: ResidualMode,
}

impl SizeEstimate {
    /// Estimated total serialized wire size in bytes (including header, directory, optional
    /// validity bitmap, and optional trailing checksum).
    #[inline]
    #[must_use]
    pub const fn estimated_bytes(&self) -> u64 {
        self.estimated_bytes
    }

    /// Winning Stage 1 anchor framing mode selected by the planner.
    #[inline]
    #[must_use]
    pub const fn anchor_mode(&self) -> AnchorMode {
        self.anchor_mode
    }

    /// Winning Stage 2 residual coding mode selected by the planner.
    #[inline]
    #[must_use]
    pub const fn residual_mode(&self) -> ResidualMode {
        self.residual_mode
    }
}

/// Reusable stateful FRSE page encoder owning [`CodecConfig`] and internal training/encoding
/// scratch buffers with zero hidden thread-local storage.
///
/// Reuse a single `FrseEncoder` across pages on a worker thread to amortize symbol-trainer
/// workspace allocation, and use [`Self::encode_into`] to reuse a caller-owned output `Vec<u8>`.
///
/// ```
/// use frse::{EncodeInput, FrseEncoder};
///
/// let mut encoder = FrseEncoder::new();
/// let rows = [b"alpha".as_slice(), b"beta"];
/// let mut wire = Vec::new();
/// let page = encoder.encode_into(EncodeInput::slices(&rows), &mut wire)?;
/// assert_eq!(page.row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Default)]
pub struct FrseEncoder {
    config: CodecConfig,
    scratch: EncodeScratch,
}

impl FrseEncoder {
    /// Create a reusable encoder with default [`CodecConfig`].
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a reusable encoder with explicit [`CodecConfig`].
    #[inline]
    #[must_use]
    pub fn with_config(config: CodecConfig) -> Self {
        Self {
            config,
            scratch: EncodeScratch::default(),
        }
    }

    /// Return the active [`CodecConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> CodecConfig {
        self.config
    }

    /// Encode `input` directly into a newly owned, right-sized [`FrseBuf<Vec<u8>>`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode(&mut self, input: EncodeInput<'_>) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        let mut wire = Vec::new();
        self.encode_into_vec(input, &mut wire)?;
        shrink_if_oversized(&mut wire);
        let layout = ValidatedLayout::parse(&wire)?;
        Ok(FrseBuf::from_validated(wire, layout))
    }

    /// Clear `out`, encode `input` directly into `out` without shrinking `out`'s existing
    /// capacity, and return a zero-copy [`FrsePage`] borrowing `out`.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode_into<'a>(
        &mut self,
        input: EncodeInput<'_>,
        out: &'a mut Vec<u8>,
    ) -> Result<FrsePage<'a>, FrseError> {
        self.encode_into_vec(input, out)?;
        let layout = ValidatedLayout::parse(out)?;
        Ok(FrsePage {
            bytes: out.as_slice(),
            layout,
        })
    }

    /// Estimate the compressed wire size and winning modes for `input` by running `Inspect + Plan`
    /// on the full array without emitting payloads.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn estimate(&mut self, input: EncodeInput<'_>) -> Result<SizeEstimate, FrseError> {
        match input.source {
            EncodeSource::Slices(rows) => {
                let rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                Ok(estimate_source(
                    &rows_source,
                    &self.config,
                    &mut self.scratch,
                ))
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(estimate_source(
                        &rows_source,
                        &self.config,
                        &mut self.scratch,
                    ))
                }
                OffsetSlice::U32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(estimate_source(
                        &rows_source,
                        &self.config,
                        &mut self.scratch,
                    ))
                }
                OffsetSlice::I64(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    Ok(estimate_source(
                        &rows_source,
                        &self.config,
                        &mut self.scratch,
                    ))
                }
            },
            EncodeSource::Views { views, buffers } => {
                let rows_source =
                    ViewRows::new_at(views, buffers, input.validity, input.validity_bit_offset)?;
                Ok(estimate_source(
                    &rows_source,
                    &self.config,
                    &mut self.scratch,
                ))
            }
        }
    }

    fn encode_into_vec(
        &mut self,
        input: EncodeInput<'_>,
        out: &mut Vec<u8>,
    ) -> Result<(), FrseError> {
        match input.source {
            EncodeSource::Slices(rows) => {
                let rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                encode_source_into(rows_source, &self.config, &mut self.scratch, out)
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    encode_source_into(rows_source, &self.config, &mut self.scratch, out)
                }
                OffsetSlice::U32(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    encode_source_into(rows_source, &self.config, &mut self.scratch, out)
                }
                OffsetSlice::I64(offsets) => {
                    let rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    encode_source_into(rows_source, &self.config, &mut self.scratch, out)
                }
            },
            EncodeSource::Views { views, buffers } => {
                let rows_source =
                    ViewRows::new_at(views, buffers, input.validity, input.validity_bit_offset)?;
                encode_source_into(rows_source, &self.config, &mut self.scratch, out)
            }
        }
    }
}

impl FrseCodec {
    /// Encode a non-nullable slice of string rows using this codec's configuration into a
    /// zero-copy [`FrseBuf<Vec<u8>>`].
    ///
    /// For nullable inputs, flat-buffer offset arrays, or 16-byte German-string views, use
    /// [`Self::encode_with`]. For reusable scratch across many pages, use [`FrseEncoder`].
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
    /// Stateless convenience wrapper over [`FrseEncoder::with_config`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets are negative, non-monotonic, or out of
    /// bounds of `data`, if any valid out-of-line view references an out-of-bounds buffer or range,
    /// or if `validity` is shorter than `ceil(row_count / 8)` bytes; returns
    /// [`FrseError::LimitExceeded`] if block dimensions exceed
    /// [`BLOCK_ROWS_MAX`](crate::BLOCK_ROWS_MAX) or
    /// [`BLOCK_UNCOMPRESSED_BYTES_MAX`](crate::BLOCK_UNCOMPRESSED_BYTES_MAX).
    pub fn encode_with(&self, input: EncodeInput<'_>) -> Result<FrseBuf<Vec<u8>>, FrseError> {
        FrseEncoder::with_config(self.config).encode(input)
    }
}

fn estimate_source<'a, R: RowSource<'a>>(
    rows: &R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> SizeEstimate {
    let row_count = rows.len();
    let null_count = rows.null_count();
    let checksum_bytes = if config.checksum() {
        CHECKSUM_BYTES as u64
    } else {
        0
    };
    let validity_bytes = if config.store_validity() && null_count > 0 && null_count < row_count {
        row_count.div_ceil(8) as u64
    } else {
        0
    };
    let framing_overhead = HEADER_AND_DIR_BYTES as u64 + validity_bytes + checksum_bytes;
    if null_count == row_count {
        let row_lens_bytes = if row_count > 0 {
            wire_cost::estimate_indexed_packed_u32_range(row_count, 0..=0) as u64
        } else {
            0
        };
        return SizeEstimate {
            estimated_bytes: framing_overhead + row_lens_bytes,
            anchor_mode: AnchorMode::Direct,
            residual_mode: ResidualMode::Empty,
        };
    }

    let sample = collect_anchor_sample(rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let ModeEstimate {
        body_wire_bytes,
        anchor_mode,
        residual_mode,
    } = estimate_anchor_mode(&sample, &effective_config, scratch);
    SizeEstimate {
        estimated_bytes: framing_overhead + body_wire_bytes,
        anchor_mode,
        residual_mode,
    }
}

fn encode_source_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    if rows.null_count() == row_count {
        return finish_zero_payload_into(rows, config, out);
    }

    let sample = collect_anchor_sample(&rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let (rows, choice) = match select_anchor_mode(
        &sample,
        &effective_config,
        WholeDictionaryCandidate::Included,
        scratch,
    ) {
        AnchorChoice::WholeDictionary { fallback } => {
            match encode_whole_dictionary_into(rows, &effective_config, scratch, out) {
                Ok(res) => return res,
                Err(rows) => {
                    let framed = match fallback {
                        Some(framed) => framed,
                        None => match select_anchor_mode(
                            &sample,
                            &effective_config,
                            WholeDictionaryCandidate::Excluded,
                            scratch,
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
            encode_stride8_prefix_into(rows, &effective_config, trained_symbol, scratch, out)
        }
        FramedChoice::PrefixDictionary {
            prefixes,
            trained_symbol,
        } => encode_prefix_dictionary_into(
            rows,
            &prefixes,
            &effective_config,
            trained_symbol,
            scratch,
            out,
        ),
        FramedChoice::Direct(trained_symbol) => encode_direct_into(
            rows,
            Some(&sample.radix),
            &effective_config,
            trained_symbol,
            scratch,
            out,
        ),
    }
}

fn finish_zero_payload_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let (validity, null_count) = if config.store_validity() {
        rows.into_validity()
    } else {
        (None, 0)
    };
    let all_null = row_count > 0 && null_count as usize == row_count;
    let has_nulls = null_count > 0;
    let mut flags = FLAG_ALL_ASCII;
    if has_nulls {
        flags |= FLAG_HAS_NULLS;
    }
    if all_null {
        flags |= FLAG_ALL_NULL;
    }
    if config.checksum() {
        flags |= FLAG_HAS_CHECKSUM;
    }
    let mut builder = WireBlockBuilder::new_in(out, 96);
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
    builder.finish(header)
}

fn encode_whole_dictionary_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<Result<(), FrseError>, R> {
    let row_count = rows.len();
    let Some(dedup) = deduplicate_whole_dictionary_rows(&rows) else {
        return Err(rows);
    };
    if dedup.total_raw == 0 {
        return Ok(finish_zero_payload_into(rows, config, out));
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
    let (validity, null_count) = if config.store_validity() {
        rows.into_validity()
    } else {
        (None, 0)
    };
    let mut flags = base_flags(null_count, row_count, all_ascii, config.checksum());

    let (anchor_flags, anchor_wire, sym_table_wire) =
        select_whole_dict_anchor_wire(&anchor_offsets, &anchor_data, config, scratch);
    flags |= anchor_flags;
    let mut ids_wire = Vec::new();
    mini_ids.write_indexed_wire(&mut ids_wire);

    let sym_len = sym_table_wire.as_ref().map_or(0, Vec::len);
    let mut builder =
        WireBlockBuilder::new_in(out, 96 + sym_len + anchor_wire.len() + ids_wire.len());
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
    Ok(builder.finish(header))
}

const COMPACT_WHOLE_DICT_MIN_ENTRIES: usize = 16;

fn select_whole_dict_symbol_candidate(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    fc_group_offsets: &[u32],
    fc_payload: &[u8],
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> Option<(u16, Vec<u8>, Vec<u8>, usize)> {
    let distinct = anchor_offsets.len() - 1;
    let empty: &[&[u8]] = &[];
    let mut best: Option<(u16, Vec<u8>, Vec<u8>, usize)> = None;

    if let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0) {
        let (sym_table, sym_encoder) = select_symbol_table(&flat_rows, &empty, config, scratch);
        if !sym_encoder.is_empty() && sym_table.has_multi_byte_phrases() {
            let mut tok_offsets = Vec::with_capacity(distinct + 1);
            let mut sym_stream = Vec::new();
            sym_encoder.encode_rows_uniform(
                &flat_rows,
                scratch.short2_mut(),
                &mut tok_offsets,
                &mut sym_stream,
            );
            let mut sym_table_wire = Vec::new();
            sym_table.write_wire(&mut sym_table_wire);
            let mut sym_flat_wire = Vec::new();
            write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_flat_wire);
            let total = sym_flat_wire.len() + sym_table_wire.len();
            best = Some((FLAG_ANCHOR_SYMBOL, sym_flat_wire, sym_table_wire, total));
        }
    }

    if config.allow_front_coded_symbol16()
        && let Ok(fc_rows) = FlatRows::new_at(fc_payload, fc_group_offsets, None, 0)
    {
        let (fc_table, fc_encoder) = select_symbol_table(&fc_rows, &empty, config, scratch);
        if !fc_encoder.is_empty() && fc_table.has_multi_byte_phrases() {
            let mut fc_tok_offsets = Vec::with_capacity(fc_group_offsets.len());
            let mut fc_sym_stream = Vec::new();
            fc_encoder.encode_rows_uniform(
                &fc_rows,
                scratch.short2_mut(),
                &mut fc_tok_offsets,
                &mut fc_sym_stream,
            );
            let mut fc_sym_table_wire = Vec::new();
            fc_table.write_wire(&mut fc_sym_table_wire);
            let mut fc_sym_wire = Vec::new();
            write_front_coded_symbol16_anchors(
                narrow(distinct),
                narrow(anchor_data.len()),
                fc_group_offsets,
                &fc_tok_offsets,
                &fc_sym_stream,
                &mut fc_sym_wire,
            );
            let total = fc_sym_wire.len() + fc_sym_table_wire.len();
            let fc_sym_max_pct = 100 - config.front_coded_symbol16_margin_percent();
            if best
                .as_ref()
                .is_none_or(|b| total * 100 <= b.3 * fc_sym_max_pct)
            {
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
    scratch: &mut EncodeScratch,
) -> (u16, Vec<u8>, Option<Vec<u8>>) {
    let distinct = anchor_offsets.len() - 1;
    let flat_size = wire_cost::flat_anchors_wire_len(distinct, anchor_data.len());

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
        scratch,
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
    scratch: &mut EncodeScratch,
) -> (u16, Vec<u8>, Option<Vec<u8>>) {
    let flat_size = wire_cost::flat_anchors_wire_len(anchor_offsets.len() - 1, anchor_data.len());
    if anchor_data.len() >= COMPACT_ANCHOR_MIN_BYTES
        && let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0)
    {
        match residuals {
            ResidualData::Symbol { symbol_table, .. } => {
                let encoder = SymbolEncoder::from_symbol_table(Arc::clone(symbol_table));
                if !encoder.is_empty() && encoder.covers_all_bytes(anchor_data) {
                    let mut tok_offsets = Vec::with_capacity(anchor_offsets.len());
                    let mut sym_stream = Vec::new();
                    encoder.encode_rows_uniform(
                        &flat_rows,
                        scratch.short2_mut(),
                        &mut tok_offsets,
                        &mut sym_stream,
                    );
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
                let (sym_table, sym_encoder) =
                    select_symbol_table(&flat_rows, &empty, config, scratch);
                if !sym_encoder.is_empty() && sym_table.has_multi_byte_phrases() {
                    let mut tok_offsets = Vec::with_capacity(anchor_offsets.len());
                    let mut sym_stream = Vec::new();
                    sym_encoder.encode_rows_uniform(
                        &flat_rows,
                        scratch.short2_mut(),
                        &mut tok_offsets,
                        &mut sym_stream,
                    );
                    let mut sym_table_wire = Vec::new();
                    sym_table.write_wire(&mut sym_table_wire);
                    let mut sym_wire = Vec::new();
                    write_symbol_flat_anchors(&tok_offsets, &sym_stream, &mut sym_wire);
                    let total = sym_wire.len() + sym_table_wire.len();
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

fn encode_stride8_prefix_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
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
            ResidualFraming::Stride8Prefix,
            scratch,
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
            ResidualFraming::Stride8Prefix,
            scratch,
        )
    };

    let (anchor_flags, anchor_wire, anchor_sym_table_wire) = select_stride8_anchor_wire(
        &anchors.byte_offsets,
        &anchors.data,
        &residuals,
        config,
        scratch,
    );
    let prefix_lens_u32: Vec<u32> = prefix_lens.iter().map(|&v| u32::from(v)).collect();
    let mut prefix_lens_wire = Vec::new();
    write_indexed_packed_u32(&prefix_lens_u32, &mut prefix_lens_wire);

    emit_framed_into(
        rows,
        AnchorMode::Stride8Prefix,
        anchor_flags,
        anchor_sym_table_wire.as_deref(),
        Some((&anchor_wire, &prefix_lens_wire)),
        &row_out_offsets,
        total_raw_bytes,
        u64_to_usize(total_residual_bytes),
        &residuals,
        config,
        out,
    )
}

fn encode_prefix_dictionary_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    sorted_prefixes: &[&[u8]],
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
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
        ResidualFraming::PrefixDictionary,
        scratch,
    );

    let mut anchor_wire = Vec::with_capacity(wire_cost::flat_anchors_wire_len(
        anchor_offsets.len() - 1,
        anchor_data.len(),
    ));
    write_flat_anchors_from_offsets(&anchor_offsets, &anchor_data, &mut anchor_wire);

    emit_framed_into(
        rows,
        AnchorMode::PrefixDictionary,
        0,
        None,
        Some((&anchor_wire, &row_anchors)),
        &row_out_offsets,
        total_raw_bytes,
        total_residual_bytes,
        &residuals,
        config,
        out,
    )
}

fn encode_direct_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    sample: Option<&RadixSample<'_>>,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
    if total_raw_bytes == 0 {
        return finish_zero_payload_into(rows, config, out);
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
        scratch,
    );
    emit_framed_into(
        rows,
        AnchorMode::Direct,
        0,
        None,
        None,
        &row_out_offsets,
        total_raw_bytes,
        total_raw_bytes,
        &residuals,
        config,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Stage 2 residual encoder sharing sample, extra anchors, config, and scratch"
)]
fn encode_framed_residuals<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    sample: Option<&RadixSample<'_>>,
    total_residual_bytes: usize,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    framing: ResidualFraming,
    scratch: &mut EncodeScratch,
) -> ResidualData {
    if total_residual_bytes == 0 {
        return ResidualData::Empty;
    }
    let deferred_radix64 = if config.allow_radix() {
        match encode_fast_residual(residuals, sample, total_residual_bytes, framing) {
            FastResidual::Encoded(res) => return res,
            FastResidual::Deferred(candidate) => candidate,
        }
    } else {
        None
    };
    let trained = match trained_symbol {
        Some(trained) => trained,
        None => select_symbol_table(residuals, extra, config, scratch),
    };
    encode_symbol_or_radix64_or_raw(
        residuals,
        total_residual_bytes,
        &trained,
        deferred_radix64,
        framing,
        scratch,
    )
}

fn residual_mode_and_wire_hint(
    residuals: &ResidualData,
    row_count: usize,
    total_residual_bytes: usize,
) -> (ResidualMode, usize, bool) {
    match residuals {
        ResidualData::Empty => (ResidualMode::Empty, 0, false),
        ResidualData::Raw { .. } => (ResidualMode::Raw, total_residual_bytes, false),
        ResidualData::Symbol {
            symbol_table,
            payload,
            ..
        } => (
            ResidualMode::Symbol,
            symbol_table.wire_len() + payload.len() + row_count,
            false,
        ),
        ResidualData::Radix(radix) => {
            let payload_len = match radix {
                RadixResidual::Nibble16(p) => p.byte_offsets[row_count] as usize,
                RadixResidual::Radix64(p) => p.byte_offsets[row_count] as usize,
                RadixResidual::SkeletonNibble16(s) => s.byte_offsets[row_count] as usize,
            };
            (
                radix.mode(),
                payload_len + row_count.div_ceil(PACKED_GROUP_SIZE) * 4 + 128,
                radix.exceptions().is_some(),
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-to-wire framed emitter"
)]
fn emit_framed_into<'a, R: OwnedRowSource<'a>>(
    rows: R,
    anchor_mode: AnchorMode,
    anchor_flags: u16,
    anchor_sym_table_wire: Option<&[u8]>,
    prefix_sections: Option<(&[u8], &[u8])>,
    row_out_offsets: &[u32],
    total_raw_bytes: usize,
    total_residual_bytes: usize,
    residuals: &ResidualData,
    config: &CodecConfig,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let all_ascii = rows.all_ascii();
    let (validity, null_count) = if config.store_validity() {
        rows.into_validity()
    } else {
        (None, 0)
    };
    let mut flags = base_flags(null_count, row_count, all_ascii, config.checksum()) | anchor_flags;

    let (residual_mode, residual_hint, has_exceptions) =
        residual_mode_and_wire_hint(residuals, row_count, total_residual_bytes);
    if has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }

    let prefix_hint = prefix_sections.map_or(0, |(a, aux)| a.len() + aux.len());
    let validity_hint = validity.as_ref().map_or(0, Vec::len);
    let mut builder = WireBlockBuilder::new_in(
        out,
        128 + residual_hint
            + prefix_hint
            + validity_hint
            + anchor_sym_table_wire.map_or(0, <[u8]>::len),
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
    builder.finish(header)
}

fn emit_symbol_sections(
    builder: &mut WireBlockBuilder<'_>,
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
    let mut res_wire = Vec::with_capacity(4 + stream_bytes + tok_wire.len());
    res_wire.extend_from_slice(&narrow::<u32, _>(stream_bytes).to_le_bytes());
    res_wire.extend_from_slice(&payload[..stream_bytes]);
    res_wire.extend_from_slice(&tok_wire);
    builder.push_section(SLOT_RESIDUALS, &res_wire)
}

fn emit_raw_section(
    builder: &mut WireBlockBuilder<'_>,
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
    builder: &mut WireBlockBuilder<'_>,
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
            push_radix_payload(byte_offsets, payload, row_count, group_count, &mut res_wire);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecodeOptions;

    #[test]
    fn frse_encoder_encode_into_reuses_buffer_without_shrinking_and_matches_encode() {
        let mut encoder = FrseEncoder::with_config(CodecConfig::default().with_checksum(true));
        assert!(encoder.config().checksum());

        let rows1: Vec<Vec<u8>> = (0..256usize)
            .map(|i| {
                format!(
                    "https://api.example.com/v2/region-{}/item-{i:04}?active=true",
                    i % 5
                )
                .into_bytes()
            })
            .collect();
        let slices1: Vec<&[u8]> = rows1.iter().map(Vec::as_slice).collect();
        let rows2: Vec<&[u8]> = vec![b"const_enum_value"; 128];

        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(b"stale bytes that must be cleared");
        let initial_cap = out.capacity();

        let owned1 = encoder
            .encode(EncodeInput::slices(&slices1))
            .expect("encode 1");
        let page1 = encoder
            .encode_into(EncodeInput::slices(&slices1), &mut out)
            .expect("encode_into 1");
        assert_eq!(page1.wire_bytes(), owned1.as_bytes());
        assert_eq!(
            out.capacity(),
            initial_cap,
            "encode_into must not shrink caller buffer"
        );
        FrsePage::open(&out, &DecodeOptions::new().with_require_checksum(true))
            .expect("valid checksummed page");

        // Second encode into the same buffer overwrites cleanly and preserves capacity.
        let owned2 = encoder
            .encode(EncodeInput::slices(&rows2))
            .expect("encode 2");
        let page2 = encoder
            .encode_into(EncodeInput::slices(&rows2), &mut out)
            .expect("encode_into 2");
        assert_eq!(page2.wire_bytes(), owned2.as_bytes());
        assert_eq!(page2.anchor_mode(), AnchorMode::WholeDictionary);
        assert_eq!(
            out.capacity(),
            initial_cap,
            "encode_into must not shrink caller buffer"
        );
    }

    #[test]
    fn frse_encoder_estimate_reports_modes_and_reasonable_sizes() {
        let mut encoder = FrseEncoder::new();

        // Empty block.
        let empty: &[&[u8]] = &[];
        let empty_est = encoder.estimate(EncodeInput::slices(empty)).expect("empty");
        assert_eq!(empty_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(empty_est.residual_mode(), ResidualMode::Empty);
        assert_eq!(empty_est.estimated_bytes(), HEADER_AND_DIR_BYTES as u64);

        // All-NULL block.
        let nulls_rows: Vec<&[u8]> = vec![b""; 64];
        let all_null_bm = [0u8; 8];
        let null_est = encoder
            .estimate(EncodeInput::slices(&nulls_rows).with_validity(&all_null_bm))
            .expect("all null");
        assert_eq!(null_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(null_est.residual_mode(), ResidualMode::Empty);
        let null_buf = encoder
            .encode(EncodeInput::slices(&nulls_rows).with_validity(&all_null_bm))
            .expect("encode all null");
        assert_eq!(
            null_est.estimated_bytes(),
            null_buf.compressed_bytes() as u64
        );

        // Low-cardinality enum -> WholeDictionary + Empty.
        let enums: Vec<&[u8]> = (0..512)
            .map(|i| match i % 4 {
                0 => b"us-east-1-production".as_slice(),
                1 => b"eu-west-1-production".as_slice(),
                2 => b"ap-south-1-production".as_slice(),
                _ => b"sa-east-1-production".as_slice(),
            })
            .collect();
        let enum_est = encoder
            .estimate(EncodeInput::slices(&enums))
            .expect("enum est");
        let enum_buf = encoder
            .encode(EncodeInput::slices(&enums))
            .expect("enum enc");
        assert_eq!(enum_est.anchor_mode(), AnchorMode::WholeDictionary);
        assert_eq!(enum_est.residual_mode(), ResidualMode::Empty);
        assert!(enum_est.estimated_bytes() >= HEADER_AND_DIR_BYTES as u64);
        assert_eq!(
            enum_buf.as_page().anchor_mode(),
            AnchorMode::WholeDictionary
        );

        // High-entropy hex -> Direct + Nibble16.
        let hexes: Vec<Vec<u8>> = (0..512usize)
            .map(|i| {
                let x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
                let y = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                format!("{x:016x}{y:016x}").into_bytes()
            })
            .collect();
        let hex_slices: Vec<&[u8]> = hexes.iter().map(Vec::as_slice).collect();
        let hex_est = encoder
            .estimate(EncodeInput::slices(&hex_slices))
            .expect("hex est");
        assert_eq!(hex_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(hex_est.residual_mode(), ResidualMode::Nibble16);
        let hex_buf = encoder
            .encode(EncodeInput::slices(&hex_slices))
            .expect("hex enc");
        let actual = hex_buf.compressed_bytes() as u64;
        assert!(
            hex_est.estimated_bytes().abs_diff(actual) * 10 <= actual,
            "hex estimate {} should be within 10% of actual {actual}",
            hex_est.estimated_bytes()
        );
    }
}
