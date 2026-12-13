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
use crate::block::encode::estimate::{ModeEstimate, estimate_block_mode};
use crate::block::encode::inspect::collect_anchor_sample;
use crate::block::encode::residual::{
    EmittedResidual, FastResidual, ResidualFraming, emit_fast_residual_into,
    emit_symbol_or_radix_or_raw_into, select_symbol_table,
};
use crate::block::encode::select::{
    AnchorChoice, FramedChoice, TrainedSymbol, WholeDictionaryCandidate, select_anchor_mode,
};
use crate::block::encode::{
    COMPACT_ANCHOR_MIN_BYTES, COMPACT_WHOLE_DICT_MIN_ENTRIES, effective_block_config,
};
use crate::block::layout::{
    BlockHeader, FLAG_ALL_ASCII, FLAG_ALL_NULL, FLAG_ANCHOR_FRONT_CODED, FLAG_ANCHOR_SYMBOL,
    FLAG_HAS_CHECKSUM, FLAG_HAS_EXCEPTIONS, FLAG_HAS_NULLS, SLOT_ANCHOR_TABLE, SLOT_AUX_IDS,
    SLOT_ROW_LENS, SLOT_SYMBOL_TABLE, SLOT_VALIDITY, ValidatedLayout, WireBlockBuilder,
};
use crate::block::wire_cost;
use crate::block::{AnchorMode, EncodeInput, EncodeSource, FrseCodec, ResidualMode};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::{EncodeScratch, SymbolEncoder, SymbolTable};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::indexed_packed::{
    write_indexed_packed, write_indexed_packed_u32_constant, write_indexed_packed_u32_lens,
};
use crate::util::input::{FlatRows, OffsetSlice, RowSource, SliceRows, ViewRows};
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

macro_rules! dispatch_encode_input {
    ($input:expr, |$rows_source:ident| $body:expr) => {{
        let input = $input;
        match input.source {
            EncodeSource::Slices(rows) => {
                let $rows_source =
                    SliceRows::new_at(rows, input.validity, input.validity_bit_offset)?;
                $body
            }
            EncodeSource::Offsets { data, byte_offsets } => match byte_offsets {
                OffsetSlice::I32(offsets) => {
                    let $rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    $body
                }
                OffsetSlice::U32(offsets) => {
                    let $rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    $body
                }
                OffsetSlice::I64(offsets) => {
                    let $rows_source =
                        FlatRows::new_at(data, offsets, input.validity, input.validity_bit_offset)?;
                    $body
                }
            },
            EncodeSource::Views { views, buffers } => {
                let $rows_source =
                    ViewRows::new_at(views, buffers, input.validity, input.validity_bit_offset)?;
                $body
            }
        }
    }};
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
        dispatch_encode_input!(input, |rows_source| Ok(estimate_source(
            &rows_source,
            &self.config,
            &mut self.scratch,
        )))
    }

    fn encode_into_vec(
        &mut self,
        input: EncodeInput<'_>,
        out: &mut Vec<u8>,
    ) -> Result<(), FrseError> {
        dispatch_encode_input!(input, |rows_source| encode_source_into(
            rows_source,
            &self.config,
            &mut self.scratch,
            out,
        ))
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
    let framing_overhead = (wire_cost::header_and_dir_wire_len()
        + wire_cost::validity_wire_len(row_count, null_count, config.store_validity())
        + wire_cost::checksum_wire_len(config.checksum())) as u64;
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
    } = estimate_block_mode(rows, &sample, &effective_config, scratch);
    SizeEstimate {
        estimated_bytes: framing_overhead + body_wire_bytes,
        anchor_mode,
        residual_mode,
    }
}

fn encode_source_into<'a, R: RowSource<'a>>(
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
            match encode_whole_dictionary_into(rows, &effective_config, scratch, out)? {
                WholeDictOutcome::Emitted => return Ok(()),
                WholeDictOutcome::Fallback(rows) => {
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

/// Outcome of attempting [`encode_whole_dictionary_into`].
enum WholeDictOutcome<R> {
    /// Whole-dictionary block was emitted into `out`.
    Emitted,
    /// Whole-dictionary aborted mid-dedup or failed `MiniBlockIds`; return `rows` for framed
    /// fallback.
    Fallback(R),
}

fn push_optional_validity<'a, R: RowSource<'a>>(
    rows: &R,
    config: &CodecConfig,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<u32, FrseError> {
    if !config.store_validity() {
        return Ok(0);
    }
    let null_count: u32 = narrow(rows.null_count());
    if null_count > 0
        && (null_count as usize) < rows.len()
        && let Some(bitmap) = rows.validity_bitmap()
    {
        builder.push_section(SLOT_VALIDITY, bitmap)?;
    }
    Ok(null_count)
}

fn emit_row_lens_section(
    row_out_offsets: &[u32],
    builder: &mut WireBlockBuilder<'_>,
) -> Result<(), FrseError> {
    if row_out_offsets.len() > 1 {
        let lens_start = builder.begin_section(SLOT_ROW_LENS);
        write_indexed_packed_u32_lens(row_out_offsets, builder.buf_mut());
        builder.finish_section(SLOT_ROW_LENS, lens_start)?;
    }
    Ok(())
}

fn finish_zero_payload_into<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let mut builder = WireBlockBuilder::new_in(out, 96);
    let null_count = push_optional_validity(&rows, config, &mut builder)?;
    let flags = base_flags(null_count, row_count, true, config.checksum());
    if row_count > 0 {
        let lens_start = builder.begin_section(SLOT_ROW_LENS);
        write_indexed_packed_u32_constant(0, row_count, builder.buf_mut());
        builder.finish_section(SLOT_ROW_LENS, lens_start)?;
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

fn encode_whole_dictionary_into<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<WholeDictOutcome<R>, FrseError> {
    let row_count = rows.len();
    let Some(dedup) = deduplicate_whole_dictionary_rows(&rows) else {
        return Ok(WholeDictOutcome::Fallback(rows));
    };
    if dedup.total_raw == 0 {
        finish_zero_payload_into(rows, config, out)?;
        return Ok(WholeDictOutcome::Emitted);
    }
    let SortedWholeDictionaryAnchors {
        anchor_data,
        anchor_offsets,
        ids,
        total_raw,
    } = dedup.sort_and_materialize();
    let distinct = anchor_offsets.len() - 1;
    let Some(mini_ids) = MiniBlockIds::encode(&ids, distinct) else {
        return Ok(WholeDictOutcome::Fallback(rows));
    };
    drop(ids);

    // Every unique valid string is in `anchor_data`, so `O(U)` check is exact.
    let all_ascii = anchor_data.is_ascii();
    let validity_hint = if config.store_validity() && rows.has_nulls() {
        row_count.div_ceil(8)
    } else {
        0
    };
    let mut builder = WireBlockBuilder::new_in(
        out,
        128 + validity_hint + anchor_data.len().min(total_raw as usize) + row_count / 2,
    );
    let null_count = push_optional_validity(&rows, config, &mut builder)?;
    let anchor_flags =
        emit_whole_dict_anchors_into(&anchor_offsets, &anchor_data, config, scratch, &mut builder)?;
    let ids_start = builder.begin_section(SLOT_AUX_IDS);
    mini_ids.write_indexed_wire(builder.buf_mut());
    builder.finish_section(SLOT_AUX_IDS, ids_start)?;

    let flags = base_flags(null_count, row_count, all_ascii, config.checksum()) | anchor_flags;
    let header = BlockHeader::new(
        AnchorMode::WholeDictionary,
        ResidualMode::Empty,
        flags,
        narrow(row_count),
        total_raw,
    );
    builder.finish(header)?;
    Ok(WholeDictOutcome::Emitted)
}

/// Materialized symbol-encoded `WholeDictionary` anchor winner returned by
/// [`select_whole_dict_symbol_winner`] with zero redundant re-training.
enum WholeDictSymbolWinner {
    SymbolFlat(Arc<SymbolTable>, SymbolEncoder),
    FrontCodedSymbol16(Arc<SymbolTable>, SymbolEncoder),
}

/// Encode `flat_rows` via `encoder` and emit optional `SLOT_SYMBOL_TABLE` + `SLOT_ANCHOR_TABLE`
/// (`SymbolFlat`) into `builder`. When `max_wire_bytes` is `Some(limit)`, rolls back to a
/// checkpoint and returns `Ok(false)` if emitted bytes exceed `limit`.
fn emit_symbol_flat_anchors_into(
    flat_rows: &FlatRows<'_, u32>,
    symbol_table: Option<&SymbolTable>,
    encoder: &SymbolEncoder,
    max_wire_bytes: Option<usize>,
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<bool, FrseError> {
    let cp = builder.checkpoint();
    let mut tok_offsets = Vec::with_capacity(flat_rows.len() + 1);
    let mut sym_stream = Vec::new();
    encoder.encode_rows_uniform(
        flat_rows,
        scratch.short2_mut(),
        &mut tok_offsets,
        &mut sym_stream,
    );
    let sym_len = if let Some(table) = symbol_table {
        let sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
        table.write_wire(builder.buf_mut());
        let len = builder.buf_mut().len() - sym_start;
        builder.finish_section(SLOT_SYMBOL_TABLE, sym_start)?;
        len
    } else {
        0
    };
    let anc_start = builder.begin_section(SLOT_ANCHOR_TABLE);
    write_symbol_flat_anchors(&tok_offsets, &sym_stream, builder.buf_mut());
    let anc_len = builder.buf_mut().len() - anc_start;
    if max_wire_bytes.is_some_and(|limit| sym_len + anc_len > limit) {
        builder.rollback(cp);
        return Ok(false);
    }
    builder.finish_section(SLOT_ANCHOR_TABLE, anc_start)?;
    Ok(true)
}

/// Probe `SymbolFlat` vs `FrontCodedSymbol16` directly in `scratch` over `FlatRows` (zero
/// `Vec<&[u8]>` copies) and materialize only the candidate that beats `baseline_limit_x100`
/// (and any prior `SymbolFlat` candidate by `front_coded_symbol16_margin_percent`), eliminating
/// redundant third-pass re-training.
fn select_whole_dict_symbol_winner(
    flat: (&[u32], &[u8]),
    front_coded: (&[u32], &[u8]),
    baseline_limit_x100: usize,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> Option<WholeDictSymbolWinner> {
    let (anchor_offsets, anchor_data) = flat;
    let (fc_group_offsets, fc_payload) = front_coded;
    let distinct = anchor_offsets.len() - 1;
    let mut sym_flat_total: Option<usize> = None;
    let mut winner: Option<WholeDictSymbolWinner> = None;

    if let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0)
        && let Some((table, encoder)) = SymbolTable::probe_and_materialize_if(
            &flat_rows,
            anchor_data.len(),
            config,
            scratch,
            |probe| {
                if !probe.has_multi_byte_phrases {
                    return false;
                }
                let tok_wire =
                    wire_cost::indexed_packed_u32_lens_wire_len(&probe.residual_token_offsets);
                let total = probe.table_wire_len as usize
                    + wire_cost::symbol_flat_anchors_wire_len(
                        tok_wire,
                        u64_to_usize(probe.residual_payload_bytes),
                    );
                sym_flat_total = Some(total);
                total * 100 <= baseline_limit_x100
            },
        )
    {
        winner = Some(WholeDictSymbolWinner::SymbolFlat(table, encoder));
    }

    if config.allow_front_coded_symbol16()
        && let Ok(fc_rows) = FlatRows::new_at(fc_payload, fc_group_offsets, None, 0)
    {
        let fc_sym_max_pct = 100 - config.front_coded_symbol16_margin_percent();
        if let Some((table, encoder)) = SymbolTable::probe_and_materialize_if(
            &fc_rows,
            fc_payload.len(),
            config,
            scratch,
            |probe| {
                if !probe.has_multi_byte_phrases {
                    return false;
                }
                let total = probe.table_wire_len as usize
                    + wire_cost::front_coded_symbol16_anchors_wire_len(
                        distinct,
                        u64_to_usize(probe.residual_payload_bytes),
                    );
                total * 100 <= baseline_limit_x100
                    && sym_flat_total.is_none_or(|prev| total * 100 <= prev * fc_sym_max_pct)
            },
        ) {
            winner = Some(WholeDictSymbolWinner::FrontCodedSymbol16(table, encoder));
        }
    }
    winner
}

/// Emit the already-materialized winning symbol-encoded `WholeDictionary` anchor representation
/// (`SLOT_SYMBOL_TABLE` + `SLOT_ANCHOR_TABLE`) directly into `builder`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-to-builder WholeDictionary symbol anchor emitter"
)]
fn emit_whole_dict_symbol_winner_into(
    winner: WholeDictSymbolWinner,
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    fc_group_offsets: &[u32],
    fc_payload: &[u8],
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<u16>, FrseError> {
    let distinct = anchor_offsets.len() - 1;
    match winner {
        WholeDictSymbolWinner::SymbolFlat(sym_table, sym_encoder) => {
            let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0) else {
                return Ok(None);
            };
            if sym_encoder.is_empty() || !sym_table.has_multi_byte_phrases() {
                return Ok(None);
            }
            emit_symbol_flat_anchors_into(
                &flat_rows,
                Some(&sym_table),
                &sym_encoder,
                None,
                scratch,
                builder,
            )?;
            Ok(Some(FLAG_ANCHOR_SYMBOL))
        }
        WholeDictSymbolWinner::FrontCodedSymbol16(fc_table, fc_encoder) => {
            let Ok(fc_rows) = FlatRows::new_at(fc_payload, fc_group_offsets, None, 0) else {
                return Ok(None);
            };
            if fc_encoder.is_empty() || !fc_table.has_multi_byte_phrases() {
                return Ok(None);
            }
            let mut fc_tok_offsets = Vec::with_capacity(fc_group_offsets.len());
            let mut fc_sym_stream = Vec::new();
            fc_encoder.encode_rows_uniform(
                &fc_rows,
                scratch.short2_mut(),
                &mut fc_tok_offsets,
                &mut fc_sym_stream,
            );
            let sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
            fc_table.write_wire(builder.buf_mut());
            builder.finish_section(SLOT_SYMBOL_TABLE, sym_start)?;
            let anc_start = builder.begin_section(SLOT_ANCHOR_TABLE);
            write_front_coded_symbol16_anchors(
                narrow(distinct),
                narrow(anchor_data.len()),
                fc_group_offsets,
                &fc_tok_offsets,
                &fc_sym_stream,
                builder.buf_mut(),
            );
            builder.finish_section(SLOT_ANCHOR_TABLE, anc_start)?;
            Ok(Some(FLAG_ANCHOR_FRONT_CODED | FLAG_ANCHOR_SYMBOL))
        }
    }
}

fn emit_whole_dict_anchors_into(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<u16, FrseError> {
    let distinct = anchor_offsets.len() - 1;
    let flat_size = wire_cost::flat_anchors_wire_len(distinct, anchor_data.len());

    if anchor_data.len() < COMPACT_ANCHOR_MIN_BYTES || distinct < COMPACT_WHOLE_DICT_MIN_ENTRIES {
        let start = builder.begin_section(SLOT_ANCHOR_TABLE);
        write_flat_anchors_from_offsets(anchor_offsets, anchor_data, builder.buf_mut());
        builder.finish_section(SLOT_ANCHOR_TABLE, start)?;
        return Ok(0);
    }

    let compact_max_pct = 100 - config.anchor_compact_margin_percent();
    let sym_over_fc_max_pct = 100 - config.anchor_symbol_over_fc_margin_percent();
    let (fc_group_offsets, fc_payload) = build_front_coded16_groups(anchor_offsets, anchor_data);
    let fc_size = wire_cost::front_coded16_anchors_wire_len(distinct, fc_payload.len());
    let fc_qualifies = fc_size * 100 <= flat_size * compact_max_pct;
    let baseline_limit_x100 = if fc_qualifies {
        fc_size * sym_over_fc_max_pct
    } else {
        flat_size * compact_max_pct
    };
    if let Some(winner) = select_whole_dict_symbol_winner(
        (anchor_offsets, anchor_data),
        (&fc_group_offsets, &fc_payload),
        baseline_limit_x100,
        config,
        scratch,
    ) && let Some(flags) = emit_whole_dict_symbol_winner_into(
        winner,
        anchor_offsets,
        anchor_data,
        &fc_group_offsets,
        &fc_payload,
        scratch,
        builder,
    )? {
        return Ok(flags);
    }

    let start = builder.begin_section(SLOT_ANCHOR_TABLE);
    if fc_qualifies {
        write_front_coded16_from_groups(
            narrow(distinct),
            &fc_group_offsets,
            &fc_payload,
            builder.buf_mut(),
        );
        builder.finish_section(SLOT_ANCHOR_TABLE, start)?;
        return Ok(FLAG_ANCHOR_FRONT_CODED);
    }
    write_flat_anchors_from_offsets(anchor_offsets, anchor_data, builder.buf_mut());
    builder.finish_section(SLOT_ANCHOR_TABLE, start)?;
    Ok(0)
}

fn emit_stride8_anchor_section(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    shared_encoder: Option<&SymbolEncoder>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<u16, FrseError> {
    let flat_size = wire_cost::flat_anchors_wire_len(anchor_offsets.len() - 1, anchor_data.len());
    let compact_max_pct = 100 - config.anchor_compact_margin_percent();
    let max_compact_wire = (flat_size * compact_max_pct) / 100;
    if anchor_data.len() >= COMPACT_ANCHOR_MIN_BYTES
        && let Ok(flat_rows) = FlatRows::new_at(anchor_data, anchor_offsets, None, 0)
    {
        if let Some(encoder) = shared_encoder {
            if !encoder.is_empty()
                && encoder.covers_all_bytes(anchor_data)
                && emit_symbol_flat_anchors_into(
                    &flat_rows,
                    None,
                    encoder,
                    Some(max_compact_wire),
                    scratch,
                    builder,
                )?
            {
                // Symbol table is shared with ResidualMode::Symbol (do not emit twice).
                return Ok(FLAG_ANCHOR_SYMBOL);
            }
        } else if let Some((sym_table, sym_encoder)) = SymbolTable::probe_and_materialize_if(
            &flat_rows,
            anchor_data.len(),
            config,
            scratch,
            |probe| {
                if !probe.has_multi_byte_phrases {
                    return false;
                }
                let tok_wire =
                    wire_cost::indexed_packed_u32_lens_wire_len(&probe.residual_token_offsets);
                let total = probe.table_wire_len as usize
                    + wire_cost::symbol_flat_anchors_wire_len(
                        tok_wire,
                        u64_to_usize(probe.residual_payload_bytes),
                    );
                total * 100 <= flat_size * compact_max_pct
            },
        ) && !sym_encoder.is_empty()
            && emit_symbol_flat_anchors_into(
                &flat_rows,
                Some(&sym_table),
                &sym_encoder,
                Some(max_compact_wire),
                scratch,
                builder,
            )?
        {
            return Ok(FLAG_ANCHOR_SYMBOL);
        }
    }
    let start = builder.begin_section(SLOT_ANCHOR_TABLE);
    write_flat_anchors_from_offsets(anchor_offsets, anchor_data, builder.buf_mut());
    builder.finish_section(SLOT_ANCHOR_TABLE, start)?;
    Ok(0)
}

fn encode_stride8_prefix_into<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let Stride8Anchors {
        anchors,
        prefix_lens,
        row_out_offsets,
        total_raw_bytes,
        total_residual_bytes,
        all_ascii,
    } = encode_stride8_prefix_anchors(&rows);

    let total_res = u64_to_usize(total_residual_bytes);
    let mut builder = WireBlockBuilder::new_in(out, 128 + anchors.data.len() + total_res / 2);
    let null_count = push_optional_validity(&rows, config, &mut builder)?;
    emit_row_lens_section(&row_out_offsets, &mut builder)?;
    let aux_start = builder.begin_section(SLOT_AUX_IDS);
    write_indexed_packed(prefix_lens.as_slice(), builder.buf_mut());
    builder.finish_section(SLOT_AUX_IDS, aux_start)?;

    let residual_view = Stride8Residuals {
        rows: &rows,
        prefix_lens: &prefix_lens,
    };
    let anchor_rows = (anchors.data.len() >= COMPACT_ANCHOR_MIN_BYTES)
        .then(|| FlatRows::new_at(&anchors.data, &anchors.byte_offsets, None, 0).ok())
        .flatten();
    let trained_symbol = trained_symbol
        .filter(|(_, enc)| anchor_rows.is_none() || enc.covers_all_bytes(&anchors.data));
    let emitted = match anchor_rows {
        Some(ref anchor_src) => emit_framed_residuals_into(
            &residual_view,
            anchor_src,
            None,
            total_res,
            config,
            trained_symbol,
            ResidualFraming::Stride8Prefix,
            scratch,
            &mut builder,
        )?,
        None => emit_framed_residuals_into(
            &residual_view,
            &(&[] as &[&[u8]]),
            None,
            total_res,
            config,
            trained_symbol,
            ResidualFraming::Stride8Prefix,
            scratch,
            &mut builder,
        )?,
    };

    let anchor_flags = emit_stride8_anchor_section(
        &anchors.byte_offsets,
        &anchors.data,
        emitted.symbol_encoder.as_deref(),
        config,
        scratch,
        &mut builder,
    )?;
    let mut flags = base_flags(null_count, row_count, all_ascii, config.checksum()) | anchor_flags;
    if emitted.has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }
    builder.finish(BlockHeader::new(
        AnchorMode::Stride8Prefix,
        emitted.mode,
        flags,
        narrow(row_count),
        narrow(total_raw_bytes),
    ))
}

fn encode_prefix_dictionary_into<'a, R: RowSource<'a>>(
    rows: R,
    sorted_prefixes: &[&[u8]],
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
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
        all_ascii,
    } = encode_prefix_dictionary_row_anchors(&rows, sorted_prefixes);

    let total_res = u64_to_usize(total_residual_bytes);
    let mut builder = WireBlockBuilder::new_in(
        out,
        128 + anchor_data.len() + row_anchors.len() + total_res / 2,
    );
    let null_count = push_optional_validity(&rows, config, &mut builder)?;
    let anc_start = builder.begin_section(SLOT_ANCHOR_TABLE);
    write_flat_anchors_from_offsets(&anchor_offsets, &anchor_data, builder.buf_mut());
    builder.finish_section(SLOT_ANCHOR_TABLE, anc_start)?;
    builder.push_section(SLOT_AUX_IDS, &row_anchors)?;
    emit_row_lens_section(&row_out_offsets, &mut builder)?;

    let residual_view = PrefixDictionaryResiduals {
        rows: &rows,
        row_anchors: &row_anchors,
        anchor_offsets: &anchor_offsets,
    };
    let empty: &[&[u8]] = &[];
    let emitted = emit_framed_residuals_into(
        &residual_view,
        &empty,
        None,
        total_res,
        config,
        trained_symbol,
        ResidualFraming::PrefixDictionary,
        scratch,
        &mut builder,
    )?;

    let mut flags = base_flags(null_count, row_count, all_ascii, config.checksum());
    if emitted.has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }
    let header = BlockHeader::new(
        AnchorMode::PrefixDictionary,
        emitted.mode,
        flags,
        narrow(row_count),
        narrow(total_raw_bytes),
    );
    builder.finish(header)
}

fn encode_direct_into<'a, R: RowSource<'a>>(
    rows: R,
    sample: Option<&RadixSample<'_>>,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let (row_out_offsets, total_raw_bytes) = rows.collect_row_offsets();
    if total_raw_bytes == 0 {
        return finish_zero_payload_into(rows, config, out);
    }
    let mut builder = WireBlockBuilder::new_in(out, 128 + total_raw_bytes / 2);
    let null_count = push_optional_validity(&rows, config, &mut builder)?;
    emit_row_lens_section(&row_out_offsets, &mut builder)?;
    let empty: &[&[u8]] = &[];
    let emitted = emit_framed_residuals_into(
        &rows,
        &empty,
        sample,
        total_raw_bytes,
        config,
        trained_symbol,
        ResidualFraming::Direct,
        scratch,
        &mut builder,
    )?;

    let mut flags = base_flags(null_count, row_count, emitted.all_ascii, config.checksum());
    if emitted.has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }
    let header = BlockHeader::new(
        AnchorMode::Direct,
        emitted.mode,
        flags,
        narrow(row_count),
        narrow(total_raw_bytes),
    );
    builder.finish(header)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Stage 2 direct-to-builder residual emitter sharing sample, extra anchors, config, and scratch"
)]
fn emit_framed_residuals_into<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    sample: Option<&RadixSample<'_>>,
    total_residual_bytes: usize,
    config: &CodecConfig,
    trained_symbol: Option<TrainedSymbol>,
    framing: ResidualFraming,
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    if total_residual_bytes == 0 {
        return Ok(EmittedResidual {
            mode: ResidualMode::Empty,
            has_exceptions: false,
            all_ascii: true,
            symbol_encoder: None,
        });
    }
    let deferred_radix = if config.allow_radix() {
        match emit_fast_residual_into(residuals, sample, total_residual_bytes, framing, builder)? {
            FastResidual::Emitted(emitted) => return Ok(emitted),
            FastResidual::Deferred(candidate) => candidate,
        }
    } else {
        None
    };
    let trained = match trained_symbol {
        Some(trained) => trained,
        None => select_symbol_table(residuals, extra, config, scratch),
    };
    emit_symbol_or_radix_or_raw_into(
        residuals,
        total_residual_bytes,
        trained,
        deferred_radix,
        framing,
        scratch,
        builder,
    )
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
    use crate::block::layout::HEADER_AND_DIR_BYTES;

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

    #[test]
    fn frse_encoder_estimate_tracks_best_level_urls() {
        // Large high-vocabulary URLs (~350 KiB) under CompressionLevel::Best -> estimate tracks
        // full-config encode closely without artificial probe-limit handicapping.
        let mut best_encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_compression_level(crate::CompressionLevel::Best)
                .with_whole_dictionary(false),
        );
        let urls: Vec<Vec<u8>> = (0..4096usize)
            .map(|i| {
                format!(
                    "https://shop-{:02}.example.com/v2/catalog/item-{:03}/review/{:04x}?ref=campaign-{:02}",
                    i % 19,
                    (i * 7) % 311,
                    (i * 31) & 0xffff,
                    (i * 13) % 43
                )
                .into_bytes()
            })
            .collect();
        let url_slices: Vec<&[u8]> = urls.iter().map(Vec::as_slice).collect();
        let url_est = best_encoder
            .estimate(EncodeInput::slices(&url_slices))
            .expect("url est");
        let url_buf = best_encoder
            .encode(EncodeInput::slices(&url_slices))
            .expect("url enc");
        let url_actual = url_buf.compressed_bytes() as u64;
        assert!(
            url_est.estimated_bytes().abs_diff(url_actual) * 100 <= url_actual * 15,
            "url estimate {} ({:?}/{:?}) should be within 15% of actual {url_actual}",
            url_est.estimated_bytes(),
            url_est.anchor_mode(),
            url_est.residual_mode()
        );
    }

    #[test]
    fn frse_encoder_estimate_is_unbiased_on_prose_and_unique_blocks() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_compression_level(crate::CompressionLevel::Best)
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );

        let vocab: Vec<String> = (0..1800usize).map(|i| format!("word{i:04}")).collect();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let prose: Vec<Vec<u8>> = (0..12_000usize)
            .map(|_| {
                let mut s = Vec::with_capacity(110);
                for w in 0..12 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let idx = ((rng >> 33) as usize) % vocab.len();
                    if w > 0 {
                        s.push(b' ');
                    }
                    s.extend_from_slice(vocab[idx].as_bytes());
                }
                s
            })
            .collect();
        let prose_slices: Vec<&[u8]> = prose.iter().map(Vec::as_slice).collect();
        let prose_est = encoder
            .estimate(EncodeInput::slices(&prose_slices))
            .expect("prose est");
        let prose_buf = encoder
            .encode(EncodeInput::slices(&prose_slices))
            .expect("prose enc");
        let prose_actual = prose_buf.compressed_bytes() as u64;
        assert_eq!(prose_est.anchor_mode(), prose_buf.as_page().anchor_mode());
        assert_eq!(prose_est.residual_mode(), ResidualMode::Symbol);
        assert!(
            prose_est.estimated_bytes().abs_diff(prose_actual) * 100 <= prose_actual * 8,
            "prose estimate {} must track actual {prose_actual} within 8%",
            prose_est.estimated_bytes(),
        );

        // High-cardinality unique search-like tokens (~800 KiB): out-of-sample scoring must
        // prevent optimistic memorization bias.
        let unique: Vec<Vec<u8>> = (0..16_384usize)
            .map(|i| {
                let a = (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
                let b = a.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                format!(
                    "q-{:02}-{} {:04x}-{:04x}-{:08x}",
                    i % 37,
                    vocab[i % 900],
                    (a >> 48) & 0xffff,
                    (b >> 48) & 0xffff,
                    (a ^ b) & 0xffff_ffff
                )
                .into_bytes()
            })
            .collect();
        let unique_slices: Vec<&[u8]> = unique.iter().map(Vec::as_slice).collect();
        let unique_est = encoder
            .estimate(EncodeInput::slices(&unique_slices))
            .expect("unique est");
        let unique_buf = encoder
            .encode(EncodeInput::slices(&unique_slices))
            .expect("unique enc");
        let unique_actual = unique_buf.compressed_bytes() as u64;
        assert!(
            unique_est.estimated_bytes() * 100 >= unique_actual * 92
                && unique_est.estimated_bytes() * 100 <= unique_actual * 108,
            "unique estimate {} must stay within +/-8% of actual {unique_actual}",
            unique_est.estimated_bytes(),
        );
    }

    #[test]
    fn frse_encoder_estimate_rejects_random_binary_overfitting() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_compression_level(crate::CompressionLevel::Best)
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let random_rows: Vec<Vec<u8>> = (0..8_192usize)
            .map(|_| {
                let mut row = Vec::with_capacity(64);
                for _ in 0..8 {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    row.extend_from_slice(&rng.to_le_bytes());
                }
                row
            })
            .collect();
        let random_slices: Vec<&[u8]> = random_rows.iter().map(Vec::as_slice).collect();
        let random_est = encoder
            .estimate(EncodeInput::slices(&random_slices))
            .expect("random est");
        let random_buf = encoder
            .encode(EncodeInput::slices(&random_slices))
            .expect("random enc");
        let random_actual = random_buf.compressed_bytes() as u64;
        assert_eq!(random_est.residual_mode(), ResidualMode::Raw);
        assert!(
            random_est.estimated_bytes().abs_diff(random_actual) * 100 <= random_actual * 5,
            "random binary estimate {} must stay within 5% of actual {random_actual}",
            random_est.estimated_bytes(),
        );
    }

    #[test]
    fn frse_encoder_estimate_handles_prefix_empty_residuals_stride8_and_sparse_nulls() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );

        // PrefixDictionary with 50% empty residuals (exact prefix matches) + 50% varied suffixes.
        let prefixed: Vec<Vec<u8>> = (0..8_192usize)
            .map(|i| {
                let base = format!("https://cdn-{:02}.example.com/static/assets/v2/", i % 8);
                if i % 2 == 0 {
                    base.into_bytes()
                } else {
                    format!("{base}img_{:05}_thumb_{:02}.webp", i, i % 97).into_bytes()
                }
            })
            .collect();
        let prefixed_slices: Vec<&[u8]> = prefixed.iter().map(Vec::as_slice).collect();
        let pref_est = encoder
            .estimate(EncodeInput::slices(&prefixed_slices))
            .expect("prefix est");
        let pref_buf = encoder
            .encode(EncodeInput::slices(&prefixed_slices))
            .expect("prefix enc");
        let pref_actual = pref_buf.compressed_bytes() as u64;
        assert_eq!(pref_est.anchor_mode(), pref_buf.as_page().anchor_mode());
        assert!(
            pref_est.estimated_bytes().abs_diff(pref_actual) * 100 <= pref_actual * 12,
            "prefix estimate {} ({:?}/{:?}) must track actual {pref_actual}",
            pref_est.estimated_bytes(),
            pref_est.anchor_mode(),
            pref_est.residual_mode(),
        );

        // 98% sparse NULLs across 32,768 rows.
        let n = 32_768usize;
        let mut validity = vec![0u8; n.div_ceil(8)];
        let sparse_storage: Vec<Vec<u8>> = (0..n)
            .map(|i| {
                if i % 50 == 0 {
                    validity[i / 8] |= 1u8 << (i % 8);
                    format!(
                        "event-log/region-{:02}/shard-{:03}/payload-{i:06}",
                        i % 16,
                        i % 128
                    )
                    .into_bytes()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let sparse_slices: Vec<&[u8]> = sparse_storage.iter().map(Vec::as_slice).collect();
        let sparse_input = EncodeInput::slices(&sparse_slices).with_validity(&validity);
        let sparse_est = encoder.estimate(sparse_input).expect("sparse est");
        let sparse_buf = encoder
            .encode(EncodeInput::slices(&sparse_slices).with_validity(&validity))
            .expect("sparse enc");
        let sparse_actual = sparse_buf.compressed_bytes() as u64;
        assert_eq!(sparse_est.anchor_mode(), sparse_buf.as_page().anchor_mode());
        assert!(
            sparse_est.estimated_bytes().abs_diff(sparse_actual) * 100 <= sparse_actual * 15,
            "sparse-null estimate {} must track actual {sparse_actual}",
            sparse_est.estimated_bytes(),
        );
    }
}
