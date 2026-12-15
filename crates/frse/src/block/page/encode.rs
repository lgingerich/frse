//! Direct encode-to-wire ([`FrseEncoder`], [`FrseCodec::encode`], [`FrseCodec::encode_with`])
//! emitting the compact `16 + 4*k`-byte directory-indexed `FRSE` (`version = 1`) wire format
//! directly into [`FrseBuf<Vec<u8>>`] or a caller-owned `Vec<u8>`.

use super::{FrseBuf, FrsePage};
use crate::block::encode::anchor::{
    ConstPrefixStripped, Delta16Anchors, Delta16Residuals, ExactConstPrefix,
    SortedWholeDictionaryAnchors, deduplicate_whole_dictionary_rows, detect_exact_const_prefix,
    encode_delta16_prefix_lens,
};
use crate::block::encode::estimate::{ModeEstimate, estimate_block_mode};
use crate::block::encode::inspect::{AnchorSample, collect_anchor_sample};
use crate::block::encode::radix_prefix::{
    DeferredRadixMultiPrefix, RadixMultiPrefixResult, try_discover_and_emit_radix_multi_prefix,
    try_emit_radix_multi_prefix_with_kept, try_replace_with_deferred_radix_multi_prefix,
};
use crate::block::encode::residual::{
    DeferredRadix, EmittedResidual, FastResidual, RadixBudget, RawResidualSpec, SharedSymbolCtx,
    emit_fast_residual_into, emit_or_defer_radix_step, emit_raw_into,
    emit_shared_symbol_or_radix_or_raw_into, emit_symbol_or_radix_or_raw_into,
    try_emit_prebuilt_radix_into,
};
use crate::block::encode::select::{
    BlockPlan, FramedPlan, PrebuiltRadixPlan, WholeDictionaryCandidate, plan_block_for_encode,
};
use crate::block::encode::{COMPACT_ANCHOR_MIN_BYTES, effective_block_config};
use crate::block::layout::{
    BlockHeader, FLAG_ALL_ASCII, FLAG_ALL_NULL, FLAG_CONST_PREFIX_ALLOWS_EMPTY,
    FLAG_EXTERNAL_SYMBOL_TABLE, FLAG_HAS_CHECKSUM, FLAG_HAS_CONST_PREFIX, FLAG_HAS_EXCEPTIONS,
    FLAG_HAS_NULLS, FLAG_RADIX_MULTI_PREFIX, FLAG_SORTED_UNIQUE, SLOT_AUX, SLOT_CONST_PREFIX,
    SLOT_DICT_IDS, SLOT_DICT_PAGE, SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_VALIDITY, ValidatedLayout,
    WireBlockBuilder,
};
use crate::block::shared_dict::FrseSharedDict;
use crate::block::wire_cost;
use crate::block::{
    AnchorMode, DELTA16_GROUP_SIZE, EncodeInput, EncodeSource, FrseCodec, ResidualMode,
};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::{EncodeScratch, SymbolTable};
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
        self.encode_into_vec(input, None, &mut wire)?;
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
        self.encode_into_vec(input, None, out)?;
        let layout = ValidatedLayout::parse(out)?;
        Ok(FrsePage {
            bytes: out.as_slice(),
            layout,
            external_dict: None,
        })
    }

    /// Train a reusable cross-page [`FrseSharedDict`] on `input` using this encoder's
    /// [`CodecConfig`] and scratch workspace.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn train_shared_dict(
        &mut self,
        input: EncodeInput<'_>,
    ) -> Result<FrseSharedDict, FrseError> {
        dispatch_encode_input!(input, |rows_source| FrseSharedDict::train_from_source(
            &rows_source,
            &self.config,
            &mut self.scratch,
        ))
    }

    /// Encode `input` against an external [`FrseSharedDict`] into a newly owned, right-sized
    /// wire buffer.
    ///
    /// Framed `Symbol` pages omit `SLOT_SYMBOL_TABLE` and set `FLAG_EXTERNAL_SYMBOL_TABLE`;
    /// pages that prefer `WholeDictionary`, `Radix`, `Raw`, or a local `SymbolTable` (for example
    /// on a distribution shift) emit self-contained wire pages that also open via
    /// [`FrsePage::open_with_dict`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode_with_dict(
        &mut self,
        input: EncodeInput<'_>,
        dict: &FrseSharedDict,
    ) -> Result<Vec<u8>, FrseError> {
        let mut wire = Vec::new();
        self.encode_into_vec(input, Some(dict), &mut wire)?;
        shrink_if_oversized(&mut wire);
        Ok(wire)
    }

    /// Single-pass encode for the first page of a multi-page column chunk: trains an
    /// [`FrseSharedDict`] on `input` only if the planner selects the framed `Symbol` path and the
    /// emitted page actually uses `FLAG_EXTERNAL_SYMBOL_TABLE`.
    ///
    /// Pages that select `WholeDictionary`, `Radix`, `RowLz`, or `Raw` incur zero dictionary
    /// training overhead and return `(wire, None)` with a self-contained page. When `Some(dict)` is
    /// returned, `wire` omits `SLOT_SYMBOL_TABLE` and must be opened with `dict` (and subsequent
    /// pages in the column chunk can pass `&dict` to [`Self::encode_with_dict`]).
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode_training_shared_dict(
        &mut self,
        input: EncodeInput<'_>,
    ) -> Result<(Vec<u8>, Option<FrseSharedDict>), FrseError> {
        let mut wire = Vec::new();
        let mut trained = None;
        dispatch_encode_input!(input, |rows_source| encode_source_into(
            rows_source,
            &self.config,
            SharedDictArg::Train(&mut trained),
            &mut self.scratch,
            &mut wire,
        ))?;
        shrink_if_oversized(&mut wire);
        Ok((wire, trained))
    }

    /// Clear `out`, encode `input` against `dict` directly into `out` without shrinking `out`'s
    /// existing capacity, and return a zero-copy [`FrsePage`] borrowing `out` and `dict`.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] if offsets, views, or validity bounds are invalid, or
    /// [`FrseError::LimitExceeded`] if block dimensions exceed wire limits.
    pub fn encode_into_with_dict<'a>(
        &mut self,
        input: EncodeInput<'_>,
        dict: &'a FrseSharedDict,
        out: &'a mut Vec<u8>,
    ) -> Result<FrsePage<'a>, FrseError> {
        self.encode_into_vec(input, Some(dict), out)?;
        let layout = ValidatedLayout::parse(out)?;
        let external_dict = layout.header().external_symbol_table().then_some(dict);
        Ok(FrsePage {
            bytes: out.as_slice(),
            layout,
            external_dict,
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
        shared_dict: Option<&FrseSharedDict>,
        out: &mut Vec<u8>,
    ) -> Result<(), FrseError> {
        let arg = match shared_dict {
            Some(dict) => SharedDictArg::Use(dict),
            None => SharedDictArg::None,
        };
        dispatch_encode_input!(input, |rows_source| encode_source_into(
            rows_source,
            &self.config,
            arg,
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

    /// Train a reusable cross-page [`FrseSharedDict`] on `input` using this codec's
    /// configuration.
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] or [`FrseError::LimitExceeded`] on invalid inputs.
    pub fn train_shared_dict(&self, input: EncodeInput<'_>) -> Result<FrseSharedDict, FrseError> {
        FrseEncoder::with_config(self.config).train_shared_dict(input)
    }

    /// Encode `input` against an external [`FrseSharedDict`] into a newly owned wire buffer.
    ///
    /// Open the returned bytes with [`FrsePage::open_with_dict`] or
    /// [`FrsePage::open_trusted_with_dict`].
    ///
    /// # Errors
    /// Returns [`FrseError::InvalidInput`] or [`FrseError::LimitExceeded`] on invalid inputs.
    pub fn encode_with_dict(
        &self,
        input: EncodeInput<'_>,
        dict: &FrseSharedDict,
    ) -> Result<Vec<u8>, FrseError> {
        FrseEncoder::with_config(self.config).encode_with_dict(input, dict)
    }
}

fn estimate_source<'a, R: RowSource<'a>>(
    rows: &R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> SizeEstimate {
    let row_count = rows.len();
    let null_count = rows.null_count();
    let validity_len = wire_cost::validity_wire_len(row_count, null_count, config.store_validity());
    let has_validity_section = validity_len > 0;
    let checksum_len = wire_cost::checksum_wire_len(config.checksum());

    if null_count == row_count {
        let section_count = usize::from(row_count > 0);
        let row_lens_bytes = if row_count > 0 {
            wire_cost::estimate_indexed_packed_u32_range(row_count, 0..=0) as u64
        } else {
            0
        };
        let header_len = wire_cost::header_and_dir_wire_len(section_count) as u64;
        return SizeEstimate {
            estimated_bytes: header_len + checksum_len as u64 + row_lens_bytes,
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
        prefix,
        has_exceptions,
    } = estimate_block_mode(rows, &sample, &effective_config, scratch);
    let section_count = match anchor_mode {
        AnchorMode::WholeDictionary => wire_cost::whole_dict_section_count(has_validity_section),
        AnchorMode::Delta16 | AnchorMode::Direct => {
            wire_cost::framed_section_count(wire_cost::FramedSectionSpec {
                anchor_mode,
                residual_mode,
                row_count: narrow(row_count),
                prefix,
                has_validity_section,
                has_exceptions,
                has_raw_payload: residual_mode == ResidualMode::Raw,
            })
        }
    };
    let framing_overhead =
        (wire_cost::header_and_dir_wire_len(section_count) + validity_len + checksum_len) as u64;
    SizeEstimate {
        estimated_bytes: framing_overhead + body_wire_bytes,
        anchor_mode,
        residual_mode,
    }
}

enum SharedDictArg<'a> {
    None,
    Use(&'a FrseSharedDict),
    Train(&'a mut Option<FrseSharedDict>),
}

fn encode_source_into<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    shared_dict: SharedDictArg<'_>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    out.clear();
    let row_count = rows.len();
    if rows.null_count() == row_count {
        return finish_zero_payload_appending(rows, config, 0, out);
    }

    let sample = collect_anchor_sample(&rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let (plan, prebuilt_radix) = plan_block_for_encode(
        &sample,
        &effective_config,
        WholeDictionaryCandidate::Included,
        false,
    );
    let (rows, framed_plan, prebuilt_radix) = match plan {
        BlockPlan::WholeDictionary => {
            match encode_whole_dictionary_into(rows, &effective_config, scratch, out)? {
                WholeDictOutcome::Emitted => return Ok(()),
                WholeDictOutcome::Fallback(rows) => {
                    let (fb_plan, fb_prebuilt) = plan_block_for_encode(
                        &sample,
                        &effective_config,
                        WholeDictionaryCandidate::Excluded,
                        false,
                    );
                    let framed = match fb_plan {
                        BlockPlan::Framed(framed) => framed,
                        BlockPlan::WholeDictionary => {
                            unreachable!("WholeDictionary disabled on fallback selection")
                        }
                    };
                    (rows, framed, fb_prebuilt)
                }
            }
        }
        BlockPlan::Framed(framed) => (rows, framed, prebuilt_radix),
    };

    emit_framed_with_shared_dict(
        rows,
        (config, &effective_config),
        (framed_plan, prebuilt_radix, &sample),
        shared_dict,
        scratch,
        out,
    )
}

fn emit_framed_with_shared_dict<'a, R: RowSource<'a>>(
    rows: R,
    (config, effective_config): (&CodecConfig, &CodecConfig),
    (framed_plan, prebuilt_radix, sample): (
        FramedPlan,
        Option<PrebuiltRadixPlan<'a>>,
        &AnchorSample<'a>,
    ),
    shared_dict: SharedDictArg<'_>,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let (trained, out_slot) = match shared_dict {
        SharedDictArg::None => (None, None),
        SharedDictArg::Use(dict) => {
            let mut ctx = FramedEmitCtx {
                config: effective_config,
                shared_dict: Some(dict),
                skip_local_shared_fallback: false,
                extra_flags: 0,
                skip_symbol: false,
                scratch,
            };
            return encode_framed_plan_appending(
                rows,
                framed_plan,
                prebuilt_radix,
                sample,
                &mut ctx,
                out,
            );
        }
        SharedDictArg::Train(out_dict) => {
            let trained = matches!(
                framed_plan,
                FramedPlan::Delta16 { skip_symbol: false }
                    | FramedPlan::Direct { skip_symbol: false }
            )
            .then(|| FrseSharedDict::train_from_source(&rows, config, scratch).ok())
            .flatten();
            (trained, Some(out_dict))
        }
    };
    let mut ctx = FramedEmitCtx {
        config: effective_config,
        shared_dict: trained.as_ref(),
        skip_local_shared_fallback: trained.is_some(),
        extra_flags: 0,
        skip_symbol: false,
        scratch,
    };
    encode_framed_plan_appending(rows, framed_plan, prebuilt_radix, sample, &mut ctx, out)?;
    if let (Some(dict), Some(out_dict)) = (trained, out_slot)
        && ValidatedLayout::parse(out)?
            .header()
            .external_symbol_table()
    {
        *out_dict = Some(dict);
    }
    Ok(())
}

struct FramedEmitCtx<'a> {
    config: &'a CodecConfig,
    shared_dict: Option<&'a FrseSharedDict>,
    skip_local_shared_fallback: bool,
    extra_flags: u16,
    skip_symbol: bool,
    scratch: &'a mut EncodeScratch,
}

/// Encode a `Framed` block (`Delta16` or `Direct`) appending directly onto `out` (reused by both
/// top-level blocks and `WholeDictionary`'s recursive `dict_page` with `FLAG_SORTED_UNIQUE`).
fn encode_framed_appending<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    extra_flags: u16,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let sample = collect_anchor_sample(&rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let is_sorted_unique = (extra_flags & FLAG_SORTED_UNIQUE) != 0;
    let (raw_plan, prebuilt_radix) = plan_block_for_encode(
        &sample,
        &effective_config,
        WholeDictionaryCandidate::Excluded,
        is_sorted_unique,
    );
    let plan = match raw_plan {
        BlockPlan::Framed(framed) => framed,
        BlockPlan::WholeDictionary => {
            unreachable!("WholeDictionary excluded for framed encoding")
        }
    };
    let mut ctx = FramedEmitCtx {
        config: &effective_config,
        shared_dict: None,
        skip_local_shared_fallback: false,
        extra_flags,
        skip_symbol: false,
        scratch,
    };
    encode_framed_plan_appending(rows, plan, prebuilt_radix, &sample, &mut ctx, out)
}

fn encode_framed_plan_appending<'a, R: RowSource<'a>>(
    rows: R,
    plan: FramedPlan,
    prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
    sample: &AnchorSample<'a>,
    ctx: &mut FramedEmitCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    match plan {
        FramedPlan::RadixFast(radix) if radix.anchor_mode == AnchorMode::Delta16 => {
            ctx.skip_symbol = false;
            encode_delta16_appending(rows, sample, prebuilt_radix, ctx, out)
        }
        FramedPlan::RadixFast(_) => {
            ctx.skip_symbol = false;
            encode_direct_appending(rows, sample, prebuilt_radix, ctx, out)
        }
        FramedPlan::Delta16 { skip_symbol } => {
            ctx.skip_symbol = skip_symbol;
            encode_delta16_appending(rows, sample, None, ctx, out)
        }
        FramedPlan::Direct { skip_symbol } => {
            ctx.skip_symbol = skip_symbol;
            encode_direct_appending(rows, sample, None, ctx, out)
        }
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

#[inline]
fn has_validity_section<'a, R: RowSource<'a>>(rows: &R, config: &CodecConfig) -> bool {
    config.store_validity() && rows.has_nulls() && rows.null_count() < rows.len()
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

fn finish_zero_payload_appending<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    extra_flags: u16,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let expected_slots =
        usize::from(has_validity_section(&rows, config)) + usize::from(row_count > 0);
    let mut builder = WireBlockBuilder::new_appending(out, 64, expected_slots);
    let stored_nulls = push_optional_validity(&rows, config, &mut builder)?;
    let flags = base_flags(stored_nulls, row_count, true, config.checksum()) | extra_flags;
    if row_count > 0 {
        let lens_start = builder.begin_section(SLOT_ROW_LENS);
        write_indexed_packed_u32_constant(0, row_count, builder.buf_mut());
        builder.finish_section(SLOT_ROW_LENS, lens_start)?;
    }
    builder.finish(BlockHeader::new(
        AnchorMode::Direct,
        ResidualMode::Empty,
        flags,
        narrow(row_count),
        0,
    ))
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
        finish_zero_payload_appending(rows, config, 0, out)?;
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
    let has_val = has_validity_section(&rows, config);
    let validity_hint = if has_val { row_count.div_ceil(8) } else { 0 };
    let mut builder = WireBlockBuilder::new_in(
        out,
        64 + validity_hint + anchor_data.len().min(total_raw as usize) + row_count / 2,
        wire_cost::whole_dict_section_count(has_val),
    );
    let null_count = push_optional_validity(&rows, config, &mut builder)?;

    let dict_start = builder.begin_section(SLOT_DICT_PAGE);
    emit_whole_dict_page_appending(
        &anchor_offsets,
        &anchor_data,
        all_ascii,
        config,
        scratch,
        builder.buf_mut(),
    )?;
    builder.finish_section(SLOT_DICT_PAGE, dict_start)?;

    let ids_start = builder.begin_section(SLOT_DICT_IDS);
    mini_ids.write_indexed_wire(builder.buf_mut());
    builder.finish_section(SLOT_DICT_IDS, ids_start)?;

    let flags = base_flags(null_count, row_count, all_ascii, config.checksum());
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

/// Emit `WholeDictionary`'s embedded `SLOT_DICT_PAGE` directly onto `out` as a recursive `Framed`
/// `FrsePage` (`FLAG_SORTED_UNIQUE`, `whole_dictionary = false`, `store_validity = false`,
/// `checksum = false`), keeping zero-copy `Direct + Raw` when `anchor_data.len() < 512` or when
/// compression does not clear `anchor_compact_margin_percent()`.
fn emit_whole_dict_page_appending(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    all_ascii: bool,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let distinct = anchor_offsets.len() - 1;
    let row_lens_wire = wire_cost::indexed_packed_u32_lens_wire_len(anchor_offsets);
    let flat_page_len =
        wire_cost::flat_dict_page_wire_len(narrow(distinct), row_lens_wire, anchor_data.len());

    if anchor_data.len() >= COMPACT_ANCHOR_MIN_BYTES {
        let dict_config = config
            .with_whole_dictionary(false)
            .with_store_validity(false)
            .with_checksum(false);
        let dict_rows = FlatRows::new_at(anchor_data, anchor_offsets, None, 0)
            .expect("sorted whole-dictionary anchor offsets are valid");
        let start = out.len();
        encode_framed_appending(dict_rows, &dict_config, FLAG_SORTED_UNIQUE, scratch, out)?;
        let compact_len = out.len() - start;
        let mode_flags = u16::from_le_bytes([out[start + 6], out[start + 7]]);
        let mode_bits = mode_flags & 0x001F;
        let has_extra_framing =
            (mode_flags & (FLAG_HAS_CONST_PREFIX | FLAG_RADIX_MULTI_PREFIX)) != 0;
        let is_direct_raw = !has_extra_framing && mode_bits == ((ResidualMode::Raw as u16) << 2);
        let compact_max_pct = 100 - config.anchor_compact_margin_percent();
        if is_direct_raw || compact_len * 100 <= flat_page_len * compact_max_pct {
            return Ok(());
        }
        out.truncate(start);
    }

    emit_direct_raw_dict_page_appending(anchor_offsets, anchor_data, all_ascii, out)
}

fn emit_direct_raw_dict_page_appending(
    anchor_offsets: &[u32],
    anchor_data: &[u8],
    all_ascii: bool,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let distinct = anchor_offsets.len() - 1;
    let raw_nonempty = !anchor_data.is_empty();
    let residual_mode = if raw_nonempty {
        ResidualMode::Raw
    } else {
        ResidualMode::Empty
    };
    let expected_slots = 1 + usize::from(raw_nonempty);
    let mut builder =
        WireBlockBuilder::new_appending(out, 32 + anchor_data.len() + distinct / 4, expected_slots);
    emit_row_lens_section(anchor_offsets, &mut builder)?;
    if raw_nonempty {
        builder.push_section(SLOT_RESIDUALS, anchor_data)?;
    }
    let flags = base_flags(0, distinct, all_ascii, false) | FLAG_SORTED_UNIQUE;
    builder.finish(BlockHeader::new(
        AnchorMode::Direct,
        residual_mode,
        flags,
        narrow(distinct),
        narrow(anchor_data.len()),
    ))
}

/// Detect an exact global `const_prefix` for `Delta16`, requiring it to clear both the standard
/// threshold and the leader savings floor (`leaders * cp.len() > 4 + cp.len()`).
fn delta16_const_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
) -> (ExactConstPrefix<'a>, &'a [u8]) {
    let exact_cp = if config.allow_const_prefix() && !sample.sample_const_prefix.is_empty() {
        detect_exact_const_prefix(rows, sample.sample_const_prefix)
    } else {
        ExactConstPrefix::EMPTY
    };
    let leaders = (exact_cp.nonempty_rows as usize).div_ceil(DELTA16_GROUP_SIZE);
    let cp = if exact_cp.clears_standard_threshold()
        && leaders.saturating_mul(exact_cp.cp.len()) > 4 + exact_cp.cp.len()
    {
        exact_cp.cp
    } else {
        &[]
    };
    (exact_cp, cp)
}

fn emit_delta16_residuals_into<'a, R: RowSource<'a>>(
    residual_view: &Delta16Residuals<'_, R>,
    cp_len: usize,
    raw: RawResidualSpec,
    prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
    ctx: &mut FramedEmitCtx<'_>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    let total_res = u64_to_usize(raw.total_bytes);
    if total_res == 0 && cp_len > 0 {
        return emit_raw_into(residual_view, 0, raw.group_offsets, builder);
    }
    if let Some(PrebuiltRadixPlan::Delta16 {
        expected_cp_len,
        radix,
    }) = prebuilt_radix
        && cp_len == expected_cp_len as usize
    {
        let ceiling =
            wire_cost::raw_residual_wire_len(residual_view.len(), total_res, raw.group_offsets);
        if let Some(emitted) = try_emit_prebuilt_radix_into(
            residual_view,
            radix,
            RadixBudget::new(total_res, ceiling, 0),
            builder,
        )? {
            return Ok(emitted);
        }
    }
    if total_res == 0 {
        return Ok(EmittedResidual::new(ResidualMode::Empty, false, true));
    }
    let deferred_radix = if ctx.config.allow_radix() {
        match emit_fast_residual_into(residual_view, None, raw, builder)? {
            FastResidual::Emitted(emitted) => return Ok(emitted),
            FastResidual::Deferred(candidate) => candidate,
        }
    } else {
        None
    };
    emit_framed_residuals_into(residual_view, raw, false, deferred_radix, ctx, builder)
}

fn encode_delta16_appending<'a, R: RowSource<'a>>(
    rows: R,
    sample: &AnchorSample<'a>,
    prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
    ctx: &mut FramedEmitCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let (exact_cp, cp) = delta16_const_prefix(&rows, sample, ctx.config);
    let Delta16Anchors {
        prefix_lens,
        row_out_offsets,
        total_raw_bytes,
        total_residual_bytes,
        all_ascii,
    } = encode_delta16_prefix_lens(&rows, cp.len());
    if total_raw_bytes == 0 {
        return finish_zero_payload_appending(rows, ctx.config, ctx.extra_flags, out);
    }
    let total_res = u64_to_usize(total_residual_bytes);
    let expected_slots =
        3 + usize::from(has_validity_section(&rows, ctx.config)) + usize::from(!cp.is_empty());
    let mut builder = WireBlockBuilder::new_appending(out, 64 + total_res / 2, expected_slots);
    let null_count = push_optional_validity(&rows, ctx.config, &mut builder)?;
    if !cp.is_empty() {
        builder.push_section(SLOT_CONST_PREFIX, cp)?;
    }
    emit_row_lens_section(&row_out_offsets, &mut builder)?;
    let aux_start = builder.begin_section(SLOT_AUX);
    write_indexed_packed(prefix_lens.as_slice(), builder.buf_mut());
    builder.finish_section(SLOT_AUX, aux_start)?;

    let allows_empty =
        !cp.is_empty() && exact_cp.allows_empty(rows.has_nulls(), ctx.config.store_validity());
    let raw = RawResidualSpec {
        total_bytes: total_residual_bytes,
        group_offsets: !cp.is_empty() && (null_count > 0 || allows_empty),
    };
    let residual_view = Delta16Residuals {
        rows: &rows,
        prefix_lens: &prefix_lens,
        cp_len: narrow(cp.len()),
    };
    let emitted = emit_delta16_residuals_into(
        &residual_view,
        cp.len(),
        raw,
        prebuilt_radix,
        ctx,
        &mut builder,
    )?;

    finish_framed_header(
        builder,
        emitted,
        FramedHeaderMeta {
            anchor_mode: AnchorMode::Delta16,
            null_count,
            row_count: narrow(row_count),
            total_raw_bytes: narrow(total_raw_bytes),
            all_ascii,
            const_prefix_allows_empty: (!cp.is_empty()).then_some(allows_empty),
            radix_multi_prefix: false,
        },
        ctx,
    )
}

/// Verified `const_prefix` parameters for a `Direct` block emission.
struct DirectConstPrefixPlan<'a> {
    cp: &'a [u8],
    standard: bool,
    allows_empty: bool,
    raw_group_offsets: bool,
    body_bytes: u32,
}

struct DirectPayloadResult {
    emitted: EmittedResidual,
    used_cp: Option<bool>,
    used_rmp: bool,
}

impl DirectPayloadResult {
    #[inline]
    const fn with_cp(emitted: EmittedResidual, used_cp: Option<bool>) -> Self {
        Self {
            emitted,
            used_cp,
            used_rmp: false,
        }
    }

    #[inline]
    const fn rmp(emitted: EmittedResidual) -> Self {
        Self {
            emitted,
            used_cp: None,
            used_rmp: true,
        }
    }
}

/// Outcome of the 3-step Direct Radix fast-path (`(cp+)Radix4`, `RadixMultiPrefix`, `(cp+)Radix64`).
enum DirectRadixFastOutcome<'a> {
    Emitted(DirectPayloadResult),
    Deferred {
        radix: Option<DeferredRadix>,
        rmp: Option<Box<DeferredRadixMultiPrefix<'a>>>,
    },
}

fn try_direct_radix_step<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    plan: &DirectConstPrefixPlan<'a>,
    cp_stripped_sample: Option<&RadixSample<'_>>,
    (budget, is_radix64): (RadixBudget, bool),
    builder: &mut WireBlockBuilder<'_>,
) -> Result<FastResidual, FrseError> {
    let valid_count = rows.len() - rows.null_count();
    if let Some(stripped_sample) = cp_stripped_sample {
        if !stripped_sample.tail_admits_radix(valid_count) {
            return Ok(FastResidual::Deferred(None));
        }
        let stripped = ConstPrefixStripped {
            rows,
            cp_len: narrow(plan.cp.len()),
        };
        let cp_budget = RadixBudget {
            total_bytes: u64::from(plan.body_bytes),
            ..budget
        };
        emit_or_defer_radix_step(&stripped, stripped_sample, cp_budget, is_radix64, builder)
    } else if plan.cp.is_empty() {
        let plain_budget = RadixBudget {
            extra_meta_bytes: 0,
            ..budget
        };
        emit_or_defer_radix_step(rows, &sample.radix, plain_budget, is_radix64, builder)
    } else {
        Ok(FastResidual::Deferred(None))
    }
}

#[inline]
fn direct_radix_budget(
    plan: &DirectConstPrefixPlan<'_>,
    row_count: usize,
    total_raw_bytes: usize,
) -> RadixBudget {
    if plan.cp.is_empty() {
        RadixBudget::new(total_raw_bytes, total_raw_bytes, 0)
    } else if plan.standard {
        RadixBudget::new(
            total_raw_bytes,
            wire_cost::raw_residual_wire_len(
                row_count,
                plan.body_bytes as usize,
                plan.raw_group_offsets,
            ),
            0,
        )
    } else {
        RadixBudget::new(total_raw_bytes, total_raw_bytes, 4 + plan.cp.len())
    }
}

fn apply_direct_radix_fast_result<'a>(
    fast: FastResidual,
    plan: &DirectConstPrefixPlan<'_>,
    deferred_radix: &mut Option<DeferredRadix>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<DirectRadixFastOutcome<'a>>, FrseError> {
    match fast {
        FastResidual::Emitted(mut emitted) => {
            let used_cp = emit_optional_direct_cp(plan, &mut emitted, builder)?;
            Ok(Some(DirectRadixFastOutcome::Emitted(
                DirectPayloadResult::with_cp(emitted, used_cp),
            )))
        }
        FastResidual::Deferred(cand) => {
            if plan.cp.is_empty() || plan.standard {
                *deferred_radix = cand;
            }
            Ok(None)
        }
    }
}

/// Fast-path Radix priority order when the tail alphabet admits Radix:
///   1. `(const_prefix +) Radix4` (`SkeletonNibble16` / `Nibble16`, 4 bits/char).
///   2. `RadixMultiPrefix` (prefers 4-bit Radix4 over 6-bit Radix64).
///   3. `(const_prefix +) Radix64` (6 bits/char).
fn try_direct_radix_fast_paths<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    plan: &DirectConstPrefixPlan<'a>,
    total_raw_bytes: usize,
    allow_rmp: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<DirectRadixFastOutcome<'a>, FrseError> {
    let row_count = rows.len();
    let budget = direct_radix_budget(plan, row_count, total_raw_bytes);
    let cp_stripped_sample = (!plan.cp.is_empty() && plan.body_bytes > 0).then(|| {
        let stripped = ConstPrefixStripped {
            rows,
            cp_len: narrow(plan.cp.len()),
        };
        RadixSample::from_source(&stripped)
    });
    let mut deferred_radix = None;
    let r4 = try_direct_radix_step(
        rows,
        sample,
        plan,
        cp_stripped_sample.as_ref(),
        (budget, false),
        builder,
    )?;
    if let Some(done) = apply_direct_radix_fast_result(r4, plan, &mut deferred_radix, builder)? {
        return Ok(done);
    }
    let mut deferred_rmp = None;
    if allow_rmp {
        let rmp_ceiling = if plan.standard {
            (4 + plan.cp.len())
                .saturating_add(u64_to_usize(budget.ceiling_bytes))
                .min(total_raw_bytes)
        } else {
            total_raw_bytes
        };
        match try_discover_and_emit_radix_multi_prefix(rows, sample, rmp_ceiling, builder)? {
            RadixMultiPrefixResult::Emitted(emitted) => {
                return Ok(DirectRadixFastOutcome::Emitted(DirectPayloadResult::rmp(
                    emitted,
                )));
            }
            RadixMultiPrefixResult::Deferred(cand) => deferred_rmp = Some(cand),
            RadixMultiPrefixResult::None => {}
        }
    }
    if deferred_radix.is_none() {
        let r64 = try_direct_radix_step(
            rows,
            sample,
            plan,
            cp_stripped_sample.as_ref(),
            (budget, true),
            builder,
        )?;
        if let Some(done) = apply_direct_radix_fast_result(r64, plan, &mut deferred_radix, builder)?
        {
            return Ok(done);
        }
    }
    Ok(DirectRadixFastOutcome::Deferred {
        radix: deferred_radix,
        rmp: deferred_rmp,
    })
}

fn emit_optional_direct_cp(
    plan: &DirectConstPrefixPlan<'_>,
    emitted: &mut EmittedResidual,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<bool>, FrseError> {
    if plan.cp.is_empty() {
        return Ok(None);
    }
    builder.push_section(SLOT_CONST_PREFIX, plan.cp)?;
    emitted.all_ascii &= plan.cp.is_ascii();
    Ok(Some(plan.allows_empty))
}

fn build_direct_const_prefix_plan<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    config: &CodecConfig,
    null_count: u32,
    total_raw_bytes: usize,
) -> DirectConstPrefixPlan<'a> {
    let exact_cp = if config.allow_const_prefix() && !sample.sample_const_prefix.is_empty() {
        detect_exact_const_prefix(rows, sample.sample_const_prefix)
    } else {
        ExactConstPrefix::EMPTY
    };
    let cp_allows_empty =
        !exact_cp.cp.is_empty() && exact_cp.allows_empty(rows.has_nulls(), config.store_validity());
    DirectConstPrefixPlan {
        cp: exact_cp.cp,
        standard: exact_cp.clears_standard_threshold(),
        allows_empty: cp_allows_empty,
        raw_group_offsets: !exact_cp.cp.is_empty() && (null_count > 0 || cp_allows_empty),
        body_bytes: narrow(
            total_raw_bytes - (exact_cp.nonempty_rows as usize).saturating_mul(exact_cp.cp.len()),
        ),
    }
}

/// Fast-path emission using the pre-discovered Tier-1 `Direct` Radix candidate, avoiding
/// redundant `detect_exact_const_prefix`, `Radix4Candidate::discover`, entropy checks, and
/// `RadixMultiPrefix` discovery. Returns `Ok(None)` (leaving `builder` rolled back) if the full
/// block diverges from the sample.
fn try_emit_prebuilt_direct_radix<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    prebuilt: PrebuiltRadixPlan<'a>,
    (null_count, total_raw_bytes): (u32, usize),
    config: &CodecConfig,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<DirectPayloadResult>, FrseError> {
    match prebuilt {
        PrebuiltRadixPlan::DirectPlain(radix) => {
            let budget = RadixBudget::new(total_raw_bytes, total_raw_bytes, 0);
            if let Some(emitted) = try_emit_prebuilt_radix_into(rows, radix, budget, builder)? {
                return Ok(Some(DirectPayloadResult::with_cp(emitted, None)));
            }
        }
        PrebuiltRadixPlan::DirectMultiPrefix { kept } => {
            if let RadixMultiPrefixResult::Emitted(emitted) =
                try_emit_radix_multi_prefix_with_kept(rows, &kept, total_raw_bytes, builder)?
            {
                return Ok(Some(DirectPayloadResult::rmp(emitted)));
            }
        }
        PrebuiltRadixPlan::DirectConstPrefix {
            expected_cp_len,
            radix,
        } => {
            let plan =
                build_direct_const_prefix_plan(rows, sample, config, null_count, total_raw_bytes);
            if plan.cp.len() == expected_cp_len as usize && plan.body_bytes > 0 {
                let budget = RadixBudget {
                    total_bytes: u64::from(plan.body_bytes),
                    ..direct_radix_budget(&plan, rows.len(), total_raw_bytes)
                };
                let stripped = ConstPrefixStripped {
                    rows,
                    cp_len: narrow(plan.cp.len()),
                };
                if let Some(mut emitted) =
                    try_emit_prebuilt_radix_into(&stripped, radix, budget, builder)?
                {
                    let used_cp = emit_optional_direct_cp(&plan, &mut emitted, builder)?;
                    return Ok(Some(DirectPayloadResult::with_cp(emitted, used_cp)));
                }
            }
        }
        PrebuiltRadixPlan::Delta16 { .. } => {}
    }
    Ok(None)
}

fn encode_direct_appending<'a, R: RowSource<'a>>(
    rows: R,
    sample: &AnchorSample<'a>,
    prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
    ctx: &mut FramedEmitCtx<'_>,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let (row_out_offsets, total_raw_bytes) = rows.collect_row_offsets();
    if total_raw_bytes == 0 {
        return finish_zero_payload_appending(rows, ctx.config, ctx.extra_flags, out);
    }
    let expected_slots = 4 + usize::from(has_validity_section(&rows, ctx.config));
    let mut builder =
        WireBlockBuilder::new_appending(out, 64 + total_raw_bytes / 2, expected_slots);
    let null_count = push_optional_validity(&rows, ctx.config, &mut builder)?;
    emit_row_lens_section(&row_out_offsets, &mut builder)?;

    let res = if let Some(prebuilt) = prebuilt_radix
        && let Some(done) = try_emit_prebuilt_direct_radix(
            &rows,
            sample,
            prebuilt,
            (null_count, total_raw_bytes),
            ctx.config,
            &mut builder,
        )? {
        done
    } else {
        let plan =
            build_direct_const_prefix_plan(&rows, sample, ctx.config, null_count, total_raw_bytes);
        emit_direct_payload_and_prefix(&rows, sample, &plan, total_raw_bytes, ctx, &mut builder)?
    };

    let all_ascii = res.emitted.all_ascii;
    finish_framed_header(
        builder,
        res.emitted,
        FramedHeaderMeta {
            anchor_mode: AnchorMode::Direct,
            null_count,
            row_count: narrow(row_count),
            total_raw_bytes: narrow(total_raw_bytes),
            all_ascii,
            const_prefix_allows_empty: res.used_cp,
            radix_multi_prefix: res.used_rmp,
        },
        ctx,
    )
}

fn emit_direct_payload_and_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &AnchorSample<'a>,
    plan: &DirectConstPrefixPlan<'a>,
    total_raw_bytes: usize,
    ctx: &mut FramedEmitCtx<'_>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<DirectPayloadResult, FrseError> {
    let branch_cp = builder.checkpoint();
    let branch_base_len = builder.buf_mut().len();
    let (deferred_radix, deferred_rmp) = if ctx.config.allow_radix() && sample.tail_admits_radix() {
        match try_direct_radix_fast_paths(
            rows,
            sample,
            plan,
            total_raw_bytes,
            ctx.config.allow_radix_multi_prefix(),
            builder,
        )? {
            DirectRadixFastOutcome::Emitted(done) => return Ok(done),
            DirectRadixFastOutcome::Deferred { radix, rmp } => (radix, rmp),
        }
    } else {
        (None, None)
    };

    let mine_lp = ctx.config.allow_long_prefix();
    let skip_cp_for_shared_lp = plan.standard
        && ctx
            .shared_dict
            .is_some_and(|dict| dict.has_long_prefix_starting_with(plan.cp));
    let (emitted, used_cp) = if plan.standard && !skip_cp_for_shared_lp {
        builder.push_section(SLOT_CONST_PREFIX, plan.cp)?;
        let stripped = ConstPrefixStripped {
            rows,
            cp_len: narrow(plan.cp.len()),
        };
        let raw = RawResidualSpec {
            total_bytes: u64::from(plan.body_bytes),
            group_offsets: plan.raw_group_offsets,
        };
        let mut em =
            emit_framed_residuals_into(&stripped, raw, mine_lp, deferred_radix, ctx, builder)?;
        em.all_ascii &= plan.cp.is_ascii();
        (em, Some(plan.allows_empty))
    } else {
        let raw = RawResidualSpec {
            total_bytes: total_raw_bytes as u64,
            group_offsets: false,
        };
        let unstripped_radix = if skip_cp_for_shared_lp {
            None
        } else {
            deferred_radix
        };
        let em = emit_framed_residuals_into(rows, raw, mine_lp, unstripped_radix, ctx, builder)?;
        (em, None)
    };

    if let Some(rmp) = deferred_rmp {
        let branch_wire_bytes =
            (builder.buf_mut().len() - branch_base_len) + if used_cp.is_some() { 4 } else { 0 };
        if let Some(rmp_emitted) = try_replace_with_deferred_radix_multi_prefix(
            rows,
            *rmp,
            branch_cp,
            branch_wire_bytes,
            builder,
        )? {
            return Ok(DirectPayloadResult::rmp(rmp_emitted));
        }
    }

    Ok(DirectPayloadResult::with_cp(emitted, used_cp))
}

struct FramedHeaderMeta {
    anchor_mode: AnchorMode,
    null_count: u32,
    row_count: u32,
    total_raw_bytes: u32,
    all_ascii: bool,
    const_prefix_allows_empty: Option<bool>,
    radix_multi_prefix: bool,
}

fn finish_framed_header(
    builder: WireBlockBuilder<'_>,
    emitted: EmittedResidual,
    meta: FramedHeaderMeta,
    ctx: &FramedEmitCtx<'_>,
) -> Result<(), FrseError> {
    let mut flags = base_flags(
        meta.null_count,
        meta.row_count as usize,
        meta.all_ascii,
        ctx.config.checksum(),
    ) | ctx.extra_flags;
    if let Some(allows_empty) = meta.const_prefix_allows_empty {
        flags |= FLAG_HAS_CONST_PREFIX;
        if allows_empty {
            flags |= FLAG_CONST_PREFIX_ALLOWS_EMPTY;
        }
    }
    if meta.radix_multi_prefix {
        flags |= FLAG_RADIX_MULTI_PREFIX;
    }
    if emitted.has_exceptions {
        flags |= FLAG_HAS_EXCEPTIONS;
    }
    if emitted.external_symbol_table {
        flags |= FLAG_EXTERNAL_SYMBOL_TABLE;
    }
    builder.finish(BlockHeader::new(
        meta.anchor_mode,
        emitted.mode,
        flags,
        meta.row_count,
        meta.total_raw_bytes,
    ))
}

fn emit_framed_residuals_into<'a, R: RowSource<'a>>(
    residuals: &R,
    raw: RawResidualSpec,
    mine_long_prefixes: bool,
    deferred_radix: Option<DeferredRadix>,
    ctx: &mut FramedEmitCtx<'_>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    if raw.total_bytes == 0 {
        return emit_raw_into(residuals, 0, raw.group_offsets, builder);
    }
    if let Some(dict) = ctx.shared_dict {
        let mut shared_ctx = SharedSymbolCtx {
            dict,
            config: ctx.config,
            scratch: ctx.scratch,
            allow_long_prefixes: mine_long_prefixes,
            skip_local_symbol: ctx.skip_symbol || ctx.skip_local_shared_fallback,
        };
        return emit_shared_symbol_or_radix_or_raw_into(
            residuals,
            raw,
            &mut shared_ctx,
            deferred_radix,
            builder,
        );
    }
    let trained = (!ctx.skip_symbol)
        .then(|| SymbolTable::train(residuals, ctx.config, mine_long_prefixes, ctx.scratch));
    emit_symbol_or_radix_or_raw_into(
        residuals,
        raw,
        trained,
        deferred_radix,
        ctx.config.allow_row_lz(),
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
    use crate::block::layout::WIRE_HEADER_LEN;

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

        // Empty block is exactly 16 bytes.
        let empty: &[&[u8]] = &[];
        let empty_est = encoder.estimate(EncodeInput::slices(empty)).expect("empty");
        assert_eq!(empty_est.anchor_mode(), AnchorMode::Direct);
        assert_eq!(empty_est.residual_mode(), ResidualMode::Empty);
        assert_eq!(empty_est.estimated_bytes(), WIRE_HEADER_LEN as u64);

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
        assert!(enum_est.estimated_bytes() >= WIRE_HEADER_LEN as u64);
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
    fn frse_encoder_estimate_handles_delta16_and_sparse_nulls() {
        let mut encoder = FrseEncoder::with_config(
            CodecConfig::default()
                .with_whole_dictionary(false)
                .with_store_validity(false),
        );

        let mut sorted_urls: Vec<Vec<u8>> = (0..8_192usize)
            .map(|i| {
                format!(
                    "https://cdn-{:02}.example.com/static/assets/v2/tenant-{:03}/img_{:05}.webp",
                    i % 8,
                    i / 64,
                    i
                )
                .into_bytes()
            })
            .collect();
        sorted_urls.sort();
        let url_slices: Vec<&[u8]> = sorted_urls.iter().map(Vec::as_slice).collect();
        let url_est = encoder
            .estimate(EncodeInput::slices(&url_slices))
            .expect("delta16 est");
        let url_buf = encoder
            .encode(EncodeInput::slices(&url_slices))
            .expect("delta16 enc");
        let url_actual = url_buf.compressed_bytes() as u64;
        assert_eq!(url_est.anchor_mode(), url_buf.as_page().anchor_mode());
        assert!(
            url_est.estimated_bytes().abs_diff(url_actual) * 100 <= url_actual * 15,
            "delta16 estimate {} ({:?}/{:?}) must track actual {url_actual}",
            url_est.estimated_bytes(),
            url_est.anchor_mode(),
            url_est.residual_mode(),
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
