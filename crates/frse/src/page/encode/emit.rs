//! Direct-to-`WireBlockBuilder` wire-emission orchestration for Stage 1 + Stage 2 FRSE pages
//! (`WholeDictionary` with recursive `dict_page`, `Delta16`, and `Direct` with optional
//! `const_prefix` or `RadixMultiPrefix`).

use super::anchor::{
    ConstPrefixStripped, Delta16Anchors, Delta16Residuals, ExactConstPrefix,
    SortedWholeDictionaryAnchors, deduplicate_whole_dictionary_rows,
    delta16_const_prefix_worthwhile, detect_exact_const_prefix, encode_delta16_prefix_lens,
};
use super::inspect::AnchorSample;
use super::radix_prefix::{
    DeferredRadixMultiPrefix, RadixMultiPrefixResult, try_discover_and_emit_radix_multi_prefix,
    try_emit_radix_multi_prefix_with_kept, try_replace_with_deferred_radix_multi_prefix,
};
use super::residual::{
    CachedSymbolTable, DeferredRadix, EmittedResidual, FastResidual, PendingSymbolCache,
    RadixBudget, RawResidualSpec, SymbolEmitCtx, emit_fast_residual_into, emit_or_defer_radix_step,
    emit_raw_into, try_emit_prebuilt_radix_into,
};
use super::select::{
    BlockPlan, FramedPlan, PrebuiltRadixPlan, WholeDictionaryCandidate, plan_block_for_encode,
};
use super::wire_cost::{self, COMPACT_ANCHOR_MIN_BYTES, effective_block_config};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::EncodeScratch;
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::page::codec::{AnchorMode, ResidualMode};
use crate::page::layout::{
    BlockHeader, FLAG_ALL_ASCII, FLAG_ALL_NULL, FLAG_CONST_PREFIX_ALLOWS_EMPTY, FLAG_HAS_CHECKSUM,
    FLAG_HAS_CONST_PREFIX, FLAG_HAS_EXCEPTIONS, FLAG_HAS_NULLS, FLAG_RADIX_MULTI_PREFIX,
    FLAG_SORTED_UNIQUE, SLOT_AUX, SLOT_CONST_PREFIX, SLOT_DICT_IDS, SLOT_DICT_PAGE, SLOT_RESIDUALS,
    SLOT_ROW_LENS, SLOT_VALIDITY, WireBlockBuilder,
};
use crate::util::indexed_packed::{
    write_indexed_packed, write_indexed_packed_u32_constant, write_indexed_packed_u32_lens,
};
use crate::util::input::{FlatRows, RowSource};
use crate::util::{narrow, u64_to_usize};

/// Summary returned after emitting a `Framed` page directly onto an output buffer.
#[derive(Clone, Copy)]
struct EmittedFramed {
    /// True iff the emitted page is plain `AnchorMode::Direct + ResidualMode::Raw` with neither
    /// `FLAG_HAS_CONST_PREFIX` nor `FLAG_RADIX_MULTI_PREFIX` (zero-copy flat `dict_page`).
    is_direct_raw: bool,
}

/// Encode `rows` directly into `out` (clearing `out` first without shrinking its capacity).
pub(super) fn encode_source_into<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    symbol_cache: Option<&mut Option<CachedSymbolTable>>,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    out.clear();
    let row_count = rows.len();
    if rows.null_count() == row_count {
        return finish_zero_payload_appending(rows, config, 0, out);
    }

    let sample = AnchorSample::collect(&rows);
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

    let mut ctx = FramedEmitCtx {
        config: &effective_config,
        symbol_cache,
        extra_flags: 0,
        skip_symbol: false,
        scratch,
    };
    ctx.encode_framed_plan_appending(rows, framed_plan, prebuilt_radix, &sample, out)?;
    Ok(())
}

/// Encode a `Framed` block (`Delta16` or `Direct`) appending directly onto `out` (reused by both
/// top-level blocks and `WholeDictionary`'s recursive `dict_page` with `FLAG_SORTED_UNIQUE`).
fn encode_framed_appending<'a, R: RowSource<'a>>(
    rows: R,
    config: &CodecConfig,
    extra_flags: u16,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<EmittedFramed, FrseError> {
    let sample = AnchorSample::collect(&rows);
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
        symbol_cache: None,
        extra_flags,
        skip_symbol: false,
        scratch,
    };
    ctx.encode_framed_plan_appending(rows, plan, prebuilt_radix, &sample, out)
}

/// Mutable framing + residual emission context for one `Framed` (`Delta16` or `Direct`) page.
struct FramedEmitCtx<'a, 'b> {
    config: &'a CodecConfig,
    symbol_cache: Option<&'b mut Option<CachedSymbolTable>>,
    extra_flags: u16,
    skip_symbol: bool,
    scratch: &'b mut EncodeScratch,
}

impl FramedEmitCtx<'_, '_> {
    fn encode_framed_plan_appending<'a, R: RowSource<'a>>(
        &mut self,
        rows: R,
        plan: FramedPlan,
        prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
        sample: &AnchorSample<'a>,
        out: &mut Vec<u8>,
    ) -> Result<EmittedFramed, FrseError> {
        match plan {
            FramedPlan::RadixFast(radix) if radix.anchor_mode == AnchorMode::Delta16 => {
                self.skip_symbol = false;
                self.encode_delta16_appending(rows, sample, prebuilt_radix, out)
            }
            FramedPlan::RadixFast(_) => {
                self.skip_symbol = false;
                self.encode_direct_appending(rows, sample, prebuilt_radix, out)
            }
            FramedPlan::Delta16 { skip_symbol } => {
                self.skip_symbol = skip_symbol;
                self.encode_delta16_appending(rows, sample, None, out)
            }
            FramedPlan::Direct { skip_symbol } => {
                self.skip_symbol = skip_symbol;
                self.encode_direct_appending(rows, sample, None, out)
            }
        }
    }

    fn commit_pending_symbol(&mut self, pending: Option<PendingSymbolCache>, wire_buf: &[u8]) {
        if let (Some(pending), Some(slot)) = (pending, self.symbol_cache.as_deref_mut()) {
            pending.commit(slot, wire_buf);
        }
    }

    fn emit_delta16_residuals_into<'a, R: RowSource<'a>>(
        &mut self,
        residual_view: &Delta16Residuals<'_, R>,
        cp_len: usize,
        raw: RawResidualSpec,
        prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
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
        let deferred_radix = if self.config.allow_radix() {
            match emit_fast_residual_into(residual_view, None, raw, builder)? {
                FastResidual::Emitted(emitted) => return Ok(emitted),
                FastResidual::Deferred(candidate) => candidate,
            }
        } else {
            None
        };
        let (emitted, pending) =
            self.emit_framed_residuals_into(residual_view, raw, false, deferred_radix, builder)?;
        self.commit_pending_symbol(pending, builder.buf_mut());
        Ok(emitted)
    }

    fn encode_delta16_appending<'a, R: RowSource<'a>>(
        &mut self,
        rows: R,
        sample: &AnchorSample<'a>,
        prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
        out: &mut Vec<u8>,
    ) -> Result<EmittedFramed, FrseError> {
        let row_count = rows.len();
        let (exact_cp, cp) = delta16_const_prefix(&rows, sample, self.config);
        let Delta16Anchors {
            prefix_lens,
            row_out_offsets,
            total_raw_bytes,
            total_residual_bytes,
            all_ascii,
        } = encode_delta16_prefix_lens(&rows, cp.len());
        if total_raw_bytes == 0 {
            finish_zero_payload_appending(rows, self.config, self.extra_flags, out)?;
            return Ok(EmittedFramed {
                is_direct_raw: false,
            });
        }
        let total_res = u64_to_usize(total_residual_bytes);
        let expected_slots =
            3 + usize::from(has_validity_section(&rows, self.config)) + usize::from(!cp.is_empty());
        let mut builder = WireBlockBuilder::new_appending(out, 64 + total_res / 2, expected_slots);
        let null_count = push_optional_validity(&rows, self.config, &mut builder)?;
        if !cp.is_empty() {
            builder.push_section(SLOT_CONST_PREFIX, cp)?;
        }
        emit_row_lens_section(&row_out_offsets, &mut builder)?;
        let aux_start = builder.begin_section(SLOT_AUX);
        write_indexed_packed(prefix_lens.as_slice(), builder.buf_mut());
        builder.finish_section(SLOT_AUX, aux_start)?;

        let allows_empty =
            !cp.is_empty() && exact_cp.allows_empty(rows.has_nulls(), self.config.store_validity());
        let raw = RawResidualSpec {
            total_bytes: total_residual_bytes,
            group_offsets: !cp.is_empty() && (null_count > 0 || allows_empty),
        };
        let residual_view = Delta16Residuals {
            rows: &rows,
            prefix_lens: &prefix_lens,
            cp_len: narrow(cp.len()),
        };
        let emitted = self.emit_delta16_residuals_into(
            &residual_view,
            cp.len(),
            raw,
            prebuilt_radix,
            &mut builder,
        )?;

        self.finish_framed_header(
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
        )
    }

    fn encode_direct_appending<'a, R: RowSource<'a>>(
        &mut self,
        rows: R,
        sample: &AnchorSample<'a>,
        prebuilt_radix: Option<PrebuiltRadixPlan<'a>>,
        out: &mut Vec<u8>,
    ) -> Result<EmittedFramed, FrseError> {
        let row_count = rows.len();
        let (row_out_offsets, total_raw_bytes) = rows.collect_row_offsets();
        if total_raw_bytes == 0 {
            finish_zero_payload_appending(rows, self.config, self.extra_flags, out)?;
            return Ok(EmittedFramed {
                is_direct_raw: false,
            });
        }
        let expected_slots = 4 + usize::from(has_validity_section(&rows, self.config));
        let mut builder =
            WireBlockBuilder::new_appending(out, 64 + total_raw_bytes / 2, expected_slots);
        let null_count = push_optional_validity(&rows, self.config, &mut builder)?;
        emit_row_lens_section(&row_out_offsets, &mut builder)?;

        let res = if let Some(prebuilt) = prebuilt_radix
            && let Some(done) = try_emit_prebuilt_direct_radix(
                &rows,
                sample,
                prebuilt,
                (null_count, total_raw_bytes),
                self.config,
                &mut builder,
            )? {
            done
        } else {
            let plan = DirectConstPrefixPlan::build(
                &rows,
                sample,
                self.config,
                null_count,
                total_raw_bytes,
            );
            self.emit_direct_payload_and_prefix(
                &rows,
                sample,
                &plan,
                total_raw_bytes,
                &mut builder,
            )?
        };

        let all_ascii = res.emitted.all_ascii;
        self.finish_framed_header(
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
        )
    }

    fn emit_direct_payload_and_prefix<'a, R: RowSource<'a>>(
        &mut self,
        rows: &R,
        sample: &AnchorSample<'a>,
        plan: &DirectConstPrefixPlan<'a>,
        total_raw_bytes: usize,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<DirectPayloadResult, FrseError> {
        let branch_cp = builder.checkpoint();
        let branch_base_len = builder.buf_mut().len();
        let (deferred_radix, deferred_rmp) =
            if self.config.allow_radix() && sample.tail_admits_radix() {
                match plan.try_radix_fast_paths(
                    rows,
                    sample,
                    total_raw_bytes,
                    self.config.allow_radix_multi_prefix(),
                    builder,
                )? {
                    DirectRadixFastOutcome::Emitted(done) => return Ok(done),
                    DirectRadixFastOutcome::Deferred { radix, rmp } => (radix, rmp),
                }
            } else {
                (None, None)
            };

        let mine_lp = self.config.allow_long_prefix();
        let (emitted, pending, used_cp) = if plan.standard {
            builder.push_section(SLOT_CONST_PREFIX, plan.cp)?;
            let stripped = ConstPrefixStripped {
                rows,
                cp_len: narrow(plan.cp.len()),
            };
            let raw = RawResidualSpec {
                total_bytes: u64::from(plan.body_bytes),
                group_offsets: plan.raw_group_offsets,
            };
            let (mut em, pending) =
                self.emit_framed_residuals_into(&stripped, raw, mine_lp, deferred_radix, builder)?;
            em.all_ascii &= plan.cp.is_ascii();
            (em, pending, Some(plan.allows_empty))
        } else {
            let raw = RawResidualSpec {
                total_bytes: total_raw_bytes as u64,
                group_offsets: false,
            };
            let (em, pending) =
                self.emit_framed_residuals_into(rows, raw, mine_lp, deferred_radix, builder)?;
            (em, pending, None)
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

        self.commit_pending_symbol(pending, builder.buf_mut());
        Ok(DirectPayloadResult::with_cp(emitted, used_cp))
    }

    fn emit_framed_residuals_into<'a, R: RowSource<'a>>(
        &mut self,
        residuals: &R,
        raw: RawResidualSpec,
        mine_long_prefixes: bool,
        deferred_radix: Option<DeferredRadix>,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<(EmittedResidual, Option<PendingSymbolCache>), FrseError> {
        if raw.total_bytes == 0 {
            return Ok((
                emit_raw_into(residuals, 0, raw.group_offsets, builder)?,
                None,
            ));
        }
        let mut sym_ctx = SymbolEmitCtx {
            config: self.config,
            scratch: self.scratch,
            cache: self.symbol_cache.as_deref_mut(),
            allow_long_prefixes: mine_long_prefixes,
            skip_symbol: self.skip_symbol,
        };
        sym_ctx.emit_symbol_or_radix_or_raw_into(residuals, raw, deferred_radix, builder)
    }

    fn finish_framed_header(
        &self,
        builder: WireBlockBuilder<'_>,
        emitted: EmittedResidual,
        meta: FramedHeaderMeta,
    ) -> Result<EmittedFramed, FrseError> {
        let mut flags = base_flags(
            meta.null_count,
            meta.row_count as usize,
            meta.all_ascii,
            self.config.checksum(),
        ) | self.extra_flags;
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
        let is_direct_raw = meta.anchor_mode == AnchorMode::Direct
            && emitted.mode == ResidualMode::Raw
            && meta.const_prefix_allows_empty.is_none()
            && !meta.radix_multi_prefix;
        builder.finish(BlockHeader::new(
            meta.anchor_mode,
            emitted.mode,
            flags,
            meta.row_count,
            meta.total_raw_bytes,
        ))?;
        Ok(EmittedFramed { is_direct_raw })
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
        DictPageInput {
            offsets: &anchor_offsets,
            data: &anchor_data,
            ids_wire_len: mini_ids.indexed_wire_len() as u64,
            all_ascii,
        },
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

/// Inputs for emitting `WholeDictionary`'s embedded `SLOT_DICT_PAGE`.
struct DictPageInput<'a> {
    offsets: &'a [u32],
    data: &'a [u8],
    ids_wire_len: u64,
    all_ascii: bool,
}

/// Emit `WholeDictionary`'s embedded `SLOT_DICT_PAGE` directly onto `out` as a recursive `Framed`
/// `FrsePage` (`FLAG_SORTED_UNIQUE`, `whole_dictionary = false`, `store_validity = false`,
/// `checksum = false`), keeping zero-copy `Direct + Raw` when `anchor_data.len() < 512` or when
/// compression does not clear `anchor_compact_margin_percent()`.
fn emit_whole_dict_page_appending(
    input: DictPageInput<'_>,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let distinct = input.offsets.len() - 1;
    let row_lens_wire = wire_cost::indexed_packed_u32_lens_wire_len(input.offsets);
    let flat_page_len =
        wire_cost::flat_dict_page_wire_len(narrow(distinct), row_lens_wire, input.data.len());
    let flat_whole_page_len = flat_page_len.saturating_add(u64_to_usize(input.ids_wire_len));

    if input.data.len() >= COMPACT_ANCHOR_MIN_BYTES {
        let dict_config = config
            .with_whole_dictionary(false)
            .with_store_validity(false)
            .with_checksum(false);
        let dict_rows = FlatRows::new_at(input.data, input.offsets, None, 0)
            .expect("sorted whole-dictionary anchor offsets are valid");
        let start = out.len();
        let emitted =
            encode_framed_appending(dict_rows, &dict_config, FLAG_SORTED_UNIQUE, scratch, out)?;
        let compact_len = out.len() - start;
        let compact_max_pct = 100 - config.anchor_compact_margin_percent();
        let page_savings_ok = flat_page_len.saturating_sub(compact_len) * 100
            >= flat_whole_page_len * config.indirection_margin_percent();
        if emitted.is_direct_raw
            || (compact_len * 100 <= flat_page_len * compact_max_pct && page_savings_ok)
        {
            return Ok(());
        }
        out.truncate(start);
    }

    emit_direct_raw_dict_page_appending(input.offsets, input.data, input.all_ascii, out)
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
    let cp = if exact_cp.clears_standard_threshold()
        && delta16_const_prefix_worthwhile(exact_cp.nonempty_rows as usize, exact_cp.cp.len())
    {
        exact_cp.cp
    } else {
        &[]
    };
    (exact_cp, cp)
}

/// Verified `const_prefix` parameters for a `Direct` block emission.
struct DirectConstPrefixPlan<'a> {
    cp: &'a [u8],
    standard: bool,
    allows_empty: bool,
    raw_group_offsets: bool,
    body_bytes: u32,
}

impl<'a> DirectConstPrefixPlan<'a> {
    fn build<R: RowSource<'a>>(
        rows: &R,
        sample: &AnchorSample<'a>,
        config: &CodecConfig,
        null_count: u32,
        total_raw_bytes: usize,
    ) -> Self {
        let exact_cp = if config.allow_const_prefix() && !sample.sample_const_prefix.is_empty() {
            detect_exact_const_prefix(rows, sample.sample_const_prefix)
        } else {
            ExactConstPrefix::EMPTY
        };
        let cp_allows_empty = !exact_cp.cp.is_empty()
            && exact_cp.allows_empty(rows.has_nulls(), config.store_validity());
        Self {
            cp: exact_cp.cp,
            standard: exact_cp.clears_standard_threshold(),
            allows_empty: cp_allows_empty,
            raw_group_offsets: !exact_cp.cp.is_empty() && (null_count > 0 || cp_allows_empty),
            body_bytes: narrow(
                total_raw_bytes
                    - (exact_cp.nonempty_rows as usize).saturating_mul(exact_cp.cp.len()),
            ),
        }
    }

    #[inline]
    fn radix_budget(&self, row_count: usize, total_raw_bytes: usize) -> RadixBudget {
        if self.cp.is_empty() {
            RadixBudget::new(total_raw_bytes, total_raw_bytes, 0)
        } else if self.standard {
            RadixBudget::new(
                total_raw_bytes,
                wire_cost::raw_residual_wire_len(
                    row_count,
                    self.body_bytes as usize,
                    self.raw_group_offsets,
                ),
                0,
            )
        } else {
            RadixBudget::new(total_raw_bytes, total_raw_bytes, 4 + self.cp.len())
        }
    }

    fn emit_optional_cp(
        &self,
        emitted: &mut EmittedResidual,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<Option<bool>, FrseError> {
        if self.cp.is_empty() {
            return Ok(None);
        }
        builder.push_section(SLOT_CONST_PREFIX, self.cp)?;
        emitted.all_ascii &= self.cp.is_ascii();
        Ok(Some(self.allows_empty))
    }

    fn try_radix_step<R: RowSource<'a>>(
        &self,
        rows: &R,
        sample: &AnchorSample<'a>,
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
                cp_len: narrow(self.cp.len()),
            };
            let cp_budget = RadixBudget {
                total_bytes: u64::from(self.body_bytes),
                ..budget
            };
            emit_or_defer_radix_step(&stripped, stripped_sample, cp_budget, is_radix64, builder)
        } else if self.cp.is_empty() {
            let plain_budget = RadixBudget {
                extra_meta_bytes: 0,
                ..budget
            };
            emit_or_defer_radix_step(rows, &sample.radix, plain_budget, is_radix64, builder)
        } else {
            Ok(FastResidual::Deferred(None))
        }
    }

    fn apply_radix_fast_result(
        &self,
        fast: FastResidual,
        deferred_radix: &mut Option<DeferredRadix>,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<Option<DirectRadixFastOutcome<'a>>, FrseError> {
        match fast {
            FastResidual::Emitted(mut emitted) => {
                let used_cp = self.emit_optional_cp(&mut emitted, builder)?;
                Ok(Some(DirectRadixFastOutcome::Emitted(
                    DirectPayloadResult::with_cp(emitted, used_cp),
                )))
            }
            FastResidual::Deferred(cand) => {
                if self.cp.is_empty() || self.standard {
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
    fn try_radix_fast_paths<R: RowSource<'a>>(
        &self,
        rows: &R,
        sample: &AnchorSample<'a>,
        total_raw_bytes: usize,
        allow_rmp: bool,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<DirectRadixFastOutcome<'a>, FrseError> {
        let row_count = rows.len();
        let budget = self.radix_budget(row_count, total_raw_bytes);
        let cp_stripped_sample = (!self.cp.is_empty() && self.body_bytes > 0).then(|| {
            let stripped = ConstPrefixStripped {
                rows,
                cp_len: narrow(self.cp.len()),
            };
            RadixSample::from_source(&stripped)
        });
        let mut deferred_radix = None;
        let r4 = self.try_radix_step(
            rows,
            sample,
            cp_stripped_sample.as_ref(),
            (budget, false),
            builder,
        )?;
        if let Some(done) = self.apply_radix_fast_result(r4, &mut deferred_radix, builder)? {
            return Ok(done);
        }
        let mut deferred_rmp = None;
        if allow_rmp {
            let rmp_ceiling = if self.standard {
                (4 + self.cp.len())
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
            let r64 = self.try_radix_step(
                rows,
                sample,
                cp_stripped_sample.as_ref(),
                (budget, true),
                builder,
            )?;
            if let Some(done) = self.apply_radix_fast_result(r64, &mut deferred_radix, builder)? {
                return Ok(done);
            }
        }
        Ok(DirectRadixFastOutcome::Deferred {
            radix: deferred_radix,
            rmp: deferred_rmp,
        })
    }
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
                DirectConstPrefixPlan::build(rows, sample, config, null_count, total_raw_bytes);
            if plan.cp.len() == expected_cp_len as usize && plan.body_bytes > 0 {
                let budget = RadixBudget {
                    total_bytes: u64::from(plan.body_bytes),
                    ..plan.radix_budget(rows.len(), total_raw_bytes)
                };
                let stripped = ConstPrefixStripped {
                    rows,
                    cp_len: narrow(plan.cp.len()),
                };
                if let Some(mut emitted) =
                    try_emit_prebuilt_radix_into(&stripped, radix, budget, builder)?
                {
                    let used_cp = plan.emit_optional_cp(&mut emitted, builder)?;
                    return Ok(Some(DirectPayloadResult::with_cp(emitted, used_cp)));
                }
            }
        }
        PrebuiltRadixPlan::Delta16 { .. } => {}
    }
    Ok(None)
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
