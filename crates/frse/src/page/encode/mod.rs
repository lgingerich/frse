//! Two-stage FRSE page encoding pipeline ([`FrseEncoder`], [`FrseCodec::encode`],
//! [`FrseCodec::encode_with`]) emitting the compact `16 + 4*k`-byte directory-indexed `FRSE`
//! (`version = 1`) wire format directly into [`FrseBuf<Vec<u8>>`] or a caller-owned `Vec<u8>`.
//!
//! Submodules (strictly acyclic DAG):
//! - [`wire_cost`]: Single-source-of-truth wire-length formulas, block-sizing constants, and
//!   shared `Delta16` framing helpers used across planner, estimator, and emitters.
//! - [`inspect`]: Contiguous 64-row stratified chunk sampling (`AnchorSample`) and Chao2
//!   cardinality extrapolation.
//! - [`residual`]: Stage 2 builders (radix 4-bit/6-bit packing and sizing, single-turn symbol
//!   training, `RowLz`, and exact checkpoint-rollback residual selection).
//! - [`plan`]: Zero-BPE 3-tier orthogonal algebraic planner (`plan_block`) across Stage 1 and
//!   Tier-1 prefix-aware `Radix` (including `RadixMultiPrefix` discovery, sizing, and emission).
//! - [`estimate`]: Block-wide wire-size estimation and [`SizeEstimate`] powering
//!   [`FrseEncoder::estimate`].
//! - `mod` (this file): Public encoder facade ([`FrseCodec`], [`EncodeInput`], [`FrseEncoder`]),
//!   Stage 1 anchor builders (`WholeDictionary` dedup/sort, `const_prefix` verification,
//!   `Delta16` prefix lengths), and direct-to-`WireBlockBuilder` wire-emission orchestration.

mod estimate;
mod inspect;
mod plan;
mod residual;
mod wire_cost;

pub use estimate::SizeEstimate;

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use estimate::estimate_source;
use inspect::AnchorSample;
use plan::{
    BlockPlan, DeferredRadixMultiPrefix, FramedPlan, PrebuiltRadixPlan, RadixMultiPrefixResult,
    WholeDictionaryCandidate, plan_block_for_encode, try_discover_and_emit_radix_multi_prefix,
    try_emit_radix_multi_prefix_with_kept, try_replace_with_deferred_radix_multi_prefix,
};
use residual::{
    CachedSymbolTable, DeferredRadix, EmittedResidual, FastResidual, PendingSymbolCache,
    RadixBudget, RawResidualSpec, SymbolEmitCtx, emit_fast_residual_into, emit_or_defer_radix_step,
    emit_raw_into, try_emit_prebuilt_radix_into,
};
use wire_cost::{
    COMPACT_ANCHOR_MIN_BYTES, delta16_const_prefix_worthwhile, effective_block_config,
    for_each_delta16_group_row_stripped,
};

use super::layout::{
    AnchorMode, BlockHeader, DELTA16_GROUP_SIZE, FLAG_ALL_ASCII, FLAG_ALL_NULL,
    FLAG_CONST_PREFIX_ALLOWS_EMPTY, FLAG_HAS_CHECKSUM, FLAG_HAS_CONST_PREFIX, FLAG_HAS_EXCEPTIONS,
    FLAG_HAS_NULLS, FLAG_RADIX_MULTI_PREFIX, FLAG_SORTED_UNIQUE, ResidualMode, SLOT_AUX,
    SLOT_CONST_PREFIX, SLOT_DICT_IDS, SLOT_DICT_PAGE, SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_VALIDITY,
    ValidatedLayout, WireBlockBuilder,
};
use super::repr::{FrseBuf, FrsePage};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::EncodeScratch;
use crate::config::{
    CodecConfig, DECODE_BUFFER_PADDING, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX,
    WHOLE_DICTIONARY_FALLBACK_ROWS_MIN,
};
use crate::errors::FrseError;
use crate::util::bytes::lcp_len;
use crate::util::indexed_packed::{
    write_indexed_packed, write_indexed_packed_u32_constant, write_indexed_packed_u32_lens,
};
use crate::util::input::{
    ColumnOffset, FlatRows, OffsetSlice, RowSource, SliceRows, ViewRows, erase_offsets,
};
use crate::util::{narrow, shrink_if_oversized, u64_to_usize};

/// Top-level configurable codec entry point (core API).
///
/// `FrseCodec::default()` uses zero-config defaults ([`CodecConfig::default`]).
///
/// - Use [`Self::encode`] for non-nullable `&[&[u8]]` slices.
/// - Use [`Self::encode_with`] with [`EncodeInput`] for Arrow/DuckDB flat offset buffers,
///   16-byte German-string views, or SQL `NULL` validity bitmaps.
///
/// # Example
///
/// ```
/// use frse::FrseCodec;
///
/// let codec = FrseCodec::default();
/// let buf = codec.encode(&[b"alpha".as_slice(), b"beta"])?;
/// assert_eq!(buf.as_page().row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct FrseCodec {
    config: CodecConfig,
}

/// Borrowed row input for [`FrseCodec::encode_with`]: a slice of byte slices, an Arrow/DuckDB-style
/// flat byte buffer with monotonic offsets, or 16-byte German-string views with backing buffers,
/// plus an optional LSB-first SQL `NULL` validity bitmap (`1` = valid, `0` = `NULL`).
///
/// ```
/// use frse::{EncodeInput, FrseCodec};
///
/// let codec = FrseCodec::default();
/// let data = b"alphabeta";
/// let offsets: [u32; 3] = [0, 5, 9];
/// let buf = codec.encode_with(EncodeInput::offsets(data, &offsets))?;
/// assert_eq!(buf.as_page().row_count(), 2);
/// # Ok::<(), frse::FrseError>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EncodeInput<'a> {
    source: EncodeSource<'a>,
    validity: Option<&'a [u8]>,
    validity_bit_offset: u64,
}

#[derive(Debug, Clone, Copy)]
enum EncodeSource<'a> {
    Slices(&'a [&'a [u8]]),
    Offsets {
        data: &'a [u8],
        byte_offsets: OffsetSlice<'a>,
    },
    Views {
        views: &'a [[u8; 16]],
        buffers: &'a [&'a [u8]],
    },
}

impl<'a> EncodeInput<'a> {
    /// Construct an input from a slice of byte slices (`&[&[u8]]`).
    #[inline]
    #[must_use]
    pub const fn slices(rows: &'a [&'a [u8]]) -> Self {
        Self {
            source: EncodeSource::Slices(rows),
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Construct a zero-copy input from a flat byte buffer and monotonic offset array (`i32` for
    /// Arrow `Utf8`, `u32` for compact buffers, `i64` for Arrow `LargeUtf8`).
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    #[inline]
    #[must_use]
    pub fn offsets<O: ColumnOffset>(data: &'a [u8], byte_offsets: &'a [O]) -> Self {
        Self {
            source: EncodeSource::Offsets {
                data,
                byte_offsets: erase_offsets(byte_offsets),
            },
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Construct a zero-copy input from 16-byte German-string views (Apache Arrow / Vortex / DuckDB
    /// `StringView` / `BinaryView` layout) and their backing data `buffers`.
    ///
    /// Each 16-byte view begins with a little-endian `u32` byte length `len`:
    /// - `len <= 12`: bytes are stored inline at `view[4..4 + len]`.
    /// - `len > 12`: `view[8..12]` is the little-endian `u32` buffer index into `buffers` and
    ///   `view[12..16]` is the little-endian `u32` byte offset, referencing
    ///   `&buffers[buffer_index][offset..offset + len]`.
    ///
    /// Avoids allocating an intermediate 16 B/row `Vec<&[u8]>` staging vector.
    #[inline]
    #[must_use]
    pub const fn views(views: &'a [[u8; 16]], buffers: &'a [&'a [u8]]) -> Self {
        Self {
            source: EncodeSource::Views { views, buffers },
            validity: None,
            validity_bit_offset: 0,
        }
    }

    /// Attach an Arrow-compatible LSB-first validity bitmap (`1` = valid, `0` = `NULL`).
    #[inline]
    #[must_use]
    pub const fn with_validity(mut self, validity: &'a [u8]) -> Self {
        self.validity = Some(validity);
        self.validity_bit_offset = 0;
        self
    }

    /// Attach an Arrow-compatible LSB-first validity bitmap starting at `bit_offset` bits into
    /// `validity` (`1` = valid, `0` = `NULL`), avoiding an intermediate copy for sliced bitmaps
    /// whose start is not byte-aligned.
    #[inline]
    #[must_use]
    pub const fn with_validity_at(mut self, validity: &'a [u8], bit_offset: u64) -> Self {
        self.validity = Some(validity);
        self.validity_bit_offset = bit_offset;
        self
    }
}

/// Reusable stateful FRSE page encoder owning [`CodecConfig`], internal training/encoding scratch
/// buffers, and an optional in-memory `SymbolTable` cache with zero hidden thread-local storage.
///
/// Every emitted page is 100% self-contained (always embedding its own `SLOT_SYMBOL_TABLE`). By
/// default, `FrseEncoder` caches its last trained `SymbolTable` in memory so subsequent pages of
/// the same column skip `Geo-LPM-BPE` training when coverage and total wire ratio stay within
/// drift bounds.
///
/// Reuse one `FrseEncoder` per column chunk (e.g. a Parquet row-group column writer or Vortex
/// chunk encoder) to amortize both scratch allocation and dictionary training, and use
/// [`Self::encode_into`] to reuse a caller-owned output `Vec<u8>`. If reusing a single encoder
/// across unrelated columns or when byte-identical deterministic output independent of prior pages
/// is required, call [`Self::reset_cache`] between columns or disable caching with
/// [`Self::with_symbol_cache`] set to `false`.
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
#[derive(Debug)]
pub struct FrseEncoder {
    config: CodecConfig,
    scratch: EncodeScratch,
    symbol_cache: Option<CachedSymbolTable>,
    symbol_cache_enabled: bool,
}

impl Default for FrseEncoder {
    #[inline]
    fn default() -> Self {
        Self::with_config(CodecConfig::default())
    }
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
            symbol_cache: None,
            symbol_cache_enabled: true,
        }
    }

    /// Enable or disable cross-page in-memory `SymbolTable` caching (enabled by default).
    ///
    /// Disabling the cache clears any cached table and guarantees each `encode` call depends only
    /// on its own input and [`CodecConfig`], while still reusing internal scratch buffers.
    #[inline]
    #[must_use]
    pub fn with_symbol_cache(mut self, enabled: bool) -> Self {
        self.symbol_cache_enabled = enabled;
        if !enabled {
            self.symbol_cache = None;
        }
        self
    }

    /// Clear any in-memory cached `SymbolTable` while keeping internal scratch buffers allocated.
    ///
    /// Call this between unrelated columns when pooling one `FrseEncoder` on a worker thread.
    #[inline]
    pub fn reset_cache(&mut self) {
        self.symbol_cache = None;
    }

    /// Return whether cross-page in-memory `SymbolTable` caching is enabled.
    #[inline]
    #[must_use]
    pub const fn symbol_cache_enabled(&self) -> bool {
        self.symbol_cache_enabled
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
        let symbol_cache = self.symbol_cache_enabled.then_some(&mut self.symbol_cache);
        dispatch_encode_input!(input, |rows_source| encode_source_into(
            rows_source,
            &self.config,
            &mut self.scratch,
            symbol_cache,
            out,
        ))
    }
}

impl FrseCodec {
    /// Create a codec with explicit [`CodecConfig`].
    #[must_use]
    pub const fn with_config(config: CodecConfig) -> Self {
        Self { config }
    }

    /// Return the active [`CodecConfig`].
    #[must_use]
    pub const fn config(&self) -> CodecConfig {
        self.config
    }

    /// Encode a non-nullable slice of string rows using this codec's configuration into a
    /// zero-copy [`FrseBuf<Vec<u8>>`].
    ///
    /// For nullable inputs, flat-buffer offset arrays, or 16-byte German-string views, use
    /// [`Self::encode_with`]. For reusable scratch and in-memory symbol-table caching across many
    /// pages, use [`FrseEncoder`].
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
        FrseEncoder::with_config(self.config())
            .with_symbol_cache(false)
            .encode(input)
    }
}

// ================================================================================================
// Direct-to-WireBlockBuilder Stage 1 + Stage 2 Emission Orchestration
// ================================================================================================

/// Summary returned after emitting a `Framed` page directly onto an output buffer.
#[derive(Clone, Copy)]
struct EmittedFramed {
    /// True iff the emitted page is plain `AnchorMode::Direct + ResidualMode::Raw` with neither
    /// `FLAG_HAS_CONST_PREFIX` nor `FLAG_RADIX_MULTI_PREFIX` (zero-copy flat `dict_page`).
    is_direct_raw: bool,
}

/// Encode `rows` directly into `out` (clearing `out` first without shrinking its capacity).
fn encode_source_into<'a, R: RowSource<'a>>(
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

// ================================================================================================
// Stage 1 Anchor Framing Builders (WholeDictionary, Exact const_prefix, Delta16)
// ================================================================================================

/// Zero-allocation `RowSource` view stripping a verified constant prefix of length `cp_len` from
/// every valid non-empty row (`row.len() == 0` and exact `const_prefix` rows yield `b""`).
struct ConstPrefixStripped<'b, R> {
    rows: &'b R,
    cp_len: u32,
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for ConstPrefixStripped<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'b [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'b [u8]> {
        let row = self.rows.row_opt(index)?;
        let cp_len = self.cp_len as usize;
        if row.len() <= cp_len {
            Some(&[])
        } else {
            Some(&row[cp_len..])
        }
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
    #[inline(always)]
    fn row_is_head(&self, index: usize) -> bool {
        self.rows.row_is_head(index)
    }
}

/// Verified full-block global constant prefix across all non-empty valid rows.
#[derive(Clone, Copy)]
struct ExactConstPrefix<'a> {
    cp: &'a [u8],
    nonempty_rows: u32,
    has_valid_empty: bool,
}

impl ExactConstPrefix<'_> {
    const EMPTY: Self = Self {
        cp: &[],
        nonempty_rows: 0,
        has_valid_empty: false,
    };

    /// Standard break-even threshold (4 B directory entry + `cp.len()` bytes + 16 B margin,
    /// requiring `cp.len() >= 2`).
    #[inline]
    #[must_use]
    fn clears_standard_threshold(&self) -> bool {
        let len = self.cp.len();
        len >= 2 && (self.nonempty_rows as usize).saturating_mul(len) > 4 + len + 16
    }

    /// Whether `FLAG_CONST_PREFIX_ALLOWS_EMPTY` must be set for `rows` under `store_validity`.
    #[inline]
    #[must_use]
    const fn allows_empty(&self, has_nulls: bool, store_validity: bool) -> bool {
        self.has_valid_empty || (!store_validity && has_nulls)
    }
}

/// Verify and refine `candidate_cp` (from `AnchorSample::sample_const_prefix`) to the exact global
/// LCP across all valid non-empty rows in `rows`, exiting immediately if any row drops the LCP to 0.
fn detect_exact_const_prefix<'a, R: RowSource<'a>>(
    rows: &R,
    candidate_cp: &'a [u8],
) -> ExactConstPrefix<'a> {
    if candidate_cp.is_empty() {
        return ExactConstPrefix::EMPTY;
    }
    let mut cp = candidate_cp;
    let mut nonempty_rows = 0u32;
    let mut has_valid_empty = false;
    for row_index in 0..rows.len() {
        let Some(row) = rows.row_opt(row_index) else {
            continue;
        };
        if row.is_empty() {
            has_valid_empty = true;
            continue;
        }
        nonempty_rows += 1;
        let common = lcp_len(cp, row);
        if common == 0 {
            return ExactConstPrefix::EMPTY;
        }
        cp = &cp[..common];
    }
    if nonempty_rows == 0 {
        return ExactConstPrefix::EMPTY;
    }
    ExactConstPrefix {
        cp,
        nonempty_rows,
        has_valid_empty,
    }
}

/// Zero-allocation `RowSource` view of `Delta16` residual suffixes
/// (`&rows.row(i)[cp_len + prefix_lens[i]..]`, yielding `&[]` for rows with `row.len() <= cp_len`).
struct Delta16Residuals<'b, R> {
    rows: &'b R,
    prefix_lens: &'b [u32],
    cp_len: u32,
}

impl<'a, 'b, R: RowSource<'a>> RowSource<'b> for Delta16Residuals<'b, R>
where
    'a: 'b,
{
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.len()
    }
    #[inline(always)]
    fn has_nulls(&self) -> bool {
        self.rows.has_nulls()
    }
    #[inline(always)]
    fn null_count(&self) -> usize {
        self.rows.null_count()
    }
    #[inline(always)]
    fn row(&self, index: usize) -> &'b [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'b [u8]> {
        let row = self.rows.row_opt(index)?;
        let cp_len = self.cp_len as usize;
        if row.len() <= cp_len {
            Some(&[])
        } else {
            Some(&row[cp_len + self.prefix_lens[index] as usize..])
        }
    }
    #[inline(always)]
    fn validity_bitmap(&self) -> Option<&[u8]> {
        self.rows.validity_bitmap()
    }
}

struct WholeDictionaryDedup<'a> {
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    ids: Vec<u32>,
    total_raw: u32,
}

struct SortedWholeDictionaryAnchors {
    anchor_data: Vec<u8>,
    anchor_offsets: Vec<u32>,
    ids: Vec<u32>,
    total_raw: u32,
}

impl<'a> WholeDictionaryDedup<'a> {
    /// Sort deduplicated `WholeDictionary` anchors in strict unsigned byte lexicographic order,
    /// remap `ids`, and materialize `anchor_data`.
    fn sort_and_materialize(mut self) -> SortedWholeDictionaryAnchors {
        let distinct = self.unique_rows.len();
        let unique_bytes = self.unique_bytes as usize;
        let already_sorted = self.unique_rows.windows(2).all(|pair| pair[0] < pair[1]);

        let mut anchor_data = Vec::with_capacity(unique_bytes + DECODE_BUFFER_PADDING as usize);
        let mut anchor_offsets = Vec::with_capacity(distinct + 1);
        anchor_offsets.push(0u32);

        if already_sorted {
            for &slice in &self.unique_rows {
                anchor_data.extend_from_slice(slice);
                anchor_offsets.push(narrow(anchor_data.len()));
            }
        } else {
            let mut order: Vec<u32> = (0..narrow::<u32, _>(distinct)).collect();
            order.sort_unstable_by(|&left_id, &right_id| {
                self.unique_rows[left_id as usize].cmp(self.unique_rows[right_id as usize])
            });

            let mut remap = vec![0u32; distinct];
            for (new_id, &old_id) in order.iter().enumerate() {
                remap[old_id as usize] = narrow(new_id);
                let slice = self.unique_rows[old_id as usize];
                anchor_data.extend_from_slice(slice);
                anchor_offsets.push(narrow(anchor_data.len()));
            }
            for row_anchor_id in &mut self.ids {
                *row_anchor_id = remap[*row_anchor_id as usize];
            }
        }

        assert_eq!(
            anchor_data.len(),
            unique_bytes,
            "materializing anchors copies every unique anchor byte once"
        );
        assert_eq!(
            anchor_offsets.len(),
            distinct + 1,
            "one offset per anchor plus the end"
        );

        SortedWholeDictionaryAnchors {
            anchor_data,
            anchor_offsets,
            ids: self.ids,
            total_raw: self.total_raw,
        }
    }
}

/// True iff the lower bound on `WholeDictionary` wire bytes (`unique_bytes` + bit-packed IDs
/// floor over valid rows) already meets or exceeds `seen_raw_bytes`.
///
/// Shared between the mid-dedup wire-divergence abort (once `seen_valid >=
/// WHOLE_DICTIONARY_FALLBACK_ROWS_MIN`) and the post-loop small-block guard.
#[inline]
fn whole_dictionary_exceeds_raw(
    seen_valid: usize,
    distinct: usize,
    unique_bytes: usize,
    seen_raw_bytes: usize,
) -> bool {
    if seen_valid == 0 || seen_raw_bytes == 0 || distinct < 2 {
        return false;
    }
    let bit_width = (distinct - 1).ilog2() as usize + 1;
    let mini_ids_floor = (seen_valid * bit_width) / 8;
    unique_bytes + mini_ids_floor >= seen_raw_bytes
}

fn deduplicate_whole_dictionary_rows<'a, R: RowSource<'a>>(
    rows: &R,
) -> Option<WholeDictionaryDedup<'a>> {
    let row_count = rows.len();
    let mut unique_rows: Vec<&'a [u8]> = Vec::with_capacity(512);
    let mut unique_bytes = 0usize;
    let mut seen_values: HashMap<&'a [u8], u32> = HashMap::with_capacity(512);
    let mut ids = Vec::with_capacity(row_count);
    let mut total_raw = 0u32;
    let mut seen_valid = 0usize;
    let mut empty_anchor_id: Option<u32> = None;

    for row_index in 0..row_count {
        let Some(row) = rows.row_opt(row_index) else {
            let anchor_id = *empty_anchor_id.get_or_insert_with(|| {
                *seen_values.entry(&b""[..]).or_insert_with(|| {
                    let new_id: u32 = narrow(unique_rows.len());
                    unique_rows.push(&b""[..]);
                    new_id
                })
            });
            ids.push(anchor_id);
            continue;
        };
        let row_len: u32 = narrow(row.len());
        total_raw += row_len;
        seen_valid += 1;
        let anchor_id = match seen_values.entry(row) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let next_unique_bytes = unique_bytes + row.len();
                let next_distinct = unique_rows.len() + 1;
                if next_unique_bytes > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX
                    || (seen_valid >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN
                        && whole_dictionary_exceeds_raw(
                            seen_valid,
                            next_distinct,
                            next_unique_bytes,
                            total_raw as usize,
                        ))
                {
                    return None;
                }
                let new_id: u32 = narrow(unique_rows.len());
                unique_rows.push(row);
                unique_bytes = next_unique_bytes;
                entry.insert(new_id);
                if row.is_empty() {
                    empty_anchor_id = Some(new_id);
                }
                new_id
            }
        };
        ids.push(anchor_id);
    }
    let distinct = unique_rows.len();
    let total_raw_usize = total_raw as usize;
    if whole_dictionary_exceeds_raw(seen_valid, distinct, unique_bytes, total_raw_usize)
        || (distinct * 2 > seen_valid && unique_bytes * 4 > total_raw_usize * 3)
    {
        return None;
    }
    Some(WholeDictionaryDedup {
        unique_rows,
        unique_bytes: narrow(unique_bytes),
        ids,
        total_raw,
    })
}

/// [`encode_delta16_prefix_lens`] result.
struct Delta16Anchors {
    /// Per-row shared prefix length with the previous non-empty row in the same 16-row group
    /// (`0` for NULL, empty, and group-leader rows).
    prefix_lens: Vec<u32>,
    /// Prefix-sum decoded row output offsets (`row_count + 1`).
    row_out_offsets: Vec<u32>,
    /// Total uncompressed row bytes (`row_out_offsets[row_count]`).
    total_raw_bytes: u64,
    /// Bytes left for Stage 2 residuals (`sum(row_len - plen)`).
    total_residual_bytes: u64,
    /// True iff every byte across all valid rows is ASCII (`<= 0x7F`).
    all_ascii: bool,
}

/// Compute per-row `Delta16` shared prefix lengths (over post-`const_prefix` bodies), fused
/// `row_out_offsets` (original full decoded lengths), total residual bytes, and `all_ascii` in a
/// single pass over `rows`.
fn encode_delta16_prefix_lens<'a, R: RowSource<'a>>(rows: &R, cp_len: usize) -> Delta16Anchors {
    let row_count = rows.len();
    let group_count = row_count.div_ceil(DELTA16_GROUP_SIZE);
    let mut prefix_lens = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut total_residual_bytes = 0usize;
    let mut all_ascii = true;

    for group_index in 0..group_count {
        let base_row = group_index * DELTA16_GROUP_SIZE;
        let group_len = (row_count - base_row).min(DELTA16_GROUP_SIZE);
        for_each_delta16_group_row_stripped(
            group_len,
            cp_len,
            |i| rows.row_opt(base_row + i),
            |_, row_opt, prefix_len| {
                let Some(row) = row_opt else {
                    prefix_lens.push(0u32);
                    row_out_offsets.push(running_offset);
                    return;
                };
                running_offset += narrow::<u32, _>(row.len());
                row_out_offsets.push(running_offset);
                if all_ascii && !row.is_ascii() {
                    all_ascii = false;
                }
                prefix_lens.push(narrow(prefix_len));
                if row.len() > cp_len {
                    total_residual_bytes += row.len() - cp_len - prefix_len;
                }
            },
        );
    }
    assert_eq!(prefix_lens.len(), row_count, "one prefix length per row");
    Delta16Anchors {
        prefix_lens,
        row_out_offsets,
        total_raw_bytes: u64::from(running_offset),
        total_residual_bytes: total_residual_bytes as u64,
        all_ascii,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DecodeOptions;
    use crate::page::layout::{AnchorMode, ResidualMode, WIRE_HEADER_LEN};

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
    fn frse_encoder_estimate_tracks_default_urls() {
        let mut encoder =
            FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));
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
        let url_est = encoder
            .estimate(EncodeInput::slices(&url_slices))
            .expect("url est");
        let url_buf = encoder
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

    #[test]
    fn whole_dictionary_mid_encode_abort_falls_back_cleanly_to_framed() {
        use super::inspect::{AnchorSample, smooth_chunk_count, stratified_chunk_start};
        use super::plan::{BlockPlan, WholeDictionaryCandidate, plan_block};
        use crate::DecodeOptions;

        let config = CodecConfig::default();
        let codec = FrseCodec::with_config(config);
        let mk_row = |mut h: u64| -> Vec<u8> {
            (0..12)
                .map(|_| {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    33 + ((h >> 56) as u8 % 90)
                })
                .collect()
        };

        // Construct blocks whose sampled 64-row chunks repeat strongly (causing Tier 0 to select
        // WholeDictionary), while unsampled rows are all distinct (triggering mid-encode abort and
        // clean re-planning with WholeDictionaryCandidate::Excluded).
        for (row_count, pool) in [(4096usize, 300usize), (4096, 4)] {
            let c_eff = smooth_chunk_count(row_count, row_count, row_count * 12);
            let mut sampled = vec![false; row_count];
            for k in 0..c_eff {
                let s = stratified_chunk_start(row_count, c_eff, k);
                sampled[s..s + 64].fill(true);
            }
            let mut seq = 0usize;
            let storage: Vec<Vec<u8>> = sampled
                .iter()
                .enumerate()
                .map(|(i, &is_s)| {
                    if is_s {
                        let id = seq % pool;
                        seq += 1;
                        mk_row((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    } else {
                        mk_row((i as u64 + 1_000_000).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    }
                })
                .collect();
            let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
            let sample = AnchorSample::collect(&SliceRows::new(&refs, None).expect("rows"));
            assert_eq!(
                plan_block(&sample, &config, WholeDictionaryCandidate::Included),
                BlockPlan::WholeDictionary
            );
            let buf = codec.encode(&refs).expect("encode");
            assert_ne!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
            let decoded = FrsePage::open(buf.as_bytes(), &DecodeOptions::new()).expect("wire");
            let (mut bytes, mut offsets) = (Vec::new(), Vec::new());
            decoded.decode().all(&mut bytes, &mut offsets);
            for (i, &exp) in refs.iter().enumerate() {
                assert_eq!(&bytes[offsets[i] as usize..offsets[i + 1] as usize], exp);
            }
        }
    }

    fn extract_symbol_table_wire(buf: &FrseBuf<Vec<u8>>) -> Vec<u8> {
        use crate::page::layout::{ResidualLayout, ValidatedLayout};
        let ValidatedLayout::Framed(f) = buf.as_page().layout else {
            panic!("expected Framed layout");
        };
        let ResidualLayout::Symbol { symbol_table, .. } = f.residuals else {
            panic!("expected Symbol residual");
        };
        symbol_table.slice(buf.as_bytes()).to_vec()
    }

    fn open_and_decode_all(buf: &FrseBuf<Vec<u8>>) -> Vec<Vec<u8>> {
        let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::default())
            .expect("every page must be 100% self-contained and canonically valid");
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        page.decode().all(&mut data, &mut offsets);
        offsets
            .windows(2)
            .map(|w| data[w[0] as usize..w[1] as usize].to_vec())
            .collect()
    }

    #[test]
    fn symbol_long_prefix_tiler_guard_and_validation_pruning() {
        use crate::codecs::symbol::SymbolTable;
        use crate::page::layout::{ResidualLayout, ValidatedLayout};
        use crate::util::wire::WireReader;

        // 1. Mid-row `LongRowTiler` tile guard: repeated 48 B pattern ONLY at offset 600 must NEVER
        //    mine a `LongPrefix`.
        let repeated_mid = "REPEATED_MID_ROW_TILE_PATTERN_NEVER_MINED_AS_LP_";
        let tiled_storage: Vec<Vec<u8>> = (0..64u32)
            .map(|i| {
                let mut row = format!("u{i:03}_").into_bytes();
                row.extend(std::iter::repeat_n(
                    b'a' + u8::try_from(i % 26).expect("mod 26"),
                    595,
                ));
                row.extend_from_slice(repeated_mid.as_bytes());
                row.extend_from_slice(b"_tail_end");
                row
            })
            .collect();
        let tiled_refs: Vec<&[u8]> = tiled_storage.iter().map(Vec::as_slice).collect();
        let tiled_buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&tiled_refs)
            .expect("encode tiled");
        if let ValidatedLayout::Framed(f) = &tiled_buf.as_page().layout
            && let ResidualLayout::Symbol { symbol_table, .. } = f.residuals
        {
            let mut reader = WireReader::new(symbol_table.slice(tiled_buf.as_bytes()));
            let mut table = SymbolTable::empty();
            table
                .reload_from_wire(&mut reader)
                .expect("read symbol table");
            assert_eq!(table.prefix_count(), 0);
        }

        // 2. Unprofitable rare prefix must prune back to `width_tag & 0x80 == 0`.
        let mut prune_storage: Vec<Vec<u8>> = (0..128usize)
            .map(|i| format!("row_{i:03}_alpha_beta_gamma_delta_epsilon_zeta").into_bytes())
            .collect();
        for idx in [10, 50, 90] {
            prune_storage[idx] =
                format!("rare_twenty_byte_pfx_row_{idx:03}_alpha_beta").into_bytes();
        }
        let prune_refs: Vec<&[u8]> = prune_storage.iter().map(Vec::as_slice).collect();
        let prune_buf = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&prune_refs)
            .expect("encode pruned");
        if let ValidatedLayout::Framed(f) = &prune_buf.as_page().layout
            && let ResidualLayout::Symbol { symbol_table, .. } = f.residuals
        {
            let sym_wire = symbol_table.slice(prune_buf.as_bytes());
            assert_eq!(sym_wire[2] & 0x80, 0);
        }
    }

    #[test]
    fn frse_encoder_symbol_cache_reuses_and_retrains_on_drift() {
        let mut enc = FrseEncoder::new();
        let mk_urls = |base: usize| -> Vec<Vec<u8>> {
            const CATS: [&str; 4] = ["books", "music", "video", "games"];
            (base..base + 1024)
                .map(|i| {
                    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                    format!(
                        "https://cdn.service-alpha.example.com/v2/catalog/region-{}/{}/item-{:06}?ref=home&lang=en",
                        h % 19,
                        CATS[(h as usize) % CATS.len()],
                        h % 1_000_000,
                    )
                    .into_bytes()
                })
                .collect()
        };

        let p0 = mk_urls(0);
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let buf0 = enc
            .encode(EncodeInput::slices(&p0_refs))
            .expect("encode p0");
        assert_eq!(open_and_decode_all(&buf0), p0);

        let p1 = mk_urls(1024);
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let buf1 = enc
            .encode(EncodeInput::slices(&p1_refs))
            .expect("encode p1");
        assert_eq!(open_and_decode_all(&buf1), p1);
        assert_eq!(
            extract_symbol_table_wire(&buf0),
            extract_symbol_table_wire(&buf1),
            "Page 1 with matching distribution must reuse cached SLOT_SYMBOL_TABLE bytes"
        );

        let p2: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "SELECT customer_id, order_total FROM warehouse_orders WHERE status = 'SHIPPED' AND shard = {} AND seq = {i:06};",
                    i % 23
                )
                .into_bytes()
            })
            .collect();
        let p2_refs: Vec<&[u8]> = p2.iter().map(Vec::as_slice).collect();
        let buf2 = enc
            .encode(EncodeInput::slices(&p2_refs))
            .expect("encode p2");
        assert_eq!(open_and_decode_all(&buf2), p2);
        assert_ne!(
            extract_symbol_table_wire(&buf0),
            extract_symbol_table_wire(&buf2)
        );
    }

    #[test]
    fn frse_encoder_symbol_cache_respects_non_ascii_and_delta16() {
        let mut enc = FrseEncoder::new();
        let p0: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "https://cdn.service-alpha.example.com/v2/catalog/region-{}/item-{i:06}?ref=home",
                    i % 19
                )
                .into_bytes()
            })
            .collect();
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let buf0 = enc
            .encode(EncodeInput::slices(&p0_refs))
            .expect("encode p0");
        assert_eq!(open_and_decode_all(&buf0), p0);

        let p1: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "https://cdn.service-alpha.example.com/v2/catalog/region-{}/café-résumé-{i:06}?ref=home",
                    i % 19
                )
                .into_bytes()
            })
            .collect();
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let buf1 = enc
            .encode(EncodeInput::slices(&p1_refs))
            .expect("encode p1");
        assert!(!buf1.as_page().is_ascii());
        assert_eq!(open_and_decode_all(&buf1), p1);
        assert_ne!(
            extract_symbol_table_wire(&buf0),
            extract_symbol_table_wire(&buf1)
        );

        let mut p2: Vec<Vec<u8>> = (0..1024)
            .map(|i| {
                format!(
                    "/var/warehouse/prod/org-{:03}_cluster-{:02}/workspace-{:03}/leaf-{i:06}_snapshot.parquet",
                    i / 16,
                    (i * 7) % 31,
                    i / 8
                )
                .into_bytes()
            })
            .collect();
        p2.sort();
        let p2_refs: Vec<&[u8]> = p2.iter().map(Vec::as_slice).collect();
        let buf2 = enc
            .encode(EncodeInput::slices(&p2_refs))
            .expect("encode p2");
        assert_eq!(open_and_decode_all(&buf2), p2);
    }

    #[test]
    fn frse_encoder_symbol_cache_guards_tiny_page_and_determinism() {
        let mk_urls = |start: usize, count: usize| -> Vec<Vec<u8>> {
            const CATS: [&str; 4] = ["books", "music", "video", "games"];
            (start..start + count)
                .map(|i| {
                    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                    format!(
                        "https://cdn.service-alpha.example.com/v2/catalog/region-{}/{}/item-{:06}?ref=home&lang=en",
                        h % 19,
                        CATS[(h as usize) % CATS.len()],
                        h % 1_000_000,
                    )
                    .into_bytes()
                })
                .collect()
        };

        // 1. Tiny Page 0 (< 8 KiB) must not populate the cache and poison Page 1.
        let mut enc = FrseEncoder::new();
        let tiny = mk_urls(0, 64);
        let tiny_refs: Vec<&[u8]> = tiny.iter().map(Vec::as_slice).collect();
        let buf_tiny = enc
            .encode(EncodeInput::slices(&tiny_refs))
            .expect("encode tiny");
        let big = mk_urls(64, 1024);
        let big_refs: Vec<&[u8]> = big.iter().map(Vec::as_slice).collect();
        let buf_big = enc
            .encode(EncodeInput::slices(&big_refs))
            .expect("encode big");
        assert_ne!(
            extract_symbol_table_wire(&buf_tiny),
            extract_symbol_table_wire(&buf_big),
            "tiny Page 0 (< 8 KiB) must not populate symbol_cache for subsequent large pages"
        );

        // 2. with_symbol_cache(false) and reset_cache() produce byte-identical deterministic output.
        let p0 = mk_urls(0, 1024);
        let p1 = mk_urls(1024, 1024);
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let fresh_p1 = FrseCodec::default()
            .encode(&p1_refs)
            .expect("fresh encode p1");

        let mut uncached = FrseEncoder::new().with_symbol_cache(false);
        assert!(!uncached.symbol_cache_enabled());
        let _ = uncached.encode(EncodeInput::slices(&p0_refs)).expect("p0");
        let uncached_p1 = uncached.encode(EncodeInput::slices(&p1_refs)).expect("p1");
        assert_eq!(uncached_p1.as_bytes(), fresh_p1.as_bytes());

        let mut reset_enc = FrseEncoder::new();
        let _ = reset_enc.encode(EncodeInput::slices(&p0_refs)).expect("p0");
        reset_enc.reset_cache();
        let reset_p1 = reset_enc.encode(EncodeInput::slices(&p1_refs)).expect("p1");
        assert_eq!(reset_p1.as_bytes(), fresh_p1.as_bytes());
    }

    #[test]
    fn frse_encoder_symbol_cache_rejects_oversized_table_on_small_trailing_page() {
        const WORDS: [&str; 16] = [
            "Warehouse",
            "Customer",
            "OrderLine",
            "Shipment",
            "Invoice",
            "Catalog",
            "Payment",
            "Tracking",
            "Supplier",
            "Discount",
            "Quantity",
            "Priority",
            "Manifest",
            "Terminal",
            "Dispatch",
            "Checkout",
        ];
        let mut enc_u12 = FrseEncoder::new();
        let large_u12: Vec<Vec<u8>> = (0u64..4096)
            .map(|i| {
                let h = i.wrapping_mul(0x517C_C1B7_2722_0A95) >> 16;
                format!(
                    "{}:{}|{}#{}@{}[{:05}]?z={}&x={}&q={:04}~END!",
                    WORDS[(h as usize) & 15],
                    WORDS[((h >> 4) as usize) & 15],
                    WORDS[((h >> 8) as usize) & 15],
                    (h >> 12) % 199,
                    WORDS[((h >> 16) as usize) & 15],
                    h % 99_999,
                    (h >> 20) % 29,
                    WORDS[((h >> 24) as usize) & 15],
                    (h >> 28) % 9973,
                )
                .into_bytes()
            })
            .collect();
        let large_refs: Vec<&[u8]> = large_u12.iter().map(Vec::as_slice).collect();
        let buf_large = enc_u12
            .encode(EncodeInput::slices(&large_refs))
            .expect("encode large u12");
        let trailing_refs: Vec<&[u8]> = large_u12[..128].iter().map(Vec::as_slice).collect();
        let buf_trailing = enc_u12
            .encode(EncodeInput::slices(&trailing_refs))
            .expect("encode trailing");
        assert_eq!(open_and_decode_all(&buf_trailing), large_u12[..128]);
        assert!(
            extract_symbol_table_wire(&buf_trailing).len()
                < extract_symbol_table_wire(&buf_large).len(),
            "small trailing page must retrain instead of embedding an oversized cached table"
        );
    }

    #[test]
    fn frse_encoder_symbol_cache_preserves_all_ascii_with_unused_non_ascii_long_prefix() {
        // Page 0 has a mix of a non-ASCII LongPrefix group ("café-résumé-...") and an ASCII group
        // ("alpha-omega-..."), so its cached SymbolTable has a non-ASCII LongPrefix entry.
        // Page 1 has ONLY the ASCII group: it can hit the cache and MUST keep is_ascii() == true.
        let mut enc = FrseEncoder::new();
        let p0: Vec<Vec<u8>> = (0u64..1024)
            .map(|i| {
                let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                if i % 2 == 0 {
                    format!(
                        "café-résumé-long-prefix-segment/region-{}/item-{:06}?ref=home",
                        h % 19,
                        h % 1_000_000,
                    )
                    .into_bytes()
                } else {
                    format!(
                        "alpha-omega-long-prefix-segment/region-{}/item-{:06}?ref=home",
                        h % 19,
                        h % 1_000_000,
                    )
                    .into_bytes()
                }
            })
            .collect();
        let p0_refs: Vec<&[u8]> = p0.iter().map(Vec::as_slice).collect();
        let buf0 = enc.encode(EncodeInput::slices(&p0_refs)).expect("p0");
        assert!(!buf0.as_page().is_ascii());

        let p1: Vec<Vec<u8>> = (1024u64..2048)
            .map(|i| {
                let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
                format!(
                    "alpha-omega-long-prefix-segment/region-{}/item-{:06}?ref=home",
                    h % 19,
                    h % 1_000_000,
                )
                .into_bytes()
            })
            .collect();
        let p1_refs: Vec<&[u8]> = p1.iter().map(Vec::as_slice).collect();
        let buf1 = enc.encode(EncodeInput::slices(&p1_refs)).expect("p1");
        assert!(
            buf1.as_page().is_ascii(),
            "pure-ASCII Page 1 must preserve FLAG_ALL_ASCII even when cached table has unused non-ASCII entries"
        );
        assert_eq!(open_and_decode_all(&buf1), p1);
    }

    struct SyntheticLargeRows<'a> {
        backing: &'a [u8],
        distinct: usize,
        row_len: usize,
        row_count: usize,
    }

    impl<'a> RowSource<'a> for SyntheticLargeRows<'a> {
        fn len(&self) -> usize {
            self.row_count
        }
        fn has_nulls(&self) -> bool {
            false
        }
        fn null_count(&self) -> usize {
            0
        }
        fn row(&self, index: usize) -> &'a [u8] {
            let s = index % self.distinct;
            &self.backing[s..s + self.row_len]
        }
        fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
            Some(self.row(index))
        }
    }

    #[test]
    fn whole_dictionary_dedup_roundtrip_and_anchor_cap_abort() {
        let rows: &[Option<&[u8]>] = &[
            Some(b"zebra"),
            None,
            Some(b"apple"),
            Some(b""),
            Some(b"zebra"),
            None,
            Some(b"\xff\x00"),
            Some(b"apple"),
        ];
        let (mut data, mut offsets, mut val) = (Vec::new(), vec![0u32], vec![0u8; 1]);
        for (i, r) in rows.iter().enumerate() {
            if let Some(b) = r {
                data.extend_from_slice(b);
                val[i / 8] |= 1u8 << (i % 8);
            }
            offsets.push(narrow(data.len()));
        }
        let src = FlatRows::new(&data, &offsets, Some(&val)).expect("valid");
        let sorted = deduplicate_whole_dictionary_rows(&src)
            .expect("fits")
            .sort_and_materialize();
        let slices: Vec<&[u8]> = sorted
            .anchor_offsets
            .windows(2)
            .map(|w| &sorted.anchor_data[w[0] as usize..w[1] as usize])
            .collect();
        assert!(slices.windows(2).all(|p| p[0] < p[1]));

        let buf = FrseCodec::default()
            .encode_with(EncodeInput::offsets(&data, &offsets).with_validity(&val))
            .expect("encode");
        let page = buf.as_page();
        let (mut dec, mut off) = (Vec::new(), Vec::new());
        page.decode().all(&mut dec, &mut off);
        for (i, exp) in rows.iter().enumerate() {
            assert_eq!(page.rows().is_valid(narrow(i)), Ok(exp.is_some()));
            assert_eq!(
                &dec[off[i] as usize..off[i + 1] as usize],
                exp.unwrap_or(&[])
            );
        }

        // Abort once unique anchor bytes exceed WHOLE_DICTIONARY_ANCHOR_BYTES_MAX.
        let distinct = WHOLE_DICTIONARY_FALLBACK_ROWS_MIN;
        let row_len = (WHOLE_DICTIONARY_ANCHOR_BYTES_MAX / distinct) + 1;
        let backing: Vec<u8> = (0..row_len + distinct)
            .map(|i| narrow(((i * 31) ^ (i >> 4)) & 0xFF))
            .collect();
        let big = SyntheticLargeRows {
            backing: &backing,
            distinct,
            row_len,
            row_count: distinct * 2,
        };
        assert!(deduplicate_whole_dictionary_rows(&big).is_none());
    }

    #[test]
    fn delta16_skips_empty_and_null_rows_without_breaking_chain() {
        let rows: &[Option<&[u8]>] = &[
            None,
            Some(b""),
            Some(b"https://example.com/a"),
            None,
            Some(b""),
            Some(b"https://example.com/ab"),
            Some(b"https://example.com/abc"),
        ];
        let mut plens = Vec::new();
        for_each_delta16_group_row_stripped(
            rows.len(),
            0,
            |i| rows[i],
            |_, _, plen| plens.push(plen),
        );
        assert_eq!(plens, vec![0, 0, 0, 0, 0, 21, 22]);
    }
}
