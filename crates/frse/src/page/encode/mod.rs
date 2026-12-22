//! Two-stage FRSE page encoding pipeline ([`FrseEncoder`], [`FrseCodec::encode`],
//! [`FrseCodec::encode_with`]) emitting the compact `16 + 4*k`-byte directory-indexed `FRSE`
//! (`version = 2`) wire format directly into [`FrseBuf<Vec<u8>>`] or a caller-owned `Vec<u8>`.
//!
//! Submodules (strictly acyclic DAG):
//! - [`wire_cost`]: Single-source-of-truth wire-length formulas, block-sizing constants, and
//!   shared `Delta16` framing helpers used across planner, estimator, and emitters.
//! - [`inspect`]: Contiguous 64-row stratified chunk sampling (`AnchorSample`) and Chao2
//!   cardinality extrapolation.
//! - [`residual`]: Stage 2 builders (radix 4-bit/6-bit packing and sizing, single-turn symbol
//!   training, `RowLz`, and exact checkpoint-rollback residual selection).
//! - [`plan`]: Zero-BPE 3-tier orthogonal algebraic planner (`plan_block`) across Stage 1 and
//!   Tier-1 prefix-aware `Radix`.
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

use estimate::estimate_source;
use inspect::AnchorSample;
use plan::{
    BlockPlan, FramedPlan, PrebuiltRadixPlan, WholeDictionaryCandidate, plan_block_for_encode,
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

use std::ops::ControlFlow;

use super::layout::{
    AnchorMode, BlockHeader, DELTA16_GROUP_SIZE, FLAG_ALL_ASCII, FLAG_ALL_NULL,
    FLAG_CONST_PREFIX_ALLOWS_EMPTY, FLAG_CONSTANT, FLAG_FOLDED_VALIDITY, FLAG_HAS_CHECKSUM,
    FLAG_HAS_CONST_PREFIX, FLAG_HAS_EXCEPTIONS, FLAG_HAS_NULLS, FLAG_LEX_SORTED_SYMS,
    FLAG_SORTED_UNIQUE, ResidualMode, SLOT_AUX, SLOT_CONST_PREFIX, SLOT_DICT_IDS, SLOT_DICT_PAGE,
    SLOT_RESIDUALS, SLOT_ROW_LENS, SLOT_VALIDITY, ValidatedLayout, WireBlockBuilder,
};
use super::repr::{FrseBuf, FrsePage};
use crate::codecs::mini_block::MiniBlockIds;
use crate::codecs::radix::RadixSample;
use crate::codecs::row_lz::RowLzScratch;
use crate::codecs::symbol::EncodeScratch;
use crate::config::{
    CodecConfig, DECODE_BUFFER_PADDING, WHOLE_DICTIONARY_ANCHOR_BYTES_MAX,
    WHOLE_DICTIONARY_FALLBACK_ROWS_MIN,
};
use crate::errors::FrseError;
use crate::util::bytes::{fast_hash_bytes, lcp_len};
use crate::util::indexed_packed::{
    write_indexed_packed, write_indexed_packed_u32_constant, write_indexed_packed_u32_lens,
};
use crate::util::input::{
    ColumnOffset, FlatRows, OffsetSlice, RowSource, SliceRows, ViewRows, erase_offsets,
    for_each_row_batch, try_for_each_row_batch,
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

/// Maximum retained element capacity for `PageEncodeScratch::{token_offsets, comp_offsets}`
/// (`128K * 4 B = 512 KiB`, matching [`WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX`] while covering
/// 122K-row DuckDB row groups without per-page reallocation).
const SCRATCH_OFFSETS_RETAIN_MAX: usize = 128 * 1024;
/// Maximum retained byte capacity for `PageEncodeScratch::row_lz_payload` (`1 MiB`, covering
/// standard 1 MiB pages while releasing multi-hundred-MiB transient spikes on exit).
const SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX: usize = 1024 * 1024;

/// Reusable per-encoder heap workspaces across Stage 1 (`WholeDictionary` deduplication) and
/// Stage 2 (`Symbol` training/encoding, transient offset/payload buffers, and `RowLz`
/// preset-dictionary/hash tables).
///
/// Sub-workspaces allocate lazily on first use so stateless `FrseCodec::encode` calls on `Radix` /
/// `Empty` / `Raw` blocks pay zero scratch allocation.
#[derive(Debug, Default)]
pub(super) struct PageEncodeScratch {
    pub(super) symbol: EncodeScratch,
    pub(super) token_offsets: Vec<u32>,
    pub(super) comp_offsets: Vec<u32>,
    pub(super) row_lz_payload: Vec<u8>,
    row_lz: Option<Box<RowLzScratch>>,
    whole_dict: Option<Box<WholeDictScratch>>,
}

impl PageEncodeScratch {
    #[inline]
    pub(super) fn row_lz_mut(&mut self) -> &mut RowLzScratch {
        self.row_lz
            .get_or_insert_with(|| Box::new(RowLzScratch::new()))
    }

    #[inline]
    pub(super) fn row_lz_parts_mut(&mut self) -> (&mut RowLzScratch, &mut Vec<u32>, &mut Vec<u8>) {
        let row_lz = self
            .row_lz
            .get_or_insert_with(|| Box::new(RowLzScratch::new()));
        (row_lz, &mut self.comp_offsets, &mut self.row_lz_payload)
    }

    #[inline]
    pub(super) fn whole_dict_mut(&mut self) -> &mut WholeDictScratch {
        self.whole_dict
            .get_or_insert_with(|| Box::new(WholeDictScratch::default()))
    }

    #[inline]
    pub(super) fn trim_offsets(buf: &mut Vec<u32>) {
        buf.clear();
        if buf.capacity() > SCRATCH_OFFSETS_RETAIN_MAX {
            buf.shrink_to(SCRATCH_OFFSETS_RETAIN_MAX);
        }
    }

    #[inline]
    pub(super) fn trim_row_lz_payload(buf: &mut Vec<u8>) {
        buf.clear();
        if buf.capacity() > SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX {
            buf.shrink_to(SCRATCH_ROW_LZ_PAYLOAD_RETAIN_MAX);
        }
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
    scratch: PageEncodeScratch,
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
            scratch: PageEncodeScratch::default(),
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
            validated: true,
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
            &rows_source,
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
    /// `FLAG_HAS_CONST_PREFIX` (zero-copy flat `dict_page`).
    is_direct_raw: bool,
}

/// Encode `rows` directly into `out` (clearing `out` first without shrinking its capacity).
#[inline(never)]
fn encode_source_into<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    scratch: &mut PageEncodeScratch,
    symbol_cache: Option<&mut Option<CachedSymbolTable>>,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    out.clear();
    let row_count = rows.len();
    if rows.null_count() == row_count {
        return finish_zero_payload_appending(rows, config, 0, out);
    }

    let sample = AnchorSample::collect(rows);
    let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
    let (plan, prebuilt_radix) = plan_block_for_encode(
        &sample,
        &effective_config,
        WholeDictionaryCandidate::Included,
        false,
    );
    let (framed_plan, prebuilt_radix) = match plan {
        BlockPlan::WholeDictionary => {
            match encode_whole_dictionary_into(rows, &effective_config, scratch, out)? {
                WholeDictOutcome::Emitted => return Ok(()),
                WholeDictOutcome::Fallback => {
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
                    (framed, fb_prebuilt)
                }
            }
        }
        BlockPlan::Framed(framed) => (framed, prebuilt_radix),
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
#[inline(never)]
fn encode_framed_appending<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    extra_flags: u16,
    scratch: &mut PageEncodeScratch,
    out: &mut Vec<u8>,
) -> Result<EmittedFramed, FrseError> {
    let sample = AnchorSample::collect(rows);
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
    scratch: &'b mut PageEncodeScratch,
}

impl FramedEmitCtx<'_, '_> {
    #[inline(never)]
    fn encode_framed_plan_appending<'a>(
        &mut self,
        rows: &dyn RowSource<'a>,
        plan: FramedPlan,
        prebuilt_radix: Option<PrebuiltRadixPlan>,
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

    #[inline(never)]
    fn emit_delta16_residuals_into<'a>(
        &mut self,
        residual_view: &Delta16Residuals<'a, '_>,
        cp_len: usize,
        raw: RawResidualSpec,
        prebuilt_radix: Option<PrebuiltRadixPlan>,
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

    #[inline(never)]
    fn encode_delta16_appending<'a>(
        &mut self,
        rows: &dyn RowSource<'a>,
        sample: &AnchorSample<'a>,
        prebuilt_radix: Option<PrebuiltRadixPlan>,
        out: &mut Vec<u8>,
    ) -> Result<EmittedFramed, FrseError> {
        let row_count = rows.len();
        let (exact_cp, cp) = delta16_const_prefix(rows, sample, self.config);
        let Delta16Anchors {
            prefix_lens,
            row_out_offsets,
            total_raw_bytes,
            total_residual_bytes,
            all_ascii,
        } = encode_delta16_prefix_lens(rows, cp.len());
        if total_raw_bytes == 0 {
            finish_zero_payload_appending(rows, self.config, self.extra_flags, out)?;
            return Ok(EmittedFramed {
                is_direct_raw: false,
            });
        }
        let total_res = u64_to_usize(total_residual_bytes);
        let expected_slots =
            3 + usize::from(has_validity_section(rows, self.config)) + usize::from(!cp.is_empty());
        let mut builder = WireBlockBuilder::new_appending(out, 64 + total_res / 2, expected_slots);
        let (null_count, folded_validity) =
            push_optional_validity(rows, self.config, &mut builder)?;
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
            rows,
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
                folded_validity,
                row_count: narrow(row_count),
                total_raw_bytes: narrow(total_raw_bytes),
                all_ascii,
                const_prefix_allows_empty: (!cp.is_empty()).then_some(allows_empty),
            },
        )
    }

    #[inline(never)]
    fn encode_direct_appending<'a>(
        &mut self,
        rows: &dyn RowSource<'a>,
        sample: &AnchorSample<'a>,
        prebuilt_radix: Option<PrebuiltRadixPlan>,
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
        let expected_slots = 4 + usize::from(has_validity_section(rows, self.config));
        let mut builder =
            WireBlockBuilder::new_appending(out, 64 + total_raw_bytes / 2, expected_slots);
        let (null_count, folded_validity) =
            push_optional_validity(rows, self.config, &mut builder)?;
        emit_row_lens_section(&row_out_offsets, &mut builder)?;

        let res = if let Some(prebuilt) = prebuilt_radix
            && let Some(done) = try_emit_prebuilt_direct_radix(
                rows,
                sample,
                prebuilt,
                (null_count, total_raw_bytes),
                self.config,
                &mut builder,
            )? {
            done
        } else {
            let plan = DirectConstPrefixPlan::build(
                rows,
                sample,
                self.config,
                null_count,
                total_raw_bytes,
            );
            self.emit_direct_payload_and_prefix(rows, sample, &plan, total_raw_bytes, &mut builder)?
        };

        let all_ascii = res.emitted.all_ascii;
        self.finish_framed_header(
            builder,
            res.emitted,
            FramedHeaderMeta {
                anchor_mode: AnchorMode::Direct,
                null_count,
                folded_validity,
                row_count: narrow(row_count),
                total_raw_bytes: narrow(total_raw_bytes),
                all_ascii,
                const_prefix_allows_empty: res.used_cp,
            },
        )
    }

    #[inline(never)]
    fn emit_direct_payload_and_prefix<'a>(
        &mut self,
        rows: &dyn RowSource<'a>,
        sample: &AnchorSample<'a>,
        plan: &DirectConstPrefixPlan<'a>,
        total_raw_bytes: usize,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<DirectPayloadResult, FrseError> {
        let deferred_radix = if self.config.allow_radix() && sample.tail_admits_radix() {
            match plan.try_radix_fast_paths(rows, sample, total_raw_bytes, builder)? {
                DirectRadixFastOutcome::Emitted(done) => return Ok(done),
                DirectRadixFastOutcome::Deferred(radix) => radix,
            }
        } else {
            None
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

        self.commit_pending_symbol(pending, builder.buf_mut());
        Ok(DirectPayloadResult::with_cp(emitted, used_cp))
    }

    #[inline(never)]
    fn emit_framed_residuals_into<'a>(
        &mut self,
        residuals: &dyn RowSource<'a>,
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
        if meta.folded_validity {
            flags |= FLAG_FOLDED_VALIDITY;
        }
        if emitted.has_exceptions {
            flags |= FLAG_HAS_EXCEPTIONS;
        }
        if emitted.mode == ResidualMode::Symbol {
            flags |= FLAG_LEX_SORTED_SYMS;
        }
        let is_direct_raw = meta.anchor_mode == AnchorMode::Direct
            && emitted.mode == ResidualMode::Raw
            && meta.const_prefix_allows_empty.is_none();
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
enum WholeDictOutcome {
    /// Whole-dictionary block was emitted into `out`.
    Emitted,
    /// Whole-dictionary aborted mid-dedup or failed `MiniBlockIds`; fall back to framed encoding.
    Fallback,
}

#[inline]
fn has_validity_section<'a>(rows: &dyn RowSource<'a>, config: &CodecConfig) -> bool {
    config.store_validity() && rows.has_nulls() && rows.null_count() < rows.len()
}

fn push_optional_validity<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<(u32, bool), FrseError> {
    if !config.store_validity() {
        return Ok((0, false));
    }
    let null_count: u32 = narrow(rows.null_count());
    if null_count > 0
        && (null_count as usize) < rows.len()
        && let Some(bitmap) = rows.validity_bitmap()
    {
        let start = builder.begin_section(SLOT_VALIDITY);
        if crate::util::bitmap::try_write_folded_validity(bitmap, rows.len(), builder.buf_mut()) {
            builder.finish_section(SLOT_VALIDITY, start)?;
            return Ok((null_count, true));
        }
        builder.buf_mut().extend_from_slice(bitmap);
        builder.finish_section(SLOT_VALIDITY, start)?;
    }
    Ok((null_count, false))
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

#[inline(never)]
fn finish_zero_payload_appending<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    extra_flags: u16,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let expected_slots =
        usize::from(has_validity_section(rows, config)) + usize::from(row_count > 0);
    let mut builder = WireBlockBuilder::new_appending(out, 64, expected_slots);
    let (stored_nulls, folded_validity) = push_optional_validity(rows, config, &mut builder)?;
    let mut flags = base_flags(stored_nulls, row_count, true, config.checksum()) | extra_flags;
    if folded_validity {
        flags |= FLAG_FOLDED_VALIDITY;
    }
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

#[inline(never)]
fn finish_constant_into<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    value: &[u8],
    total_raw: u32,
    out: &mut Vec<u8>,
) -> Result<(), FrseError> {
    let row_count = rows.len();
    let has_val = has_validity_section(rows, config);
    let expected_slots = 1 + usize::from(has_val);
    let mut builder = WireBlockBuilder::new_in(out, 64 + value.len(), expected_slots);
    let (stored_nulls, folded_validity) = push_optional_validity(rows, config, &mut builder)?;
    builder.push_section(SLOT_CONST_PREFIX, value)?;
    let mut flags = base_flags(stored_nulls, row_count, value.is_ascii(), config.checksum())
        | FLAG_CONSTANT
        | FLAG_HAS_CONST_PREFIX;
    if folded_validity {
        flags |= FLAG_FOLDED_VALIDITY;
    }
    builder.finish(BlockHeader::new(
        AnchorMode::Direct,
        ResidualMode::Empty,
        flags,
        narrow(row_count),
        total_raw,
    ))
}

#[inline(never)]
fn encode_whole_dictionary_into<'a>(
    rows: &dyn RowSource<'a>,
    config: &CodecConfig,
    scratch: &mut PageEncodeScratch,
    out: &mut Vec<u8>,
) -> Result<WholeDictOutcome, FrseError> {
    let row_count = rows.len();
    let Some(dedup) = deduplicate_whole_dictionary_rows(rows, scratch.whole_dict_mut()) else {
        return Ok(WholeDictOutcome::Fallback);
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
    let stored_nulls = if config.store_validity() {
        rows.null_count()
    } else {
        0
    };
    let valid_count = row_count - stored_nulls;
    let is_constant = (distinct == 1 || (distinct == 2 && anchor_offsets[1] == 0))
        && !anchor_data.is_empty()
        && (valid_count as u64).checked_mul(anchor_data.len() as u64) == Some(u64::from(total_raw));
    if is_constant {
        finish_constant_into(rows, config, &anchor_data, total_raw, out)?;
        return Ok(WholeDictOutcome::Emitted);
    }
    let Some(mini_ids) = MiniBlockIds::encode(&ids, distinct) else {
        return Ok(WholeDictOutcome::Fallback);
    };
    drop(ids);

    // Every unique valid string is in `anchor_data`, so `O(U)` check is exact.
    let all_ascii = anchor_data.is_ascii();
    let has_val = has_validity_section(rows, config);
    let validity_hint = if has_val { row_count.div_ceil(8) } else { 0 };
    let mut builder = WireBlockBuilder::new_in(
        out,
        64 + validity_hint + anchor_data.len().min(total_raw as usize) + row_count / 2,
        wire_cost::whole_dict_section_count(has_val),
    );
    let (null_count, folded_validity) = push_optional_validity(rows, config, &mut builder)?;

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

    let mut flags = base_flags(null_count, row_count, all_ascii, config.checksum());
    if folded_validity {
        flags |= FLAG_FOLDED_VALIDITY;
    }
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
    scratch: &mut PageEncodeScratch,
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
            encode_framed_appending(&dict_rows, &dict_config, FLAG_SORTED_UNIQUE, scratch, out)?;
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
fn delta16_const_prefix<'a>(
    rows: &dyn RowSource<'a>,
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
    fn build(
        rows: &dyn RowSource<'a>,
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

    fn try_radix_step(
        &self,
        rows: &dyn RowSource<'a>,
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
    ) -> Result<Option<DirectRadixFastOutcome>, FrseError> {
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
    ///   2. `(const_prefix +) Radix64` (6 bits/char).
    fn try_radix_fast_paths(
        &self,
        rows: &dyn RowSource<'a>,
        sample: &AnchorSample<'a>,
        total_raw_bytes: usize,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<DirectRadixFastOutcome, FrseError> {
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
        Ok(DirectRadixFastOutcome::Deferred(deferred_radix))
    }
}

struct DirectPayloadResult {
    emitted: EmittedResidual,
    used_cp: Option<bool>,
}

impl DirectPayloadResult {
    #[inline]
    const fn with_cp(emitted: EmittedResidual, used_cp: Option<bool>) -> Self {
        Self { emitted, used_cp }
    }
}

/// Outcome of the 2-step Direct Radix fast-path (`(cp+)Radix4`, `(cp+)Radix64`).
enum DirectRadixFastOutcome {
    Emitted(DirectPayloadResult),
    Deferred(Option<DeferredRadix>),
}

/// Fast-path emission using the pre-discovered Tier-1 `Direct` Radix candidate, avoiding
/// redundant `detect_exact_const_prefix`, `Radix4Candidate::discover`, and entropy checks.
/// Returns `Ok(None)` (leaving `builder` rolled back) if the full block diverges from the sample.
fn try_emit_prebuilt_direct_radix<'a>(
    rows: &dyn RowSource<'a>,
    sample: &AnchorSample<'a>,
    prebuilt: PrebuiltRadixPlan,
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
    folded_validity: bool,
    row_count: u32,
    total_raw_bytes: u32,
    all_ascii: bool,
    const_prefix_allows_empty: Option<bool>,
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
struct ConstPrefixStripped<'a, 'b> {
    rows: &'b dyn RowSource<'a>,
    cp_len: u32,
}

impl<'a> RowSource<'a> for ConstPrefixStripped<'a, '_> {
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
    fn row(&self, index: usize) -> &'a [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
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
    #[inline(always)]
    fn all_rows_are_heads(&self) -> bool {
        self.rows.all_rows_are_heads()
    }
    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let count = self.rows.fill_batch(start, out);
        if count == 0 {
            return 0;
        }
        let cp_len = self.cp_len as usize;
        for row in out[..count].iter_mut().flatten() {
            *row = if row.len() <= cp_len {
                &[]
            } else {
                &row[cp_len..]
            };
        }
        count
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
fn detect_exact_const_prefix<'a>(
    rows: &dyn RowSource<'a>,
    candidate_cp: &'a [u8],
) -> ExactConstPrefix<'a> {
    if candidate_cp.is_empty() {
        return ExactConstPrefix::EMPTY;
    }
    let mut cp = candidate_cp;
    let mut nonempty_rows = 0u32;
    let mut has_valid_empty = false;
    if try_for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            let Some(row) = row_opt else {
                continue;
            };
            if row.is_empty() {
                has_valid_empty = true;
                continue;
            }
            nonempty_rows += 1;
            let common = lcp_len(cp, row);
            if common == 0 {
                return ControlFlow::Break(());
            }
            cp = &cp[..common];
        }
        ControlFlow::Continue(())
    })
    .is_break()
    {
        return ExactConstPrefix::EMPTY;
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
struct Delta16Residuals<'a, 'b> {
    rows: &'b dyn RowSource<'a>,
    prefix_lens: &'b [u32],
    cp_len: u32,
}

impl<'a> RowSource<'a> for Delta16Residuals<'a, '_> {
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
    fn row(&self, index: usize) -> &'a [u8] {
        match self.row_opt(index) {
            Some(row) => row,
            None => &[],
        }
    }
    #[inline(always)]
    fn row_opt(&self, index: usize) -> Option<&'a [u8]> {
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
    fn fill_batch(&self, start: usize, out: &mut [Option<&'a [u8]>]) -> usize {
        let count = self.rows.fill_batch(start, out);
        if count == 0 {
            return 0;
        }
        let cp_len = self.cp_len as usize;
        for (slot, &plen) in out[..count]
            .iter_mut()
            .zip(&self.prefix_lens[start..start + count])
        {
            if let Some(row) = slot {
                *row = if row.len() <= cp_len {
                    &[]
                } else {
                    &row[cp_len + plen as usize..]
                };
            }
        }
        count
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

/// Empty-slot sentinel for [`WholeDictDedupSlot::id_plus_one`].
const DEDUP_SLOT_EMPTY: u32 = 0;

/// Maximum retained open-addressing slots in [`WholeDictScratch`] between pages (`64K * 8 B =
/// 512 KiB`) so one high-cardinality page does not permanently pin multi-MiB scratch memory.
const WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, Default)]
struct WholeDictDedupSlot {
    /// Upper 32 bits of the 64-bit row hash; filters bucket collisions without touching row data.
    fp: u32,
    /// `0` when empty; otherwise `unique_id + 1`.
    id_plus_one: u32,
}

/// Reusable flat open-addressing hash table for `WholeDictionary` deduplication (8 B per slot,
/// zero per-page table allocation in steady state, L1d-resident for `<= 512` distinct rows).
#[derive(Debug, Default)]
pub(super) struct WholeDictScratch {
    slots: Vec<WholeDictDedupSlot>,
    hashes: Vec<u64>,
}

impl WholeDictScratch {
    fn reset(&mut self, row_count: usize) {
        let initial = row_count.next_power_of_two().clamp(64, 1024);
        self.slots.clear();
        self.slots.resize(initial, WholeDictDedupSlot::default());
        self.hashes.clear();
    }

    #[inline(always)]
    fn find(&self, row: &[u8], hash: u64, unique_rows: &[&[u8]]) -> Result<u32, usize> {
        let fp = (hash >> 32) as u32;
        let mask = self.slots.len() - 1;
        let mut idx = u64_to_usize(hash) & mask;
        loop {
            let slot = self.slots[idx];
            if slot.id_plus_one == DEDUP_SLOT_EMPTY {
                return Err(idx);
            }
            let id = slot.id_plus_one - 1;
            if slot.fp == fp && unique_rows[id as usize] == row {
                return Ok(id);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    fn insert_at(&mut self, slot_idx: usize, hash: u64, new_id: u32) {
        self.slots[slot_idx] = WholeDictDedupSlot {
            fp: (hash >> 32) as u32,
            id_plus_one: new_id + 1,
        };
        self.hashes.push(hash);
        if self.hashes.len() * 2 >= self.slots.len() {
            self.grow();
        }
    }

    fn insert_absent(&mut self, hash: u64, new_id: u32) {
        let mask = self.slots.len() - 1;
        let mut idx = u64_to_usize(hash) & mask;
        while self.slots[idx].id_plus_one != DEDUP_SLOT_EMPTY {
            idx = (idx + 1) & mask;
        }
        self.insert_at(idx, hash, new_id);
    }

    #[cold]
    fn grow(&mut self) {
        let new_len = self.slots.len() * 2;
        self.slots.clear();
        self.slots.resize(new_len, WholeDictDedupSlot::default());
        let mask = new_len - 1;
        for (id, &hash) in self.hashes.iter().enumerate() {
            let mut idx = u64_to_usize(hash) & mask;
            while self.slots[idx].id_plus_one != DEDUP_SLOT_EMPTY {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = WholeDictDedupSlot {
                fp: (hash >> 32) as u32,
                id_plus_one: narrow::<u32, _>(id + 1),
            };
        }
    }

    fn trim_excess(&mut self) {
        if self.slots.capacity() > WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX {
            self.slots.clear();
            self.slots.shrink_to(WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX);
        }
        if self.hashes.capacity() > WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX / 2 {
            self.hashes.clear();
            self.hashes
                .shrink_to(WHOLE_DICT_SCRATCH_RETAIN_SLOTS_MAX / 2);
        }
    }
}

fn deduplicate_whole_dictionary_rows<'a>(
    rows: &dyn RowSource<'a>,
    scratch: &mut WholeDictScratch,
) -> Option<WholeDictionaryDedup<'a>> {
    let result = deduplicate_whole_dictionary_rows_inner(rows, scratch);
    scratch.trim_excess();
    result
}

#[inline]
fn whole_dictionary_mid_dedup_aborts(
    seen_valid: usize,
    next_distinct: usize,
    next_unique_bytes: usize,
    total_raw: u32,
) -> bool {
    next_unique_bytes > WHOLE_DICTIONARY_ANCHOR_BYTES_MAX
        || (seen_valid >= WHOLE_DICTIONARY_FALLBACK_ROWS_MIN
            && whole_dictionary_exceeds_raw(
                seen_valid,
                next_distinct,
                next_unique_bytes,
                total_raw as usize,
            ))
}

#[inline]
fn ensure_empty_anchor(
    empty_anchor_id: &mut Option<u32>,
    unique_rows: &mut Vec<&[u8]>,
    scratch: &mut WholeDictScratch,
) -> u32 {
    *empty_anchor_id.get_or_insert_with(|| {
        let new_id: u32 = narrow(unique_rows.len());
        scratch.insert_absent(fast_hash_bytes(&[]), new_id);
        unique_rows.push(&b""[..]);
        new_id
    })
}

struct WholeDictDedupState<'a> {
    unique_rows: Vec<&'a [u8]>,
    unique_bytes: u32,
    total_raw: u32,
    seen_valid: u32,
    empty_anchor_id: Option<u32>,
}

impl<'a> WholeDictDedupState<'a> {
    #[inline]
    fn intern(&mut self, row: &'a [u8], scratch: &mut WholeDictScratch) -> Option<u32> {
        if row.is_empty()
            && let Some(id) = self.empty_anchor_id
        {
            return Some(id);
        }
        let hash = fast_hash_bytes(row);
        match scratch.find(row, hash, &self.unique_rows) {
            Ok(id) => Some(id),
            Err(slot_idx) => {
                let next_unique_bytes = (self.unique_bytes as usize) + row.len();
                if whole_dictionary_mid_dedup_aborts(
                    self.seen_valid as usize,
                    self.unique_rows.len() + 1,
                    next_unique_bytes,
                    self.total_raw,
                ) {
                    return None;
                }
                let new_id: u32 = narrow(self.unique_rows.len());
                self.unique_rows.push(row);
                self.unique_bytes = narrow(next_unique_bytes);
                scratch.insert_at(slot_idx, hash, new_id);
                if row.is_empty() {
                    self.empty_anchor_id = Some(new_id);
                }
                Some(new_id)
            }
        }
    }
}

fn deduplicate_whole_dictionary_rows_inner<'a>(
    rows: &dyn RowSource<'a>,
    scratch: &mut WholeDictScratch,
) -> Option<WholeDictionaryDedup<'a>> {
    let row_count = rows.len();
    scratch.reset(row_count);
    let mut state = WholeDictDedupState {
        unique_rows: Vec::with_capacity(512),
        unique_bytes: 0,
        total_raw: 0,
        seen_valid: 0,
        empty_anchor_id: None,
    };
    let mut ids = Vec::with_capacity(row_count);
    let mut last_row: Option<(&'a [u8], u32)> = None;

    if try_for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            let Some(row) = row_opt else {
                ids.push(ensure_empty_anchor(
                    &mut state.empty_anchor_id,
                    &mut state.unique_rows,
                    scratch,
                ));
                continue;
            };
            state.total_raw += narrow::<u32, _>(row.len());
            state.seen_valid += 1;
            if let Some((prev_row, prev_id)) = last_row
                && row == prev_row
            {
                ids.push(prev_id);
                continue;
            }
            let Some(anchor_id) = state.intern(row, scratch) else {
                return ControlFlow::Break(());
            };
            last_row = Some((row, anchor_id));
            ids.push(anchor_id);
        }
        ControlFlow::Continue(())
    })
    .is_break()
    {
        return None;
    }
    let total_raw_usize = state.total_raw as usize;
    let unique_bytes_usize = state.unique_bytes as usize;
    let seen_valid_usize = state.seen_valid as usize;
    if whole_dictionary_exceeds_raw(
        seen_valid_usize,
        state.unique_rows.len(),
        unique_bytes_usize,
        total_raw_usize,
    ) || (state.unique_rows.len() * 2 > seen_valid_usize
        && unique_bytes_usize * 4 > total_raw_usize * 3)
    {
        return None;
    }
    Some(WholeDictionaryDedup {
        unique_rows: state.unique_rows,
        unique_bytes: state.unique_bytes,
        ids,
        total_raw: state.total_raw,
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
#[inline(never)]
fn encode_delta16_prefix_lens<'a>(rows: &dyn RowSource<'a>, cp_len: usize) -> Delta16Anchors {
    let row_count = rows.len();
    let mut prefix_lens = Vec::with_capacity(row_count);
    let mut row_out_offsets = Vec::with_capacity(row_count + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    let mut total_residual_bytes = 0usize;
    let mut all_ascii = true;

    // `ROW_BATCH_SIZE` (64) is an exact multiple of `DELTA16_GROUP_SIZE` (16), so each batch
    // yields 1..=4 aligned 16-row Delta16 groups with one virtual `fill_batch` call per 64 rows.
    for_each_row_batch(rows, |_, batch| {
        for group in batch.chunks(DELTA16_GROUP_SIZE) {
            for_each_delta16_group_row_stripped(
                group.len(),
                cp_len,
                |i| group[i],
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
    });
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
mod tests;
