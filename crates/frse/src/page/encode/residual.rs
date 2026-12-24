//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`, embedded per page with
//!   optional in-memory encoder-side reuse across pages).
//! - Strict-`O(1)` random-access preset-dictionary row-local LZ77 (`RowLz`).
//! - Uncompressed literal fallback (`Raw`).

use std::ops::ControlFlow;
use std::sync::Arc;

use super::scratch::PageEncodeScratch;
use super::wire_cost;
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN, PforSizes,
    Radix4Candidate, Radix64Candidate, RadixExceptions, RadixSample, SkeletonTemplate,
    discover_radix64_sample, encode_with_pfor_exceptions_into, radix_entropy_stats,
    refine_radix64_alphabet, skeleton_entropy_stats,
};
use crate::codecs::symbol::{PHRASE_LEN_MAX, PreparedSymbolEncoder, SymbolEncoder, SymbolTable};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::page::layout::{
    BuilderCheckpoint, ResidualMode, SLOT_EXCEPTIONS, SLOT_RADIX_META, SLOT_RESIDUALS,
    SLOT_SYMBOL_TABLE, WireBlockBuilder,
};
use crate::util::indexed_packed::write_indexed_packed_u32_lens;
use crate::util::input::{RowSource, for_each_row_batch, try_for_each_row_batch};
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

/// Wire budget passed to direct radix emitters (`total_bytes`, `ceiling_bytes`, and any extra
/// prefix/aux metadata charged against `ceiling_bytes`).
#[derive(Clone, Copy)]
pub(super) struct RadixBudget {
    pub(super) total_bytes: u64,
    pub(super) ceiling_bytes: u64,
    pub(super) extra_meta_bytes: u32,
}

impl RadixBudget {
    #[inline]
    pub(super) fn new(total_bytes: usize, ceiling_bytes: usize, extra_meta_bytes: usize) -> Self {
        Self {
            total_bytes: total_bytes as u64,
            ceiling_bytes: ceiling_bytes as u64,
            extra_meta_bytes: narrow(extra_meta_bytes),
        }
    }
}

/// Raw residual byte volume and group-offset layout passed to Stage-2 emitters.
#[derive(Clone, Copy)]
pub(super) struct RawResidualSpec {
    pub(super) total_bytes: u64,
    pub(super) group_offsets: bool,
}

/// Pre-discovered Radix candidate forwarded from Tier 1 or deferred across `Symbol` training so
/// every `SkeletonNibble16` / `Nibble16` / `Radix64` path shares one sizing, counting, and
/// emission pipeline.
pub(super) enum PrebuiltRadix {
    Radix4(Radix4Candidate),
    Radix64(Radix64Candidate),
}

/// Prepared radix candidate with validated algebraic floor, refined alphabet, and [`PforSizes`].
struct PreparedRadix {
    sizes: PforSizes,
    kind: PreparedRadixKind,
}

enum PreparedRadixKind {
    SkeletonNibble16 {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
    },
    Nibble16 {
        alphabet: Box<Alphabet16>,
        assert_no_exceptions: bool,
    },
    Radix64 {
        alphabet: Box<Alphabet64>,
    },
}

/// Exact algebraic byte savings for a packed radix width: `shift = 1` for `Nibble16`
/// (`sum(floor(L / 2))`, `L <= 1` saves `0 B`), `shift = 2` for `Radix64` (`sum(floor(L / 4))`,
/// `L <= 3` saves `0 B`).
#[inline]
fn exact_radix_saving<'a>(rows: &dyn RowSource<'a>, shift: u32) -> usize {
    let mut sum = 0usize;
    for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            if let Some(row) = row_opt {
                sum += row.len() >> shift;
            }
        }
    });
    sum
}

impl PreparedRadix {
    /// Enforce exact algebraic savings floors, refine `Radix64` if needed, and compute [`PforSizes`].
    fn prepare<'a>(
        candidate: PrebuiltRadix,
        rows: &dyn RowSource<'a>,
        budget: RadixBudget,
        trust_all_fit: bool,
    ) -> Option<Self> {
        let total_raw = u64_to_usize(budget.total_bytes);
        let ceiling = u64_to_usize(budget.ceiling_bytes);
        let extra = budget.extra_meta_bytes as usize;
        let group_offsets = wire_cost::group_offsets_wire_len(rows.len());
        let mk_sizes = |payload_est: usize, meta: usize| PforSizes {
            total_raw_bytes: narrow(total_raw),
            payload_estimate: narrow(payload_est),
            meta_bytes: narrow(meta),
            ceiling_bytes: narrow(ceiling),
        };
        match candidate {
            PrebuiltRadix::Radix4(Radix4Candidate::SkeletonNibble16 { alphabet, skeleton }) => {
                let valid_count = rows.len() - rows.null_count();
                let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
                let meta = extra + Alphabet16::WIRE_LEN + skeleton.wire_len() + group_offsets;
                (meta < ceiling).then(|| Self {
                    sizes: mk_sizes((valid_count * per_row).min(total_raw), meta),
                    kind: PreparedRadixKind::SkeletonNibble16 { alphabet, skeleton },
                })
            }
            PrebuiltRadix::Radix4(Radix4Candidate::Nibble16 { alphabet, all_fit }) => {
                let max_saving = exact_radix_saving(rows, 1);
                let min_payload = total_raw - max_saving;
                let meta = extra + Alphabet16::WIRE_LEN + group_offsets;
                (max_saving > Alphabet16::WIRE_LEN && min_payload + meta < ceiling).then(|| Self {
                    sizes: mk_sizes(min_payload, meta),
                    kind: PreparedRadixKind::Nibble16 {
                        alphabet,
                        assert_no_exceptions: trust_all_fit && all_fit,
                    },
                })
            }
            PrebuiltRadix::Radix64(cand) => {
                // `ceil(6L / 8) == L - floor(L / 4)`, so every valid row saves `floor(L / 4)` B.
                let max_saving = exact_radix_saving(rows, 2);
                let min_payload = total_raw - max_saving;
                let meta = extra + Alphabet64::WIRE_LEN + group_offsets;
                (max_saving > Alphabet64::WIRE_LEN && min_payload + meta < ceiling).then(|| Self {
                    sizes: mk_sizes(min_payload, meta),
                    kind: PreparedRadixKind::Radix64 {
                        alphabet: refine_radix64_alphabet(cand, rows),
                    },
                })
            }
        }
    }

    fn meta_and_ascii(&self) -> (ResidualMode, bool, bool) {
        match &self.kind {
            PreparedRadixKind::SkeletonNibble16 { alphabet, skeleton } => (
                ResidualMode::SkeletonNibble16,
                alphabet.is_ascii() && skeleton.is_ascii(),
                false,
            ),
            PreparedRadixKind::Nibble16 {
                alphabet,
                assert_no_exceptions,
            } => (
                ResidualMode::Nibble16,
                alphabet.is_ascii(),
                *assert_no_exceptions,
            ),
            PreparedRadixKind::Radix64 { alphabet } => {
                (ResidualMode::Radix64, alphabet.is_ascii(), false)
            }
        }
    }

    fn write_meta(&self, out: &mut Vec<u8>) {
        match &self.kind {
            PreparedRadixKind::SkeletonNibble16 { alphabet, skeleton } => {
                alphabet.write_wire(out);
                skeleton.write_wire(out);
            }
            PreparedRadixKind::Nibble16 { alphabet, .. } => alphabet.write_wire(out),
            PreparedRadixKind::Radix64 { alphabet } => alphabet.write_wire(out),
        }
    }

    fn encode_pfor<'a>(
        &self,
        rows: &dyn RowSource<'a>,
        out: &mut Vec<u8>,
    ) -> Option<Option<Box<RadixExceptions>>> {
        match &self.kind {
            PreparedRadixKind::SkeletonNibble16 { alphabet, skeleton } => {
                encode_with_pfor_exceptions_into(rows, &self.sizes, out, |row, buf| {
                    skeleton.try_encode_row(row, alphabet, buf)
                })
            }
            PreparedRadixKind::Nibble16 { alphabet, .. } => {
                encode_with_pfor_exceptions_into(rows, &self.sizes, out, |row, buf| {
                    alphabet.try_encode_row(row, buf)
                })
            }
            PreparedRadixKind::Radix64 { alphabet } => {
                encode_with_pfor_exceptions_into(rows, &self.sizes, out, |row, buf| {
                    alphabet.try_encode_row(row, buf)
                })
            }
        }
    }

    fn finish_exceptions(
        &self,
        exceptions: Option<Box<RadixExceptions>>,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<EmittedResidual, FrseError> {
        let (mode, meta_ascii, assert_no_exceptions) = self.meta_and_ascii();
        if assert_no_exceptions {
            assert!(
                exceptions.is_none(),
                "an exact full-block Nibble16 alphabet covers every valid row with no exceptions"
            );
        }
        let has_exceptions = exceptions.is_some();
        let exc_ascii = exceptions.as_deref().is_none_or(RadixExceptions::is_ascii);
        if let Some(ex) = exceptions {
            builder.write_section(SLOT_EXCEPTIONS, |buf| {
                ex.write_wire(buf);
                Ok(())
            })?;
        }
        Ok(EmittedResidual::new(
            mode,
            has_exceptions,
            meta_ascii && exc_ascii,
        ))
    }

    /// Emit `SLOT_RADIX_META`, `SLOT_RESIDUALS`, and optional `SLOT_EXCEPTIONS` directly into
    /// `builder`, rolling back on failure or ceiling exceedance.
    #[inline(never)]
    fn emit_into<'a>(
        &self,
        rows: &dyn RowSource<'a>,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<Option<EmittedResidual>, FrseError> {
        let cp = builder.checkpoint();
        builder.write_section(SLOT_RADIX_META, |buf| {
            self.write_meta(buf);
            Ok(())
        })?;
        let Some(exceptions) =
            builder.try_write_section(SLOT_RESIDUALS, |buf| Ok(self.encode_pfor(rows, buf)))?
        else {
            builder.rollback(cp);
            return Ok(None);
        };
        Ok(Some(self.finish_exceptions(exceptions, builder)?))
    }

    /// Stage `SLOT_RESIDUALS` in `stage_buf`; if it strictly beats `self.sizes.ceiling_bytes`,
    /// roll `builder` back to `rollback_cp` and emit all radix sections in a single encode pass.
    #[inline(never)]
    fn emit_staged_into<'a>(
        &self,
        rows: &dyn RowSource<'a>,
        rollback_cp: BuilderCheckpoint,
        stage_buf: &mut Vec<u8>,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<Option<EmittedResidual>, FrseError> {
        stage_buf.clear();
        let Some(exceptions) = self.encode_pfor(rows, stage_buf) else {
            return Ok(None);
        };
        builder.rollback(rollback_cp);
        builder.write_section(SLOT_RADIX_META, |buf| {
            self.write_meta(buf);
            Ok(())
        })?;
        builder.push_section(SLOT_RESIDUALS, stage_buf)?;
        Ok(Some(self.finish_exceptions(exceptions, builder)?))
    }
}

/// Check the unified Shannon bigram + 8-gram high-entropy gate for a `Radix4Candidate`.
fn radix4_is_high_entropy(candidate: &Radix4Candidate, sample: &RadixSample<'_>) -> bool {
    let stats = match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton_entropy_stats(sample, skeleton, alphabet)
        }
        Radix4Candidate::Nibble16 { alphabet, .. } => radix_entropy_stats(sample, alphabet),
    };
    stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN)
}

/// Summary returned after Stage 2 directly emits its residual sections into [`WireBlockBuilder`].
pub(super) struct EmittedResidual {
    pub(super) mode: ResidualMode,
    pub(super) has_exceptions: bool,
    /// Exact `all_ascii` over the residual rows (used by `Direct` to skip a standalone ASCII scan).
    pub(super) all_ascii: bool,
}

impl EmittedResidual {
    #[inline(always)]
    pub(super) const fn new(mode: ResidualMode, has_exceptions: bool, all_ascii: bool) -> Self {
        Self {
            mode,
            has_exceptions,
            all_ascii,
        }
    }
}

/// A low-entropy radix candidate deferred from [`emit_fast_residual_into`] to compete against
/// `Symbol` by exact wire size in [`SymbolEmitCtx::emit_symbol_or_radix_or_raw_into`].
pub(super) struct DeferredRadix {
    candidate: PrebuiltRadix,
    extra_meta_bytes: u32,
}

/// [`emit_fast_residual_into`] result.
pub(super) enum FastResidual {
    /// Residuals already emitted directly into [`WireBlockBuilder`] without symbol training.
    Emitted(EmittedResidual),
    /// Residuals still to emit, with an optional deferred radix candidate to weigh against `Symbol`.
    Deferred(Option<DeferredRadix>),
}

/// Emit or defer `Radix4` (`!is_radix64`) or `Radix64` (`is_radix64`) directly into `builder`.
pub(super) fn emit_or_defer_radix_step<'a>(
    residuals: &dyn RowSource<'a>,
    sample: &RadixSample<'_>,
    budget: RadixBudget,
    is_radix64: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<FastResidual, FrseError> {
    let (candidate, high_entropy) = if is_radix64 {
        let Some(cand) = discover_radix64_sample(sample) else {
            return Ok(FastResidual::Deferred(None));
        };
        let high_entropy = cand.high_entropy;
        (PrebuiltRadix::Radix64(cand), high_entropy)
    } else {
        let Some(cand) = Radix4Candidate::discover(sample, residuals) else {
            return Ok(FastResidual::Deferred(None));
        };
        let high_entropy = radix4_is_high_entropy(&cand, sample);
        (PrebuiltRadix::Radix4(cand), high_entropy)
    };
    if !high_entropy {
        return Ok(FastResidual::Deferred(Some(DeferredRadix {
            candidate,
            extra_meta_bytes: budget.extra_meta_bytes,
        })));
    }
    let Some(prepared) = PreparedRadix::prepare(candidate, residuals, budget, true) else {
        return Ok(FastResidual::Deferred(None));
    };
    Ok(match prepared.emit_into(residuals, builder)? {
        Some(emitted) => FastResidual::Emitted(emitted),
        None => FastResidual::Deferred(None),
    })
}

/// Emit `residuals` directly into `builder` right away when they are empty or high-entropy
/// `SkeletonNibble16` / `Nibble16` / `Radix64`; otherwise defer to `Symbol` training.
#[inline(never)]
pub(super) fn emit_fast_residual_into<'a>(
    residuals: &dyn RowSource<'a>,
    sample: Option<&RadixSample<'_>>,
    raw: RawResidualSpec,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<FastResidual, FrseError> {
    let total_residual_bytes = u64_to_usize(raw.total_bytes);
    if total_residual_bytes == 0 {
        return Ok(FastResidual::Emitted(EmittedResidual::new(
            ResidualMode::Empty,
            false,
            true,
        )));
    }
    let ceiling_bytes =
        wire_cost::raw_residual_wire_len(residuals.len(), total_residual_bytes, raw.group_offsets);
    let owned_sample;
    let sample = match sample {
        Some(sample) => sample,
        None => {
            owned_sample = RadixSample::from_source(residuals);
            &owned_sample
        }
    };
    let valid_count = residuals.len() - residuals.null_count();
    if !sample.tail_admits_radix(valid_count) {
        return Ok(FastResidual::Deferred(None));
    }
    let budget = RadixBudget::new(total_residual_bytes, ceiling_bytes, 0);
    match emit_or_defer_radix_step(residuals, sample, budget, false, builder)? {
        FastResidual::Deferred(None) => {
            emit_or_defer_radix_step(residuals, sample, budget, true, builder)
        }
        result => Ok(result),
    }
}

/// Try a deferred radix candidate against `ceiling` (the already-emitted branch wire size when
/// `rollback_cp` is `Some`, or `raw_wire` when `None`), staging into `stage_buf` when a prior
/// branch is live so rollback happens only on a confirmed win.
#[inline(never)]
pub(super) fn try_emit_deferred_radix_into<'a>(
    residuals: &dyn RowSource<'a>,
    (total_residual_bytes, ceiling): (usize, usize),
    deferred_radix: DeferredRadix,
    rollback_cp: Option<BuilderCheckpoint>,
    stage_buf: &mut Vec<u8>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let budget = RadixBudget {
        total_bytes: total_residual_bytes as u64,
        ceiling_bytes: ceiling as u64,
        extra_meta_bytes: deferred_radix.extra_meta_bytes,
    };
    let Some(prepared) = PreparedRadix::prepare(deferred_radix.candidate, residuals, budget, true)
    else {
        return Ok(None);
    };
    match rollback_cp {
        None => prepared.emit_into(residuals, builder),
        Some(cp) => {
            let result = prepared.emit_staged_into(residuals, cp, stage_buf, builder);
            PageEncodeScratch::trim_row_lz_payload(stage_buf);
            result
        }
    }
}

/// Relative total-wire-ratio drift ceiling (`+15%` over the page that trained the cached table,
/// including `SLOT_SYMBOL_TABLE` bytes) before retraining a fresh local `SymbolTable` and updating
/// the in-memory encoder cache.
const CACHED_SYMBOL_DRIFT_RATIO_NUM: u128 = 115;
/// Slightly looser (`+20%`) ceiling for the `O(sample)` pre-encode probe so sample variance does
/// not false-reject a valid hit while genuine distribution drift or `table_wire` bloat on smaller
/// pages is rejected before encoding the full page.
const CACHED_SYMBOL_PROBE_DRIFT_NUM: u128 = 120;
const CACHED_SYMBOL_DRIFT_RATIO_DEN: u128 = 100;
/// Minimum residual bytes required to populate or replace the in-memory symbol cache so a tiny
/// page (including a tiny Page 0 or trailing page) never installs a weak table with a loose
/// baseline ratio.
const CACHED_SYMBOL_MIN_BYTES: usize = 8 * 1024;

/// In-memory cached `SymbolTable` reused across pages inside [`FrseEncoder`](crate::FrseEncoder)
/// while still embedding `SLOT_SYMBOL_TABLE` into every page so every wire block stays 100%
/// self-contained.
#[derive(Debug)]
pub(super) struct CachedSymbolTable {
    encoder: PreparedSymbolEncoder,
    table_wire: Vec<u8>,
    /// Numerator / denominator of the total compressed residual ratio
    /// `(`SLOT_SYMBOL_TABLE` + `SLOT_RESIDUALS`) / total_residual_bytes` on the page that trained
    /// this table, stored as integers for exact drift comparison.
    baseline_total_wire: u64,
    baseline_raw_bytes: u64,
}

impl CachedSymbolTable {
    fn from_trained(
        symbol_table: Arc<SymbolTable>,
        table_wire: Vec<u8>,
        total_wire_bytes: usize,
        raw_bytes: usize,
    ) -> Self {
        Self {
            encoder: PreparedSymbolEncoder::from_table(symbol_table),
            table_wire,
            baseline_total_wire: total_wire_bytes as u64,
            baseline_raw_bytes: raw_bytes as u64,
        }
    }

    #[inline]
    fn within_ratio(&self, total_wire_bytes: usize, raw_bytes: usize, num: u128) -> bool {
        // total_wire / raw <= (baseline_total_wire / baseline_raw) * (num / 100)
        let lhs = u128::from(total_wire_bytes as u64)
            * u128::from(self.baseline_raw_bytes)
            * CACHED_SYMBOL_DRIFT_RATIO_DEN;
        let rhs = u128::from(self.baseline_total_wire) * u128::from(raw_bytes as u64) * num;
        lhs <= rhs
    }
}

/// Deferred cache-population token returned when a freshly trained `SymbolTable` wins Stage 2.
///
/// Deferring [`CachedSymbolTable::from_trained`] until after `DeferredRadix` and `RowLz`
/// finish competing guarantees rolled-back `Symbol` branches never pay the
/// `PreparedSymbolEncoder` build cost or evict a valid cached table.
pub(super) struct PendingSymbolCache {
    symbol_table: Arc<SymbolTable>,
    sym_start: usize,
    sym_len: usize,
    combined_wire: usize,
    raw_bytes: usize,
}

impl PendingSymbolCache {
    pub(super) fn commit(self, slot: &mut Option<Box<CachedSymbolTable>>, wire_buf: &[u8]) {
        let table_wire = wire_buf[self.sym_start..self.sym_start + self.sym_len].to_vec();
        *slot = Some(Box::new(CachedSymbolTable::from_trained(
            self.symbol_table,
            table_wire,
            self.combined_wire,
            self.raw_bytes,
        )));
    }
}

/// Mutable Stage 2 symbol-encoding context carrying trainer scratch and optional in-memory cache.
pub(super) struct SymbolEmitCtx<'a> {
    pub(super) config: &'a CodecConfig,
    pub(super) scratch: &'a mut PageEncodeScratch,
    pub(super) cache: Option<&'a mut Option<Box<CachedSymbolTable>>>,
    pub(super) allow_long_prefixes: bool,
}

/// Exact wire lower bound proving `Symbol` (`SLOT_SYMBOL_TABLE` + `SLOT_RESIDUALS`) cannot beat
/// `raw_wire` on tiny residual blocks (`<= 1 KiB`), skipping `SymbolTable::train` completely.
fn tiny_symbol_cannot_amortize<'a>(
    residuals: &dyn RowSource<'a>,
    total_residual_bytes: usize,
    raw_wire: usize,
    allow_long_prefixes: bool,
) -> bool {
    if total_residual_bytes > 1024 {
        return false;
    }
    let (mut mask, mut nonempty) = ([0u64; 4], 0usize);
    for_each_row_batch(residuals, |_, batch| {
        for row in batch.iter().flatten() {
            if !row.is_empty() {
                nonempty += 1;
                for &b in *row {
                    mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
            }
        }
    });
    let distinct: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
    let min_tokens = if allow_long_prefixes {
        nonempty
    } else {
        nonempty.max(total_residual_bytes.div_ceil(usize::from(PHRASE_LEN_MAX)))
    };
    // Wire floor: 8 B table hdr + 2*distinct + 4 B stream_len + 8 B tok_index hdr + min_tokens.
    20 + 2 * distinct + min_tokens >= raw_wire
}

#[inline]
fn rows_are_ascii<'a>(rows: &dyn RowSource<'a>) -> bool {
    try_for_each_row_batch(rows, |_, batch| {
        for &row_opt in batch {
            if let Some(row) = row_opt
                && !row.is_ascii()
            {
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(())
    })
    .is_continue()
}

/// Stream `[stream_len: u32][sym_stream][tok_wire]` directly into `SLOT_RESIDUALS` reusing
/// caller-owned `token_offsets`, returning `Ok(Some(prefix_wire + res_len))` iff `encode_stream`
/// succeeds and the total strictly beats `ceiling_wire`.
fn emit_symbol_residual_section(
    row_count: usize,
    prefix_wire: usize,
    ceiling_wire: usize,
    token_offsets: &mut Vec<u32>,
    builder: &mut WireBlockBuilder<'_>,
    encode_stream: impl FnOnce(&mut Vec<u32>, &mut Vec<u8>) -> bool,
) -> Result<Option<usize>, FrseError> {
    token_offsets.clear();
    token_offsets.reserve(row_count + 1);
    let result = builder.try_write_section(SLOT_RESIDUALS, |buf| {
        let res_start = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());
        let stream_start = buf.len();
        if !encode_stream(token_offsets, buf) {
            return Ok(None);
        }
        assert_eq!(
            token_offsets.len(),
            row_count + 1,
            "symbol token_offsets must hold row_count + 1 cumulative entries"
        );
        let stream_len = buf.len() - stream_start;
        if prefix_wire.saturating_add(4).saturating_add(stream_len) >= ceiling_wire {
            return Ok(None);
        }
        let stream_len_u32 = u32::try_from(stream_len).map_err(|_| FrseError::LimitExceeded {
            detail: "wire section exceeds 4 GiB limit",
        })?;
        buf[res_start..res_start + 4].copy_from_slice(&stream_len_u32.to_le_bytes());
        crate::util::tok_index::write_symbol_tok_index(token_offsets, buf);
        let res_len = buf.len() - res_start;
        if prefix_wire.saturating_add(res_len) >= ceiling_wire {
            return Ok(None);
        }
        Ok(Some(prefix_wire + res_len))
    });
    PageEncodeScratch::trim_offsets(token_offsets);
    result
}

/// Emit `SLOT_SYMBOL_TABLE` and `SLOT_RESIDUALS` (`[stream_len: u32][sym_stream][tok_wire]`)
/// directly into `builder`, returning `Ok(Some((sym_start, sym_len, combined_wire_len)))` iff the
/// combined size strictly beats `ceiling_wire`.
fn emit_symbol_sections_direct<'a>(
    symbol_table: &SymbolTable,
    encoder: &mut SymbolEncoder<'_>,
    residuals: &dyn RowSource<'a>,
    ceiling_wire: usize,
    token_offsets: &mut Vec<u32>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<(usize, usize, usize)>, FrseError> {
    let Some((sym_start, sym_len)) = builder.try_write_section(SLOT_SYMBOL_TABLE, |buf| {
        let start = buf.len();
        symbol_table.write_wire(buf);
        let len = buf.len() - start;
        Ok((len < ceiling_wire).then_some((start, len)))
    })?
    else {
        return Ok(None);
    };
    let Some(combined) = emit_symbol_residual_section(
        residuals.len(),
        sym_len,
        ceiling_wire,
        token_offsets,
        builder,
        |offs, buf| {
            encoder.encode_rows_uniform(residuals, offs, buf);
            true
        },
    )?
    else {
        return Ok(None);
    };
    Ok(Some((sym_start, sym_len, combined)))
}

type EmittedSymbol = (usize, bool, Option<PendingSymbolCache>);

impl SymbolEmitCtx<'_> {
    /// Try encoding with an in-memory [`CachedSymbolTable`] while still embedding
    /// `SLOT_SYMBOL_TABLE` (100% self-contained wire page). Returns
    /// `Ok(Some((combined_wire, all_ascii)))` on cache hit within drift tolerance, or rolls back
    /// `builder` to `cp` and returns `Ok(None)`.
    fn try_emit_cached_symbol<'a>(
        &mut self,
        residuals: &dyn RowSource<'a>,
        (total_residual_bytes, raw_wire): (usize, usize),
        cp: BuilderCheckpoint,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<Option<(usize, bool)>, FrseError> {
        let Some(cached) = self.cache.as_deref().and_then(Option::as_ref) else {
            return Ok(None);
        };
        let table = cached.encoder.table();
        let sym_len = cached.table_wire.len();
        if (!self.allow_long_prefixes && table.has_long_prefixes()) || sym_len >= raw_wire {
            return Ok(None);
        }
        let Some((sample_raw, sample_stream)) = cached.encoder.probe_sample(
            residuals,
            self.allow_long_prefixes,
            self.scratch.symbol.short2_mut(),
        ) else {
            return Ok(None);
        };
        if sample_raw > 0 {
            let projected_stream = (u128::from(sample_stream as u64)
                * u128::from(total_residual_bytes as u64))
            .div_ceil(u128::from(sample_raw as u64));
            let projected_total = sym_len
                .saturating_add(4)
                .saturating_add(usize::try_from(projected_stream).unwrap_or(usize::MAX));
            if projected_total >= raw_wire
                || !cached.within_ratio(
                    projected_total,
                    total_residual_bytes,
                    CACHED_SYMBOL_PROBE_DRIFT_NUM,
                )
            {
                return Ok(None);
            }
        }
        builder.push_section(SLOT_SYMBOL_TABLE, &cached.table_wire)?;
        let allow_lp = self.allow_long_prefixes;
        let combined = emit_symbol_residual_section(
            residuals.len(),
            sym_len,
            raw_wire,
            &mut self.scratch.token_offsets,
            builder,
            |offs, buf| {
                cached.encoder.try_encode_rows_uniform(
                    residuals,
                    allow_lp,
                    self.scratch.symbol.short2_mut(),
                    offs,
                    buf,
                )
            },
        )?;
        if let Some(combined_wire) = combined
            && cached.within_ratio(
                combined_wire,
                total_residual_bytes,
                CACHED_SYMBOL_DRIFT_RATIO_NUM,
            )
        {
            let ascii = table.is_ascii() || rows_are_ascii(residuals);
            return Ok(Some((combined_wire, ascii)));
        }
        builder.rollback(cp);
        Ok(None)
    }

    fn emit_cached_or_local_symbol<'a>(
        &mut self,
        residuals: &dyn RowSource<'a>,
        total_residual_bytes: usize,
        raw_wire: usize,
        cp: BuilderCheckpoint,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<Option<EmittedSymbol>, FrseError> {
        if tiny_symbol_cannot_amortize(
            residuals,
            total_residual_bytes,
            raw_wire,
            self.allow_long_prefixes,
        ) {
            return Ok(None);
        }
        if let Some((combined_wire, ascii)) =
            self.try_emit_cached_symbol(residuals, (total_residual_bytes, raw_wire), cp, builder)?
        {
            return Ok(Some((combined_wire, ascii, None)));
        }
        let (symbol_table, mut encoder) = SymbolTable::train(
            residuals,
            self.config,
            self.allow_long_prefixes,
            &mut self.scratch.symbol,
        );
        if !symbol_table.has_multi_byte_phrases() {
            return Ok(None);
        }
        if let Some((sym_start, sym_len, combined_wire)) = emit_symbol_sections_direct(
            &symbol_table,
            &mut encoder,
            residuals,
            raw_wire,
            &mut self.scratch.token_offsets,
            builder,
        )? {
            let ascii = symbol_table.is_ascii();
            let pending = (self.cache.is_some() && total_residual_bytes >= CACHED_SYMBOL_MIN_BYTES)
                .then_some(PendingSymbolCache {
                    symbol_table,
                    sym_start,
                    sym_len,
                    combined_wire,
                    raw_bytes: total_residual_bytes,
                });
            return Ok(Some((combined_wire, ascii, pending)));
        }
        builder.rollback(cp);
        Ok(None)
    }

    /// MDL residual emitter across optional `Symbol` (with optional in-memory table reuse),
    /// deferred `SkeletonNibble16`/`Nibble16`/`Radix64`, `RowLz`, and `Raw`, streaming directly
    /// into `builder` with LIFO checkpoint rollback on loss.
    #[inline(never)]
    pub(super) fn emit_symbol_or_radix_or_raw_into<'a>(
        &mut self,
        residuals: &dyn RowSource<'a>,
        raw: RawResidualSpec,
        deferred_radix: Option<DeferredRadix>,
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<(EmittedResidual, Option<PendingSymbolCache>), FrseError> {
        let total_residual_bytes = u64_to_usize(raw.total_bytes);
        let raw_wire = wire_cost::raw_residual_wire_len(
            residuals.len(),
            total_residual_bytes,
            raw.group_offsets,
        );
        let cp = builder.checkpoint();
        let symbol_emitted = self.emit_cached_or_local_symbol(
            residuals,
            total_residual_bytes,
            raw_wire,
            cp,
            builder,
        )?;
        let ceiling = symbol_emitted
            .as_ref()
            .map_or(raw_wire, |&(wire, _, _)| wire);
        assert!(ceiling <= raw_wire, "a kept Symbol beats Raw");
        let rollback_cp = symbol_emitted.is_some().then_some(cp);
        if let Some(deferred) = deferred_radix
            && let Some(emitted) = try_emit_deferred_radix_into(
                residuals,
                (total_residual_bytes, ceiling),
                deferred,
                rollback_cp,
                &mut self.scratch.row_lz_payload,
                builder,
            )?
        {
            return Ok((emitted, None));
        }
        if self.config.allow_row_lz()
            && let Some(emitted) = try_emit_row_lz_into(
                residuals,
                total_residual_bytes,
                ceiling,
                rollback_cp,
                self.scratch,
                builder,
            )?
        {
            return Ok((emitted, None));
        }
        if let Some((_, all_ascii, pending)) = symbol_emitted {
            return Ok((
                EmittedResidual::new(ResidualMode::Symbol, false, all_ascii),
                pending,
            ));
        }
        Ok((
            emit_raw_into(residuals, total_residual_bytes, raw.group_offsets, builder)?,
            None,
        ))
    }
}

/// Minimum total residual bytes before considering `ResidualMode::RowLz`.
const ROW_LZ_MIN_TOTAL_BYTES: usize = 8 * 1024;
/// Minimum average non-null row residual length (or sampled row length >= 256 B) to attempt `RowLz`.
const ROW_LZ_MIN_AVG_LEN: usize = 96;
const ROW_LZ_LONG_ROW_TRIGGER: usize = 256;
pub(super) const ROW_LZ_DICT_MAX_BUDGET: usize = 24 * 1024;
/// Minimum compression saving required for `RowLz` to replace an already-accepted `Symbol` branch
/// (`5%`), preserving `Symbol`'s faster SIMD decode when ratio is within noise while still letting
/// `RowLz` replace `Raw` at `0%` margin.
pub(super) const ROW_LZ_OVER_SYMBOL_MAX_PCT: usize = 95;

/// Single-source-of-truth eligibility predicate for `ResidualMode::RowLz`, shared by both
/// Stage-2 emission and `FrseEncoder::estimate`.
#[inline]
pub(super) fn row_lz_admits_rows<'a>(
    rows: &dyn RowSource<'a>,
    cp_len: usize,
    total_residual_bytes: usize,
    valid_rows: usize,
) -> bool {
    if total_residual_bytes < ROW_LZ_MIN_TOTAL_BYTES || rows.len() == 0 {
        return false;
    }
    if total_residual_bytes / valid_rows.max(1) >= ROW_LZ_MIN_AVG_LEN {
        return true;
    }
    let step = (rows.len() / 16).max(1);
    (0..rows.len()).step_by(step).take(16).any(|idx| {
        rows.row_opt(idx)
            .is_some_and(|row| row.len().saturating_sub(cp_len) >= ROW_LZ_LONG_ROW_TRIGGER)
    })
}

/// Try encoding `residuals` with preset-dictionary `RowLz`, replacing any prior emitted `Symbol`
/// branch (`rollback_cp`) iff the exact `[7] RESIDUALS` wire length beats `ceiling` by at least
/// `100 - ROW_LZ_OVER_SYMBOL_MAX_PCT` (or strictly beats `Raw` when `rollback_cp` is `None`).
#[inline(never)]
fn try_emit_row_lz_into<'a>(
    residuals: &dyn RowSource<'a>,
    total_residual_bytes: usize,
    ceiling: usize,
    rollback_cp: Option<BuilderCheckpoint>,
    scratch: &mut PageEncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let effective_ceiling = if rollback_cp.is_some() {
        ceiling.saturating_mul(ROW_LZ_OVER_SYMBOL_MAX_PCT) / 100
    } else {
        ceiling
    }
    .min(u32::MAX as usize);
    let valid_rows = residuals.len().saturating_sub(residuals.null_count());
    if !row_lz_admits_rows(residuals, 0, total_residual_bytes, valid_rows)
        || effective_ceiling <= 16
    {
        return Ok(None);
    }
    let result = try_emit_row_lz_into_inner(
        residuals,
        (total_residual_bytes, effective_ceiling),
        rollback_cp,
        scratch,
        builder,
    );
    PageEncodeScratch::trim_offsets(&mut scratch.comp_offsets);
    PageEncodeScratch::trim_row_lz_payload(&mut scratch.row_lz_payload);
    result
}

fn try_emit_row_lz_into_inner<'a>(
    residuals: &dyn RowSource<'a>,
    (total_residual_bytes, effective_ceiling): (usize, usize),
    rollback_cp: Option<BuilderCheckpoint>,
    scratch: &mut PageEncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let (row_lz, comp_offsets, payload) = scratch.row_lz_parts_mut();
    let dict_budget = (total_residual_bytes / 10).min(ROW_LZ_DICT_MAX_BUDGET);
    let dict = row_lz.prepare_dict(residuals, dict_budget);
    let hdr_len = wire_cost::row_lz_residual_wire_len(dict.len(), 0, 0);
    if hdr_len >= effective_ceiling {
        return Ok(None);
    }

    payload.clear();
    payload.reserve(effective_ceiling.min(total_residual_bytes + hdr_len));
    payload.extend_from_slice(&narrow::<u16, _>(dict.len()).to_le_bytes());
    payload.extend_from_slice(dict);
    let stream_len_pos = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let stream_start = payload.len();

    comp_offsets.clear();
    comp_offsets.reserve(residuals.len() + 1);
    let mut all_ascii = true;
    let aborted = try_for_each_row_batch(residuals, |_, batch| {
        for &row_opt in batch {
            let cur_stream = payload.len() - stream_start;
            let Ok(cur_stream_u32) = u32::try_from(cur_stream) else {
                return ControlFlow::Break(());
            };
            comp_offsets.push(cur_stream_u32);
            if let Some(row) = row_opt {
                if all_ascii && !row.is_ascii() {
                    all_ascii = false;
                }
                row_lz.encode_row(row, payload);
                if payload.len() >= effective_ceiling {
                    return ControlFlow::Break(());
                }
            }
        }
        ControlFlow::Continue(())
    });
    if aborted.is_break() {
        return Ok(None);
    }
    let stream_len = payload.len() - stream_start;
    let Ok(stream_len_u32) = u32::try_from(stream_len) else {
        return Ok(None);
    };
    comp_offsets.push(stream_len_u32);
    assert_eq!(
        comp_offsets.len(),
        residuals.len() + 1,
        "row_lz comp_offsets must hold row_count + 1 cumulative entries"
    );
    payload[stream_len_pos..stream_len_pos + 4].copy_from_slice(&stream_len_u32.to_le_bytes());
    write_indexed_packed_u32_lens(comp_offsets, payload);
    if payload.len() >= effective_ceiling {
        return Ok(None);
    }

    if let Some(cp) = rollback_cp {
        builder.rollback(cp);
    }
    builder.push_section(SLOT_RESIDUALS, payload)?;
    Ok(Some(EmittedResidual::new(
        ResidualMode::RowLz,
        false,
        all_ascii,
    )))
}

/// Stream raw literal residuals directly into `SLOT_RESIDUALS` in `builder`, fusing `all_ascii`.
///
/// When `total_residual_bytes == 0` (e.g., every non-empty row matched `const_prefix` exactly),
/// `SLOT_RESIDUALS` is omitted (`ResidualMode::Raw` with 0-byte payload). When `raw_group_offsets`
/// is true (`const_prefix` combined with NULL or valid-empty rows), prefixes `[7] RESIDUALS` with
/// `[group_offsets: [u32 LE; ceil(num_rows / 64)]]`.
#[inline(never)]
pub(super) fn emit_raw_into<'a>(
    residuals: &dyn RowSource<'a>,
    total_residual_bytes: usize,
    raw_group_offsets: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    if total_residual_bytes == 0 {
        return Ok(EmittedResidual::new(ResidualMode::Raw, false, true));
    }
    let all_ascii = builder.write_section(SLOT_RESIDUALS, |buf| {
        let res_start = buf.len();
        let row_count = residuals.len();
        let dir_bytes = if raw_group_offsets {
            wire_cost::group_offsets_wire_len(row_count)
        } else {
            0
        };
        buf.reserve(dir_bytes + total_residual_bytes);
        if raw_group_offsets {
            buf.resize(res_start + dir_bytes, 0);
        }
        const { assert!(crate::util::input::ROW_BATCH_SIZE == PACKED_GROUP_SIZE) };
        let mut all_ascii = true;
        let mut data_written = 0usize;
        for_each_row_batch(residuals, |start, batch| {
            if raw_group_offsets {
                // Hot per-batch emit: debug-only check that batch starts align to 64-row groups.
                debug_assert_eq!(
                    start % PACKED_GROUP_SIZE,
                    0,
                    "batch starts must align to 64-row group boundaries"
                );
                let group_index = start / PACKED_GROUP_SIZE;
                let off_pos = res_start + group_index * size_of::<u32>();
                buf[off_pos..off_pos + size_of::<u32>()]
                    .copy_from_slice(&narrow::<u32, _>(data_written).to_le_bytes());
            }
            for &row_opt in batch {
                if let Some(row) = row_opt {
                    if all_ascii && !row.is_ascii() {
                        all_ascii = false;
                    }
                    buf.extend_from_slice(row);
                    data_written += row.len();
                }
            }
        });
        assert_eq!(data_written, total_residual_bytes, "Raw keeps every byte");
        Ok(all_ascii)
    })?;
    Ok(EmittedResidual::new(ResidualMode::Raw, false, all_ascii))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::input::SliceRows;

    fn assert_staged_and_direct_agree(
        rows: &[&[u8]],
        validity: Option<&[u8]>,
        alphabet: &Alphabet64,
        ceilings: &[usize],
    ) {
        let source = SliceRows::new(rows, validity).expect("valid rows");
        let total_raw: usize = (0..source.len())
            .filter_map(|i| source.row_opt(i).map(<[u8]>::len))
            .sum();
        let lower_bound = (total_raw * 6) / 8 + Alphabet64::WIRE_LEN;
        let mut stage_buf = Vec::new();
        for &ceiling in ceilings {
            let sizes = PforSizes {
                total_raw_bytes: narrow(total_raw),
                payload_estimate: narrow((total_raw * 6).div_ceil(8)),
                meta_bytes: narrow(Alphabet64::WIRE_LEN),
                ceiling_bytes: narrow(ceiling),
            };
            let prepared = PreparedRadix {
                sizes,
                kind: PreparedRadixKind::Radix64 {
                    alphabet: Box::new(alphabet.clone()),
                },
            };
            let mut direct_wire = Vec::new();
            let mut direct_builder = WireBlockBuilder::new_in(&mut direct_wire, 128, 4);
            let direct = prepared
                .emit_into(&source, &mut direct_builder)
                .expect("direct emit");

            let mut staged_wire = Vec::new();
            let mut staged_builder = WireBlockBuilder::new_in(&mut staged_wire, 128, 4);
            let cp = staged_builder.checkpoint();
            let staged = prepared
                .emit_staged_into(&source, cp, &mut stage_buf, &mut staged_builder)
                .expect("staged emit");
            assert_eq!(direct.is_some(), staged.is_some(), "ceiling={ceiling}");
            if direct.is_some() {
                assert_eq!(direct_wire, staged_wire, "ceiling={ceiling}");
                assert!(lower_bound < ceiling);
            }
        }
    }

    #[test]
    fn radix64_staged_matches_direct_across_clean_empty_and_pfor() {
        let alphabet = Alphabet64::from_digit_bytes(
            *b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
        );

        // 1. Clean varied lengths (mod 4 = 0..3) + NULL at row 8.
        let clean: &[&[u8]] = &[
            b"",
            b"A",
            b"AB",
            b"ABC",
            b"ABCD",
            b"ABCDE",
            b"ABCDEFG",
            b"0123456789abcdef",
            b"!NULL!",
            b"XYZ0123456789+/",
        ];
        let val = [0xFFu8, 0b10];
        let payload: usize = [0usize, 1, 2, 3, 4, 5, 7, 16, 15]
            .into_iter()
            .map(|l| (l * 6).div_ceil(8))
            .sum();
        let w = payload + Alphabet64::WIRE_LEN;
        assert_staged_and_direct_agree(
            clean,
            Some(&val),
            &alphabet,
            &[0, Alphabet64::WIRE_LEN, w - 1, w, w + 1],
        );

        // 2. All-NULL rows.
        assert_staged_and_direct_agree(
            &[b"!!!", b"@@@"],
            Some(&[0u8]),
            &alphabet,
            &[0, Alphabet64::WIRE_LEN, Alphabet64::WIRE_LEN + 1],
        );

        // 3. Within-budget PFOR exception (1/32 rows, <10% bytes) sweeping exact threshold.
        let mut with_exc: Vec<&[u8]> = vec![b"0123456789abcdef"; 32];
        with_exc[1] = b"!@#$%^&*";
        let src = SliceRows::new(&with_exc, None).expect("valid");
        let raw: usize = with_exc.iter().map(|r| r.len()).sum();
        let probe = PforSizes {
            total_raw_bytes: narrow(raw),
            payload_estimate: narrow((raw * 6).div_ceil(8)),
            meta_bytes: narrow(Alphabet64::WIRE_LEN),
            ceiling_bytes: u64::MAX,
        };
        let mut probe_wire = Vec::new();
        let reserved_hdr = crate::page::layout::header_and_dir_bytes(4);
        let mut probe_builder = WireBlockBuilder::new_in(&mut probe_wire, 128, 4);
        let group_dir = wire_cost::group_offsets_wire_len(src.len());
        let emitted = PreparedRadix {
            sizes: probe,
            kind: PreparedRadixKind::Radix64 {
                alphabet: Box::new(alphabet.clone()),
            },
        }
        .emit_into(&src, &mut probe_builder)
        .expect("emit");
        assert_eq!(emitted.map(|e| e.mode), Some(ResidualMode::Radix64));
        // `probe_wire.len() - reserved_hdr` = meta (64) + group_dir + payload + exceptions;
        // subtract `group_dir` because `sizes.meta_bytes` in this unit test excludes `group_dir`.
        let exact_wire = (probe_wire.len() - reserved_hdr) - group_dir;
        let body_lower = 31 * (16usize * 6).div_ceil(8) + 8 + Alphabet64::WIRE_LEN;
        let mut ceilings = vec![0, Alphabet64::WIRE_LEN, Alphabet64::WIRE_LEN + 20];
        ceilings.extend((body_lower - 1)..=(exact_wire + 1));
        assert_staged_and_direct_agree(&with_exc, None, &alphabet, &ceilings);

        // 4. Over-budget PFOR exceptions (2/16 > 1/16).
        let mut over: Vec<&[u8]> = vec![b"0123456789abcdef"; 16];
        over[0] = b"!";
        over[1] = b"@";
        assert_staged_and_direct_agree(&over, None, &alphabet, &[0, Alphabet64::WIRE_LEN, 100_000]);
    }

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn assert_roundtrip(refs: &[&[u8]], wire: &[u8]) {
        let page = crate::FrsePage::open(wire, &crate::DecodeOptions::new()).expect("valid page");
        let (mut bytes, mut offsets) = (Vec::new(), Vec::new());
        page.decode().all(&mut bytes, &mut offsets);
        assert_eq!(offsets.len(), refs.len() + 1);
        for (i, &expected) in refs.iter().enumerate() {
            assert_eq!(
                &bytes[offsets[i] as usize..offsets[i + 1] as usize],
                expected
            );
        }
    }

    #[test]
    fn nibble16_entropy_gate_keeps_uniform_hex_on_fast_path() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let rows: Vec<Vec<u8>> = (0..512)
            .map(|_| {
                (0..64)
                    .map(|_| HEX[(splitmix64(&mut rng) & 0x0F) as usize])
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("valid rows");
        let total_raw: usize = refs.iter().map(|r| r.len()).sum();

        let sample = RadixSample::from_source(&src);
        let alphabet = Alphabet16::from_digit_bytes(*HEX);
        let stats = radix_entropy_stats(&sample, &alphabet);
        assert!(
            stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN),
            "uniform hex entropy {:.3} should pass >= {NIBBLE16_ENTROPY_BPC_MIN}",
            stats.entropy_bpc
        );
        let mut wire = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
        assert!(matches!(
            emit_fast_residual_into(
                &src,
                Some(&sample),
                RawResidualSpec {
                    total_bytes: total_raw as u64,
                    group_offsets: false,
                },
                &mut builder,
            )
            .expect("emit"),
            FastResidual::Emitted(EmittedResidual {
                mode: ResidualMode::Nibble16,
                ..
            })
        ));

        let buf = crate::FrseCodec::default().encode(&refs).expect("encode");
        assert_eq!(buf.as_page().residual_mode(), crate::ResidualMode::Nibble16);
        assert_roundtrip(&refs, buf.as_bytes());
    }

    #[test]
    fn nibble16_entropy_gate_lets_symbol_beat_nibble16_on_base10_decimals() {
        const DIGITS: &[u8; 10] = b"0123456789";
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let rows: Vec<Vec<u8>> = (0..1024)
            .map(|_| {
                (0..76)
                    .map(|_| DIGITS[(splitmix64(&mut rng) % 10) as usize])
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("valid rows");
        let total_raw: usize = refs.iter().map(|r| r.len()).sum();

        let sample = RadixSample::from_source(&src);
        let mut digit_bytes = [0u8; 16];
        digit_bytes[..10].copy_from_slice(DIGITS);
        let alphabet = Alphabet16::from_digit_bytes(digit_bytes);
        let stats = radix_entropy_stats(&sample, &alphabet);
        assert!(
            !stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN),
            "base-10 decimal entropy {:.3} should be < {NIBBLE16_ENTROPY_BPC_MIN}",
            stats.entropy_bpc
        );
        let mut wire = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
        assert!(matches!(
            emit_fast_residual_into(
                &src,
                Some(&sample),
                RawResidualSpec {
                    total_bytes: total_raw as u64,
                    group_offsets: false,
                },
                &mut builder,
            )
            .expect("emit"),
            FastResidual::Deferred(Some(DeferredRadix {
                candidate: PrebuiltRadix::Radix4(Radix4Candidate::Nibble16 { .. }),
                ..
            }))
        ));

        let buf = crate::FrseCodec::default().encode(&refs).expect("encode");
        assert_eq!(buf.as_page().residual_mode(), crate::ResidualMode::Symbol);
        let nibble16_payload_floor = total_raw / 2 + Alphabet16::WIRE_LEN;
        assert!(
            buf.compressed_bytes() < nibble16_payload_floor,
            "Symbol wire ({}) should beat Nibble16 floor ({nibble16_payload_floor})",
            buf.compressed_bytes()
        );
        assert_roundtrip(&refs, buf.as_bytes());
    }

    #[test]
    fn nibble16_entropy_gate_lets_symbol_beat_nibble16_on_skewed_hex_bloom_filters() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut rng = 0xFEED_FACE_1234_5678u64;
        let rows: Vec<Vec<u8>> = (0..128)
            .map(|_| {
                (0..512)
                    .map(|_| {
                        let r = splitmix64(&mut rng);
                        if (r % 100) < 95 {
                            b'0'
                        } else {
                            HEX[1 + ((r >> 8) as usize % 15)]
                        }
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&refs, None).expect("valid rows");
        let total_raw: usize = refs.iter().map(|r| r.len()).sum();

        let sample = RadixSample::from_source(&src);
        let alphabet = Alphabet16::from_digit_bytes(*HEX);
        let stats = radix_entropy_stats(&sample, &alphabet);
        assert!(
            stats.entropy_bpc < 1.0,
            "95%-zero hex bloom entropy {:.3} should be well below 1.0",
            stats.entropy_bpc
        );
        let mut wire = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
        assert!(matches!(
            emit_fast_residual_into(
                &src,
                Some(&sample),
                RawResidualSpec {
                    total_bytes: total_raw as u64,
                    group_offsets: false,
                },
                &mut builder,
            )
            .expect("emit"),
            FastResidual::Deferred(Some(DeferredRadix {
                candidate: PrebuiltRadix::Radix4(Radix4Candidate::Nibble16 { .. }),
                ..
            }))
        ));

        let buf = crate::FrseCodec::default().encode(&refs).expect("encode");
        assert_eq!(buf.as_page().residual_mode(), crate::ResidualMode::Symbol);
        let nibble16_payload_floor = total_raw / 2 + Alphabet16::WIRE_LEN;
        assert!(
            buf.compressed_bytes() * 2 < nibble16_payload_floor,
            "Symbol wire ({}) should be less than half of Nibble16 floor ({nibble16_payload_floor})",
            buf.compressed_bytes()
        );
        assert_roundtrip(&refs, buf.as_bytes());
    }

    #[test]
    fn algebraic_radix_saving_identities_hold_for_0_to_1024() {
        for len in 0usize..=1024 {
            let radix64_packed = (len * 6).div_ceil(8);
            assert_eq!(
                len - radix64_packed,
                len / 4,
                "Radix64 exact saving mismatch at len={len}"
            );
            let nibble16_packed = len.div_ceil(2);
            assert_eq!(
                len - nibble16_packed,
                len / 2,
                "Nibble16 exact saving mismatch at len={len}"
            );
        }
    }

    #[test]
    fn shannon_bigram_and_8gram_gate_nibble16_cases() {
        use crate::util::u64_to_usize;

        const HEX: &[u8; 16] = b"0123456789abcdef";
        const BASE10: &[u8; 10] = b"0123456789";

        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let hex_alpha = Alphabet16::from_digit_bytes(*HEX);
        let mut b10_bytes = [0u8; 16];
        b10_bytes[..10].copy_from_slice(BASE10);
        let b10_alpha = Alphabet16::from_digit_bytes(b10_bytes);

        // 1. Random hex -> passes Nibble16 gate (~4.0 bpc).
        let rand_hex: Vec<Vec<u8>> = (0..512)
            .map(|_| {
                (0..32)
                    .map(|_| HEX[u64_to_usize(splitmix64(&mut rng) & 0xF)])
                    .collect()
            })
            .collect();
        let rand_refs: Vec<&[u8]> = rand_hex.iter().map(Vec::as_slice).collect();
        let rand_st = radix_entropy_stats(&RadixSample::from_rows(&rand_refs), &hex_alpha);
        assert!(rand_st.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN));

        // 2. Zero-padded 16B hex ("00" + 14 random hex) -> passes Nibble16 gate.
        let zero_pad: Vec<Vec<u8>> = (0..512)
            .map(|_| {
                let mut r = Vec::with_capacity(16);
                r.extend_from_slice(b"00");
                for _ in 0..14 {
                    r.push(HEX[u64_to_usize(splitmix64(&mut rng) & 0xF)]);
                }
                r
            })
            .collect();
        let zp_refs: Vec<&[u8]> = zero_pad.iter().map(Vec::as_slice).collect();
        let zp_st = radix_entropy_stats(&RadixSample::from_rows(&zp_refs), &hex_alpha);
        assert!(zp_st.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN));

        // 3. Repeating "0123456789abcdef" -> ~2.0 bpc, blocked.
        let rep_hex: Vec<&[u8]> = vec![b"0123456789abcdef0123456789abcdef"; 512];
        let rep_st = radix_entropy_stats(&RadixSample::from_rows(&rep_hex), &hex_alpha);
        assert!(!rep_st.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN));

        // 4. hex_token_pairs_32B (100 random 16B hex tokens paired) -> blocked by 8-gram check.
        let pool: Vec<Vec<u8>> = (0..100)
            .map(|_| {
                (0..16)
                    .map(|_| HEX[u64_to_usize(splitmix64(&mut rng) & 0xF)])
                    .collect()
            })
            .collect();
        let tok_pairs: Vec<Vec<u8>> = (0..4096)
            .map(|_| {
                let a = &pool[u64_to_usize(splitmix64(&mut rng)) % pool.len()];
                let b = &pool[u64_to_usize(splitmix64(&mut rng)) % pool.len()];
                let mut r = Vec::with_capacity(32);
                r.extend_from_slice(a);
                r.extend_from_slice(b);
                r
            })
            .collect();
        let tok_refs: Vec<&[u8]> = tok_pairs.iter().map(Vec::as_slice).collect();
        let tok_st = radix_entropy_stats(&RadixSample::from_rows(&tok_refs), &hex_alpha);
        assert!(!tok_st.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN));
        let tok_buf = crate::FrseCodec::default()
            .encode(&tok_refs)
            .expect("encode");
        assert_eq!(tok_buf.as_page().residual_mode(), ResidualMode::Symbol);
        assert_roundtrip(&tok_refs, tok_buf.as_bytes());

        // 5. Base-10 decimals (~3.32 bpc) -> blocked.
        let b10: Vec<Vec<u8>> = (0..512)
            .map(|_| {
                (0..32)
                    .map(|_| BASE10[u64_to_usize(splitmix64(&mut rng)) % 10])
                    .collect()
            })
            .collect();
        let b10_refs: Vec<&[u8]> = b10.iter().map(Vec::as_slice).collect();
        let b10_st = radix_entropy_stats(&RadixSample::from_rows(&b10_refs), &b10_alpha);
        assert!(!b10_st.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN));
    }

    fn assert_radix64_fast_path(rows: &[Vec<u8>]) {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let cand = discover_radix64_sample(&RadixSample::from_rows(&refs)).expect("radix64");
        assert!(cand.high_entropy, "expected Radix64 fast-path");
        let buf = crate::FrseCodec::default().encode(&refs).expect("encode");
        assert_eq!(buf.as_page().residual_mode(), ResidualMode::Radix64);
        assert_roundtrip(&refs, buf.as_bytes());
    }

    #[test]
    fn shannon_bigram_and_8gram_gate_radix64_cases() {
        use crate::codecs::radix::{RADIX64_ENTROPY_BIGRAMS_MIN, RADIX64_ENTROPY_BPC_MIN};
        use crate::util::u64_to_usize;

        const BASE32: &[u8; 32] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
        const BASE36: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";

        let mut rng = 0xBEEF_CAFE_8765_4321u64;

        // 1. ULID/Base32 (26B) -> passes Radix64 fast-path (~5.0 bpc).
        let ulids: Vec<Vec<u8>> = (0u64..1024)
            .map(|_| {
                (0..26)
                    .map(|_| BASE32[u64_to_usize(splitmix64(&mut rng) & 31)])
                    .collect()
            })
            .collect();
        assert_radix64_fast_path(&ulids);

        // 2. Base36 -> passes Radix64 gate (~5.17 bpc).
        let b36: Vec<Vec<u8>> = (0..512)
            .map(|_| {
                (0..24)
                    .map(|_| BASE36[u64_to_usize(splitmix64(&mut rng)) % 36])
                    .collect()
            })
            .collect();
        let b36_refs: Vec<&[u8]> = b36.iter().map(Vec::as_slice).collect();
        assert!(
            discover_radix64_sample(&RadixSample::from_rows(&b36_refs))
                .expect("r64")
                .high_entropy
        );

        // 3. 24B Base64 with "==" padding (63 data chars + '=' = 64 symbols) -> passes Radix64
        //    fast-path (~5.8+ bpc, where Renyi H2 would collapse on the "==" spike).
        const BASE64_EQ: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+=";
        let b64_alpha = Alphabet64::from_digit_bytes(*BASE64_EQ);
        let b64_eq: Vec<Vec<u8>> = (0..1024)
            .map(|_| {
                let mut r = Vec::with_capacity(24);
                for _ in 0..22 {
                    r.push(BASE64_EQ[u64_to_usize(splitmix64(&mut rng)) % 63]);
                }
                r.extend_from_slice(b"==");
                r
            })
            .collect();
        let b64_refs: Vec<&[u8]> = b64_eq.iter().map(Vec::as_slice).collect();
        let b64_st = radix_entropy_stats(&RadixSample::from_rows(&b64_refs), &b64_alpha);
        assert!(b64_st.is_high_entropy(RADIX64_ENTROPY_BIGRAMS_MIN, RADIX64_ENTROPY_BPC_MIN));
        assert_radix64_fast_path(&b64_eq);

        // 4. English prose / JSON (<= 3.8 bpc) -> must NOT fast-path Radix64.
        let prose: Vec<Vec<u8>> = (0..512)
            .map(|i| {
                format!(
                    "the quick brown fox jumps over the lazy dog record {i} status active region east"
                )
                .into_bytes()
            })
            .collect();
        let prose_refs: Vec<&[u8]> = prose.iter().map(Vec::as_slice).collect();
        if let Some(prose_cand) = discover_radix64_sample(&RadixSample::from_rows(&prose_refs)) {
            assert!(!prose_cand.high_entropy, "prose must not fast-path Radix64");
        }
    }

    #[test]
    fn algebraic_radix_floors_4b_hex_admitted_and_3b_base64_rejected() {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        const BASE64: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut rng = 0x1122_3344_5566_7788u64;

        // 4B_hex_16k -> admitted by exact sum(L / 2) floor and compresses ~1.9x via Nibble16.
        let hex4: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                (0..4)
                    .map(|_| HEX[(splitmix64(&mut rng) & 0xF) as usize])
                    .collect()
            })
            .collect();
        let hex4_refs: Vec<&[u8]> = hex4.iter().map(Vec::as_slice).collect();
        let hex4_buf = crate::FrseCodec::default()
            .encode(&hex4_refs)
            .expect("encode 4B hex");
        assert_eq!(hex4_buf.as_page().residual_mode(), ResidualMode::Nibble16);
        assert!(
            hex4_buf.compressed_bytes() * 17 < (16_384 * 4) * 10,
            "4B_hex_16k should compress >1.7x via Nibble16, got {} B",
            hex4_buf.compressed_bytes()
        );
        assert_roundtrip(&hex4_refs, hex4_buf.as_bytes());

        // 3B_base64_16k -> sum(L / 4) == 0, so Radix64 rejects immediately.
        let b64_3: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                (0..3)
                    .map(|_| BASE64[(splitmix64(&mut rng) & 63) as usize])
                    .collect()
            })
            .collect();
        let b64_3_refs: Vec<&[u8]> = b64_3.iter().map(Vec::as_slice).collect();
        let src = SliceRows::new(&b64_3_refs, None).expect("rows");
        let sample = RadixSample::from_source(&src);
        if let Some(cand) = discover_radix64_sample(&sample) {
            assert!(
                PreparedRadix::prepare(
                    PrebuiltRadix::Radix64(cand),
                    &src,
                    RadixBudget::new(16_384 * 3, 16_384 * 3, 0),
                    false,
                )
                .is_none(),
                "3B_base64_16k must be rejected by exact sum(L/4) floor"
            );
        }
        let b64_3_buf = crate::FrseCodec::default()
            .encode(&b64_3_refs)
            .expect("encode 3B base64");
        assert_ne!(b64_3_buf.as_page().residual_mode(), ResidualMode::Radix64);
        assert_roundtrip(&b64_3_refs, b64_3_buf.as_bytes());
    }

    #[test]
    fn prepare_radix4_skeleton_caps_payload_estimate_at_total_raw_bytes() {
        // Sparse-NULL column with mostly empty `""` valid rows and a few 36-byte UUID rows:
        // `RadixSample::from_source` skips empty rows during sparse backfill, so `SkeletonNibble16`
        // discovers a 32-variable-byte skeleton while `valid_count * 16` far exceeds
        // `total_raw_bytes`. `payload_estimate` must stay capped at `total_raw_bytes`.
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut rng = 0x5151_7E7E_A5A5_1234u64;
        let uuid_count = 64usize;
        let empty_valid_count = 1_000usize;
        let total_rows = 12_000usize;

        let uuids: Vec<Vec<u8>> = (0..uuid_count)
            .map(|_| {
                let mut u = Vec::with_capacity(36);
                for pos in 0..36 {
                    if matches!(pos, 8 | 13 | 18 | 23) {
                        u.push(b'-');
                    } else {
                        u.push(HEX[u64_to_usize(splitmix64(&mut rng) & 0x0F)]);
                    }
                }
                u
            })
            .collect();

        let mut refs: Vec<&[u8]> = vec![b""; total_rows];
        let mut validity = vec![0u8; total_rows.div_ceil(8)];
        for (i, u) in uuids.iter().enumerate() {
            refs[i] = u.as_slice();
            validity[i / 8] |= 1u8 << (i % 8);
        }
        for i in uuid_count..(uuid_count + empty_valid_count) {
            validity[i / 8] |= 1u8 << (i % 8);
        }

        let src = SliceRows::new(&refs, Some(&validity)).expect("valid rows");
        let total_raw_bytes = uuid_count * 36;
        let sample = RadixSample::from_source(&src);
        let cand = Radix4Candidate::discover(&sample, &src)
            .expect("sparse UUID sample should discover SkeletonNibble16");
        let PreparedRadix {
            sizes,
            kind: PreparedRadixKind::SkeletonNibble16 { .. },
        } = PreparedRadix::prepare(
            PrebuiltRadix::Radix4(cand),
            &src,
            RadixBudget::new(total_raw_bytes, usize::MAX, 0),
            false,
        )
        .expect("expected SkeletonNibble16 candidate")
        else {
            panic!("expected SkeletonNibble16 candidate");
        };
        assert!(
            sizes.payload_estimate <= total_raw_bytes as u64,
            "payload_estimate ({}) must not exceed total_raw_bytes ({total_raw_bytes})",
            sizes.payload_estimate
        );
    }
}
