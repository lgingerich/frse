//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`, embedded per page with
//!   optional in-memory encoder-side reuse across pages).
//! - Strict-`O(1)` random-access preset-dictionary row-local LZ77 (`RowLz`).
//! - Uncompressed literal fallback (`Raw`).

use std::ops::ControlFlow;
use std::sync::Arc;

use super::PageEncodeScratch;
use super::wire_cost::{self, scale_bytes};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN, PforCounted,
    PforSizes, Radix4Candidate, Radix64Candidate, RadixExceptions, RadixSample,
    count_with_pfor_exceptions, discover_radix64_sample, encode_with_pfor_exceptions_into,
    nibble16_beats_ceiling, radix_entropy_stats, radix64_beats_ceiling, refine_radix64_alphabet,
    skeleton_beats_ceiling, skeleton_entropy_stats,
};
use crate::codecs::symbol::{
    Huff12Tables, PreparedSymbolEncoder, SymbolEncoder, SymbolTable, SymbolWidth,
    compute_code_lens, read_u12_token,
};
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

/// Exact wire-byte components of a count-only radix sizing probe (no payload allocation).
#[derive(Clone, Copy)]
struct RadixWireCount {
    mode: ResidualMode,
    meta_bytes: u32,
    payload_bytes: u64,
    exception_wire_bytes: u64,
}

/// Result of counting the best `Radix4` / `Radix64` residual wire size via `CountingPforSink`
/// (shared between Tier 1 planning and `estimate.rs`).
#[derive(Clone, Copy)]
pub(super) struct RadixCountEstimate {
    pub(super) wire_len: u64,
    pub(super) mode: ResidualMode,
    pub(super) has_exceptions: bool,
    pub(super) high_entropy: bool,
}

/// Scaling parameters for [`estimate_best_radix_count`] (fixed-width fields only).
#[derive(Clone, Copy)]
pub(super) struct RadixCountScale {
    pub(super) sample_bytes: u64,
    pub(super) target_row_count: u32,
    pub(super) valid_count: u32,
    pub(super) scale: f64,
}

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

/// Pre-discovered high-entropy Radix candidate forwarded from Tier 1 into emission so hot radix
/// pages emit in one pass without re-running sample discovery or bigram/8-gram entropy checks.
pub(super) enum PrebuiltRadix {
    Radix4(Radix4Candidate),
    Radix64(Radix64Candidate),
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

/// Compute [`PforSizes`] for a pre-discovered [`Radix4Candidate`], enforcing the exact algebraic
/// `Nibble16` saving floor and charging `budget.extra_meta_bytes` against `budget.ceiling_bytes`.
fn build_radix4_pfor_sizes<'a>(
    rows: &dyn RowSource<'a>,
    candidate: &Radix4Candidate,
    budget: RadixBudget,
) -> Option<PforSizes> {
    let total_raw_bytes = u64_to_usize(budget.total_bytes);
    let ceiling_bytes = u64_to_usize(budget.ceiling_bytes);
    let extra_meta_bytes = budget.extra_meta_bytes as usize;
    let group_offsets = wire_cost::group_offsets_wire_len(rows.len());
    let (payload_estimate, meta_bytes) = match candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            let meta_bytes =
                extra_meta_bytes + Alphabet16::WIRE_LEN + skeleton.wire_len() + group_offsets;
            if meta_bytes >= ceiling_bytes {
                return None;
            }
            ((valid_count * per_row).min(total_raw_bytes), meta_bytes)
        }
        Radix4Candidate::Nibble16 { .. } => {
            let max_saving = exact_radix_saving(rows, 1);
            let meta_bytes = extra_meta_bytes + Alphabet16::WIRE_LEN + group_offsets;
            let min_payload = total_raw_bytes - max_saving;
            // Exact algebraic viability: `sum(L / 2) > Alphabet16::WIRE_LEN` against raw tails
            // and `min_payload + meta_bytes < ceiling_bytes` against the overall ceiling.
            if max_saving <= Alphabet16::WIRE_LEN || min_payload + meta_bytes >= ceiling_bytes {
                return None;
            }
            (min_payload, meta_bytes)
        }
    };
    Some(PforSizes {
        total_raw_bytes: narrow(total_raw_bytes),
        payload_estimate: narrow(payload_estimate),
        meta_bytes: narrow(meta_bytes),
        ceiling_bytes: narrow(ceiling_bytes),
    })
}

/// Discover a viable `Radix4` candidate (`SkeletonNibble16` or `Nibble16`), enforce the exact
/// algebraic `Nibble16` floor, and build its [`PforSizes`].
fn prepare_radix4<'a>(
    rows: &dyn RowSource<'a>,
    sample: &RadixSample<'_>,
    budget: RadixBudget,
) -> Option<(Radix4Candidate, PforSizes)> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    let sizes = build_radix4_pfor_sizes(rows, &candidate, budget)?;
    Some((candidate, sizes))
}

/// Check the unified Shannon bigram + 8-gram high-entropy gate for a `Radix4Candidate`.
fn radix4_is_high_entropy(
    candidate: &Radix4Candidate,
    sample: &RadixSample<'_>,
    entropy_fallback: Option<&RadixSample<'_>>,
) -> bool {
    let stats = match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            skeleton_entropy_stats(sample, skeleton, alphabet)
        }
        Radix4Candidate::Nibble16 { alphabet, .. } => {
            let primary = radix_entropy_stats(sample, alphabet);
            if primary.bigrams < NIBBLE16_ENTROPY_BIGRAMS_MIN
                && let Some(fb) = entropy_fallback
            {
                radix_entropy_stats(fb, alphabet)
            } else {
                primary
            }
        }
    };
    stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN)
}

/// Emit a [`Radix4Candidate`] directly into `builder`; `trust_all_fit` is false when `candidate`
/// came from a sample rather than an exact full-block scan.
#[inline(never)]
fn emit_radix4_candidate_into<'a>(
    rows: &dyn RowSource<'a>,
    candidate: &Radix4Candidate,
    sizes: &PforSizes,
    trust_all_fit: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => emit_radix_sections_into(
            rows,
            sizes,
            RadixSectionMeta {
                mode: ResidualMode::SkeletonNibble16,
                meta_ascii: alphabet.is_ascii() && skeleton.is_ascii(),
                assert_no_exceptions: false,
            },
            |out| {
                alphabet.write_wire(out);
                skeleton.write_wire(out);
            },
            |row, sink| skeleton.try_encode_row(row, alphabet, sink),
            builder,
        ),
        Radix4Candidate::Nibble16 { alphabet, all_fit } => emit_radix_sections_into(
            rows,
            sizes,
            RadixSectionMeta {
                mode: ResidualMode::Nibble16,
                meta_ascii: alphabet.is_ascii(),
                assert_no_exceptions: trust_all_fit && *all_fit,
            },
            |out| alphabet.write_wire(out),
            |row, sink| alphabet.try_encode_row(row, sink),
            builder,
        ),
    }
}

/// Emit a pre-discovered high-entropy [`PrebuiltRadix`] directly into `builder` without
/// re-running sample discovery or bigram entropy checks. Rolls back and returns `Ok(None)` if
/// full-block PFOR exceptions exceed `budget.ceiling_bytes`.
#[inline(never)]
pub(super) fn try_emit_prebuilt_radix_into<'a>(
    rows: &dyn RowSource<'a>,
    prebuilt: PrebuiltRadix,
    budget: RadixBudget,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    match prebuilt {
        PrebuiltRadix::Radix4(candidate) => {
            let Some(sizes) = build_radix4_pfor_sizes(rows, &candidate, budget) else {
                return Ok(None);
            };
            emit_radix4_candidate_into(rows, &candidate, &sizes, false, builder)
        }
        PrebuiltRadix::Radix64(candidate) => {
            try_emit_radix64_into(rows, budget, candidate, builder)
        }
    }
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

#[derive(Clone, Copy)]
struct RadixSectionMeta {
    mode: ResidualMode,
    meta_ascii: bool,
    assert_no_exceptions: bool,
}

/// Emit `SLOT_RADIX_META`, `SLOT_RESIDUALS` (`[group_offsets][packed_payload]`), and optional
/// `SLOT_EXCEPTIONS` directly into `builder`, rolling back via checkpoint if encoding fails or
/// exceeds `sizes.ceiling_bytes`.
fn emit_radix_sections_into<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    meta: RadixSectionMeta,
    write_meta: impl FnOnce(&mut Vec<u8>),
    try_encode_row: impl FnMut(&[u8], &mut crate::codecs::radix::DirectPforSink<'_>) -> bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let cp = builder.checkpoint();
    let meta_start = builder.begin_section(SLOT_RADIX_META);
    write_meta(builder.buf_mut());
    builder.finish_section(SLOT_RADIX_META, meta_start)?;

    let res_start = builder.begin_section(SLOT_RESIDUALS);
    let Some(exceptions) =
        encode_with_pfor_exceptions_into(rows, sizes, builder.buf_mut(), try_encode_row)
    else {
        builder.rollback(cp);
        return Ok(None);
    };
    builder.finish_section(SLOT_RESIDUALS, res_start)?;

    if meta.assert_no_exceptions {
        assert!(
            exceptions.is_none(),
            "an exact full-block Nibble16 alphabet covers every valid row with no exceptions"
        );
    }
    let has_exceptions = exceptions.is_some();
    let exc_ascii = exceptions.as_deref().is_none_or(RadixExceptions::is_ascii);
    if let Some(ex) = exceptions {
        let exc_start = builder.begin_section(SLOT_EXCEPTIONS);
        ex.write_wire(builder.buf_mut());
        builder.finish_section(SLOT_EXCEPTIONS, exc_start)?;
    }
    Ok(Some(EmittedResidual::new(
        meta.mode,
        has_exceptions,
        meta.meta_ascii && exc_ascii,
    )))
}

/// Count-only counterpart of [`emit_fast_residual_into`] for MDL sample estimation, returning
/// `(wire_count, high_entropy, candidate)` so Tier-1 planning can forward the already-discovered
/// `Radix4Candidate` directly into emission without re-running discovery or entropy scoring.
///
/// `entropy_fallback` is only consulted for `Nibble16` bigram entropy when `sample` has fewer than
/// `NIBBLE16_ENTROPY_BIGRAMS_MIN` bigrams (e.g. sparse `Delta16` stripped residuals), never
/// for `Radix4Candidate::discover` (which must inspect `sample`'s actual residual lengths).
fn count_radix4_wire_with_candidate<'a>(
    rows: &dyn RowSource<'a>,
    sample: &RadixSample<'_>,
    entropy_fallback: Option<&RadixSample<'_>>,
    total_raw_bytes: usize,
) -> Option<(RadixWireCount, bool, Radix4Candidate)> {
    let budget = RadixBudget::new(
        total_raw_bytes,
        total_raw_bytes + wire_cost::group_offsets_wire_len(rows.len()),
        0,
    );
    let (candidate, sizes) = prepare_radix4(rows, sample, budget)?;
    let high_entropy = radix4_is_high_entropy(&candidate, sample, entropy_fallback);
    let (
        fixed_meta,
        mode,
        PforCounted {
            payload_bytes,
            exception_wire_bytes,
        },
    ) = match &candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => (
            Alphabet16::WIRE_LEN + skeleton.wire_len(),
            ResidualMode::SkeletonNibble16,
            count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                skeleton.try_encode_row(row, alphabet, sink)
            })?,
        ),
        Radix4Candidate::Nibble16 { alphabet, .. } => (
            Alphabet16::WIRE_LEN,
            ResidualMode::Nibble16,
            count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                alphabet.try_encode_row(row, sink)
            })?,
        ),
    };
    Some((
        RadixWireCount {
            mode,
            meta_bytes: narrow(fixed_meta),
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
        candidate,
    ))
}

/// Check the exact zero-false-negative Radix64 algebraic floor (`sum(L / 4)`) against
/// `budget.ceiling_bytes` (charging `budget.extra_meta_bytes`), refine `candidate` over `rows`,
/// and build [`PforSizes`].
fn prepare_radix64<'a>(
    rows: &dyn RowSource<'a>,
    budget: RadixBudget,
    candidate: Radix64Candidate,
) -> Option<(Box<Alphabet64>, PforSizes)> {
    let total_raw_bytes = u64_to_usize(budget.total_bytes);
    let ceiling_bytes = u64_to_usize(budget.ceiling_bytes);
    let max_saving = exact_radix_saving(rows, 2);
    let min_payload = total_raw_bytes - max_saving;
    let meta_bytes = (budget.extra_meta_bytes as usize)
        + Alphabet64::WIRE_LEN
        + wire_cost::group_offsets_wire_len(rows.len());
    // Exact algebraic viability: `ceil(6L / 8) == L - floor(L / 4)`, so every valid row saves
    // `floor(L / 4)` bytes (`L <= 3` saves `0 B`) and every exception saves `<= 0 B`.
    if max_saving <= Alphabet64::WIRE_LEN || min_payload + meta_bytes >= ceiling_bytes {
        return None;
    }
    let alphabet = refine_radix64_alphabet(candidate, rows);
    let sizes = PforSizes {
        total_raw_bytes: narrow(total_raw_bytes),
        payload_estimate: narrow(min_payload),
        meta_bytes: narrow(meta_bytes),
        ceiling_bytes: narrow(ceiling_bytes),
    };
    Some((alphabet, sizes))
}

/// Emit `rows` directly as `Radix64` with a pre-refined [`Alphabet64`] alphabet.
#[inline(never)]
fn emit_radix64_into<'a>(
    rows: &dyn RowSource<'a>,
    sizes: &PforSizes,
    alphabet: &Alphabet64,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    emit_radix_sections_into(
        rows,
        sizes,
        RadixSectionMeta {
            mode: ResidualMode::Radix64,
            meta_ascii: alphabet.is_ascii(),
            assert_no_exceptions: false,
        },
        |out| alphabet.write_wire(out),
        |row, sink| alphabet.try_encode_row(row, sink),
        builder,
    )
}

/// Emit `rows` directly as `Radix64` (with optional PFOR sparse exceptions) when total wire
/// bytes strictly beat `budget.ceiling_bytes`.
fn try_emit_radix64_into<'a>(
    rows: &dyn RowSource<'a>,
    budget: RadixBudget,
    candidate: Radix64Candidate,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let Some((alphabet, sizes)) = prepare_radix64(rows, budget, candidate) else {
        return Ok(None);
    };
    emit_radix64_into(rows, &sizes, &alphabet, builder)
}

/// Count-only counterpart of [`try_emit_radix64_into`] for MDL sample estimation (zero payload
/// allocation, sharing the exact same PFOR budget and wire-length logic).
fn count_radix64_wire<'a>(
    rows: &dyn RowSource<'a>,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<RadixWireCount> {
    assert!(
        total_raw_bytes <= ceiling_bytes,
        "callers pass a ceiling at least as large as total_raw_bytes"
    );
    let budget = RadixBudget::new(
        total_raw_bytes,
        ceiling_bytes + wire_cost::group_offsets_wire_len(rows.len()),
        0,
    );
    let (alphabet, sizes) = prepare_radix64(rows, budget, candidate)?;
    let PforCounted {
        payload_bytes,
        exception_wire_bytes,
    } = count_with_pfor_exceptions(rows, &sizes, |row, sink| alphabet.try_encode_row(row, sink))?;
    Some(RadixWireCount {
        mode: ResidualMode::Radix64,
        meta_bytes: narrow(Alphabet64::WIRE_LEN),
        payload_bytes,
        exception_wire_bytes,
    })
}

#[inline]
fn scale_radix_count_estimate(
    wc: RadixWireCount,
    high_entropy: bool,
    scaling: RadixCountScale,
) -> RadixCountEstimate {
    let wire_len = wire_cost::radix_residual_wire_len(
        scaling.target_row_count as usize,
        wc.meta_bytes as usize,
        scale_bytes(u64_to_usize(wc.payload_bytes), scaling.scale),
        scale_bytes(u64_to_usize(wc.exception_wire_bytes), scaling.scale),
    ) as u64;
    RadixCountEstimate {
        wire_len,
        mode: wc.mode,
        has_exceptions: wc.exception_wire_bytes > 0,
        high_entropy,
    }
}

/// Count the best `Radix4` (`SkeletonNibble16` / `Nibble16`) or `Radix64` residual wire bytes for
/// `residual_rows` scaled by `scaling.scale`, also returning the winning [`PrebuiltRadix`] so
/// Tier-1 emission never re-runs discovery or entropy checks. Skips `Radix64` whenever `Radix4`
/// succeeds with zero exceptions (`16 + ceil(L/2) < 64 + ceil(3L/4)` for every `L >= 0`).
pub(super) fn estimate_best_radix_count_with_candidate<'a>(
    residual_rows: &dyn RowSource<'a>,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    scaling: RadixCountScale,
) -> Option<(RadixCountEstimate, PrebuiltRadix)> {
    let total_sample_bytes = u64_to_usize(scaling.sample_bytes);
    if total_sample_bytes == 0 || !radix_sample.tail_admits_radix(scaling.valid_count as usize) {
        return None;
    }
    let mut best: Option<(RadixCountEstimate, PrebuiltRadix)> = None;

    if let Some((wc, high_entropy, candidate)) = count_radix4_wire_with_candidate(
        residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        total_sample_bytes,
    ) {
        best = Some((
            scale_radix_count_estimate(wc, high_entropy, scaling),
            PrebuiltRadix::Radix4(candidate),
        ));
    }

    // Exception-free 4-bit Radix strictly dominates 6-bit Radix64 (`16 + ceil(L/2) < 64 + ceil(3L/4)`).
    if best.as_ref().is_none_or(|(cur, _)| cur.has_exceptions)
        && let Some(candidate) = discover_radix64_sample(radix_sample)
    {
        let high_entropy = candidate.high_entropy;
        if let Some(wc) = count_radix64_wire(
            residual_rows,
            total_sample_bytes,
            total_sample_bytes,
            candidate.clone(),
        ) {
            let est = scale_radix_count_estimate(wc, high_entropy, scaling);
            if best
                .as_ref()
                .is_none_or(|(cur, _)| est.wire_len < cur.wire_len)
            {
                best = Some((est, PrebuiltRadix::Radix64(candidate)));
            }
        }
    }

    best
}

/// Count the best `Radix4` (`SkeletonNibble16` / `Nibble16`) or `Radix64` residual wire bytes for
/// `residual_rows` scaled by `scaling.scale`, preferring 4-bit Radix over 6-bit Radix when smaller.
/// Shared by Tier-1 planning and `estimate.rs`.
pub(super) fn estimate_best_radix_count<'a>(
    residual_rows: &dyn RowSource<'a>,
    radix_sample: &RadixSample<'_>,
    radix4_entropy_fallback: Option<&RadixSample<'_>>,
    scaling: RadixCountScale,
) -> Option<RadixCountEstimate> {
    estimate_best_radix_count_with_candidate(
        residual_rows,
        radix_sample,
        radix4_entropy_fallback,
        scaling,
    )
    .map(|(est, _)| est)
}

/// A radix candidate deferred from [`emit_fast_residual_into`] to compete against `Symbol` by exact
/// wire size in [`SymbolEmitCtx::emit_symbol_or_radix_or_raw_into`].
pub(super) enum DeferredRadix {
    /// Low-entropy `SkeletonNibble16` or `Nibble16` that may lose to `Symbol`.
    Radix4 {
        candidate: Radix4Candidate,
        sizes: PforSizes,
    },
    /// Low-entropy `Radix64` that may lose to `Symbol`.
    Radix64 {
        candidate: Radix64Candidate,
        extra_meta_bytes: u32,
    },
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
    if is_radix64 {
        let Some(candidate) = discover_radix64_sample(sample) else {
            return Ok(FastResidual::Deferred(None));
        };
        if !candidate.high_entropy {
            return Ok(FastResidual::Deferred(Some(DeferredRadix::Radix64 {
                candidate,
                extra_meta_bytes: budget.extra_meta_bytes,
            })));
        }
        return Ok(
            match try_emit_radix64_into(residuals, budget, candidate, builder)? {
                Some(emitted) => FastResidual::Emitted(emitted),
                None => FastResidual::Deferred(None),
            },
        );
    }
    let Some((candidate, sizes)) = prepare_radix4(residuals, sample, budget) else {
        return Ok(FastResidual::Deferred(None));
    };
    if radix4_is_high_entropy(&candidate, sample, None) {
        return Ok(
            match emit_radix4_candidate_into(residuals, &candidate, &sizes, true, builder)? {
                Some(emitted) => FastResidual::Emitted(emitted),
                None => FastResidual::Deferred(None),
            },
        );
    }
    Ok(FastResidual::Deferred(Some(DeferredRadix::Radix4 {
        candidate,
        sizes,
    })))
}

/// Try `Radix4` first and fall through to `Radix64` when no `Radix4` candidate emits or defers.
pub(super) fn emit_or_defer_radix_into<'a>(
    residuals: &dyn RowSource<'a>,
    sample: &RadixSample<'_>,
    budget: RadixBudget,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<FastResidual, FrseError> {
    match emit_or_defer_radix_step(residuals, sample, budget, false, builder)? {
        FastResidual::Deferred(None) => {
            emit_or_defer_radix_step(residuals, sample, budget, true, builder)
        }
        result => Ok(result),
    }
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
    emit_or_defer_radix_into(residuals, sample, budget, builder)
}

/// Check `beats_ceiling` when `rollback_cp` is `Some` (rolling back `builder` before emitting),
/// or emit directly when `rollback_cp` is `None`.
fn replace_branch_with_radix(
    rollback_cp: Option<BuilderCheckpoint>,
    builder: &mut WireBlockBuilder<'_>,
    beats_ceiling: impl FnOnce() -> bool,
    emit: impl FnOnce(&mut WireBlockBuilder<'_>) -> Result<Option<EmittedResidual>, FrseError>,
) -> Result<Option<EmittedResidual>, FrseError> {
    match rollback_cp {
        None => emit(builder),
        Some(cp) if beats_ceiling() => {
            builder.rollback(cp);
            Ok(Some(emit(builder)?.expect(
                "beats_ceiling computes the exact size encode_with_pfor_exceptions_into checks",
            )))
        }
        Some(_) => Ok(None),
    }
}

/// Try a deferred radix candidate against `ceiling` (the already-emitted branch wire size when
/// `rollback_cp` is `Some`, or `raw_wire` when `None`), rolling `builder` back before emitting the
/// winning radix sections so both payloads are never live simultaneously.
#[inline(never)]
pub(super) fn try_emit_deferred_radix_into<'a>(
    residuals: &dyn RowSource<'a>,
    total_residual_bytes: usize,
    ceiling: usize,
    deferred_radix: DeferredRadix,
    rollback_cp: Option<BuilderCheckpoint>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    match deferred_radix {
        DeferredRadix::Radix4 {
            candidate,
            mut sizes,
        } => {
            let floor = match candidate {
                Radix4Candidate::SkeletonNibble16 { .. } => sizes.meta_bytes,
                Radix4Candidate::Nibble16 { .. } => sizes.payload_estimate + sizes.meta_bytes,
            };
            if u64_to_usize(floor) >= ceiling {
                return Ok(None);
            }
            sizes.ceiling_bytes = narrow(ceiling);
            replace_branch_with_radix(
                rollback_cp,
                builder,
                || match &candidate {
                    Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
                        skeleton_beats_ceiling(residuals, &sizes, alphabet, skeleton)
                    }
                    Radix4Candidate::Nibble16 { alphabet, .. } => {
                        nibble16_beats_ceiling(residuals, &sizes, alphabet)
                    }
                },
                |b| emit_radix4_candidate_into(residuals, &candidate, &sizes, true, b),
            )
        }
        DeferredRadix::Radix64 {
            candidate,
            extra_meta_bytes,
        } => {
            let budget = RadixBudget {
                total_bytes: total_residual_bytes as u64,
                ceiling_bytes: ceiling as u64,
                extra_meta_bytes,
            };
            let Some((alphabet, sizes)) = prepare_radix64(residuals, budget, candidate) else {
                return Ok(None);
            };
            replace_branch_with_radix(
                rollback_cp,
                builder,
                || radix64_beats_ceiling(residuals, &sizes, &alphabet),
                |b| emit_radix64_into(residuals, &sizes, &alphabet, b),
            )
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

    #[inline]
    fn within_drift(&self, total_wire_bytes: usize, raw_bytes: usize) -> bool {
        self.within_ratio(total_wire_bytes, raw_bytes, CACHED_SYMBOL_DRIFT_RATIO_NUM)
    }

    #[inline]
    fn within_sample_drift(&self, projected_total_wire: usize, raw_bytes: usize) -> bool {
        self.within_ratio(
            projected_total_wire,
            raw_bytes,
            CACHED_SYMBOL_PROBE_DRIFT_NUM,
        )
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
    pub(super) fn commit(self, slot: &mut Option<CachedSymbolTable>, wire_buf: &[u8]) {
        let table_wire = wire_buf[self.sym_start..self.sym_start + self.sym_len].to_vec();
        *slot = Some(CachedSymbolTable::from_trained(
            self.symbol_table,
            table_wire,
            self.combined_wire,
            self.raw_bytes,
        ));
    }
}

/// Mutable Stage 2 symbol-encoding context carrying trainer scratch and optional in-memory cache.
pub(super) struct SymbolEmitCtx<'a> {
    pub(super) config: &'a CodecConfig,
    pub(super) scratch: &'a mut PageEncodeScratch,
    pub(super) cache: Option<&'a mut Option<CachedSymbolTable>>,
    pub(super) allow_long_prefixes: bool,
    pub(super) skip_symbol: bool,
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
/// caller-owned `token_offsets`, returning `Ok(Some(prefix_wire + res_len))` iff the total
/// strictly beats `ceiling_wire`.
fn emit_symbol_residual_section(
    row_count: usize,
    prefix_wire: usize,
    ceiling_wire: usize,
    token_offsets: &mut Vec<u32>,
    builder: &mut WireBlockBuilder<'_>,
    encode_stream: impl FnOnce(&mut Vec<u32>, &mut Vec<u8>),
) -> Result<Option<usize>, FrseError> {
    token_offsets.clear();
    token_offsets.reserve(row_count + 1);
    let result = emit_symbol_residual_section_inner(
        prefix_wire,
        ceiling_wire,
        token_offsets,
        builder,
        encode_stream,
    )
    .map(|opt| opt.map(|(combined, _)| combined));
    PageEncodeScratch::trim_offsets(token_offsets);
    result
}

fn emit_symbol_residual_section_inner(
    prefix_wire: usize,
    ceiling_wire: usize,
    token_offsets: &mut Vec<u32>,
    builder: &mut WireBlockBuilder<'_>,
    encode_stream: impl FnOnce(&mut Vec<u32>, &mut Vec<u8>),
) -> Result<Option<(usize, usize)>, FrseError> {
    let res_start = builder.begin_section(SLOT_RESIDUALS);
    builder.buf_mut().extend_from_slice(&0u32.to_le_bytes());
    let stream_start = builder.buf_mut().len();
    encode_stream(token_offsets, builder.buf_mut());
    let stream_len = builder.buf_mut().len() - stream_start;
    if prefix_wire.saturating_add(4).saturating_add(stream_len) >= ceiling_wire {
        return Ok(None);
    }
    let stream_len_u32 = u32::try_from(stream_len).map_err(|_| FrseError::LimitExceeded {
        detail: "wire section exceeds 4 GiB limit",
    })?;
    builder.buf_mut()[res_start..res_start + 4].copy_from_slice(&stream_len_u32.to_le_bytes());
    write_indexed_packed_u32_lens(token_offsets, builder.buf_mut());
    let res_len = builder.buf_mut().len() - res_start;
    if prefix_wire.saturating_add(res_len) >= ceiling_wire {
        return Ok(None);
    }
    builder.finish_section(SLOT_RESIDUALS, res_start)?;
    Ok(Some((prefix_wire + res_len, stream_len)))
}

/// Minimum fixed-width (`U8`/`U12`) symbol stream byte length before evaluating `Huff12`.
/// Below `4 KiB`, the `N/2`-byte code-length header and wider bit-offset directory rarely clear
/// the `5%` wire-savings margin over fixed-width SIMD codes.
const HUFF12_MIN_STREAM_BYTES: usize = 4096;

/// Minimum total `Symbol` wire savings (`5%`) required to upgrade a `U8`/`U12` page to
/// `SymbolWidth::Huff12`, preserving full-speed SIMD `U8`/`U12` decoding when fixed-width codes
/// are already near entropy.
const HUFF12_MIN_SAVINGS_PERCENT: usize = 5;

/// Attempt to upgrade an already-emitted `U8`/`U12` symbol payload in `builder` to
/// `SymbolWidth::Huff12` by transcoding the exact token stream when `Huff12` saves at least
/// `HUFF12_MIN_SAVINGS_PERCENT`% of total `Symbol` wire bytes and fits `u32` cumulative bit
/// offsets.
type Huff12Upgrade = (usize, usize, usize, Arc<SymbolTable>);
type EmittedDirectSymbol = (usize, usize, usize, Option<Arc<SymbolTable>>);

/// Compute the exact `IndexedPackedU32` wire bytes for per-row `Huff12` bit lengths.
fn compute_huff12_tok_wire(
    width: SymbolWidth,
    src: &[u8],
    token_offsets: &[u32],
    code_lens: &[u8],
) -> Vec<u8> {
    let mut bit_offsets = Vec::with_capacity(token_offsets.len());
    bit_offsets.push(0u32);
    let mut cum_bits = 0u32;
    let mut prev = token_offsets[0] as usize;
    for &end_u32 in &token_offsets[1..] {
        let end = end_u32 as usize;
        let mut row_bits = 0u32;
        match width {
            SymbolWidth::U8 => {
                for &b in &src[prev..end] {
                    row_bits += u32::from(code_lens[usize::from(b)]);
                }
            }
            SymbolWidth::U12 => {
                for ti in prev..end {
                    row_bits += u32::from(code_lens[read_u12_token(src, ti)]);
                }
            }
            SymbolWidth::Huff12 => unreachable!("guarded by caller"),
        }
        cum_bits = cum_bits
            .checked_add(row_bits)
            .expect("total_bits <= u32::MAX was checked before computing bit offsets");
        bit_offsets.push(cum_bits);
        prev = end;
    }
    let mut tok_wire = Vec::new();
    write_indexed_packed_u32_lens(&bit_offsets, &mut tok_wire);
    tok_wire
}

/// Count symbol frequencies in `src`, run length-limited `Huff12` Package-Merge with floor weight 1
/// on single-byte fallbacks, and return `(code_lens, huff_stream_len, huff_tok_wire)` when exact
/// `Huff12` wire bytes beat `fixed_combined` by at least `HUFF12_MIN_SAVINGS_PERCENT`% and fit
/// `u32` cumulative bit offsets.
fn plan_huff12_upgrade(
    symbol_table: &SymbolTable,
    src: &[u8],
    token_offsets: &[u32],
    (sym_len, fixed_combined, total_tokens): (usize, usize, usize),
) -> Option<(Vec<u8>, usize, Vec<u8>)> {
    let total_symbols = usize::from(symbol_table.symbol_count());
    let mut freqs = vec![0u32; total_symbols];
    match symbol_table.width() {
        SymbolWidth::U8 => {
            for &b in src {
                freqs[usize::from(b)] += 1;
            }
        }
        SymbolWidth::U12 => {
            for ti in 0..total_tokens {
                freqs[read_u12_token(src, ti)] += 1;
            }
        }
        SymbolWidth::Huff12 => return None,
    }
    let mut pm_freqs = freqs.clone();
    for (sym, slot) in pm_freqs
        .iter_mut()
        .enumerate()
        .take(usize::from(symbol_table.body_count()))
    {
        if *slot == 0 && symbol_table.phrase_len(sym) == 1 {
            *slot = 1;
        }
    }
    let (code_lens, _) = compute_code_lens(&pm_freqs)?;
    let total_bits: u64 = freqs
        .iter()
        .zip(&code_lens)
        .map(|(&f, &l)| u64::from(f) * u64::from(l))
        .sum();
    if total_bits > u64::from(u32::MAX) {
        return None;
    }
    let huff_sym_extra = Huff12Tables::wire_len(total_symbols);
    let huff_stream_len = u64_to_usize(total_bits.div_ceil(8));
    let min_huff_wire = sym_len + huff_sym_extra + 4 + huff_stream_len;
    let max_allowed = fixed_combined.saturating_mul(100 - HUFF12_MIN_SAVINGS_PERCENT);
    if min_huff_wire.saturating_mul(100) > max_allowed {
        return None;
    }
    let huff_tok_wire =
        compute_huff12_tok_wire(symbol_table.width(), src, token_offsets, &code_lens);
    let exact_huff_wire = min_huff_wire + huff_tok_wire.len();
    if exact_huff_wire.saturating_mul(100) > max_allowed {
        return None;
    }
    Some((code_lens, huff_stream_len, huff_tok_wire))
}

fn try_upgrade_symbol_to_huff12(
    symbol_table: &SymbolTable,
    sym_cp: BuilderCheckpoint,
    (sym_start, sym_len, fixed_combined, stream_len): (usize, usize, usize, usize),
    row_count: usize,
    token_offsets: &mut [u32],
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<Huff12Upgrade>, FrseError> {
    if symbol_table.width() == SymbolWidth::Huff12
        || row_count == 0
        || stream_len < HUFF12_MIN_STREAM_BYTES
    {
        return Ok(None);
    }
    let stream_start = sym_start + sym_len + 4;
    let total_tokens = token_offsets[row_count] as usize;
    let Some((code_lens, huff_stream_len, huff_tok_wire)) = plan_huff12_upgrade(
        symbol_table,
        &builder.buf_mut()[stream_start..stream_start + stream_len],
        token_offsets,
        (sym_len, fixed_combined, total_tokens),
    ) else {
        return Ok(None);
    };

    let huff = Huff12Tables::from_code_lens(code_lens, true)
        .expect("Package-Merge always produces valid canonical Huff12Tables");
    let huff_table = symbol_table.to_huff12(huff);
    let src_copy = builder.buf_mut()[stream_start..stream_start + stream_len].to_vec();

    builder.rollback(sym_cp);
    let new_sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
    huff_table.write_wire(builder.buf_mut());
    let new_sym_len = builder.buf_mut().len() - new_sym_start;
    builder.finish_section(SLOT_SYMBOL_TABLE, new_sym_start)?;

    let new_res_start = builder.begin_section(SLOT_RESIDUALS);
    let stream_len_u32 = u32::try_from(huff_stream_len).map_err(|_| FrseError::LimitExceeded {
        detail: "wire section exceeds 4 GiB limit",
    })?;
    builder
        .buf_mut()
        .extend_from_slice(&stream_len_u32.to_le_bytes());
    let new_stream_start = builder.buf_mut().len();
    builder
        .buf_mut()
        .reserve(huff_stream_len + huff_tok_wire.len());
    let huff_tbl = huff_table.huff_tables();
    match symbol_table.width() {
        SymbolWidth::U8 => {
            huff_tbl.transcode_u8_stream(&src_copy, token_offsets, builder.buf_mut());
        }
        SymbolWidth::U12 => {
            huff_tbl.transcode_u12_stream(&src_copy, token_offsets, builder.buf_mut());
        }
        SymbolWidth::Huff12 => unreachable!("guarded above"),
    }
    let actual_stream_len = builder.buf_mut().len() - new_stream_start;
    assert_eq!(
        actual_stream_len, huff_stream_len,
        "transcoded Huff12 stream length must match Package-Merge total_bits"
    );
    builder.buf_mut().extend_from_slice(&huff_tok_wire);
    let new_res_len = builder.buf_mut().len() - new_res_start;
    let new_combined = new_sym_len + new_res_len;
    assert!(
        new_combined <= fixed_combined,
        "exact Huff12 upgrade gate must never exceed fixed-width Symbol wire length"
    );
    builder.finish_section(SLOT_RESIDUALS, new_res_start)?;
    Ok(Some((
        new_sym_start,
        new_sym_len,
        new_combined,
        Arc::new(huff_table),
    )))
}

/// Emit `SLOT_SYMBOL_TABLE` and `SLOT_RESIDUALS` (`[stream_len: u32][sym_stream][tok_wire]`)
/// directly into `builder`, returning `Ok(Some((sym_start, sym_len, combined_wire_len, huff_table)))`
/// iff the combined size strictly beats `ceiling_wire`.
fn emit_symbol_sections_direct<'a>(
    symbol_table: &SymbolTable,
    encoder: &mut SymbolEncoder<'_>,
    residuals: &dyn RowSource<'a>,
    ceiling_wire: usize,
    token_offsets: &mut Vec<u32>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedDirectSymbol>, FrseError> {
    let sym_cp = builder.checkpoint();
    let sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
    symbol_table.write_wire(builder.buf_mut());
    let sym_len = builder.buf_mut().len() - sym_start;
    if sym_len >= ceiling_wire {
        return Ok(None);
    }
    builder.finish_section(SLOT_SYMBOL_TABLE, sym_start)?;
    token_offsets.clear();
    token_offsets.reserve(residuals.len() + 1);
    let result = (|| {
        let Some((combined, stream_len)) = emit_symbol_residual_section_inner(
            sym_len,
            ceiling_wire,
            token_offsets,
            builder,
            |offs, buf| {
                encoder.encode_rows_uniform(residuals, offs, buf);
            },
        )?
        else {
            return Ok(None);
        };
        if let Some((h_start, h_len, h_combined, huff_table)) = try_upgrade_symbol_to_huff12(
            symbol_table,
            sym_cp,
            (sym_start, sym_len, combined, stream_len),
            residuals.len(),
            token_offsets,
            builder,
        )? {
            return Ok(Some((h_start, h_len, h_combined, Some(huff_table))));
        }
        Ok(Some((sym_start, sym_len, combined, None)))
    })();
    PageEncodeScratch::trim_offsets(token_offsets);
    result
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
        // Huff12 stores cumulative per-row bit offsets in `IndexedPackedU32` (`u32`). Worst-case
        // 12 bits per residual byte guarantees `cum_bits <= u32::MAX` without aborting mid-encode;
        // giant >357 MiB pages fall back to local training which checks exact `total_bits`.
        let huff_bit_budget_exceeded = table.width() == SymbolWidth::Huff12
            && u64::try_from(total_residual_bytes)
                .ok()
                .and_then(|b| b.checked_mul(12))
                .is_none_or(|max_bits| max_bits > u64::from(u32::MAX));
        if (!self.allow_long_prefixes && table.has_long_prefixes())
            || sym_len >= raw_wire
            || huff_bit_budget_exceeded
        {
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
                || !cached.within_sample_drift(projected_total, total_residual_bytes)
            {
                return Ok(None);
            }
        }
        if !cached.encoder.covers_rows(residuals) {
            return Ok(None);
        }
        let sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
        builder.buf_mut().extend_from_slice(&cached.table_wire);
        builder.finish_section(SLOT_SYMBOL_TABLE, sym_start)?;
        let allow_lp = self.allow_long_prefixes;
        let combined = emit_symbol_residual_section(
            residuals.len(),
            sym_len,
            raw_wire,
            &mut self.scratch.token_offsets,
            builder,
            |offs, buf| {
                cached.encoder.encode_rows_uniform(
                    residuals,
                    allow_lp,
                    self.scratch.symbol.short2_mut(),
                    offs,
                    buf,
                );
            },
        )?;
        if let Some(combined_wire) = combined
            && cached.within_drift(combined_wire, total_residual_bytes)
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
        if self.skip_symbol {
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
        if let Some((sym_start, sym_len, combined_wire, huff_table)) = emit_symbol_sections_direct(
            &symbol_table,
            &mut encoder,
            residuals,
            raw_wire,
            &mut self.scratch.token_offsets,
            builder,
        )? {
            let final_table = huff_table.unwrap_or(symbol_table);
            let ascii = final_table.is_ascii();
            let pending = (self.cache.is_some() && total_residual_bytes >= CACHED_SYMBOL_MIN_BYTES)
                .then_some(PendingSymbolCache {
                    symbol_table: final_table,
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
        self.finish_symbol_or_radix_or_raw_into(
            residuals,
            (raw, raw_wire),
            (symbol_emitted, deferred_radix, cp),
            builder,
        )
    }

    /// Shared post-Symbol MDL cascade (`DeferredRadix` -> `RowLz` -> kept `Symbol` -> `Raw`).
    #[inline(never)]
    fn finish_symbol_or_radix_or_raw_into<'a>(
        &mut self,
        residuals: &dyn RowSource<'a>,
        (raw, raw_wire): (RawResidualSpec, usize),
        (symbol_emitted, deferred_radix, cp): (
            Option<EmittedSymbol>,
            Option<DeferredRadix>,
            BuilderCheckpoint,
        ),
        builder: &mut WireBlockBuilder<'_>,
    ) -> Result<(EmittedResidual, Option<PendingSymbolCache>), FrseError> {
        let total_residual_bytes = u64_to_usize(raw.total_bytes);
        let ceiling = symbol_emitted
            .as_ref()
            .map_or(raw_wire, |&(wire, _, _)| wire);
        assert!(ceiling <= raw_wire, "a kept Symbol beats Raw");
        if let Some(deferred) = deferred_radix
            && let Some(emitted) = try_emit_deferred_radix_into(
                residuals,
                total_residual_bytes,
                ceiling,
                deferred,
                symbol_emitted.is_some().then_some(cp),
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
                symbol_emitted.is_some().then_some(cp),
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
    let prepared = row_lz.prepare_dict(residuals, dict_budget);
    let dict = prepared.dict();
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

    let mut enc = prepared.into_encoder();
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
                enc.encode_row(row, payload);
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
    let res_start = builder.begin_section(SLOT_RESIDUALS);
    let row_count = residuals.len();
    let dir_bytes = if raw_group_offsets {
        wire_cost::group_offsets_wire_len(row_count)
    } else {
        0
    };
    let buf = builder.buf_mut();
    buf.reserve(dir_bytes + total_residual_bytes);
    if raw_group_offsets {
        buf.resize(res_start + dir_bytes, 0);
    }
    let mut all_ascii = true;
    let mut data_written = 0usize;
    for_each_row_batch(residuals, |start, batch| {
        if raw_group_offsets {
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
    builder.finish_section(SLOT_RESIDUALS, res_start)?;
    Ok(EmittedResidual::new(ResidualMode::Raw, false, all_ascii))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::input::SliceRows;

    fn assert_beats_ceiling_agrees(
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
        for &ceiling in ceilings {
            let sizes = PforSizes {
                total_raw_bytes: narrow(total_raw),
                payload_estimate: narrow((total_raw * 6).div_ceil(8)),
                meta_bytes: narrow(Alphabet64::WIRE_LEN),
                ceiling_bytes: narrow(ceiling),
            };
            let predicted = radix64_beats_ceiling(&source, &sizes, alphabet);
            let mut wire = Vec::new();
            let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
            let encoded = emit_radix64_into(&source, &sizes, alphabet, &mut builder).expect("emit");
            assert_eq!(predicted, encoded.is_some(), "ceiling={ceiling}");
            if encoded.is_some() {
                assert!(lower_bound < ceiling);
            }
        }
    }

    #[test]
    fn radix64_beats_ceiling_matches_encoder_across_clean_empty_and_pfor() {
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
        assert_beats_ceiling_agrees(
            clean,
            Some(&val),
            &alphabet,
            &[0, Alphabet64::WIRE_LEN, w - 1, w, w + 1],
        );

        // 2. All-NULL rows.
        assert_beats_ceiling_agrees(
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
        let emitted = emit_radix64_into(&src, &probe, &alphabet, &mut probe_builder).expect("emit");
        assert!(matches!(
            emitted,
            Some(EmittedResidual {
                mode: ResidualMode::Radix64,
                ..
            })
        ));
        // `probe_wire.len() - reserved_hdr` = meta (64) + group_dir + payload + exceptions;
        // subtract `group_dir` because `sizes.meta_bytes` in this unit test excludes `group_dir`.
        let exact_wire = (probe_wire.len() - reserved_hdr) - group_dir;
        let body_lower = 31 * (16usize * 6).div_ceil(8) + 8 + Alphabet64::WIRE_LEN;
        let mut ceilings = vec![0, Alphabet64::WIRE_LEN, Alphabet64::WIRE_LEN + 20];
        ceilings.extend((body_lower - 1)..=(exact_wire + 1));
        assert_beats_ceiling_agrees(&with_exc, None, &alphabet, &ceilings);

        // 4. Over-budget PFOR exceptions (2/16 > 1/16).
        let mut over: Vec<&[u8]> = vec![b"0123456789abcdef"; 16];
        over[0] = b"!";
        over[1] = b"@";
        assert_beats_ceiling_agrees(&over, None, &alphabet, &[0, Alphabet64::WIRE_LEN, 100_000]);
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
            FastResidual::Deferred(Some(DeferredRadix::Radix4 {
                candidate: Radix4Candidate::Nibble16 { .. },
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
            FastResidual::Deferred(Some(DeferredRadix::Radix4 {
                candidate: Radix4Candidate::Nibble16 { .. },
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
            let mut wire = Vec::new();
            let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
            assert!(
                try_emit_radix64_into(
                    &src,
                    RadixBudget::new(16_384 * 3, 16_384 * 3, 0),
                    cand,
                    &mut builder,
                )
                .expect("emit")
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
        let (candidate, sizes) = prepare_radix4(
            &src,
            &sample,
            RadixBudget::new(total_raw_bytes, usize::MAX, 0),
        )
        .expect("sparse UUID sample should discover SkeletonNibble16");
        assert!(
            matches!(candidate, Radix4Candidate::SkeletonNibble16 { .. }),
            "expected SkeletonNibble16 candidate"
        );
        assert!(
            sizes.payload_estimate <= total_raw_bytes as u64,
            "payload_estimate ({}) must not exceed total_raw_bytes ({total_raw_bytes})",
            sizes.payload_estimate
        );
    }
}
