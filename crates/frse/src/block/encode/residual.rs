//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`).
//! - Uncompressed literal fallback (`Raw`).

use std::sync::Arc;

use crate::block::ResidualMode;
use crate::block::layout::{
    BuilderCheckpoint, SLOT_EXCEPTIONS, SLOT_RADIX_META, SLOT_RESIDUALS, SLOT_SYMBOL_TABLE,
    WireBlockBuilder,
};
use crate::block::wire_cost;
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN, PforCounted,
    PforSizes, Radix4Candidate, Radix64Candidate, RadixExceptions, RadixSample, SkeletonTemplate,
    count_with_pfor_exceptions, discover_radix64_sample, encode_with_pfor_exceptions_into,
    nibble16_beats_ceiling, radix_entropy_stats, radix64_beats_ceiling, refine_radix64_alphabet,
    skeleton_beats_ceiling, skeleton_entropy_stats,
};
use crate::codecs::symbol::{EncodeScratch, SymbolEncoder, SymbolTable};
use crate::config::CodecConfig;
use crate::errors::FrseError;
use crate::util::indexed_packed::write_indexed_packed_u32_lens;
use crate::util::input::RowSource;
use crate::util::wire::PACKED_GROUP_SIZE;
use crate::util::{narrow, u64_to_usize};

pub(in crate::block) fn select_symbol_table<'a, R: RowSource<'a>>(
    residuals: &R,
    config: &CodecConfig,
    mine_long_prefixes: bool,
    scratch: &mut EncodeScratch,
) -> (Arc<SymbolTable>, SymbolEncoder) {
    SymbolTable::train(residuals, config, mine_long_prefixes, scratch)
}

/// Exact wire-byte components of a count-only radix sizing probe (no payload allocation).
#[derive(Clone, Copy)]
pub(super) struct RadixWireCount {
    pub(super) mode: ResidualMode,
    pub(super) meta_bytes: u32,
    pub(super) payload_bytes: u64,
    pub(super) exception_wire_bytes: u64,
}

/// Exact algebraic byte savings for `Nibble16`: each row of length `L` packs to
/// `ceil(L / 2) == L - floor(L / 2)`, saving `floor(L / 2)` bytes/row (`L <= 1` saves `0 B`).
#[inline]
fn exact_nibble16_saving<'a, R: RowSource<'a>>(rows: &R) -> usize {
    (0..rows.len())
        .filter_map(|i| rows.row_opt(i))
        .map(|row| row.len() >> 1)
        .sum()
}

/// Exact algebraic byte savings for `Radix64`: each row of length `L` packs to
/// `ceil(6L / 8) == L - floor(L / 4)`, saving `floor(L / 4)` bytes/row (`L <= 3` saves `0 B`).
#[inline]
fn exact_radix64_saving<'a, R: RowSource<'a>>(rows: &R) -> usize {
    (0..rows.len())
        .filter_map(|i| rows.row_opt(i))
        .map(|row| row.len() >> 2)
        .sum()
}

/// Compute [`PforSizes`] for a pre-discovered [`Radix4Candidate`], enforcing the exact algebraic
/// `Nibble16` saving floor and charging `extra_meta_bytes` against `ceiling_bytes`.
fn build_radix4_pfor_sizes<'a, R: RowSource<'a>>(
    rows: &R,
    candidate: &Radix4Candidate,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
) -> Option<PforSizes> {
    let group_offsets = wire_cost::group_offsets_wire_len(rows.len());
    match candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            let meta_bytes =
                extra_meta_bytes + Alphabet16::WIRE_LEN + skeleton.wire_len() + group_offsets;
            if meta_bytes >= ceiling_bytes {
                return None;
            }
            Some(PforSizes {
                total_raw_bytes: narrow(total_raw_bytes),
                payload_estimate: narrow((valid_count * per_row).min(total_raw_bytes)),
                meta_bytes: narrow(meta_bytes),
                ceiling_bytes: narrow(ceiling_bytes),
            })
        }
        Radix4Candidate::Nibble16 { .. } => {
            let max_saving = exact_nibble16_saving(rows);
            let meta_bytes = extra_meta_bytes + Alphabet16::WIRE_LEN + group_offsets;
            let min_payload = total_raw_bytes - max_saving;
            // Exact algebraic viability: `sum(L / 2) > Alphabet16::WIRE_LEN` against raw tails
            // and `min_payload + meta_bytes < ceiling_bytes` against the overall ceiling.
            if max_saving <= Alphabet16::WIRE_LEN || min_payload + meta_bytes >= ceiling_bytes {
                return None;
            }
            Some(PforSizes {
                total_raw_bytes: narrow(total_raw_bytes),
                payload_estimate: narrow(min_payload),
                meta_bytes: narrow(meta_bytes),
                ceiling_bytes: narrow(ceiling_bytes),
            })
        }
    }
}

/// Discover a viable `Radix4` candidate (`SkeletonNibble16` or `Nibble16`), enforce the exact
/// algebraic `Nibble16` floor, and build its [`PforSizes`] charging `extra_meta_bytes` (such as
/// `SLOT_AUX` for `RadixMultiPrefix` or `SLOT_CONST_PREFIX` in radix-unlock mode) against
/// `ceiling_bytes`.
pub(super) fn prepare_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
) -> Option<(Radix4Candidate, PforSizes)> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    let sizes = build_radix4_pfor_sizes(
        rows,
        &candidate,
        total_raw_bytes,
        ceiling_bytes,
        extra_meta_bytes,
    )?;
    Some((candidate, sizes))
}

/// Emit a pre-discovered high-entropy [`Radix4Candidate`] directly into `builder` without
/// re-running sample discovery or bigram entropy checks. Passes `all_fit = false` because the
/// candidate was discovered on a sample rather than an exact full-block scan; rolls back and
/// returns `Ok(None)` if full-block PFOR exceptions exceed `ceiling_bytes`.
pub(in crate::block) fn try_emit_prebuilt_radix4_into<'a, R: RowSource<'a>>(
    rows: &R,
    candidate: &Radix4Candidate,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let Some(sizes) = build_radix4_pfor_sizes(
        rows,
        candidate,
        total_raw_bytes,
        ceiling_bytes,
        extra_meta_bytes,
    ) else {
        return Ok(None);
    };
    match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            emit_skeleton_nibble16_into(rows, &sizes, alphabet, skeleton, builder)
        }
        Radix4Candidate::Nibble16 { alphabet, .. } => {
            emit_nibble16_into(rows, &sizes, alphabet, false, builder)
        }
    }
}

/// Summary returned after Stage 2 directly emits its residual sections into [`WireBlockBuilder`].
pub(in crate::block) struct EmittedResidual {
    pub(in crate::block) mode: ResidualMode,
    pub(in crate::block) has_exceptions: bool,
    /// Exact `all_ascii` over the residual rows (used by `Direct` to skip a standalone ASCII scan).
    pub(in crate::block) all_ascii: bool,
}

/// Emit `SLOT_RADIX_META`, `SLOT_RESIDUALS` (`[group_offsets][packed_payload]`), and optional
/// `SLOT_EXCEPTIONS` directly into `builder`, rolling back via checkpoint if encoding fails or
/// exceeds `sizes.ceiling_bytes`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal direct-to-builder radix section emitter"
)]
fn emit_radix_sections_into<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    mode: ResidualMode,
    meta_ascii: bool,
    write_meta: impl FnOnce(&mut Vec<u8>),
    try_encode_row: impl FnMut(&[u8], &mut crate::codecs::radix::DirectPforSink<'_>) -> bool,
    assert_no_exceptions: bool,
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

    if assert_no_exceptions {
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
    Ok(Some(EmittedResidual {
        mode,
        has_exceptions,
        all_ascii: meta_ascii && exc_ascii,
    }))
}

/// Emit `rows` directly as `Nibble16` with a pre-discovered [`Alphabet16`] alphabet.
fn emit_nibble16_into<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: &Alphabet16,
    all_fit: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    emit_radix_sections_into(
        rows,
        sizes,
        ResidualMode::Nibble16,
        alphabet.is_ascii(),
        |out| alphabet.write_wire(out),
        |row, sink| alphabet.try_encode_row(row, sink),
        all_fit,
        builder,
    )
}

/// Emit `rows` directly as `SkeletonNibble16` with a pre-discovered alphabet and skeleton template.
fn emit_skeleton_nibble16_into<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    emit_radix_sections_into(
        rows,
        sizes,
        ResidualMode::SkeletonNibble16,
        alphabet.is_ascii() && skeleton.is_ascii(),
        |out| {
            alphabet.write_wire(out);
            skeleton.write_wire(out);
        },
        |row, sink| skeleton.try_encode_row(row, alphabet, sink),
        false,
        builder,
    )
}

/// Count-only counterpart of [`emit_fast_residual_into`] for MDL sample estimation, returning
/// `(wire_count, high_entropy, candidate)` so Tier-1 planning can forward the already-discovered
/// `Radix4Candidate` directly into emission without re-running discovery or entropy scoring.
pub(super) fn count_radix4_wire_with_candidate<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    entropy_fallback: Option<&RadixSample<'_>>,
    total_raw_bytes: usize,
) -> Option<(RadixWireCount, bool, Radix4Candidate)> {
    let (candidate, sizes) = prepare_radix4(
        rows,
        sample,
        total_raw_bytes,
        total_raw_bytes + wire_cost::group_offsets_wire_len(rows.len()),
        0,
    )?;
    let (fixed_meta, mode) = match &candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => (
            Alphabet16::WIRE_LEN + skeleton.wire_len(),
            ResidualMode::SkeletonNibble16,
        ),
        Radix4Candidate::Nibble16 { .. } => (Alphabet16::WIRE_LEN, ResidualMode::Nibble16),
    };
    let (
        PforCounted {
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    ) = match &candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            let high_entropy = skeleton_entropy_stats(sample, skeleton, alphabet)
                .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN);
            let counted = count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                skeleton.try_encode_row(row, alphabet, sink)
            })?;
            (counted, high_entropy)
        }
        Radix4Candidate::Nibble16 { alphabet, .. } => {
            let stats = radix_entropy_stats(sample, alphabet.inverse());
            let effective_stats = if stats.bigrams < NIBBLE16_ENTROPY_BIGRAMS_MIN
                && let Some(fb) = entropy_fallback
            {
                radix_entropy_stats(fb, alphabet.inverse())
            } else {
                stats
            };
            let high_entropy = effective_stats
                .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN);
            let counted = count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                alphabet.try_encode_row(row, sink)
            })?;
            (counted, high_entropy)
        }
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

/// Count-only counterpart of [`emit_fast_residual_into`] for MDL sample estimation (zero payload
/// allocation, sharing the exact same PFOR budget, algebraic floor, and Shannon bigram gate).
///
/// `entropy_fallback` is only consulted for `Nibble16` bigram entropy when `sample` has fewer than
/// `NIBBLE16_ENTROPY_BIGRAMS_MIN` bigrams (e.g. sparse `Delta16` stripped residuals), never
/// for `Radix4Candidate::discover` (which must inspect `sample`'s actual residual lengths).
pub(super) fn count_radix4_wire<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    entropy_fallback: Option<&RadixSample<'_>>,
    total_raw_bytes: usize,
) -> Option<(RadixWireCount, bool)> {
    count_radix4_wire_with_candidate(rows, sample, entropy_fallback, total_raw_bytes)
        .map(|(wire, high_ent, _)| (wire, high_ent))
}

/// Check the exact zero-false-negative Radix64 algebraic floor (`sum(L / 4)`) against
/// `ceiling_bytes` (charging `extra_meta_bytes`), refine `candidate` over `rows`, and build
/// [`PforSizes`].
pub(super) fn prepare_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<(Box<Alphabet64>, PforSizes)> {
    let max_saving = exact_radix64_saving(rows);
    let min_payload = total_raw_bytes - max_saving;
    let meta_bytes =
        extra_meta_bytes + Alphabet64::WIRE_LEN + wire_cost::group_offsets_wire_len(rows.len());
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
pub(super) fn emit_radix64_into<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: &Alphabet64,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    emit_radix_sections_into(
        rows,
        sizes,
        ResidualMode::Radix64,
        alphabet.is_ascii(),
        |out| alphabet.write_wire(out),
        |row, sink| alphabet.try_encode_row(row, sink),
        false,
        builder,
    )
}

/// Emit `rows` directly as `Radix64` (with optional PFOR sparse exceptions) when total wire
/// bytes strictly beat `ceiling_bytes`.
pub(in crate::block) fn try_emit_radix64_into<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
    candidate: Radix64Candidate,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    let Some((alphabet, sizes)) = prepare_radix64(
        rows,
        total_raw_bytes,
        ceiling_bytes,
        extra_meta_bytes,
        candidate,
    ) else {
        return Ok(None);
    };
    emit_radix64_into(rows, &sizes, &alphabet, builder)
}

/// Count-only counterpart of [`try_emit_radix64_into`] for MDL sample estimation (zero payload
/// allocation, sharing the exact same PFOR budget and wire-length logic).
pub(super) fn count_radix64_wire<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<RadixWireCount> {
    assert!(
        total_raw_bytes <= ceiling_bytes,
        "callers pass a ceiling at least as large as total_raw_bytes"
    );
    let (alphabet, sizes) = prepare_radix64(
        rows,
        total_raw_bytes,
        ceiling_bytes + wire_cost::group_offsets_wire_len(rows.len()),
        0,
        candidate,
    )?;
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

/// A radix candidate deferred from [`emit_fast_residual_into`] to compete against `Symbol` by exact
/// wire size in [`emit_symbol_or_radix_or_raw_into`].
pub(in crate::block) enum DeferredRadix {
    /// Low-entropy `SkeletonNibble16` whose variable digits may lose to `Symbol`.
    SkeletonNibble16 {
        alphabet: Box<Alphabet16>,
        skeleton: Box<SkeletonTemplate>,
        sizes: PforSizes,
    },
    /// Low-entropy `Nibble16` that may lose to `Symbol`.
    Nibble16 {
        alphabet: Box<Alphabet16>,
        all_fit: bool,
        sizes: PforSizes,
    },
    /// Low-entropy `Radix64` that may lose to `Symbol`.
    Radix64 {
        candidate: Radix64Candidate,
        extra_meta_bytes: u32,
    },
}

/// [`emit_fast_residual_into`] result.
pub(in crate::block) enum FastResidual {
    /// Residuals already emitted directly into [`WireBlockBuilder`] without symbol training.
    Emitted(EmittedResidual),
    /// Residuals still to emit, with an optional deferred radix candidate to weigh against `Symbol`.
    Deferred(Option<DeferredRadix>),
}

pub(in crate::block) fn emit_or_defer_radix4_into<'a, R: RowSource<'a>>(
    residuals: &R,
    sample: &RadixSample<'_>,
    total_residual_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<FastResidual>, FrseError> {
    let Some((candidate, sizes)) = prepare_radix4(
        residuals,
        sample,
        total_residual_bytes,
        ceiling_bytes,
        extra_meta_bytes,
    ) else {
        return Ok(None);
    };
    match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            if skeleton_entropy_stats(sample, &skeleton, &alphabet)
                .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN)
            {
                if let Some(emitted) =
                    emit_skeleton_nibble16_into(residuals, &sizes, &alphabet, &skeleton, builder)?
                {
                    return Ok(Some(FastResidual::Emitted(emitted)));
                }
                Ok(None)
            } else {
                Ok(Some(FastResidual::Deferred(Some(
                    DeferredRadix::SkeletonNibble16 {
                        alphabet,
                        skeleton,
                        sizes,
                    },
                ))))
            }
        }
        Radix4Candidate::Nibble16 { alphabet, all_fit } => {
            if radix_entropy_stats(sample, alphabet.inverse())
                .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN)
            {
                if let Some(emitted) =
                    emit_nibble16_into(residuals, &sizes, &alphabet, all_fit, builder)?
                {
                    return Ok(Some(FastResidual::Emitted(emitted)));
                }
                Ok(None)
            } else {
                Ok(Some(FastResidual::Deferred(Some(
                    DeferredRadix::Nibble16 {
                        alphabet,
                        all_fit,
                        sizes,
                    },
                ))))
            }
        }
    }
}

/// Emit `residuals` directly as high-entropy `Radix64` or return a deferred low-entropy `Radix64`
/// candidate.
pub(in crate::block) fn emit_or_defer_radix64_into<'a, R: RowSource<'a>>(
    residuals: &R,
    sample: &RadixSample<'_>,
    total_residual_bytes: usize,
    ceiling_bytes: usize,
    extra_meta_bytes: usize,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<FastResidual, FrseError> {
    let Some(candidate) = discover_radix64_sample(sample) else {
        return Ok(FastResidual::Deferred(None));
    };
    if !candidate.high_entropy {
        return Ok(FastResidual::Deferred(Some(DeferredRadix::Radix64 {
            candidate,
            extra_meta_bytes: narrow(extra_meta_bytes),
        })));
    }
    match try_emit_radix64_into(
        residuals,
        total_residual_bytes,
        ceiling_bytes,
        extra_meta_bytes,
        candidate,
        builder,
    )? {
        Some(emitted) => Ok(FastResidual::Emitted(emitted)),
        None => Ok(FastResidual::Deferred(None)),
    }
}

/// Emit `residuals` directly into `builder` right away when they are empty or high-entropy
/// `SkeletonNibble16` / `Nibble16` / `Radix64`; otherwise defer to `Symbol` training.
pub(in crate::block) fn emit_fast_residual_into<'a, R: RowSource<'a>>(
    residuals: &R,
    sample: Option<&RadixSample<'_>>,
    total_residual_bytes: usize,
    raw_group_offsets: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<FastResidual, FrseError> {
    if total_residual_bytes == 0 {
        return Ok(FastResidual::Emitted(EmittedResidual {
            mode: ResidualMode::Empty,
            has_exceptions: false,
            all_ascii: true,
        }));
    }
    let ceiling_bytes =
        wire_cost::raw_residual_wire_len(residuals.len(), total_residual_bytes, raw_group_offsets);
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
    if let Some(result) = emit_or_defer_radix4_into(
        residuals,
        sample,
        total_residual_bytes,
        ceiling_bytes,
        0,
        builder,
    )? {
        return Ok(result);
    }
    emit_or_defer_radix64_into(
        residuals,
        sample,
        total_residual_bytes,
        ceiling_bytes,
        0,
        builder,
    )
}

/// Check `beats_ceiling` when `symbol_cp` is `Some` (rolling back `builder` before emitting),
/// or emit directly when `symbol_cp` is `None`.
fn replace_symbol_with_radix(
    symbol_cp: Option<BuilderCheckpoint>,
    builder: &mut WireBlockBuilder<'_>,
    beats_ceiling: impl FnOnce() -> bool,
    emit: impl FnOnce(&mut WireBlockBuilder<'_>) -> Result<Option<EmittedResidual>, FrseError>,
) -> Result<Option<EmittedResidual>, FrseError> {
    match symbol_cp {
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

/// Try a deferred radix candidate against `ceiling` (the emitted `Symbol` wire size when
/// `symbol_cp` is `Some`, or `raw_wire` when `None`), rolling `builder` back before emitting the
/// winning radix sections so both payloads are never live simultaneously.
pub(super) fn try_emit_deferred_radix_into<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    ceiling: usize,
    deferred_radix: DeferredRadix,
    symbol_cp: Option<BuilderCheckpoint>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<EmittedResidual>, FrseError> {
    match deferred_radix {
        DeferredRadix::SkeletonNibble16 {
            alphabet,
            skeleton,
            mut sizes,
        } => {
            if u64_to_usize(sizes.meta_bytes) >= ceiling {
                return Ok(None);
            }
            sizes.ceiling_bytes = narrow(ceiling);
            replace_symbol_with_radix(
                symbol_cp,
                builder,
                || skeleton_beats_ceiling(residuals, &sizes, &alphabet, &skeleton),
                |b| emit_skeleton_nibble16_into(residuals, &sizes, &alphabet, &skeleton, b),
            )
        }
        DeferredRadix::Nibble16 {
            alphabet,
            all_fit,
            mut sizes,
        } => {
            if u64_to_usize(sizes.payload_estimate + sizes.meta_bytes) >= ceiling {
                return Ok(None);
            }
            sizes.ceiling_bytes = narrow(ceiling);
            replace_symbol_with_radix(
                symbol_cp,
                builder,
                || nibble16_beats_ceiling(residuals, &sizes, &alphabet),
                |b| emit_nibble16_into(residuals, &sizes, &alphabet, all_fit, b),
            )
        }
        DeferredRadix::Radix64 {
            candidate,
            extra_meta_bytes,
        } => {
            let Some((alphabet, sizes)) = prepare_radix64(
                residuals,
                total_residual_bytes,
                ceiling,
                extra_meta_bytes as usize,
                candidate,
            ) else {
                return Ok(None);
            };
            replace_symbol_with_radix(
                symbol_cp,
                builder,
                || radix64_beats_ceiling(residuals, &sizes, &alphabet),
                |b| emit_radix64_into(residuals, &sizes, &alphabet, b),
            )
        }
    }
}

/// Evaluate whether `deferred_radix` strictly beats `ceiling` without emitting into `builder`.
pub(super) fn deferred_radix_beats_ceiling<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    ceiling: usize,
    deferred_radix: &mut DeferredRadix,
) -> bool {
    match deferred_radix {
        DeferredRadix::SkeletonNibble16 {
            alphabet,
            skeleton,
            sizes,
        } => {
            if u64_to_usize(sizes.meta_bytes) >= ceiling {
                return false;
            }
            sizes.ceiling_bytes = narrow(ceiling);
            skeleton_beats_ceiling(residuals, sizes, alphabet, skeleton)
        }
        DeferredRadix::Nibble16 {
            alphabet, sizes, ..
        } => {
            if u64_to_usize(sizes.payload_estimate + sizes.meta_bytes) >= ceiling {
                return false;
            }
            sizes.ceiling_bytes = narrow(ceiling);
            nibble16_beats_ceiling(residuals, sizes, alphabet)
        }
        DeferredRadix::Radix64 {
            candidate,
            extra_meta_bytes,
        } => {
            let Some((alphabet, sizes)) = prepare_radix64(
                residuals,
                total_residual_bytes,
                ceiling,
                *extra_meta_bytes as usize,
                candidate.clone(),
            ) else {
                return false;
            };
            radix64_beats_ceiling(residuals, &sizes, &alphabet)
        }
    }
}

/// Emit `SLOT_SYMBOL_TABLE` and `SLOT_RESIDUALS` (`[stream_len: u32][sym_stream][tok_wire]`)
/// directly into `builder`, returning `Ok(Some(combined_wire_len))` iff the combined size
/// strictly beats `raw_wire`, or `Ok(None)` (leaving rollback to the caller) without failing on
/// speculative >4 GiB `U12` expansion.
fn emit_symbol_sections_direct<'a, R: RowSource<'a>>(
    symbol_table: &SymbolTable,
    encoder: &SymbolEncoder,
    residuals: &R,
    raw_wire: usize,
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<Option<usize>, FrseError> {
    let sym_start = builder.begin_section(SLOT_SYMBOL_TABLE);
    symbol_table.write_wire(builder.buf_mut());
    let sym_len = builder.buf_mut().len() - sym_start;
    if sym_len >= raw_wire {
        return Ok(None);
    }
    builder.finish_section(SLOT_SYMBOL_TABLE, sym_start)?;

    let res_start = builder.begin_section(SLOT_RESIDUALS);
    builder.buf_mut().extend_from_slice(&0u32.to_le_bytes());
    let stream_start = builder.buf_mut().len();
    let mut token_offsets = Vec::with_capacity(residuals.len() + 1);
    encoder.encode_rows_uniform(
        residuals,
        scratch.short2_mut(),
        &mut token_offsets,
        builder.buf_mut(),
    );
    let stream_len = builder.buf_mut().len() - stream_start;
    if sym_len.saturating_add(4).saturating_add(stream_len) >= raw_wire {
        return Ok(None);
    }
    let stream_len_u32 = u32::try_from(stream_len).map_err(|_| FrseError::LimitExceeded {
        detail: "wire section exceeds 4 GiB limit",
    })?;
    builder.buf_mut()[res_start..res_start + 4].copy_from_slice(&stream_len_u32.to_le_bytes());
    write_indexed_packed_u32_lens(&token_offsets, builder.buf_mut());
    let res_len = builder.buf_mut().len() - res_start;
    if sym_len.saturating_add(res_len) >= raw_wire {
        return Ok(None);
    }
    builder.finish_section(SLOT_RESIDUALS, res_start)?;
    Ok(Some(sym_len + res_len))
}

/// Emit deferred low-entropy `Radix` (when strictly beating `Raw`) or fall back directly to `Raw`
/// without training a `SymbolTable` (used on tiny blocks where symbol-table wire overhead cannot
/// amortize).
pub(in crate::block) fn emit_deferred_radix_or_raw_into<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    raw_group_offsets: bool,
    deferred_radix: Option<DeferredRadix>,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    let raw_wire =
        wire_cost::raw_residual_wire_len(residuals.len(), total_residual_bytes, raw_group_offsets);
    if let Some(deferred) = deferred_radix
        && let Some(emitted) = try_emit_deferred_radix_into(
            residuals,
            total_residual_bytes,
            raw_wire,
            deferred,
            None,
            builder,
        )?
    {
        return Ok(emitted);
    }
    emit_raw_into(residuals, total_residual_bytes, raw_group_offsets, builder)
}

/// MDL residual emitter across `Symbol`, deferred `SkeletonNibble16`/`Nibble16`/`Radix64`, and
/// `Raw`, streaming directly into `builder` with LIFO checkpoint rollback on loss.
#[expect(
    clippy::too_many_arguments,
    reason = "internal MDL residual emitter taking trained symbol, deferred radix, scratch, and builder"
)]
pub(in crate::block) fn emit_symbol_or_radix_or_raw_into<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    raw_group_offsets: bool,
    trained: (Arc<SymbolTable>, SymbolEncoder),
    deferred_radix: Option<DeferredRadix>,
    scratch: &mut EncodeScratch,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    let (symbol_table, encoder) = trained;
    let raw_wire =
        wire_cost::raw_residual_wire_len(residuals.len(), total_residual_bytes, raw_group_offsets);
    let cp = builder.checkpoint();
    let mut symbol_wire = None;
    // An empty or single-byte-only symbol table can never shrink raw bytes.
    if symbol_table.has_multi_byte_phrases() {
        if let Some(emitted_wire) = emit_symbol_sections_direct(
            &symbol_table,
            &encoder,
            residuals,
            raw_wire,
            scratch,
            builder,
        )? {
            symbol_wire = Some(emitted_wire);
        } else {
            builder.rollback(cp);
        }
    }

    let ceiling = symbol_wire.unwrap_or(raw_wire);
    assert!(ceiling <= raw_wire, "a kept Symbol beats Raw");
    if let Some(deferred) = deferred_radix
        && let Some(emitted) = try_emit_deferred_radix_into(
            residuals,
            total_residual_bytes,
            ceiling,
            deferred,
            symbol_wire.is_some().then_some(cp),
            builder,
        )?
    {
        return Ok(emitted);
    }

    if symbol_wire.is_some() {
        return Ok(EmittedResidual {
            mode: ResidualMode::Symbol,
            has_exceptions: false,
            all_ascii: symbol_table.is_ascii(),
        });
    }
    emit_raw_into(residuals, total_residual_bytes, raw_group_offsets, builder)
}

/// Stream raw literal residuals directly into `SLOT_RESIDUALS` in `builder`, fusing `all_ascii`.
///
/// When `total_residual_bytes == 0` (e.g., every non-empty row matched `const_prefix` exactly),
/// `SLOT_RESIDUALS` is omitted (`ResidualMode::Raw` with 0-byte payload). When `raw_group_offsets`
/// is true (`const_prefix` combined with NULL or valid-empty rows), prefixes `[7] RESIDUALS` with
/// `[group_offsets: [u32 LE; ceil(num_rows / 64)]]`.
pub(in crate::block) fn emit_raw_into<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    raw_group_offsets: bool,
    builder: &mut WireBlockBuilder<'_>,
) -> Result<EmittedResidual, FrseError> {
    if total_residual_bytes == 0 {
        return Ok(EmittedResidual {
            mode: ResidualMode::Raw,
            has_exceptions: false,
            all_ascii: true,
        });
    }
    let res_start = builder.begin_section(SLOT_RESIDUALS);
    let mut all_ascii = true;
    let buf = builder.buf_mut();
    if raw_group_offsets {
        let row_count = residuals.len();
        let group_count = row_count.div_ceil(PACKED_GROUP_SIZE);
        let dir_bytes = group_count * size_of::<u32>();
        buf.reserve(dir_bytes + total_residual_bytes);
        buf.resize(res_start + dir_bytes, 0);
        let mut data_written = 0usize;
        for group_index in 0..group_count {
            let off_pos = res_start + group_index * size_of::<u32>();
            buf[off_pos..off_pos + size_of::<u32>()]
                .copy_from_slice(&narrow::<u32, _>(data_written).to_le_bytes());
            let start = group_index * PACKED_GROUP_SIZE;
            let end = (start + PACKED_GROUP_SIZE).min(row_count);
            for row_index in start..end {
                if let Some(row) = residuals.row_opt(row_index) {
                    if all_ascii && !row.is_ascii() {
                        all_ascii = false;
                    }
                    buf.extend_from_slice(row);
                    data_written += row.len();
                }
            }
        }
        assert_eq!(
            data_written, total_residual_bytes,
            "Raw with group_offsets keeps every byte"
        );
    } else {
        buf.reserve(total_residual_bytes);
        for row_index in 0..residuals.len() {
            if let Some(row) = residuals.row_opt(row_index) {
                if all_ascii && !row.is_ascii() {
                    all_ascii = false;
                }
                buf.extend_from_slice(row);
            }
        }
        assert_eq!(
            buf.len() - res_start,
            total_residual_bytes,
            "Raw keeps every byte"
        );
    }
    builder.finish_section(SLOT_RESIDUALS, res_start)?;
    Ok(EmittedResidual {
        mode: ResidualMode::Raw,
        has_exceptions: false,
        all_ascii,
    })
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
        let reserved_hdr = crate::block::layout::header_and_dir_bytes(4);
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
        let stats = radix_entropy_stats(&sample, alphabet.inverse());
        assert!(
            stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN),
            "uniform hex entropy {:.3} should pass >= {NIBBLE16_ENTROPY_BPC_MIN}",
            stats.entropy_bpc
        );
        let mut wire = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
        assert!(matches!(
            emit_fast_residual_into(&src, Some(&sample), total_raw, false, &mut builder)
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
        let stats = radix_entropy_stats(&sample, alphabet.inverse());
        assert!(
            !stats.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN),
            "base-10 decimal entropy {:.3} should be < {NIBBLE16_ENTROPY_BPC_MIN}",
            stats.entropy_bpc
        );
        let mut wire = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
        assert!(matches!(
            emit_fast_residual_into(&src, Some(&sample), total_raw, false, &mut builder)
                .expect("emit"),
            FastResidual::Deferred(Some(DeferredRadix::Nibble16 { .. }))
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
        let stats = radix_entropy_stats(&sample, alphabet.inverse());
        assert!(
            stats.entropy_bpc < 1.0,
            "95%-zero hex bloom entropy {:.3} should be well below 1.0",
            stats.entropy_bpc
        );
        let mut wire = Vec::new();
        let mut builder = WireBlockBuilder::new_in(&mut wire, 128, 4);
        assert!(matches!(
            emit_fast_residual_into(&src, Some(&sample), total_raw, false, &mut builder)
                .expect("emit"),
            FastResidual::Deferred(Some(DeferredRadix::Nibble16 { .. }))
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
        let rand_st = radix_entropy_stats(&RadixSample::from_rows(&rand_refs), hex_alpha.inverse());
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
        let zp_st = radix_entropy_stats(&RadixSample::from_rows(&zp_refs), hex_alpha.inverse());
        assert!(zp_st.is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN));

        // 3. Repeating "0123456789abcdef" -> ~2.0 bpc, blocked.
        let rep_hex: Vec<&[u8]> = vec![b"0123456789abcdef0123456789abcdef"; 512];
        let rep_st = radix_entropy_stats(&RadixSample::from_rows(&rep_hex), hex_alpha.inverse());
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
        let tok_st = radix_entropy_stats(&RadixSample::from_rows(&tok_refs), hex_alpha.inverse());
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
        let b10_st = radix_entropy_stats(&RadixSample::from_rows(&b10_refs), b10_alpha.inverse());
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
        let b64_st = radix_entropy_stats(&RadixSample::from_rows(&b64_refs), b64_alpha.inverse());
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
                try_emit_radix64_into(&src, 16_384 * 3, 16_384 * 3, 0, cand, &mut builder)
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
        let (candidate, sizes) = prepare_radix4(&src, &sample, total_raw_bytes, usize::MAX, 0)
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
