//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`).
//! - Uncompressed literal fallback (`Raw`).

use std::sync::Arc;

use super::select::TrainedSymbol;
use crate::block::wire_cost;
use crate::block::{
    AnchorMode, PackedResidual, RadixResidual, ResidualData, ResidualMode, SkeletonResidual,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN, PforCounted,
    PforSizes, Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample, SkeletonTemplate,
    count_with_pfor_exceptions, discover_radix64_sample, encode_with_pfor_exceptions,
    radix_entropy_stats, radix64_beats_ceiling, refine_radix64_alphabet, skeleton_entropy_stats,
};
use crate::codecs::symbol::{EncodeScratch, SymbolTable};
use crate::config::{CodecConfig, RESIDUAL_PADDING_BYTES};
use crate::util::input::RowSource;
use crate::util::{narrow, shrink_if_oversized};

pub(in crate::block) fn select_symbol_table<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> TrainedSymbol {
    select_symbol_table_scaled(residuals, extra, 0, config, scratch)
}

pub(super) fn select_symbol_table_scaled<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    target_raw_bytes: usize,
    config: &CodecConfig,
    scratch: &mut EncodeScratch,
) -> TrainedSymbol {
    let (symbol_table, encoder) = SymbolTable::train_scaled_with_extra(
        residuals,
        extra,
        target_raw_bytes,
        config,
        None,
        scratch,
    );
    (symbol_table, Box::new(encoder))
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

/// Discover a viable `Radix4` candidate (`SkeletonNibble16` or `Nibble16`), enforce the exact
/// algebraic `Nibble16` floor, and build its [`PforSizes`], shared by [`encode_fast_residual`]
/// and [`count_radix4_wire`].
fn prepare_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
) -> Option<(Radix4Candidate, PforSizes, usize)> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    let group_offsets = wire_cost::group_offsets_wire_len(rows.len());
    let (sizes, max_saving) = match &candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            (
                PforSizes {
                    total_raw_bytes: narrow(total_raw_bytes),
                    payload_estimate: narrow(valid_count * per_row),
                    meta_bytes: narrow(Alphabet16::WIRE_LEN + skeleton.wire_len() + group_offsets),
                    ceiling_bytes: narrow(ceiling_bytes),
                },
                0,
            )
        }
        Radix4Candidate::Nibble16 { .. } => {
            let max_saving = exact_nibble16_saving(rows);
            let meta_bytes = Alphabet16::WIRE_LEN + group_offsets;
            let min_payload = total_raw_bytes - max_saving;
            // Exact algebraic viability: `sum(L / 2) > Alphabet16::WIRE_LEN + 4 * G` against raw
            // (and `min_payload + meta_bytes < ceiling_bytes` against any tighter ceiling).
            if max_saving <= Alphabet16::WIRE_LEN || min_payload + meta_bytes >= ceiling_bytes {
                return None;
            }
            (
                PforSizes {
                    total_raw_bytes: narrow(total_raw_bytes),
                    payload_estimate: narrow(min_payload),
                    meta_bytes: narrow(meta_bytes),
                    ceiling_bytes: narrow(ceiling_bytes),
                },
                max_saving,
            )
        }
    };
    Some((candidate, sizes, max_saving))
}

/// Encode `rows` as uniform `Nibble16` with a pre-discovered [`Alphabet16`] alphabet.
fn encode_nibble16_with_alphabet<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: Box<Alphabet16>,
    all_fit: bool,
) -> Option<ResidualData> {
    let RadixEncoded {
        group_offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))?;
    if all_fit {
        assert!(
            exceptions.is_none(),
            "an exact full-block Nibble16 alphabet covers every valid row with no exceptions"
        );
    }
    Some(ResidualData::Radix(RadixResidual::Nibble16(
        PackedResidual {
            alphabet,
            group_offsets,
            payload,
            exceptions,
        },
    )))
}

/// Exact zero-allocation wire-byte check determining whether `Nibble16` with `alphabet` fits
/// within the PFOR exception budget and strictly beats `sizes.ceiling_bytes`.
fn nibble16_beats_ceiling<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: &Alphabet16,
) -> bool {
    count_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))
        .is_some()
}

/// Exact zero-allocation wire-byte check determining whether `SkeletonNibble16` fits within the
/// PFOR exception budget and strictly beats `sizes.ceiling_bytes`.
fn skeleton_beats_ceiling<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: &Alphabet16,
    skeleton: &SkeletonTemplate,
) -> bool {
    count_with_pfor_exceptions(rows, sizes, |row, sink| {
        skeleton.try_encode_row(row, alphabet, sink)
    })
    .is_some()
}

/// Encode `rows` as `SkeletonNibble16` with a pre-discovered alphabet and skeleton template.
fn encode_skeleton_nibble16<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: Box<Alphabet16>,
    skeleton: Box<SkeletonTemplate>,
) -> Option<ResidualData> {
    let RadixEncoded {
        group_offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(rows, sizes, |row, sink| {
        skeleton.try_encode_row(row, &alphabet, sink)
    })?;
    Some(ResidualData::Radix(RadixResidual::SkeletonNibble16(
        SkeletonResidual {
            alphabet,
            skeleton,
            group_offsets,
            payload,
            exceptions,
        },
    )))
}

/// Count-only counterpart of [`encode_fast_residual`] for MDL sample estimation (zero payload
/// allocation, sharing the exact same PFOR budget, algebraic floor, and Shannon bigram gate).
pub(super) fn count_radix4_wire<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<(RadixWireCount, bool)> {
    let (candidate, sizes, _) = prepare_radix4(
        rows,
        sample,
        total_raw_bytes,
        total_raw_bytes + wire_cost::group_offsets_wire_len(rows.len()),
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
    ) = match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            let high_entropy = skeleton_entropy_stats(sample, &skeleton, &alphabet)
                .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN);
            let counted = count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                skeleton.try_encode_row(row, &alphabet, sink)
            })?;
            (counted, high_entropy)
        }
        Radix4Candidate::Nibble16 { alphabet, .. } => {
            let high_entropy = radix_entropy_stats(sample, alphabet.inverse())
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
    ))
}

/// Check the exact zero-false-negative Radix64 algebraic floor (`sum(L / 4)`) against
/// `ceiling_bytes`, refine `candidate` over `rows`, and build [`PforSizes`].
fn prepare_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<(Box<Alphabet64>, PforSizes)> {
    let max_saving = exact_radix64_saving(rows);
    let min_payload = total_raw_bytes - max_saving;
    let meta_bytes = Alphabet64::WIRE_LEN + wire_cost::group_offsets_wire_len(rows.len());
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

/// Encode `rows` as uniform `Radix64` with a pre-refined [`Alphabet64`] alphabet.
fn encode_radix64_with_alphabet<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: Box<Alphabet64>,
) -> Option<ResidualData> {
    let RadixEncoded {
        group_offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))?;
    Some(ResidualData::Radix(RadixResidual::Radix64(
        PackedResidual {
            alphabet,
            group_offsets,
            payload,
            exceptions,
        },
    )))
}

/// Encode `rows` as uniform `Radix64` (with optional PFOR sparse exceptions) when total wire
/// bytes (`payload + 64B alphabet + exceptions`) strictly beat `ceiling_bytes`.
pub(super) fn try_encode_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<ResidualData> {
    assert!(
        total_raw_bytes <= ceiling_bytes,
        "callers pass a ceiling at least as large as total_raw_bytes"
    );
    let (alphabet, sizes) = prepare_radix64(rows, total_raw_bytes, ceiling_bytes, candidate)?;
    encode_radix64_with_alphabet(rows, &sizes, alphabet)
}

/// Count-only counterpart of [`try_encode_radix64`] for MDL sample estimation (zero payload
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

/// A radix candidate deferred from [`encode_fast_residual`] to compete against `Symbol` by exact
/// wire size in [`encode_symbol_or_radix64_or_raw`].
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
        max_saving: u64,
        sizes: PforSizes,
    },
    /// Low-entropy `Radix64` that may lose to `Symbol`.
    Radix64(Radix64Candidate),
}

/// [`encode_fast_residual`] result.
pub(in crate::block) enum FastResidual {
    /// Residuals encoded without symbol training (`Empty`, `SkeletonNibble16`, high-entropy
    /// `Nibble16`, or high-entropy `Radix64`).
    Encoded(ResidualData),
    /// Residuals still to encode, with a deferred radix candidate to weigh against `Symbol`.
    Deferred(Option<DeferredRadix>),
}

/// Encode `residuals` right away when they are empty, fit `SkeletonNibble16`, or are high-entropy
/// `Nibble16` / `Radix64` tokens; otherwise defer to `Symbol` training. Reuses `sample` when
/// provided, or samples `residuals` on demand.
pub(in crate::block) fn encode_fast_residual<'a, R: RowSource<'a>>(
    residuals: &R,
    sample: Option<&RadixSample<'_>>,
    total_residual_bytes: usize,
    framing: ResidualFraming,
) -> FastResidual {
    if total_residual_bytes == 0 {
        return FastResidual::Encoded(ResidualData::Empty);
    }
    let raw_wire = wire_cost::raw_residual_wire_len(
        framing.anchor_mode(),
        residuals.len(),
        total_residual_bytes,
    );
    let owned_sample;
    let sample = match sample {
        Some(sample) => sample,
        None => {
            owned_sample = RadixSample::from_source(residuals);
            &owned_sample
        }
    };
    if let Some((candidate, sizes, max_saving)) =
        prepare_radix4(residuals, sample, total_residual_bytes, raw_wire)
    {
        match candidate {
            Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
                if skeleton_entropy_stats(sample, &skeleton, &alphabet)
                    .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN)
                {
                    if let Some(radix4_residuals) =
                        encode_skeleton_nibble16(residuals, &sizes, alphabet, skeleton)
                    {
                        return FastResidual::Encoded(radix4_residuals);
                    }
                } else {
                    return FastResidual::Deferred(Some(DeferredRadix::SkeletonNibble16 {
                        alphabet,
                        skeleton,
                        sizes,
                    }));
                }
            }
            Radix4Candidate::Nibble16 { alphabet, all_fit } => {
                if radix_entropy_stats(sample, alphabet.inverse())
                    .is_high_entropy(NIBBLE16_ENTROPY_BIGRAMS_MIN, NIBBLE16_ENTROPY_BPC_MIN)
                {
                    if let Some(radix4_residuals) =
                        encode_nibble16_with_alphabet(residuals, &sizes, alphabet, all_fit)
                    {
                        return FastResidual::Encoded(radix4_residuals);
                    }
                } else {
                    return FastResidual::Deferred(Some(DeferredRadix::Nibble16 {
                        alphabet,
                        all_fit,
                        max_saving: narrow(max_saving),
                        sizes,
                    }));
                }
            }
        }
    }
    let Some(candidate) = discover_radix64_sample(sample) else {
        return FastResidual::Deferred(None);
    };
    if !candidate.high_entropy {
        return FastResidual::Deferred(Some(DeferredRadix::Radix64(candidate)));
    }
    match try_encode_radix64(residuals, total_residual_bytes, raw_wire, candidate) {
        Some(radix64_residuals) => FastResidual::Encoded(radix64_residuals),
        None => FastResidual::Deferred(None),
    }
}

/// How residuals relate to their rows, which decides whether `Raw` residuals store offsets.
#[derive(Clone, Copy)]
pub(in crate::block) enum ResidualFraming {
    /// Each residual is its whole row (`Direct`: `Raw` reuses `row_out_offsets`).
    Direct,
    /// Residuals follow a `Stride8Prefix` anchor (`Raw` computes group spans from `row_lens - prefix_lens`).
    Stride8Prefix,
    /// Residuals follow a `PrefixDictionary` anchor (`Raw` stores `4 * G` group offsets).
    PrefixDictionary,
}

impl ResidualFraming {
    #[inline]
    pub(crate) const fn anchor_mode(self) -> AnchorMode {
        match self {
            Self::Direct => AnchorMode::Direct,
            Self::Stride8Prefix => AnchorMode::Stride8Prefix,
            Self::PrefixDictionary => AnchorMode::PrefixDictionary,
        }
    }
}

/// Try a deferred `Nibble16` or `Radix64` candidate against `ceiling` (the best `Symbol` wire
/// size, or `raw_wire` when `best_symbol` is `None`), dropping `best_symbol` before
/// allocating the winning radix buffers so both payloads are never live simultaneously.
fn try_encode_deferred_radix<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    ceiling: usize,
    deferred_radix: DeferredRadix,
    best_symbol: &mut Option<(usize, ResidualData)>,
) -> Option<ResidualData> {
    match deferred_radix {
        DeferredRadix::SkeletonNibble16 {
            alphabet,
            skeleton,
            mut sizes,
        } => {
            let meta_bytes = Alphabet16::WIRE_LEN
                + skeleton.wire_len()
                + wire_cost::group_offsets_wire_len(residuals.len());
            if meta_bytes >= ceiling {
                return None;
            }
            sizes.meta_bytes = narrow(meta_bytes);
            sizes.ceiling_bytes = narrow(ceiling);
            if best_symbol.is_none() {
                return encode_skeleton_nibble16(residuals, &sizes, alphabet, skeleton);
            }
            if skeleton_beats_ceiling(residuals, &sizes, &alphabet, &skeleton) {
                *best_symbol = None;
                return Some(
                    encode_skeleton_nibble16(residuals, &sizes, alphabet, skeleton).expect(
                        "skeleton_beats_ceiling computes the exact size encode_with_pfor_exceptions checks",
                    ),
                );
            }
            None
        }
        DeferredRadix::Nibble16 {
            alphabet,
            all_fit,
            max_saving,
            mut sizes,
        } => {
            let meta_bytes =
                Alphabet16::WIRE_LEN + wire_cost::group_offsets_wire_len(residuals.len());
            let min_payload = total_residual_bytes - crate::util::u64_to_usize(max_saving);
            if min_payload + meta_bytes >= ceiling {
                return None;
            }
            sizes.meta_bytes = narrow(meta_bytes);
            sizes.ceiling_bytes = narrow(ceiling);
            if best_symbol.is_none() {
                return encode_nibble16_with_alphabet(residuals, &sizes, alphabet, all_fit);
            }
            if nibble16_beats_ceiling(residuals, &sizes, &alphabet) {
                *best_symbol = None;
                return Some(
                    encode_nibble16_with_alphabet(residuals, &sizes, alphabet, all_fit).expect(
                        "nibble16_beats_ceiling computes the exact size encode_with_pfor_exceptions checks",
                    ),
                );
            }
            None
        }
        DeferredRadix::Radix64(candidate) => {
            let (alphabet, sizes) =
                prepare_radix64(residuals, total_residual_bytes, ceiling, candidate)?;
            if best_symbol.is_none() {
                return encode_radix64_with_alphabet(residuals, &sizes, alphabet);
            }
            if radix64_beats_ceiling(residuals, &sizes, &alphabet) {
                *best_symbol = None;
                return Some(encode_radix64_with_alphabet(residuals, &sizes, alphabet).expect(
                    "radix64_beats_ceiling computes the exact size encode_with_pfor_exceptions checks",
                ));
            }
            None
        }
    }
}

/// MDL residual selector across `Symbol` (with `trained`, whose table costs
/// `trained.0.wire_len()` on the wire), deferred `Nibble16` / `Radix64`, and `Raw`.
pub(in crate::block) fn encode_symbol_or_radix64_or_raw<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    trained: &TrainedSymbol,
    deferred_radix: Option<DeferredRadix>,
    framing: ResidualFraming,
    scratch: &mut EncodeScratch,
) -> ResidualData {
    let (symbol_table, encoder) = trained;
    let raw_wire = wire_cost::raw_residual_wire_len(
        framing.anchor_mode(),
        residuals.len(),
        total_residual_bytes,
    );
    let mut best_symbol: Option<(usize, ResidualData)> = None;
    // An empty or single-byte-only symbol table can never shrink raw bytes.
    if symbol_table.has_multi_byte_phrases() {
        let mut token_offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_residual_bytes / 2 + 64);
        encoder.encode_rows_uniform(
            residuals,
            scratch.short2_mut(),
            &mut token_offsets,
            &mut payload,
        );
        let offsets_wire = wire_cost::indexed_packed_u32_lens_wire_len(&token_offsets);
        let symbol_wire = wire_cost::symbol_residual_total_wire_len(
            symbol_table.wire_len(),
            payload.len(),
            offsets_wire,
        );
        if symbol_wire < raw_wire {
            payload.resize(payload.len() + RESIDUAL_PADDING_BYTES, 0);
            shrink_if_oversized(&mut payload);
            best_symbol = Some((
                symbol_wire,
                ResidualData::Symbol {
                    symbol_table: Arc::clone(symbol_table),
                    token_offsets,
                    payload,
                },
            ));
        }
    }

    let ceiling = best_symbol
        .as_ref()
        .map_or(raw_wire, |(symbol_wire, _)| *symbol_wire);
    assert!(ceiling <= raw_wire, "a kept Symbol beats Raw");
    if let Some(deferred) = deferred_radix
        && let Some(radix) = try_encode_deferred_radix(
            residuals,
            total_residual_bytes,
            ceiling,
            deferred,
            &mut best_symbol,
        )
    {
        return radix;
    }

    if let Some((_, symbol_residuals)) = best_symbol {
        return symbol_residuals;
    }
    encode_raw_residuals(residuals, total_residual_bytes, framing)
}

pub(super) fn encode_raw_residuals<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    framing: ResidualFraming,
) -> ResidualData {
    let mut payload = Vec::with_capacity(total_residual_bytes + RESIDUAL_PADDING_BYTES);
    let byte_offsets = match framing {
        ResidualFraming::Direct | ResidualFraming::Stride8Prefix => {
            for row_index in 0..residuals.len() {
                if let Some(row) = residuals.row_opt(row_index) {
                    payload.extend_from_slice(row);
                }
            }
            None
        }
        ResidualFraming::PrefixDictionary => {
            let mut row_offsets = Vec::with_capacity(residuals.len() + 1);
            for row_index in 0..residuals.len() {
                row_offsets.push(narrow(payload.len()));
                if let Some(row) = residuals.row_opt(row_index) {
                    payload.extend_from_slice(row);
                }
            }
            row_offsets.push(narrow(payload.len()));
            Some(row_offsets)
        }
    };
    assert_eq!(payload.len(), total_residual_bytes, "Raw keeps every byte");
    payload.resize(payload.len() + RESIDUAL_PADDING_BYTES, 0);
    ResidualData::Raw {
        byte_offsets,
        payload,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::radix::RadixExceptions;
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
            let encoded = encode_radix64_with_alphabet(&source, &sizes, Box::new(alphabet.clone()));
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
        let exact_wire =
            match encode_radix64_with_alphabet(&src, &probe, Box::new(alphabet.clone())) {
                Some(ResidualData::Radix(RadixResidual::Radix64(p))) => {
                    (p.payload.len() - RESIDUAL_PADDING_BYTES)
                        + p.exceptions.as_deref().map_or(0, RadixExceptions::wire_len)
                        + Alphabet64::WIRE_LEN
                }
                _ => panic!("expected Radix64"),
            };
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
        assert!(matches!(
            encode_fast_residual(&src, Some(&sample), total_raw, ResidualFraming::Direct),
            FastResidual::Encoded(ResidualData::Radix(RadixResidual::Nibble16(_)))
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
        assert!(matches!(
            encode_fast_residual(&src, Some(&sample), total_raw, ResidualFraming::Direct),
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
        assert!(matches!(
            encode_fast_residual(&src, Some(&sample), total_raw, ResidualFraming::Direct),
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
            assert!(
                try_encode_radix64(&src, 16_384 * 3, 16_384 * 3, cand).is_none(),
                "3B_base64_16k must be rejected by exact sum(L/4) floor"
            );
        }
        let b64_3_buf = crate::FrseCodec::default()
            .encode(&b64_3_refs)
            .expect("encode 3B base64");
        assert_ne!(b64_3_buf.as_page().residual_mode(), ResidualMode::Radix64);
        assert_roundtrip(&b64_3_refs, b64_3_buf.as_bytes());
    }
}
