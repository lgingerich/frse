//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`).
//! - Uncompressed literal fallback (`Raw`).

use std::sync::Arc;

use super::select::TrainedSymbol;
use crate::block::wire_cost;
use crate::block::{AnchorMode, PackedResidual, RadixResidual, ResidualData, SkeletonResidual};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, PforCounted, PforSizes, Radix4Candidate, Radix64Candidate,
    RadixEncoded, RadixSample, count_with_pfor_exceptions, discover_radix64_sample,
    encode_with_pfor_exceptions, radix64_beats_ceiling, refine_radix64_alphabet,
};
use crate::codecs::symbol::{SymbolEncoder, SymbolTable};
use crate::config::{CodecConfig, RESIDUAL_PADDING_BYTES};
use crate::util::input::RowSource;
use crate::util::{narrow, shrink_if_oversized};

/// Selected symbol dictionary & encoder (freshly trained per-block dictionary).
pub(in crate::block) enum SymbolChoice {
    Trained(Arc<SymbolTable>, Box<SymbolEncoder>),
}

impl SymbolChoice {
    #[inline]
    pub(in crate::block) fn symbol_table(&self) -> &SymbolTable {
        match self {
            Self::Trained(symbol_table, _) => symbol_table,
        }
    }

    #[inline]
    pub(super) fn symbol_table_arc(&self) -> Arc<SymbolTable> {
        match self {
            Self::Trained(symbol_table, _) => Arc::clone(symbol_table),
        }
    }

    #[inline]
    pub(in crate::block) fn encoder(&self) -> &SymbolEncoder {
        match self {
            Self::Trained(_, encoder) => encoder,
        }
    }

    #[inline]
    pub(super) fn wire_overhead(&self) -> usize {
        match self {
            Self::Trained(symbol_table, _) => symbol_table.wire_len(),
        }
    }

    #[inline]
    pub(super) fn into_trained(self) -> Option<TrainedSymbol> {
        match self {
            Self::Trained(symbol_table, encoder) => Some((symbol_table, encoder)),
        }
    }
}

pub(in crate::block) fn select_symbol_table<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    config: &CodecConfig,
) -> SymbolChoice {
    select_symbol_table_scaled(residuals, extra, 0, config)
}

pub(super) fn select_symbol_table_scaled<'a, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    target_raw_bytes: usize,
    config: &CodecConfig,
) -> SymbolChoice {
    let (symbol_table, encoder) =
        SymbolTable::train_scaled_with_extra(residuals, extra, target_raw_bytes, config, None);
    SymbolChoice::Trained(symbol_table, Box::new(encoder))
}

/// Exact wire-byte components of a count-only radix sizing probe (no payload allocation).
#[derive(Clone, Copy)]
pub(super) struct RadixWireCount {
    pub(super) meta_bytes: u32,
    pub(super) payload_bytes: u64,
    pub(super) exception_wire_bytes: u64,
}

/// Count valid non-empty rows when `discover` did not already perform an exact full-block scan.
fn resolve_nibble16_nonempty_count<'a, R: RowSource<'a>>(rows: &R, known: Option<u32>) -> usize {
    if let Some(count) = known {
        return count as usize;
    }
    let mut nonempty_count = 0usize;
    for row_index in 0..rows.len() {
        if let Some(row) = rows.row_opt(row_index)
            && !row.is_empty()
        {
            nonempty_count += 1;
        }
    }
    nonempty_count
}

/// Discover a viable `Radix4` candidate (`SkeletonNibble16` or `Nibble16`), enforce the Nibble16
/// length guard, and build its [`PforSizes`], shared by [`try_encode_radix4`] and
/// [`count_radix4_wire`].
fn prepare_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
) -> Option<(Radix4Candidate, PforSizes)> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    let group_offsets = wire_cost::group_offsets_wire_len(rows.len());
    let sizes = match &candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            PforSizes {
                total_raw_bytes: narrow(total_raw_bytes),
                payload_estimate: narrow(valid_count * per_row),
                meta_bytes: narrow(Alphabet16::WIRE_LEN + skeleton.wire_len() + group_offsets),
                ceiling_bytes: narrow(ceiling_bytes),
            }
        }
        Radix4Candidate::Nibble16 { nonempty_count, .. } => {
            let nonempty_count = resolve_nibble16_nonempty_count(rows, *nonempty_count);
            if nonempty_count == 0 || total_raw_bytes < nonempty_count * 6 {
                return None;
            }
            PforSizes {
                total_raw_bytes: narrow(total_raw_bytes),
                payload_estimate: narrow(total_raw_bytes / 2),
                meta_bytes: narrow(Alphabet16::WIRE_LEN + group_offsets),
                ceiling_bytes: narrow(ceiling_bytes),
            }
        }
    };
    Some((candidate, sizes))
}

/// Minimum per-character Shannon entropy (bits/char) for `Nibble16` (fixed 4.0 bits/char) to
/// take the unconditional fast-path without competing against `Symbol`.
///
/// Below this threshold (e.g., base-10 decimals at `log2(10) ≈ 3.32` bits/char or skewed hex
/// bloom filters at `~0.35` bits/char), `Symbol` phrase coding can beat 4.0 bits/char, so
/// `Nibble16` is deferred and compared against `Symbol` by exact wire size.
const NIBBLE16_FAST_PATH_ENTROPY_MIN: f64 = 3.65;

/// Exact per-character Shannon entropy `H = -Σ (c_i / N) * log2(c_i / N)` (bits/char) over the
/// `<= 16`-symbol alphabet on `sample.rows`.
fn nibble16_sample_entropy(sample: &RadixSample<'_>, alphabet: &Alphabet16) -> f64 {
    let inverse = alphabet.inverse();
    let mut counts = [0u64; 16];
    let mut total = 0u64;
    for &row in &sample.rows {
        for &byte in row {
            let digit = inverse[usize::from(byte)];
            if digit < 16 {
                counts[usize::from(digit)] += 1;
                total += 1;
            }
        }
    }
    if total == 0 {
        return 0.0;
    }
    let inv_total = 1.0 / (total as f64);
    let mut entropy = 0.0f64;
    for &count in &counts {
        if count > 0 {
            let p = (count as f64) * inv_total;
            entropy -= p * p.log2();
        }
    }
    entropy
}

/// Encode `rows` as uniform `Nibble16` with a pre-discovered [`Alphabet16`] alphabet.
fn encode_nibble16_with_alphabet<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: Box<Alphabet16>,
    all_fit: bool,
) -> Option<ResidualData> {
    let RadixEncoded {
        byte_offsets,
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
            byte_offsets,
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

/// Encode `rows` as `SkeletonNibble16` with a pre-discovered alphabet and skeleton template.
fn encode_skeleton_nibble16<'a, R: RowSource<'a>>(
    rows: &R,
    sizes: &PforSizes,
    alphabet: Box<Alphabet16>,
    skeleton: Box<crate::codecs::radix::SkeletonTemplate>,
) -> Option<ResidualData> {
    let RadixEncoded {
        byte_offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(rows, sizes, |row, sink| {
        skeleton.try_encode_row(row, &alphabet, sink)
    })?;
    Some(ResidualData::Radix(RadixResidual::SkeletonNibble16(
        SkeletonResidual {
            alphabet,
            skeleton,
            byte_offsets,
            payload,
            exceptions,
        },
    )))
}

/// Count-only counterpart of [`try_encode_radix4`] for MDL sample estimation (zero payload
/// allocation, sharing the exact same PFOR budget and wire-length logic).
/// Count the wire bytes of `Radix4` (`SkeletonNibble16` or `Nibble16`) on `rows` without
/// allocating the payload, returning `(wire_count, high_entropy)` where `high_entropy` is true when
/// `Radix4` takes the unconditional fast-path without competing against `Symbol`.
pub(super) fn count_radix4_wire<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<(RadixWireCount, bool)> {
    let (candidate, sizes) = prepare_radix4(
        rows,
        sample,
        total_raw_bytes,
        total_raw_bytes + wire_cost::group_offsets_wire_len(rows.len()),
    )?;
    let fixed_meta = match &candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => {
            Alphabet16::WIRE_LEN + skeleton.wire_len()
        }
        Radix4Candidate::Nibble16 { .. } => Alphabet16::WIRE_LEN,
    };
    let (
        PforCounted {
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    ) = match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => (
            count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                skeleton.try_encode_row(row, &alphabet, sink)
            })?,
            true,
        ),
        Radix4Candidate::Nibble16 { alphabet, .. } => {
            let high_entropy =
                nibble16_sample_entropy(sample, &alphabet) >= NIBBLE16_FAST_PATH_ENTROPY_MIN;
            let counted = count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                alphabet.try_encode_row(row, sink)
            })?;
            (counted, high_entropy)
        }
    };
    Some((
        RadixWireCount {
            meta_bytes: narrow(fixed_meta),
            payload_bytes,
            exception_wire_bytes,
        },
        high_entropy,
    ))
}

/// Check the exact zero-false-negative Radix64 wire floor against `ceiling_bytes`, refine
/// `candidate` over `rows`, and build [`PforSizes`].
fn prepare_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<(Box<Alphabet64>, PforSizes)> {
    let meta_bytes = Alphabet64::WIRE_LEN + wire_cost::group_offsets_wire_len(rows.len());
    // Exact zero-false-negative lower bound: `sum(ceil(6L_i/8)) >= floor(6 * sum(L_i) / 8)`.
    if (total_raw_bytes * 6) / 8 + meta_bytes >= ceiling_bytes {
        return None;
    }
    let alphabet = refine_radix64_alphabet(candidate, rows);
    let sizes = PforSizes {
        total_raw_bytes: narrow(total_raw_bytes),
        payload_estimate: narrow((total_raw_bytes * 6).div_ceil(8)),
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
        byte_offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(rows, sizes, |row, sink| alphabet.try_encode_row(row, sink))?;
    Some(ResidualData::Radix(RadixResidual::Radix64(
        PackedResidual {
            alphabet,
            byte_offsets,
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
        meta_bytes: narrow(Alphabet64::WIRE_LEN),
        payload_bytes,
        exception_wire_bytes,
    })
}

/// A radix candidate deferred from [`encode_fast_residual`] to compete against `Symbol` by exact
/// wire size in [`encode_symbol_or_radix64_or_raw`].
pub(in crate::block) enum DeferredRadix {
    /// Low-entropy `Nibble16` (`H < NIBBLE16_FAST_PATH_ENTROPY_MIN`) that may lose to `Symbol`.
    Nibble16 {
        alphabet: Box<Alphabet16>,
        all_fit: bool,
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
    if let Some((candidate, sizes)) =
        prepare_radix4(residuals, sample, total_residual_bytes, raw_wire)
    {
        match candidate {
            Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
                if let Some(radix4_residuals) =
                    encode_skeleton_nibble16(residuals, &sizes, alphabet, skeleton)
                {
                    return FastResidual::Encoded(radix4_residuals);
                }
            }
            Radix4Candidate::Nibble16 {
                alphabet, all_fit, ..
            } => {
                if nibble16_sample_entropy(sample, &alphabet) >= NIBBLE16_FAST_PATH_ENTROPY_MIN {
                    if let Some(radix4_residuals) =
                        encode_nibble16_with_alphabet(residuals, &sizes, alphabet, all_fit)
                    {
                        return FastResidual::Encoded(radix4_residuals);
                    }
                } else {
                    return FastResidual::Deferred(Some(DeferredRadix::Nibble16 {
                        alphabet,
                        all_fit,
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
        DeferredRadix::Nibble16 {
            alphabet,
            all_fit,
            mut sizes,
        } => {
            // Exact zero-false-negative lower bound on Nibble16 wire cost: every covered row of
            // length L packs to `ceil(L/2) >= L/2` bytes, every exception stores raw
            // `L >= ceil(L/2)` bytes plus id/offset overhead, and
            // `sum(ceil(L_i/2)) >= floor(sum(L_i) / 2)`.
            let meta_bytes =
                Alphabet16::WIRE_LEN + wire_cost::group_offsets_wire_len(residuals.len());
            if (total_residual_bytes / 2) + meta_bytes >= ceiling {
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

/// MDL residual selector across `Symbol` (with `choice`, whose table costs
/// `choice.wire_overhead()` on the wire), deferred `Nibble16` / `Radix64`, and `Raw`.
pub(in crate::block) fn encode_symbol_or_radix64_or_raw<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    choice: &SymbolChoice,
    deferred_radix: Option<DeferredRadix>,
    framing: ResidualFraming,
) -> ResidualData {
    let raw_wire = wire_cost::raw_residual_wire_len(
        framing.anchor_mode(),
        residuals.len(),
        total_residual_bytes,
    );
    let mut best_symbol: Option<(usize, ResidualData)> = None;
    if !choice.encoder().is_empty() {
        let mut token_offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_residual_bytes / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(residuals, &mut token_offsets, &mut payload);
        let offsets_wire = wire_cost::indexed_packed_u32_lens_wire_len(&token_offsets);
        let symbol_wire = wire_cost::symbol_residual_total_wire_len(
            choice.wire_overhead(),
            payload.len(),
            offsets_wire,
        );
        if symbol_wire < raw_wire {
            payload.resize(payload.len() + RESIDUAL_PADDING_BYTES, 0);
            shrink_if_oversized(&mut payload);
            best_symbol = Some((
                symbol_wire,
                ResidualData::Symbol {
                    symbol_table: choice.symbol_table_arc(),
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
        let entropy = nibble16_sample_entropy(&sample, &alphabet);
        assert!(
            entropy >= NIBBLE16_FAST_PATH_ENTROPY_MIN,
            "uniform hex entropy {entropy:.3} should be >= {NIBBLE16_FAST_PATH_ENTROPY_MIN}"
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
        let entropy = nibble16_sample_entropy(&sample, &alphabet);
        assert!(
            entropy < NIBBLE16_FAST_PATH_ENTROPY_MIN,
            "base-10 decimal entropy {entropy:.3} should be < {NIBBLE16_FAST_PATH_ENTROPY_MIN}"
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
        let entropy = nibble16_sample_entropy(&sample, &alphabet);
        assert!(
            entropy < 1.0,
            "95%-zero hex bloom entropy {entropy:.3} should be well below 1.0"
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
}
