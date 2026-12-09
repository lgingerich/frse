//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`).
//! - Uncompressed literal fallback (`Raw`).

use std::sync::Arc;

use super::select::TrainedSymbol;
use super::{BlockContents, EncodeSettings, OwnedRowSource, SEED_FINGERPRINT_BYTES};
use super::{assert_framed_totals, collect_row_offsets};
use crate::block::{
    BlockData, FrseBlock, PackedResidual, RadixResidual, ResidualData, ResidualMode,
    SkeletonResidual,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, PforCounted, PforSizes, Radix4Candidate, Radix64Candidate,
    RadixEncoded, RadixSample, count_with_pfor_exceptions, discover_radix64_sample,
    encode_with_pfor_exceptions, radix64_beats_ceiling, refine_radix64_alphabet,
};
use crate::codecs::symbol::{
    SeedDictionary, SymbolEncoder, SymbolScratchSlot, SymbolTable, scan_present_bytes,
};
use crate::config::RESIDUAL_PADDING_BYTES;
use crate::util::input::RowSource;
use crate::util::wire::packed_u32_lens_wire_len;
use crate::util::{narrow, shrink_if_oversized};

/// Selected symbol dictionary & encoder (a borrowed external [`SeedDictionary`], a cached
/// [`ColumnEncoder`](super::ColumnEncoder) encoder whose table is still written inline, or a
/// freshly trained per-block dictionary).
pub(super) enum SymbolChoice<'s> {
    Seed(&'s SeedDictionary),
    Cached(&'s SymbolEncoder),
    Trained(Arc<SymbolTable>, Box<SymbolEncoder>),
}

impl<'s> SymbolChoice<'s> {
    #[inline]
    pub(super) fn symbol_table(&self) -> &SymbolTable {
        match self {
            Self::Seed(seed) => &seed.symbol_table,
            Self::Cached(encoder) => encoder.symbol_table(),
            Self::Trained(symbol_table, _) => symbol_table,
        }
    }

    #[inline]
    pub(super) fn symbol_table_arc(&self) -> Arc<SymbolTable> {
        match self {
            Self::Seed(seed) => Arc::clone(&seed.symbol_table),
            Self::Cached(encoder) => encoder.symbol_table_arc(),
            Self::Trained(symbol_table, _) => Arc::clone(symbol_table),
        }
    }

    #[inline]
    pub(super) fn encoder(&self) -> &SymbolEncoder {
        match self {
            Self::Seed(seed) => seed.encoder(),
            Self::Cached(encoder) => encoder,
            Self::Trained(_, encoder) => encoder,
        }
    }

    #[inline]
    pub(super) fn seed_fingerprint(&self) -> Option<u128> {
        match self {
            Self::Seed(seed) => Some(seed.fingerprint()),
            Self::Cached(_) | Self::Trained(_, _) => None,
        }
    }

    #[inline]
    pub(super) fn wire_overhead(&self) -> usize {
        match self {
            Self::Seed(_) => SEED_FINGERPRINT_BYTES,
            Self::Cached(encoder) => encoder.symbol_table().wire_len(),
            Self::Trained(symbol_table, _) => symbol_table.wire_len(),
        }
    }

    #[inline]
    pub(super) fn into_trained(self) -> Option<TrainedSymbol> {
        match self {
            Self::Seed(_) | Self::Cached(_) => None,
            Self::Trained(symbol_table, encoder) => Some((symbol_table, encoder)),
        }
    }
}

/// Stage 2 residual strategy passed to framed encoders.
pub(super) enum ResidualPlan {
    /// Run full Stage 2 selection (radix discovery, symbol training, and raw fallback), reusing
    /// a `SymbolTable` already trained during full-block MDL probing when present.
    Auto(Option<TrainedSymbol>),
    /// Skip radix discovery and encode directly with `Symbol` (falling back to `Raw` if `Symbol`
    /// does not beat `Raw`).
    Symbol,
    /// Skip radix discovery and symbol training, emitting `Raw` residuals directly.
    Raw,
}

impl ResidualPlan {
    #[inline]
    pub(super) const fn from_hint(mode: ResidualMode) -> Self {
        match mode {
            ResidualMode::Symbol => Self::Symbol,
            ResidualMode::Raw => Self::Raw,
            ResidualMode::Empty
            | ResidualMode::SkeletonNibble16
            | ResidualMode::Nibble16
            | ResidualMode::Radix64 => Self::Auto(None),
        }
    }
}

impl FrseBlock {
    pub(super) fn encode_direct<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sample: Option<&RadixSample<'_>>,
        settings: EncodeSettings<'_>,
        plan: ResidualPlan,
        mut scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        let finish = |source: R, residuals: ResidualData, seed_fp: Option<u128>| {
            Self::finish_direct(
                source,
                total_raw_bytes,
                settings.config.checksum(),
                row_out_offsets,
                residuals,
                seed_fp,
            )
        };
        if total_raw_bytes == 0 {
            return finish(rows, ResidualData::Empty, None);
        }
        let (trained_symbol, deferred_radix64) = match plan {
            ResidualPlan::Raw => {
                let raw = encode_raw_residuals(&rows, total_raw_bytes, ResidualFraming::Direct);
                return finish(rows, raw, None);
            }
            ResidualPlan::Symbol => (None, None),
            ResidualPlan::Auto(trained_symbol) => {
                let deferred = if settings.config.allow_radix() {
                    match encode_fast_residual(&rows, sample, total_raw_bytes) {
                        FastResidual::Encoded(residuals) => return finish(rows, residuals, None),
                        FastResidual::Deferred(candidate) => candidate,
                    }
                } else {
                    None
                };
                (trained_symbol, deferred)
            }
        };

        let choice = match trained_symbol {
            Some((symbol_table, encoder)) => SymbolChoice::Trained(symbol_table, encoder),
            None => {
                let empty: &[&[u8]] = &[];
                select_symbol_table(&rows, &empty, settings, scratch.as_deref_mut())
            }
        };
        let residual_data = encode_symbol_or_radix64_or_raw(
            &rows,
            total_raw_bytes,
            &choice,
            deferred_radix64,
            ResidualFraming::Direct,
            scratch,
        );
        let seed_fingerprint = if matches!(residual_data, ResidualData::Symbol { .. }) {
            choice.seed_fingerprint()
        } else {
            None
        };
        finish(rows, residual_data, seed_fingerprint)
    }

    pub(super) fn finish_direct<'a, R: OwnedRowSource<'a>>(
        rows: R,
        total_raw_bytes: usize,
        has_checksum: bool,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
        external_seed_fingerprint: Option<u128>,
    ) -> Self {
        assert_framed_totals(&row_out_offsets, rows.len(), total_raw_bytes);
        if total_raw_bytes == 0 {
            assert!(
                matches!(residuals, ResidualData::Empty),
                "a block with no bytes has no residual stream to code"
            );
        }
        if matches!(residuals, ResidualData::Empty) {
            assert_eq!(
                total_raw_bytes, 0,
                "Empty residuals decode to no bytes, so the block must hold none"
            );
        }
        if external_seed_fingerprint.is_some() {
            assert!(
                matches!(residuals, ResidualData::Symbol { .. }),
                "a Direct block references the seed only when its Symbol residuals use it"
            );
        }
        let symbol_table = match &residuals {
            ResidualData::Symbol { symbol_table, .. } => Some(Arc::clone(symbol_table)),
            _ => None,
        };
        Self::assemble(
            rows,
            has_checksum,
            BlockContents {
                total_raw_bytes: narrow(total_raw_bytes),
                symbol_table,
                external_seed_fingerprint,
                external_whole_dict_fingerprint: None,
                data: BlockData::Framed {
                    prefix: None,
                    row_out_offsets,
                    residuals,
                },
            },
        )
    }
}

pub(super) fn select_symbol_table<'a, 's, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    settings: EncodeSettings<'s>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> SymbolChoice<'s> {
    select_symbol_table_scaled(residuals, extra, 0, settings, scratch)
}

pub(super) fn select_symbol_table_scaled<'a, 's, R: RowSource<'a>, E: RowSource<'a>>(
    residuals: &R,
    extra: &E,
    target_raw_bytes: usize,
    settings: EncodeSettings<'s>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> SymbolChoice<'s> {
    let mut precomputed_scan = None;
    if let Some(seed_dictionary) = settings.seed {
        let encoder = seed_dictionary.encoder();
        if encoder.covers_all_possible_bytes() {
            return SymbolChoice::Seed(seed_dictionary);
        }
        let scan = scan_present_bytes(residuals, extra);
        if encoder.covers_byte_mask(scan.present()) {
            return SymbolChoice::Seed(seed_dictionary);
        }
        precomputed_scan = Some(scan);
    } else if let Some(cached) = settings.cached_symbol
        && !cached.is_empty()
    {
        if cached.covers_all_possible_bytes() {
            return SymbolChoice::Cached(cached);
        }
        let scan = scan_present_bytes(residuals, extra);
        if cached.covers_byte_mask(scan.present()) {
            return SymbolChoice::Cached(cached);
        }
        precomputed_scan = Some(scan);
    }
    let (symbol_table, encoder) = SymbolTable::train_scaled_with_extra(
        residuals,
        extra,
        target_raw_bytes,
        settings.config,
        precomputed_scan,
        scratch,
    );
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
) -> Option<(Radix4Candidate, PforSizes)> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    let sizes = match &candidate {
        Radix4Candidate::SkeletonNibble16 { skeleton, .. } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            PforSizes {
                total_raw_bytes: narrow(total_raw_bytes),
                payload_estimate: narrow(valid_count * per_row),
                meta_bytes: narrow(Alphabet16::WIRE_LEN + skeleton.wire_len()),
                ceiling_bytes: narrow(total_raw_bytes),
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
                meta_bytes: narrow(Alphabet16::WIRE_LEN),
                ceiling_bytes: narrow(total_raw_bytes),
            }
        }
    };
    Some((candidate, sizes))
}

/// Try uniform `SkeletonNibble16` or `Nibble16` encoding with optional PFOR sparse exceptions.
/// Returns `Some(ResidualData)` only when exceptions stay within budget (`<= 6.25%` valid rows
/// and `<= 10%` raw bytes) and total wire bytes strictly beat `Raw`.
pub(super) fn try_encode_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<ResidualData> {
    let (candidate, sizes) = prepare_radix4(rows, sample, total_raw_bytes)?;
    match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            let RadixEncoded {
                byte_offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(rows, &sizes, |row, sink| {
                skeleton.try_encode_row(row, &alphabet, sink)
            })?;
            let optional_offsets =
                (exceptions.is_some() || rows.has_nulls()).then_some(byte_offsets);
            Some(ResidualData::Radix(RadixResidual::SkeletonNibble16(
                SkeletonResidual {
                    alphabet,
                    skeleton,
                    byte_offsets: optional_offsets,
                    payload,
                    exceptions,
                },
            )))
        }
        Radix4Candidate::Nibble16 {
            alphabet, all_fit, ..
        } => {
            let RadixEncoded {
                byte_offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(rows, &sizes, |row, sink| {
                alphabet.try_encode_row(row, sink)
            })?;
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
    }
}

/// Count-only counterpart of [`try_encode_radix4`] for MDL sample estimation (zero payload
/// allocation, sharing the exact same PFOR budget and wire-length logic).
pub(super) fn count_radix4_wire<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<RadixWireCount> {
    let (candidate, sizes) = prepare_radix4(rows, sample, total_raw_bytes)?;
    let PforCounted {
        payload_bytes,
        exception_wire_bytes,
    } = match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                skeleton.try_encode_row(row, &alphabet, sink)
            })?
        }
        Radix4Candidate::Nibble16 { alphabet, .. } => {
            count_with_pfor_exceptions(rows, &sizes, |row, sink| {
                alphabet.try_encode_row(row, sink)
            })?
        }
    };
    Some(RadixWireCount {
        meta_bytes: narrow(sizes.meta_bytes),
        payload_bytes,
        exception_wire_bytes,
    })
}

/// Check the exact zero-false-negative Radix64 wire floor against `ceiling_bytes`, refine
/// `candidate` over `rows`, and build [`PforSizes`].
fn prepare_radix64<'a, R: RowSource<'a>>(
    rows: &R,
    total_raw_bytes: usize,
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<(Box<Alphabet64>, PforSizes)> {
    // Exact zero-false-negative lower bound: `sum(ceil(6L_i/8)) >= floor(6 * sum(L_i) / 8)`.
    if (total_raw_bytes * 6) / 8 + Alphabet64::WIRE_LEN >= ceiling_bytes {
        return None;
    }
    let alphabet = refine_radix64_alphabet(candidate, rows);
    let sizes = PforSizes {
        total_raw_bytes: narrow(total_raw_bytes),
        payload_estimate: narrow((total_raw_bytes * 6).div_ceil(8)),
        meta_bytes: narrow(Alphabet64::WIRE_LEN),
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
    let (alphabet, sizes) = prepare_radix64(rows, total_raw_bytes, ceiling_bytes, candidate)?;
    let PforCounted {
        payload_bytes,
        exception_wire_bytes,
    } = count_with_pfor_exceptions(rows, &sizes, |row, sink| alphabet.try_encode_row(row, sink))?;
    Some(RadixWireCount {
        meta_bytes: narrow(sizes.meta_bytes),
        payload_bytes,
        exception_wire_bytes,
    })
}

/// [`encode_fast_residual`] result.
pub(super) enum FastResidual {
    /// Residuals encoded without symbol training (`Empty`, `Radix4`, or high-entropy `Radix64`).
    Encoded(ResidualData),
    /// Residuals still to encode, with a `Radix64` candidate to weigh against `Symbol`.
    Deferred(Option<Radix64Candidate>),
}

/// Encode `residuals` right away when they are empty, fit `Radix4`, or are high-entropy
/// `Radix64` tokens; otherwise defer to `Symbol` training. Reuses `sample` when provided, or
/// samples `residuals` on demand.
pub(super) fn encode_fast_residual<'a, R: RowSource<'a>>(
    residuals: &R,
    sample: Option<&RadixSample<'_>>,
    total_residual_bytes: usize,
) -> FastResidual {
    if total_residual_bytes == 0 {
        return FastResidual::Encoded(ResidualData::Empty);
    }
    let owned_sample;
    let sample = match sample {
        Some(sample) => sample,
        None => {
            owned_sample = RadixSample::from_source(residuals);
            &owned_sample
        }
    };
    if let Some(radix4_residuals) = try_encode_radix4(residuals, sample, total_residual_bytes) {
        return FastResidual::Encoded(radix4_residuals);
    }
    let Some(candidate) = discover_radix64_sample(sample) else {
        return FastResidual::Deferred(None);
    };
    if !candidate.high_entropy {
        return FastResidual::Deferred(Some(candidate));
    }
    match try_encode_radix64(
        residuals,
        total_residual_bytes,
        total_residual_bytes,
        candidate,
    ) {
        Some(radix64_residuals) => FastResidual::Encoded(radix64_residuals),
        None => FastResidual::Deferred(None),
    }
}

/// How residuals relate to their rows, which decides whether `Raw` residuals store offsets.
#[derive(Clone, Copy)]
pub(super) enum ResidualFraming {
    /// Each residual is its whole row, so `Raw` reuses the block's `row_out_offsets`.
    Direct,
    /// Residuals follow a stripped anchor prefix, so `Raw` stores its own offsets.
    Prefixed,
}

/// MDL residual selector across `Symbol` (with `choice`, whose table costs
/// `choice.wire_overhead()` on the wire), deferred `Radix64`, and `Raw`.
pub(super) fn encode_symbol_or_radix64_or_raw<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    choice: &SymbolChoice<'_>,
    radix64_candidate: Option<Radix64Candidate>,
    framing: ResidualFraming,
    scratch: Option<&mut SymbolScratchSlot>,
) -> ResidualData {
    let mut best_symbol: Option<(usize, ResidualData)> = None;
    if !choice.encoder().is_empty() {
        let mut token_offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_residual_bytes / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(residuals, &mut token_offsets, &mut payload, scratch);
        let offsets_wire = packed_u32_lens_wire_len(&token_offsets);
        let symbol_wire = payload.len() + offsets_wire + choice.wire_overhead();
        if symbol_wire < total_residual_bytes {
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
        .map_or(total_residual_bytes, |(symbol_wire, _)| *symbol_wire);
    assert!(ceiling <= total_residual_bytes, "a kept Symbol beats Raw");
    // Exact zero-false-negative lower bound on Radix64 wire cost: every covered row of length L
    // packs to `ceil(6L/8) >= 6L/8` bytes, every exception stores raw `L >= ceil(6L/8)` bytes plus
    // id/offset overhead, and `sum(ceil(6L_i/8)) >= floor(6 * sum(L_i) / 8)`. Skipping here avoids
    // two full-block scans when `Symbol` already beat Radix64's mathematical floor.
    if let Some(candidate) = radix64_candidate
        && let Some((alphabet, sizes)) =
            prepare_radix64(residuals, total_residual_bytes, ceiling, candidate)
    {
        // Check exact Radix64 wire cost with zero allocations so we can drop `best_symbol` BEFORE
        // allocating the winning Radix64 buffers (avoiding holding both payloads simultaneously).
        if best_symbol.is_none() {
            // No `Symbol` payload is live to drop first, so encode `Radix64` directly in one pass.
            if let Some(radix64) = encode_radix64_with_alphabet(residuals, &sizes, alphabet) {
                return radix64;
            }
        } else if radix64_beats_ceiling(residuals, &sizes, &alphabet) {
            drop(best_symbol);
            return encode_radix64_with_alphabet(residuals, &sizes, alphabet).expect(
                "radix64_beats_ceiling computes the exact size encode_with_pfor_exceptions checks",
            );
        }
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
        ResidualFraming::Direct => {
            for row_index in 0..residuals.len() {
                if let Some(row) = residuals.row_opt(row_index) {
                    payload.extend_from_slice(row);
                }
            }
            None
        }
        ResidualFraming::Prefixed => {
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

    #[test]
    fn seed_miss_carries_byte_scan_without_rescanning() {
        use crate::config::CodecConfig;
        use std::cell::Cell;

        struct Counting<'a>(&'a [&'a [u8]], Cell<usize>);
        impl<'a> RowSource<'a> for Counting<'a> {
            fn len(&self) -> usize {
                self.0.len()
            }
            fn has_nulls(&self) -> bool {
                false
            }
            fn null_count(&self) -> usize {
                0
            }
            fn row(&self, i: usize) -> &'a [u8] {
                self.0[i]
            }
            fn row_opt(&self, i: usize) -> Option<&'a [u8]> {
                self.1.set(self.1.get() + 1);
                Some(self.0[i])
            }
        }

        let cfg = CodecConfig::default();
        let seed_rows: Vec<&[u8]> = vec![b"aaaaaaaa_bbbbbbbb"; 32];
        let seed = SeedDictionary::train(seed_rows.as_slice(), &cfg);
        let mut miss_rows: Vec<&[u8]> = vec![b"aaaaaaaa_bbbbbbbb"; 32];
        miss_rows[31] = b"aaaaaaaa_bbbbbbbb_Z";
        let src = Counting(&miss_rows, Cell::new(0));
        let empty: &[&[u8]] = &[];
        let choice = select_symbol_table_scaled(
            &src,
            &empty,
            0,
            EncodeSettings {
                config: &cfg,
                seed: Some(&seed),
                cached_symbol: None,
            },
            None,
        );
        assert!(choice.seed_fingerprint().is_none());
        assert!(choice.encoder().covers_all_bytes(b"aaaaaaaa_bbbbbbbb_Z"));
        // Single `scan_present_bytes` pass (previously `covers_all_source` + rescan = 2 * len).
        assert_eq!(src.1.get(), miss_rows.len());
    }
}
