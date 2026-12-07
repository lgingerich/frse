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
    BlockData, FrseBlock, PackedResidual, RadixResidual, ResidualData, SkeletonResidual,
};
use crate::codecs::radix::{
    Alphabet16, Alphabet64, PforSizes, Radix4Candidate, Radix64Candidate, RadixEncoded,
    RadixSample, discover_radix64_sample, encode_with_pfor_exceptions, radix64_beats_ceiling,
    refine_radix64_alphabet,
};
use crate::codecs::symbol::{SeedDictionary, SymbolEncoder, SymbolScratchSlot, SymbolTable};
use crate::config::RESIDUAL_PADDING_BYTES;
use crate::util::input::RowSource;
use crate::util::wire::packed_u32_lens_wire_len;
use crate::util::{narrow, shrink_if_oversized};

/// Selected symbol dictionary & encoder (either a borrowed external [`SeedDictionary`] or a
/// freshly trained per-block dictionary).
pub(super) enum SymbolChoice<'s> {
    Seed(&'s SeedDictionary),
    Trained(Arc<SymbolTable>, Box<SymbolEncoder>),
}

impl<'s> SymbolChoice<'s> {
    #[inline]
    pub(super) fn symbol_table(&self) -> &SymbolTable {
        match self {
            Self::Seed(seed) => &seed.symbol_table,
            Self::Trained(symbol_table, _) => symbol_table,
        }
    }

    #[inline]
    pub(super) fn symbol_table_arc(&self) -> Arc<SymbolTable> {
        match self {
            Self::Seed(seed) => Arc::clone(&seed.symbol_table),
            Self::Trained(symbol_table, _) => Arc::clone(symbol_table),
        }
    }

    #[inline]
    pub(super) fn encoder(&self) -> &SymbolEncoder {
        match self {
            Self::Seed(seed) => seed.encoder(),
            Self::Trained(_, encoder) => encoder,
        }
    }

    #[inline]
    pub(super) fn seed_fingerprint(&self) -> Option<u128> {
        match self {
            Self::Seed(seed) => Some(seed.fingerprint()),
            Self::Trained(_, _) => None,
        }
    }

    #[inline]
    pub(super) fn wire_overhead(&self) -> usize {
        match self {
            Self::Seed(_) => SEED_FINGERPRINT_BYTES,
            Self::Trained(symbol_table, _) => symbol_table.wire_len(),
        }
    }

    #[inline]
    pub(super) fn into_trained(self) -> Option<TrainedSymbol> {
        match self {
            Self::Seed(_) => None,
            Self::Trained(symbol_table, encoder) => Some((symbol_table, encoder)),
        }
    }
}

impl FrseBlock {
    pub(super) fn encode_direct<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sample: &RadixSample<'_>,
        settings: EncodeSettings<'_>,
        trained_symbol: Option<TrainedSymbol>,
        mut scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        if total_raw_bytes == 0 {
            return Self::finish_direct(
                rows,
                0,
                settings.config.checksum(),
                row_out_offsets,
                ResidualData::Empty,
                None,
            );
        }

        let mut deferred_radix64: Option<Radix64Candidate> = None;
        if let Some(radix4_residuals) = try_encode_radix4(&rows, sample, total_raw_bytes) {
            return Self::finish_direct(
                rows,
                total_raw_bytes,
                settings.config.checksum(),
                row_out_offsets,
                radix4_residuals,
                None,
            );
        }
        if let Some(candidate) = discover_radix64_sample(sample) {
            if candidate.high_entropy {
                if let Some(radix64_residuals) =
                    try_encode_radix64(&rows, total_raw_bytes, candidate)
                {
                    return Self::finish_direct(
                        rows,
                        total_raw_bytes,
                        settings.config.checksum(),
                        row_out_offsets,
                        radix64_residuals,
                        None,
                    );
                }
            } else {
                deferred_radix64 = Some(candidate);
            }
        }

        let choice = match trained_symbol {
            Some((symbol_table, encoder)) => SymbolChoice::Trained(symbol_table, encoder),
            None => select_symbol_table(&rows, &[], settings, scratch.as_deref_mut()),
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

        Self::finish_direct(
            rows,
            total_raw_bytes,
            settings.config.checksum(),
            row_out_offsets,
            residual_data,
            seed_fingerprint,
        )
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
                data: BlockData::Framed {
                    prefix: None,
                    row_out_offsets,
                    residuals,
                },
            },
        )
    }
}

pub(super) fn select_symbol_table<'a, 's, R: RowSource<'a>>(
    residuals: &R,
    extra: &[&'a [u8]],
    settings: EncodeSettings<'s>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> SymbolChoice<'s> {
    select_symbol_table_scaled(residuals, extra, 0, settings, scratch)
}

pub(super) fn select_symbol_table_scaled<'a, 's, R: RowSource<'a>>(
    residuals: &R,
    extra: &[&'a [u8]],
    target_raw_bytes: usize,
    settings: EncodeSettings<'s>,
    scratch: Option<&mut SymbolScratchSlot>,
) -> SymbolChoice<'s> {
    if let Some(seed_dictionary) = settings.seed {
        let encoder = seed_dictionary.encoder();
        let all_covered = encoder.covers_all_source(residuals)
            && extra.iter().all(|row| encoder.covers_all_bytes(row));
        if all_covered {
            return SymbolChoice::Seed(seed_dictionary);
        }
    }
    let (symbol_table, encoder) = if extra.is_empty() {
        SymbolTable::train_scaled(residuals, target_raw_bytes, settings.config, scratch)
    } else {
        SymbolTable::train_scaled_with_extra(
            residuals,
            extra,
            target_raw_bytes,
            settings.config,
            scratch,
        )
    };
    SymbolChoice::Trained(symbol_table, Box::new(encoder))
}

/// Try uniform `SkeletonNibble16` or `Nibble16` encoding with optional PFOR sparse exceptions.
/// Returns `Some(ResidualData)` only when exceptions stay within budget (`<= 6.25%` valid rows
/// and `<= 10%` raw bytes) and total wire bytes strictly beat `Raw`.
pub(super) fn try_encode_radix4<'a, R: RowSource<'a>>(
    rows: &R,
    sample: &RadixSample<'_>,
    total_raw_bytes: usize,
) -> Option<ResidualData> {
    let candidate = Radix4Candidate::discover(sample, rows)?;
    match candidate {
        Radix4Candidate::SkeletonNibble16 { alphabet, skeleton } => {
            let valid_count = rows.len() - rows.null_count();
            let per_row = usize::from(skeleton.variable_len()).div_ceil(2);
            let sizes = PforSizes {
                total_raw_bytes: narrow(total_raw_bytes),
                payload_estimate: narrow(valid_count * per_row),
                meta_bytes: narrow(Alphabet16::WIRE_LEN + skeleton.wire_len()),
                ceiling_bytes: narrow(total_raw_bytes),
            };
            let RadixEncoded {
                byte_offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                &sizes,
                |row| skeleton.matches_row(row, &alphabet),
                |row, out| skeleton.encode(row, &alphabet, out),
            )?;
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
        Radix4Candidate::Nibble16 { alphabet } => {
            let mut nonempty_count = 0usize;
            for row_index in 0..rows.len() {
                if rows.is_valid(row_index) && !rows.row(row_index).is_empty() {
                    nonempty_count += 1;
                }
            }
            if nonempty_count == 0 || total_raw_bytes < nonempty_count * 6 {
                return None;
            }
            let RadixEncoded {
                byte_offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                &PforSizes {
                    total_raw_bytes: narrow(total_raw_bytes),
                    payload_estimate: narrow(total_raw_bytes / 2),
                    meta_bytes: narrow(Alphabet16::WIRE_LEN),
                    ceiling_bytes: narrow(total_raw_bytes),
                },
                |row| alphabet.covers(row),
                |row, out| alphabet.encode(row, out),
            )?;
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
    } = encode_with_pfor_exceptions(
        rows,
        sizes,
        |row| alphabet.covers(row),
        |row, out| alphabet.encode(row, out),
    )?;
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
    ceiling_bytes: usize,
    candidate: Radix64Candidate,
) -> Option<ResidualData> {
    let mut payload_estimate = 0u64;
    let mut total_raw_bytes = 0usize;
    for row_index in 0..rows.len() {
        if rows.is_valid(row_index) {
            let row_len = rows.row(row_index).len();
            total_raw_bytes += row_len;
            payload_estimate += ((row_len as u64) * 6).div_ceil(8);
        }
    }
    assert!(
        payload_estimate <= total_raw_bytes as u64,
        "6-bit packing never takes more than one byte per raw byte"
    );
    assert!(
        total_raw_bytes <= ceiling_bytes,
        "callers pass the Raw size, which counts every residual byte, as the ceiling"
    );
    // Cannot overflow: `payload_estimate` is at most 6/8 of the `u32`-bounded block bytes.
    if payload_estimate + 64 >= ceiling_bytes as u64 {
        return None;
    }
    let alphabet = refine_radix64_alphabet(candidate, rows);
    let sizes = PforSizes {
        total_raw_bytes: narrow(total_raw_bytes),
        payload_estimate,
        meta_bytes: narrow(Alphabet64::WIRE_LEN),
        ceiling_bytes: narrow(ceiling_bytes),
    };
    encode_radix64_with_alphabet(rows, &sizes, alphabet)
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
    if let Some(candidate) = radix64_candidate {
        // Check exact Radix64 wire cost with zero allocations so we can drop `best_symbol` BEFORE
        // allocating the winning Radix64 buffers (avoiding holding both payloads simultaneously).
        let alphabet = refine_radix64_alphabet(candidate, residuals);
        let sizes = PforSizes {
            total_raw_bytes: narrow(total_residual_bytes),
            payload_estimate: narrow((total_residual_bytes * 6).div_ceil(8)),
            meta_bytes: narrow(Alphabet64::WIRE_LEN),
            ceiling_bytes: narrow(ceiling),
        };
        if radix64_beats_ceiling(residuals, &sizes, &alphabet) {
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

fn encode_raw_residuals<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    framing: ResidualFraming,
) -> ResidualData {
    let mut payload = Vec::with_capacity(total_residual_bytes + RESIDUAL_PADDING_BYTES);
    let byte_offsets = match framing {
        ResidualFraming::Direct => {
            for row_index in 0..residuals.len() {
                if residuals.is_valid(row_index) {
                    payload.extend_from_slice(residuals.row(row_index));
                }
            }
            None
        }
        ResidualFraming::Prefixed => {
            let mut row_offsets = Vec::with_capacity(residuals.len() + 1);
            for row_index in 0..residuals.len() {
                row_offsets.push(narrow(payload.len()));
                if residuals.is_valid(row_index) {
                    payload.extend_from_slice(residuals.row(row_index));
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
