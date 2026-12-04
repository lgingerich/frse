//! Stage 2 (within-row residual coding) encoders:
//! - Bounded-alphabet SIMD radix packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) with optional
//!   PFOR sparse exception patching.
//! - Learned zero-escape phrase symbol tables (`Symbol`, `U8` / `U12`).
//! - Uncompressed literal fallback (`Raw`).

use std::sync::{Arc, OnceLock};

use super::EncodeSettings;
use super::OwnedRowSource;
use super::select::TrainedSymbol;
use crate::block::{
    BlockData, FrseBlock, PackedResidual, RadixResidual, ResidualData, SkeletonResidual,
};
use crate::codecs::radix::{
    Alphabet64, Radix4Candidate, Radix64Candidate, RadixEncoded, RadixSample,
    discover_radix64_sample, encode_with_pfor_exceptions, radix64_beats_ceiling,
    refine_radix64_alphabet,
};
use crate::codecs::symbol::{SeedDictionary, SymbolEncoder, SymbolScratchSlot, SymbolTable};
use crate::util::input::RowSource;
use crate::util::shrink_if_oversized;
use crate::util::wire::packed_u32_lens_wire_bytes;

/// Selected symbol dictionary & encoder (either a borrowed external [`SeedDictionary`] or a
/// freshly trained per-block dictionary).
pub(super) enum SymbolChoice<'s> {
    Seed(&'s SeedDictionary),
    Trained(Arc<SymbolTable>, Box<SymbolEncoder>),
}

impl<'s> SymbolChoice<'s> {
    #[inline]
    pub(super) fn table(&self) -> &SymbolTable {
        match self {
            Self::Seed(seed) => &seed.table,
            Self::Trained(dict, _) => dict,
        }
    }

    #[inline]
    pub(super) fn table_arc(&self) -> Arc<SymbolTable> {
        match self {
            Self::Seed(seed) => Arc::clone(&seed.table),
            Self::Trained(dict, _) => Arc::clone(dict),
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
            Self::Seed(_) => 16,
            Self::Trained(dict, _) => dict.wire_bytes(),
        }
    }

    #[inline]
    pub(super) fn into_trained(self) -> Option<TrainedSymbol> {
        match self {
            Self::Seed(_) => None,
            Self::Trained(dict, encoder) => Some((dict, encoder)),
        }
    }
}

impl FrseBlock {
    pub(super) fn encode_direct<'a, R: OwnedRowSource<'a>>(
        rows: R,
        sample: &RadixSample<'_>,
        row_out_offsets: Vec<u32>,
        total_raw_bytes: usize,
        settings: EncodeSettings<'_>,
        trained_symbol: Option<TrainedSymbol>,
        mut scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let num_rows = rows.len();
        if total_raw_bytes == 0 {
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                0,
                validity,
                null_count,
                settings.config.checksum,
                row_out_offsets,
                ResidualData::Empty,
                None,
                None,
            );
        }

        let mut deferred_radix64: Option<Radix64Candidate> = None;
        if let Some(radix4_residuals) = try_encode_radix4(&rows, sample, total_raw_bytes) {
            let (validity, null_count) = rows.into_validity();
            return Self::finish_direct(
                num_rows,
                total_raw_bytes,
                validity,
                null_count,
                settings.config.checksum,
                row_out_offsets,
                radix4_residuals,
                None,
                None,
            );
        }
        if let Some(candidate) = discover_radix64_sample(sample) {
            if candidate.high_entropy {
                if let Some(radix64_residuals) =
                    try_encode_radix64(&rows, total_raw_bytes, candidate)
                {
                    let (validity, null_count) = rows.into_validity();
                    return Self::finish_direct(
                        num_rows,
                        total_raw_bytes,
                        validity,
                        null_count,
                        settings.config.checksum,
                        row_out_offsets,
                        radix64_residuals,
                        None,
                        None,
                    );
                }
            } else {
                deferred_radix64 = Some(candidate);
            }
        }

        let choice = match trained_symbol {
            Some((dict, encoder)) => SymbolChoice::Trained(dict, encoder),
            None => select_symbol_table(&rows, &[], settings, scratch.as_deref_mut()),
        };
        let residual_data = encode_symbol_or_radix64_or_raw(
            &rows,
            total_raw_bytes,
            Some(&choice),
            deferred_radix64,
            choice.wire_overhead(),
            true,
            scratch,
        );
        let uses_sym = matches!(residual_data, ResidualData::Symbol { .. });
        let symbol_table = uses_sym.then(|| choice.table_arc());
        let seed_fingerprint = if uses_sym {
            choice.seed_fingerprint()
        } else {
            None
        };
        let (validity, null_count) = rows.into_validity();

        Self::finish_direct(
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            settings.config.checksum,
            row_out_offsets,
            residual_data,
            symbol_table,
            seed_fingerprint,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_direct(
        num_rows: usize,
        total_raw_bytes: usize,
        validity: Option<Vec<u8>>,
        null_count: usize,
        has_checksum: bool,
        row_out_offsets: Vec<u32>,
        residuals: ResidualData,
        symbol_table: Option<Arc<SymbolTable>>,
        external_seed_fingerprint: Option<u128>,
    ) -> Self {
        let mut block = Self {
            num_rows,
            total_raw_bytes,
            validity,
            null_count,
            has_checksum,
            zone_map: OnceLock::new(),
            symbol_table,
            external_seed_fingerprint,
            data: BlockData::Framed {
                prefix: None,
                row_out_offsets,
                residuals,
            },
            wire_bytes: 0,
        };
        block.wire_bytes = block.compute_wire_bytes();
        block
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
    if let Some(seed_dict) = settings.seed {
        let encoder = seed_dict.encoder();
        let all_covered = encoder.covers_all_source(residuals)
            && extra.iter().all(|row| encoder.covers_all_bytes(row));
        if all_covered {
            return SymbolChoice::Seed(seed_dict);
        }
    }
    let (dict, encoder) = if extra.is_empty() {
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
    SymbolChoice::Trained(dict, Box::new(encoder))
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
            let per_row = usize::from(skeleton.var_len).div_ceil(2);
            let meta_bytes = 16 + 9 + skeleton.const_mask.count_ones() as usize;
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                valid_count * per_row,
                meta_bytes,
                total_raw_bytes,
                |row| skeleton.matches_row(row, &alphabet),
                |row, out| skeleton.encode(row, &alphabet, out),
            )?;
            let offsets_opt = (exceptions.is_some() || rows.has_nulls()).then_some(offsets);
            Some(ResidualData::Radix(RadixResidual::SkeletonNibble16(
                SkeletonResidual {
                    alphabet,
                    skeleton,
                    offsets: offsets_opt,
                    payload,
                    exceptions,
                },
            )))
        }
        Radix4Candidate::Nibble16 { alphabet } => {
            let mut nonempty_count = 0usize;
            for row_idx in 0..rows.len() {
                if rows.is_valid(row_idx) && !rows.row(row_idx).is_empty() {
                    nonempty_count += 1;
                }
            }
            if nonempty_count == 0 || total_raw_bytes < nonempty_count * 6 {
                return None;
            }
            let RadixEncoded {
                offsets,
                payload,
                exceptions,
            } = encode_with_pfor_exceptions(
                rows,
                total_raw_bytes,
                total_raw_bytes / 2,
                16,
                total_raw_bytes,
                |row| alphabet.covers(row),
                |row, out| alphabet.encode(row, out),
            )?;
            Some(ResidualData::Radix(RadixResidual::Nibble16(
                PackedResidual {
                    alphabet,
                    offsets,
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
    total_raw_bytes: usize,
    est_payload: usize,
    ceiling_bytes: usize,
    alphabet: Box<Alphabet64>,
) -> Option<ResidualData> {
    let RadixEncoded {
        offsets,
        payload,
        exceptions,
    } = encode_with_pfor_exceptions(
        rows,
        total_raw_bytes,
        est_payload,
        64,
        ceiling_bytes,
        |row| alphabet.covers(row),
        |row, out| alphabet.encode(row, out),
    )?;
    Some(ResidualData::Radix(RadixResidual::Radix64(
        PackedResidual {
            alphabet,
            offsets,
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
    let mut est_payload = 0u64;
    let mut total_raw_bytes = 0usize;
    for row_idx in 0..rows.len() {
        if rows.is_valid(row_idx) {
            let row_len = rows.row(row_idx).len();
            total_raw_bytes += row_len;
            est_payload += ((row_len as u64) * 6).div_ceil(8);
        }
    }
    if est_payload.saturating_add(64) >= ceiling_bytes as u64 {
        return None;
    }
    let alphabet = refine_radix64_alphabet(candidate, rows);
    encode_radix64_with_alphabet(
        rows,
        total_raw_bytes,
        est_payload as usize,
        ceiling_bytes,
        alphabet,
    )
}

/// MDL residual selector across `Symbol`, deferred `Radix64`, and `Raw`.
pub(super) fn encode_symbol_or_radix64_or_raw<'a, R: RowSource<'a>>(
    residuals: &R,
    total_residual_bytes: usize,
    sym: Option<&SymbolChoice<'_>>,
    radix64_candidate: Option<Radix64Candidate>,
    dict_wire_overhead: usize,
    is_direct: bool,
    scratch: Option<&mut SymbolScratchSlot>,
) -> ResidualData {
    let mut best_sym: Option<(usize, ResidualData)> = None;
    if let Some(choice) = sym
        && !choice.encoder().is_empty()
    {
        let mut offsets = Vec::with_capacity(residuals.len() + 1);
        let mut payload = Vec::with_capacity(total_residual_bytes / 2 + 64);
        choice
            .encoder()
            .encode_rows_uniform(residuals, &mut offsets, &mut payload, scratch);
        let offsets_wire = packed_u32_lens_wire_bytes(&offsets);
        let sym_wire = payload.len() + offsets_wire + dict_wire_overhead;
        if sym_wire < total_residual_bytes {
            payload.resize(payload.len() + 32, 0);
            shrink_if_oversized(&mut payload);
            best_sym = Some((
                sym_wire,
                ResidualData::Symbol {
                    dict: choice.table_arc(),
                    offsets,
                    payload,
                },
            ));
        }
    }

    let ceiling = best_sym
        .as_ref()
        .map_or(total_residual_bytes, |(sym_wire, _)| *sym_wire);
    if let Some(candidate) = radix64_candidate {
        // Check exact Radix64 wire cost with zero allocations so we can drop `best_sym` BEFORE
        // allocating the winning Radix64 buffers (avoiding holding both payloads simultaneously).
        let alphabet = refine_radix64_alphabet(candidate, residuals);
        if radix64_beats_ceiling(residuals, total_residual_bytes, ceiling, &alphabet) {
            drop(best_sym);
            let est_payload = ((total_residual_bytes as u64) * 6).div_ceil(8) as usize;
            if let Some(radix64_residuals) = encode_radix64_with_alphabet(
                residuals,
                total_residual_bytes,
                est_payload,
                ceiling,
                alphabet,
            ) {
                return radix64_residuals;
            }
            // Unreachable since `radix64_beats_ceiling` matches `encode_with_pfor_exceptions`,
            // but fall through cleanly to `Raw` if ever hit.
            best_sym = None;
        }
    }

    if let Some((_, sym_residuals)) = best_sym {
        return sym_residuals;
    }

    let mut payload = Vec::with_capacity(total_residual_bytes + 32);
    let offsets = if is_direct {
        for row_idx in 0..residuals.len() {
            if residuals.is_valid(row_idx) {
                payload.extend_from_slice(residuals.row(row_idx));
            }
        }
        None
    } else {
        let mut row_offsets = Vec::with_capacity(residuals.len() + 1);
        for row_idx in 0..residuals.len() {
            row_offsets.push(payload.len() as u32);
            if residuals.is_valid(row_idx) {
                payload.extend_from_slice(residuals.row(row_idx));
            }
        }
        row_offsets.push(payload.len() as u32);
        Some(row_offsets)
    };
    payload.resize(payload.len() + 32, 0);
    ResidualData::Raw { offsets, payload }
}
