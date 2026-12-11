//! Two-stage FRSE block encoding pipeline:
//!
//! 1. **Stage 1 — Anchor framing ([`anchor`]):** Cross-row deduplication and 1-hop prefix
//!    stripping (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, or `Direct`).
//! 2. **Stage 2 — Residual coding ([`residual`]):** Uniform within-row encoding of the leftover
//!    bytes (`SkeletonNibble16`, `Nibble16`, `Radix64`, `Symbol`, `Raw`, or `Empty`).
//!
//! Submodules:
//! - [`select`]: Contiguous 32-row chunk sampling, Chao2 cardinality extrapolation, prefix mining,
//!   and holdout MDL selection across Stage 1 and Stage 2.
//! - [`anchor`]: Stage 1 builders (`WholeDictionary` + front-coding, `Stride8Prefix`,
//!   `PrefixDictionary`, and standalone anchor compression).
//! - [`residual`]: Stage 2 builders (`Direct`, radix 4-bit/6-bit packing, symbol training, and
//!   MDL residual selection).

pub(in crate::block) mod anchor;
pub(in crate::block) mod residual;
pub(in crate::block) mod select;

use select::SMALL_BLOCK_BYTES_MAX;

use crate::config::CodecConfig;
use crate::util::input::RowSource;

/// Fewest anchor bytes worth attempting `FrontCoded16` / `SymbolFlat` / `FrontCodedSymbol16`
/// compaction on `WholeDictionary` or `Stride8Prefix` anchors.
pub(in crate::block) const COMPACT_ANCHOR_MIN_BYTES: usize = 512;

/// How many times its own LCP-table wire bytes front coding must remove from a `WholeDictionary`
/// table that also gets a `SymbolTable`: the symbol table already folds shared prefixes into
/// multi-byte phrases, so front coding only pays when the prefixes are long.
pub(super) const FRONT_CODING_SAVING_RATIO_MIN: usize = 3;

/// Ownership helper to extract canonical validity bytes out of a validated `RowSource`.
pub(in crate::block) trait OwnedRowSource<'a>: RowSource<'a> + Sized {
    fn into_validity(self) -> (Option<Vec<u8>>, u32);
}

impl<'a> OwnedRowSource<'a> for crate::util::input::SliceRows<'a> {
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, u32) {
        self.take_validity()
    }
}

impl<'a, O: crate::util::input::ColumnOffset> OwnedRowSource<'a>
    for crate::util::input::FlatRows<'a, O>
{
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, u32) {
        self.take_validity()
    }
}

impl<'a> OwnedRowSource<'a> for crate::util::input::ViewRows<'a> {
    #[inline]
    fn into_validity(self) -> (Option<Vec<u8>>, u32) {
        self.take_validity()
    }
}

pub(in crate::block) fn collect_row_offsets<'a, R: RowSource<'a>>(rows: &R) -> (Vec<u32>, usize) {
    rows.collect_row_offsets()
}

/// Cap symbol training rounds to 2 on blocks below [`SMALL_BLOCK_BYTES_MAX`] so small blocks do
/// not spend multi-round training overhead on tiny inputs.
pub(in crate::block) fn effective_block_config(
    config: &CodecConfig,
    estimated_raw_bytes: usize,
) -> CodecConfig {
    if estimated_raw_bytes < SMALL_BLOCK_BYTES_MAX && config.train_rounds() > 2 {
        config.with_probe_limits(config.symbols_max(), 2)
    } else {
        *config
    }
}

#[cfg(test)]
mod tests {
    use super::select::{
        AnchorChoice, WholeDictionaryCandidate, collect_anchor_sample, select_anchor_mode,
    };
    use super::*;
    use crate::util::input::SliceRows;
    use crate::{AnchorMode, DecodeOptions, FrseCodec, FrsePage};

    #[test]
    fn whole_dictionary_abort_dispatches_tournament_and_prefilter_fallbacks() {
        let config = CodecConfig::default();
        let codec = FrseCodec::with_config(config);
        let mk_row = |mut h: u64| -> Vec<u8> {
            (0..48)
                .map(|_| {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    33 + ((h >> 56) as u8 % 90)
                })
                .collect()
        };

        // Case 1: tournament-selected WholeDictionary (`fallback: Some(_)`).
        // Case 2: prefilter fast-path WholeDictionary (`fallback: None`).
        for (row_count, pool, expect_fallback) in [(1024usize, 256usize, true), (4096, 4, false)] {
            let max_g8 =
                (row_count / crate::block::STRIDE8_ROWS) - (32 / crate::block::STRIDE8_ROWS);
            let mut sampled = vec![false; row_count];
            for c in 0..16usize {
                let s = ((c * max_g8) / 15) * crate::block::STRIDE8_ROWS;
                sampled[s..s + 32].fill(true);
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
            let sample = collect_anchor_sample(&SliceRows::new(&refs, None).expect("rows"));
            let mut scratch = crate::codecs::symbol::EncodeScratch::default();
            assert!(matches!(
                select_anchor_mode(
                    &sample,
                    &config,
                    WholeDictionaryCandidate::Included,
                    &mut scratch,
                ),
                AnchorChoice::WholeDictionary { fallback } if fallback.is_some() == expect_fallback
            ));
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
}
