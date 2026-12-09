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

mod anchor;
mod column;
mod residual;
mod select;

pub(super) use anchor::encode_whole_dictionary_group_offsets;
pub use column::ColumnEncoder;

use std::sync::{Arc, OnceLock};

use residual::ResidualPlan;
use select::{
    AnchorChoice, FramedChoice, SMALL_BLOCK_BYTES_MAX, WholeDictionaryCandidate,
    collect_anchor_sample, select_anchor_mode,
};

use super::{BlockData, EncodeOptions, FrseBlock, ResidualData};
use crate::codecs::radix::RadixSample;
use crate::codecs::symbol::{SeedDictionary, SymbolEncoder, SymbolScratchSlot, SymbolTable};
use crate::config::CodecConfig;
use crate::util::input::RowSource;
use crate::util::narrow;

/// Wire bytes of the `u128` seed fingerprint a block writes in place of an inline `SymbolTable`.
const SEED_FINGERPRINT_BYTES: usize = size_of::<u128>();

/// Fewest anchor bytes worth training a per-block `SymbolTable` for (without a seed): below this,
/// the trained table's wire overhead outweighs what it can save.
const ANCHOR_TRAINING_BYTES_MIN: usize = 128;

/// How many times its own LCP-table wire bytes front coding must remove from a `WholeDictionary`
/// table that also gets a `SymbolTable`: the symbol table already folds shared prefixes into
/// multi-byte phrases, so front coding only pays when the prefixes are long.
const FRONT_CODING_SAVING_RATIO_MIN: usize = 3;

/// Read-only encode settings threaded through anchor/residual selection and building: the codec
/// configuration, an optional cross-page external symbol seed, and an optional cached
/// [`SymbolEncoder`] reused across blocks of a [`ColumnEncoder`] while still writing each block's
/// inline `SymbolTable` to wire.
#[derive(Debug, Clone, Copy)]
pub(super) struct EncodeSettings<'a> {
    pub(super) config: &'a CodecConfig,
    pub(super) seed: Option<&'a SeedDictionary>,
    pub(super) cached_symbol: Option<&'a SymbolEncoder>,
}

/// Ownership helper to extract canonical validity bytes out of a validated `RowSource`.
pub(super) trait OwnedRowSource<'a>: RowSource<'a> + Sized {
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

impl FrseBlock {
    pub(super) fn encode_source<'a, R: OwnedRowSource<'a>>(
        rows: R,
        config: &CodecConfig,
        options: EncodeOptions<'_>,
    ) -> Self {
        let mut scratch = options
            .scratch
            .map(|codec_scratch| &mut codec_scratch.symbol);
        let row_count = rows.len();

        // Empty or all-NULL block: always encode as `Direct + Empty` (100% wire-compatible,
        // avoiding `WholeDictionary` table/mini-block overhead and enabling O(R) zero-fill decode).
        if rows.null_count() == row_count {
            return Self::finish_zero_payload(rows, config.checksum());
        }

        let sample = collect_anchor_sample(&rows);
        let effective_config = effective_block_config(config, sample.estimated_total_raw_bytes());
        let block_settings = EncodeSettings {
            config: &effective_config,
            seed: options.seed,
            cached_symbol: None,
        };
        let (rows, choice) = match select_anchor_mode(
            &sample,
            block_settings,
            scratch.as_deref_mut(),
            WholeDictionaryCandidate::Included,
        ) {
            AnchorChoice::WholeDictionary { fallback } => {
                match Self::encode_whole_dictionary(rows, block_settings, scratch.as_deref_mut()) {
                    Ok(block) => return block,
                    Err(rows) => {
                        // WholeDictionary aborted mid-encode (cardinality or byte budget exceeded);
                        // dispatch the tournament's winning framed mode directly when available,
                        // or run framed selection if WholeDictionary took the prefilter fast-path.
                        let framed = match fallback {
                            Some(framed) => framed,
                            None => match select_anchor_mode(
                                &sample,
                                block_settings,
                                scratch.as_deref_mut(),
                                WholeDictionaryCandidate::Excluded,
                            ) {
                                AnchorChoice::Framed(framed) => framed,
                                AnchorChoice::WholeDictionary { .. } => {
                                    unreachable!("WholeDictionary disabled on fallback selection")
                                }
                            },
                        };
                        (rows, framed)
                    }
                }
            }
            AnchorChoice::Framed(framed) => (rows, framed),
        };

        Self::encode_framed_choice(rows, choice, &sample.radix, block_settings, scratch)
    }

    fn encode_framed_choice<'a, R: OwnedRowSource<'a>>(
        rows: R,
        choice: FramedChoice<'_>,
        radix_sample: &RadixSample<'_>,
        settings: EncodeSettings<'_>,
        scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        match choice {
            FramedChoice::Stride8Prefix(trained_symbol) => Self::encode_stride8_prefix(
                rows,
                settings,
                ResidualPlan::Auto(trained_symbol),
                scratch,
            ),
            FramedChoice::PrefixDictionary {
                prefixes,
                trained_symbol,
            } => Self::encode_prefix_dictionary(
                rows,
                &prefixes,
                settings,
                ResidualPlan::Auto(trained_symbol),
                scratch,
            ),
            FramedChoice::Direct(trained_symbol) => Self::encode_direct(
                rows,
                Some(radix_sample),
                settings,
                ResidualPlan::Auto(trained_symbol),
                scratch,
            ),
        }
    }

    /// Encode any zero-payload (`AllNull` or `AllEmpty`) block as wire-compatible `Direct + Empty`.
    pub(super) fn finish_zero_payload<'a, R: OwnedRowSource<'a>>(
        rows: R,
        has_checksum: bool,
    ) -> Self {
        let row_out_offsets = vec![0u32; rows.len() + 1];
        Self::finish_direct(
            rows,
            0,
            has_checksum,
            row_out_offsets,
            ResidualData::Empty,
            None,
        )
    }

    /// The one constructor for encoded blocks: takes the validity bitmap from `rows` and
    /// initializes lazy `zone_map` and `wire_len` caches.
    pub(super) fn assemble<'a, R: OwnedRowSource<'a>>(
        rows: R,
        has_checksum: bool,
        contents: BlockContents,
    ) -> Self {
        let BlockContents {
            total_raw_bytes,
            symbol_table,
            external_seed_fingerprint,
            external_whole_dict_fingerprint,
            data,
        } = contents;
        let row_count = rows.len();
        let (validity, null_count) = rows.into_validity();
        assert!(
            null_count as usize <= row_count,
            "a block cannot hold more NULLs than rows"
        );
        if null_count as usize == row_count {
            assert_eq!(total_raw_bytes, 0, "NULL rows hold no bytes");
        }
        Self {
            row_count: narrow(row_count),
            validity,
            null_count,
            has_checksum,
            zone_map: OnceLock::new(),
            symbol_table,
            external_seed_fingerprint,
            external_whole_dict_fingerprint,
            data,
            wire_len: OnceLock::new(),
        }
    }
}

/// The parts of a block an encoder chooses; [`FrseBlock::assemble`] adds the row count, validity,
/// and checksum flag.
pub(super) struct BlockContents {
    pub(super) total_raw_bytes: u32,
    pub(super) symbol_table: Option<Arc<SymbolTable>>,
    /// Set when `symbol_table` is the caller's seed dictionary.
    pub(super) external_seed_fingerprint: Option<u128>,
    /// Set when `BlockData::WholeDictionary::anchors` is a shared external whole dictionary.
    pub(super) external_whole_dict_fingerprint: Option<u128>,
    pub(super) data: BlockData,
}

/// Assert the framed encoders' shared output invariant: a leading `0` plus one offset per row,
/// ending at the block's raw byte total (the write-side pair of the reader's checked recompute).
fn assert_framed_totals(row_out_offsets: &[u32], row_count: usize, total_raw_bytes: usize) {
    assert_eq!(
        row_out_offsets.len(),
        row_count + 1,
        "row_out_offsets holds a leading 0 plus one end offset per row"
    );
    assert_eq!(row_out_offsets[0], 0, "the first row starts at byte 0");
    assert_eq!(
        row_out_offsets[row_count] as usize, total_raw_bytes,
        "row_out_offsets ends at the block's raw byte total"
    );
}

fn collect_row_offsets<'a, R: RowSource<'a>>(rows: &R) -> (Vec<u32>, usize) {
    rows.collect_row_offsets()
}

/// Cap symbol training rounds to 2 on blocks below [`SMALL_BLOCK_BYTES_MAX`] so small blocks do
/// not spend multi-round training overhead on tiny inputs.
fn effective_block_config(config: &CodecConfig, estimated_raw_bytes: usize) -> CodecConfig {
    if estimated_raw_bytes < SMALL_BLOCK_BYTES_MAX && config.train_rounds() > 2 {
        config
            .with_train_rounds(2)
            .expect("2 is inside TRAIN_ROUNDS_RANGE")
    } else {
        *config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::input::SliceRows;
    use crate::{AnchorMode, FrseCodec, ReadOptions};

    #[test]
    fn whole_dictionary_abort_dispatches_tournament_and_prefilter_fallbacks() {
        let config = CodecConfig::default();
        let settings = EncodeSettings {
            config: &config,
            seed: None,
            cached_symbol: None,
        };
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
            assert!(matches!(
                select_anchor_mode(&sample, settings, None, WholeDictionaryCandidate::Included),
                AnchorChoice::WholeDictionary { fallback } if fallback.is_some() == expect_fallback
            ));
            let block = codec.encode(&refs).expect("encode");
            assert_ne!(block.anchor_mode(), AnchorMode::WholeDictionary);
            let decoded =
                FrseBlock::from_bytes(&block.to_bytes(), &ReadOptions::new()).expect("wire");
            let (mut bytes, mut offsets) = (Vec::new(), Vec::new());
            decoded.decode().all(&mut bytes, &mut offsets);
            for (i, &exp) in refs.iter().enumerate() {
                assert_eq!(&bytes[offsets[i] as usize..offsets[i + 1] as usize], exp);
            }
        }
    }
}
