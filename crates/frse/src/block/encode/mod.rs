//! Two-stage FRSE block encoding pipeline:
//!
//! 1. **Stage 1 — Anchor framing ([`anchor`]):** Cross-row deduplication and in-stream prefix
//!    delta stripping (`WholeDictionary`, `Delta16`, or `Direct`).
//! 2. **Stage 2 — Residual coding ([`residual`]):** Uniform within-row encoding of the leftover
//!    bytes (`SkeletonNibble16`, `Nibble16`, `Radix64`, `Symbol`, `Raw`, or `Empty`).
//!
//! Submodules:
//! - [`inspect`]: Contiguous 64-row stratified chunk sampling (`AnchorSample`) and Chao2
//!   cardinality extrapolation.
//! - [`select`]: Zero-BPE 3-tier orthogonal algebraic planner (`plan_block`) across Stage 1 and
//!   Tier-1 prefix-aware `Radix`.
//! - [`estimate`]: Block-wide wire-size estimation powering [`FrseEncoder::estimate`](crate::FrseEncoder::estimate).
//! - [`anchor`]: Stage 1 builders (`WholeDictionary` deduplication, `const_prefix` verification,
//!   and `Delta16` prefix deltas).
//! - [`radix_prefix`]: Backward-from-tail prefix discovery and emission for `RadixMultiPrefix`.
//! - [`residual`]: Stage 2 builders (radix 4-bit/6-bit packing, single-turn symbol training, and
//!   exact checkpoint-rollback residual selection).

pub(in crate::block) mod anchor;
pub(in crate::block) mod estimate;
pub(in crate::block) mod inspect;
pub(in crate::block) mod radix_prefix;
pub(in crate::block) mod residual;
pub(in crate::block) mod select;

use select::SMALL_BLOCK_BYTES_MAX;

use crate::config::CodecConfig;

/// Fewest dictionary bytes worth attempting compressed framed encoding on `WholeDictionary`'s
/// embedded `dict_page` instead of zero-copy `Direct + Raw`.
pub(in crate::block) const COMPACT_ANCHOR_MIN_BYTES: usize = 512;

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
    use super::inspect::{collect_anchor_sample, smooth_chunk_count, stratified_chunk_start};
    use super::select::{BlockPlan, WholeDictionaryCandidate, plan_block};
    use super::*;
    use crate::util::input::SliceRows;
    use crate::{AnchorMode, DecodeOptions, FrseCodec, FrsePage};

    #[test]
    fn whole_dictionary_mid_encode_abort_falls_back_cleanly_to_framed() {
        let config = CodecConfig::default();
        let codec = FrseCodec::with_config(config);
        let mk_row = |mut h: u64| -> Vec<u8> {
            (0..12)
                .map(|_| {
                    h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    33 + ((h >> 56) as u8 % 90)
                })
                .collect()
        };

        // Construct blocks whose sampled 64-row chunks repeat strongly (causing Tier 0 to select
        // WholeDictionary), while unsampled rows are all distinct (triggering mid-encode abort and
        // clean re-planning with WholeDictionaryCandidate::Excluded).
        for (row_count, pool) in [(4096usize, 300usize), (4096, 4)] {
            let c_eff = smooth_chunk_count(row_count, row_count, row_count * 12);
            let mut sampled = vec![false; row_count];
            for k in 0..c_eff {
                let s = stratified_chunk_start(row_count, c_eff, k);
                sampled[s..s + 64].fill(true);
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
            assert_eq!(
                plan_block(&sample, &config, WholeDictionaryCandidate::Included),
                BlockPlan::WholeDictionary
            );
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
