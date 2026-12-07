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
mod residual;
mod select;

use std::sync::{Arc, OnceLock};

use select::{AnchorChoice, WholeDictionaryCandidate, collect_anchor_sample, select_anchor_mode};

use super::{BlockData, EncodeOptions, FrseBlock, ResidualData};
use crate::codecs::symbol::{SeedDictionary, SymbolTable};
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
/// configuration plus an optional cross-page symbol seed.
#[derive(Debug, Clone, Copy)]
pub(super) struct EncodeSettings<'a> {
    pub(super) config: &'a CodecConfig,
    pub(super) seed: Option<&'a SeedDictionary>,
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
        let settings = EncodeSettings {
            config,
            seed: options.seed,
        };
        let row_count = rows.len();

        // Empty or all-NULL block. All-NULL blocks store compactly as `WholeDictionary`
        // (1 constant `""` anchor -> 4B per 64 rows) for `>= 16` rows; empty and tiny blocks are
        // `Direct + Empty`.
        if rows.null_count() == row_count {
            let rows = if row_count >= 16 {
                match Self::encode_whole_dictionary(rows, settings, scratch) {
                    Ok(block) => return block,
                    Err(rows) => rows,
                }
            } else {
                rows
            };
            let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
            return Self::finish_direct(
                rows,
                total_raw_bytes,
                config.checksum(),
                row_out_offsets,
                ResidualData::Empty,
                None,
            );
        }

        let sample = collect_anchor_sample(&rows);
        let (rows, choice) = match select_anchor_mode(
            &sample,
            settings,
            scratch.as_deref_mut(),
            WholeDictionaryCandidate::Included,
        ) {
            AnchorChoice::WholeDictionary => {
                match Self::encode_whole_dictionary(rows, settings, scratch.as_deref_mut()) {
                    Ok(block) => return block,
                    Err(rows) => {
                        // WholeDictionary aborted mid-encode (cardinality or byte budget exceeded);
                        // re-select among framed modes (`Stride8Prefix` / `PrefixDictionary` /
                        // `Direct`).
                        let fallback = select_anchor_mode(
                            &sample,
                            settings,
                            scratch.as_deref_mut(),
                            WholeDictionaryCandidate::Excluded,
                        );
                        (rows, fallback)
                    }
                }
            }
            other => (rows, other),
        };

        match choice {
            AnchorChoice::Stride8Prefix(trained_symbol) => {
                Self::encode_stride8_prefix(rows, settings, trained_symbol, scratch)
            }
            AnchorChoice::PrefixDictionary {
                prefixes,
                trained_symbol,
            } => Self::encode_prefix_dictionary(rows, &prefixes, settings, trained_symbol, scratch),
            AnchorChoice::Direct(trained_symbol) => {
                Self::encode_direct(rows, &sample.radix, settings, trained_symbol, scratch)
            }
            AnchorChoice::WholeDictionary => {
                unreachable!("WholeDictionary disabled on fallback selection")
            }
        }
    }

    /// The one constructor for encoded blocks: takes the validity bitmap from `rows` and computes
    /// `wire_len` from the finished block, so no caller sees a placeholder size.
    fn assemble<'a, R: OwnedRowSource<'a>>(
        rows: R,
        has_checksum: bool,
        contents: BlockContents,
    ) -> Self {
        let BlockContents {
            total_raw_bytes,
            symbol_table,
            external_seed_fingerprint,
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
        let mut block = Self {
            row_count: narrow(row_count),
            total_raw_bytes,
            validity,
            null_count,
            has_checksum,
            zone_map: OnceLock::new(),
            symbol_table,
            external_seed_fingerprint,
            data,
            wire_len: 0,
        };
        // `compute_wire_len` counts the block's own writer, so it runs on the finished block.
        block.wire_len = block.compute_wire_len();
        block
    }
}

/// The parts of a block an encoder chooses; [`FrseBlock::assemble`] adds the row count, validity,
/// checksum flag, and wire size.
struct BlockContents {
    total_raw_bytes: u32,
    symbol_table: Option<Arc<SymbolTable>>,
    /// Set when `symbol_table` is the caller's seed dictionary.
    external_seed_fingerprint: Option<u128>,
    data: BlockData,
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
    let mut row_out_offsets = Vec::with_capacity(rows.len() + 1);
    row_out_offsets.push(0u32);
    let mut running_offset = 0u32;
    for row_index in 0..rows.len() {
        if rows.is_valid(row_index) {
            running_offset += narrow::<u32, _>(rows.row(row_index).len());
        }
        row_out_offsets.push(running_offset);
    }
    (row_out_offsets, running_offset as usize)
}
