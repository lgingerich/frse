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

use std::sync::OnceLock;

use select::{AnchorChoice, collect_anchor_sample, select_anchor_mode};

use super::{BlockData, FrseBlock, ResidualData};
use crate::codecs::symbol::{SeedDictionary, SymbolScratchSlot};
use crate::config::CodecConfig;
use crate::util::input::RowSource;
use crate::util::narrow;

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
        seed: Option<&SeedDictionary>,
        mut scratch: Option<&mut SymbolScratchSlot>,
    ) -> Self {
        let settings = EncodeSettings { config, seed };
        let row_count = rows.len();
        if row_count == 0 {
            return Self::empty_block(config.checksum);
        }

        // All-NULL block: store compactly as `WholeDictionary` (1 constant `""` anchor -> 4B per 64 rows)
        // for `>= 16` rows, or `Direct + Empty` for tiny blocks.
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
                config.checksum,
                row_out_offsets,
                ResidualData::Empty,
                None,
            );
        }

        let valid_count = row_count - rows.null_count();
        let sample = collect_anchor_sample(&rows);
        let choice = select_anchor_mode(
            &sample,
            row_count,
            valid_count,
            rows.has_nulls(),
            settings,
            scratch.as_deref_mut(),
            true,
        );
        let (rows, choice) = match choice {
            AnchorChoice::WholeDictionary => {
                match Self::encode_whole_dictionary(rows, settings, scratch.as_deref_mut()) {
                    Ok(block) => return block,
                    Err(rows) => {
                        // WholeDictionary aborted mid-encode (cardinality or byte budget exceeded);
                        // re-select among framed modes (`Stride8Prefix` / `PrefixDictionary` / `Direct`).
                        let fallback = select_anchor_mode(
                            &sample,
                            row_count,
                            valid_count,
                            rows.has_nulls(),
                            settings,
                            scratch.as_deref_mut(),
                            false,
                        );
                        (rows, fallback)
                    }
                }
            }
            other => (rows, other),
        };

        let (row_out_offsets, total_raw_bytes) = collect_row_offsets(&rows);
        match choice {
            AnchorChoice::Stride8Prefix(trained_symbol) => Self::encode_stride8_prefix(
                rows,
                row_out_offsets,
                total_raw_bytes,
                settings,
                trained_symbol,
                scratch,
            ),
            AnchorChoice::PrefixDictionary {
                prefixes,
                trained_symbol,
            } => Self::encode_prefix_dictionary(
                rows,
                &prefixes,
                row_out_offsets,
                total_raw_bytes,
                settings,
                trained_symbol,
                scratch,
            ),
            AnchorChoice::Direct(trained_symbol) => Self::encode_direct(
                rows,
                &sample.radix,
                row_out_offsets,
                total_raw_bytes,
                settings,
                trained_symbol,
                scratch,
            ),
            AnchorChoice::WholeDictionary => {
                unreachable!("WholeDictionary disabled on fallback selection")
            }
        }
    }

    fn empty_block(has_checksum: bool) -> Self {
        let mut block = Self {
            row_count: 0,
            total_raw_bytes: 0,
            validity: None,
            null_count: 0,
            has_checksum,
            zone_map: OnceLock::new(),
            symbol_table: None,
            external_seed_fingerprint: None,
            data: BlockData::Framed {
                prefix: None,
                row_out_offsets: vec![0],
                residuals: ResidualData::Empty,
            },
            wire_len: 0,
        };
        block.wire_len = block.compute_wire_len();
        block
    }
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
