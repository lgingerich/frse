//! Parquet/block baseline columnar string codecs and deterministic 8-regime benchmark corpus.
//!
//! Official upstream C++ symbol/phrase baselines (FSST-8/12, OptFSST-8/12, OnPair16) live in
//! `crates/official_baselines`.

pub mod corpus;
pub mod parquet_codecs;

use parquet_codecs::{
    DeltaByteArrayBlock, DeltaByteArrayZstd3Block, DeltaLengthByteArrayBlock, PlainLz4Block,
    PlainZstd3Block, RleDictBlock, RleDictZstd3Block, slice_contains,
};

/// All 7 Parquet and general-compressor baseline codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind {
    RleDictionary,
    DeltaByteArray,
    DeltaLengthByteArray,
    PlainLz4,
    PlainZstd3,
    RleDictZstd3,
    DeltaByteArrayZstd3,
}

impl BaselineKind {
    /// All Parquet/block baselines in canonical reporting order.
    pub const ALL: [Self; 7] = [
        Self::RleDictionary,
        Self::DeltaByteArray,
        Self::DeltaLengthByteArray,
        Self::PlainLz4,
        Self::PlainZstd3,
        Self::RleDictZstd3,
        Self::DeltaByteArrayZstd3,
    ];

    /// Short display label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::RleDictionary => "RLE_DICT",
            Self::DeltaByteArray => "DELTA_BA",
            Self::DeltaLengthByteArray => "DELTA_LEN",
            Self::PlainLz4 => "PLAIN+LZ4",
            Self::PlainZstd3 => "PLAIN+Zstd3",
            Self::RleDictZstd3 => "RLE_DICT+Zstd3",
            Self::DeltaByteArrayZstd3 => "DELTA_BA+Zstd3",
        }
    }
}

/// Static-dispatch container for an encoded Parquet/block baseline.
#[derive(Debug, Clone)]
pub enum BaselineBlock {
    RleDictionary(RleDictBlock),
    DeltaByteArray(DeltaByteArrayBlock),
    DeltaLengthByteArray(DeltaLengthByteArrayBlock),
    PlainLz4(PlainLz4Block),
    PlainZstd3(PlainZstd3Block),
    RleDictZstd3(RleDictZstd3Block),
    DeltaByteArrayZstd3(DeltaByteArrayZstd3Block),
}

impl BaselineBlock {
    /// Encode a block of rows with the requested baseline codec.
    #[must_use]
    pub fn encode(kind: BaselineKind, rows: &[&[u8]]) -> Self {
        match kind {
            BaselineKind::RleDictionary => Self::RleDictionary(RleDictBlock::encode(rows)),
            BaselineKind::DeltaByteArray => Self::DeltaByteArray(DeltaByteArrayBlock::encode(rows)),
            BaselineKind::DeltaLengthByteArray => {
                Self::DeltaLengthByteArray(DeltaLengthByteArrayBlock::encode(rows))
            }
            BaselineKind::PlainLz4 => Self::PlainLz4(PlainLz4Block::encode(rows)),
            BaselineKind::PlainZstd3 => Self::PlainZstd3(PlainZstd3Block::encode(rows)),
            BaselineKind::RleDictZstd3 => Self::RleDictZstd3(RleDictZstd3Block::encode(rows)),
            BaselineKind::DeltaByteArrayZstd3 => {
                Self::DeltaByteArrayZstd3(DeltaByteArrayZstd3Block::encode(rows))
            }
        }
    }

    /// Honest total serialized bytes (header + dictionary + row offsets/lengths + payload).
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        match self {
            Self::RleDictionary(b) => b.serialized_bytes,
            Self::DeltaByteArray(b) => b.serialized_bytes,
            Self::DeltaLengthByteArray(b) => b.serialized_bytes,
            Self::PlainLz4(b) => b.serialized_bytes,
            Self::PlainZstd3(b) => b.serialized_bytes,
            Self::RleDictZstd3(b) => b.serialized_bytes,
            Self::DeltaByteArrayZstd3(b) => b.serialized_bytes,
        }
    }

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        match self {
            Self::RleDictionary(b) => b.decode_all(out, row_offsets),
            Self::DeltaByteArray(b) => b.decode_all(out, row_offsets),
            Self::DeltaLengthByteArray(b) => b.decode_all(out, row_offsets),
            Self::PlainLz4(b) => b.decode_all(out, row_offsets),
            Self::PlainZstd3(b) => b.decode_all(out, row_offsets),
            Self::RleDictZstd3(b) => b.decode_all(out, row_offsets),
            Self::DeltaByteArrayZstd3(b) => b.decode_all(out, row_offsets),
        }
    }

    /// Decode a single row at `row_id`.
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        match self {
            Self::RleDictionary(b) => b.decode_row(row_id, out),
            Self::DeltaByteArray(b) => b.decode_row(row_id, out),
            Self::DeltaLengthByteArray(b) => b.decode_row(row_id, out),
            Self::PlainLz4(b) => b.decode_row(row_id, out),
            Self::PlainZstd3(b) => b.decode_row(row_id, out),
            Self::RleDictZstd3(b) => b.decode_row(row_id, out),
            Self::DeltaByteArrayZstd3(b) => b.decode_row(row_id, out),
        }
    }

    /// Evaluate `contains(row, needle)` over the entire block (`RLE_DICTIONARY` uses its native
    /// dictionary-level filter; other baselines decode & scan).
    pub fn filter_contains(
        &self,
        needle: &[u8],
        out_matches: &mut Vec<bool>,
        scratch: &mut Vec<u8>,
        offsets: &mut Vec<u32>,
    ) {
        if let Self::RleDictionary(b) = self {
            b.filter_contains(needle, out_matches);
            return;
        }
        self.decode_all(scratch, offsets);
        let n = offsets.len().saturating_sub(1);
        out_matches.clear();
        out_matches.reserve(n);
        for i in 0..n {
            let s = offsets[i] as usize;
            let e = offsets[i + 1] as usize;
            out_matches.push(slice_contains(&scratch[s..e], needle));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{Regime, generate_column};

    #[test]
    fn all_parquet_baselines_roundtrip_all_8_regimes() {
        let mut out = Vec::new();
        let mut offsets = Vec::new();
        let mut row_buf = Vec::new();

        for regime in Regime::ALL {
            let col = generate_column(regime, 16 * 1024);
            let rows = col.rows();
            for kind in BaselineKind::ALL {
                let block = BaselineBlock::encode(kind, &rows);
                block.decode_all(&mut out, &mut offsets);
                assert_eq!(offsets.len(), rows.len() + 1, "{kind:?} on {regime:?}");
                for (i, &expected) in rows.iter().enumerate() {
                    let s = offsets[i] as usize;
                    let e = offsets[i + 1] as usize;
                    assert_eq!(
                        &out[s..e],
                        expected,
                        "decode_all mismatch {kind:?} {regime:?} row {i}"
                    );
                }
                // Spot-check random access on first, middle, last rows
                for &idx in &[0, rows.len() / 2, rows.len().saturating_sub(1)] {
                    block.decode_row(idx, &mut row_buf);
                    assert_eq!(
                        row_buf.as_slice(),
                        rows[idx],
                        "decode_row mismatch {kind:?} {regime:?} row {idx}"
                    );
                }
            }
        }
    }
}
