//! Parquet/block baseline columnar string codecs.
//!
//! Official upstream C++ symbol/phrase baselines (FSST-8/12, OptFSST-8/12, OnPair16) live in
//! `benches/ffi`.

use crate::parquet_codecs::{
    DeltaByteArrayBlock, DeltaByteArrayZstd3Block, DeltaLengthByteArrayBlock,
    DeltaLengthByteArrayZstd3Block, PlainLz4Block, PlainZstd3Block, RleDictBlock,
    RleDictZstd3Block,
};

/// All 8 Parquet and general-compressor baseline codecs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaselineKind {
    RleDictionary,
    DeltaByteArray,
    DeltaLengthByteArray,
    PlainLz4,
    PlainZstd3,
    RleDictZstd3,
    DeltaByteArrayZstd3,
    DeltaLengthByteArrayZstd3,
}

impl BaselineKind {
    /// All Parquet/block baselines in canonical reporting order.
    pub const ALL: [Self; 8] = [
        Self::RleDictionary,
        Self::DeltaByteArray,
        Self::DeltaLengthByteArray,
        Self::PlainLz4,
        Self::PlainZstd3,
        Self::RleDictZstd3,
        Self::DeltaByteArrayZstd3,
        Self::DeltaLengthByteArrayZstd3,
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
            Self::DeltaLengthByteArrayZstd3 => "DELTA_LEN+Zstd3",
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
    DeltaLengthByteArrayZstd3(DeltaLengthByteArrayZstd3Block),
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
            BaselineKind::DeltaLengthByteArrayZstd3 => {
                Self::DeltaLengthByteArrayZstd3(DeltaLengthByteArrayZstd3Block::encode(rows))
            }
        }
    }

    /// Honest total serialized bytes (header + dictionary + row offsets/lengths + payload).
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        match self {
            Self::RleDictionary(block) => block.serialized_bytes,
            Self::DeltaByteArray(block) => block.serialized_bytes,
            Self::DeltaLengthByteArray(block) => block.serialized_bytes,
            Self::PlainLz4(block) => block.serialized_bytes,
            Self::PlainZstd3(block) => block.serialized_bytes,
            Self::RleDictZstd3(block) => block.serialized_bytes,
            Self::DeltaByteArrayZstd3(block) => block.serialized_bytes,
            Self::DeltaLengthByteArrayZstd3(block) => block.serialized_bytes,
        }
    }

    /// Decode the entire block sequentially into reusable `out` and `row_offsets`.
    pub fn decode_all(&self, out: &mut Vec<u8>, row_offsets: &mut Vec<u32>) {
        match self {
            Self::RleDictionary(block) => block.decode_all(out, row_offsets),
            Self::DeltaByteArray(block) => block.decode_all(out, row_offsets),
            Self::DeltaLengthByteArray(block) => block.decode_all(out, row_offsets),
            Self::PlainLz4(block) => block.decode_all(out, row_offsets),
            Self::PlainZstd3(block) => block.decode_all(out, row_offsets),
            Self::RleDictZstd3(block) => block.decode_all(out, row_offsets),
            Self::DeltaByteArrayZstd3(block) => block.decode_all(out, row_offsets),
            Self::DeltaLengthByteArrayZstd3(block) => block.decode_all(out, row_offsets),
        }
    }

    /// Decode a single row at `row_id`.
    pub fn decode_row(&self, row_id: usize, out: &mut Vec<u8>) {
        match self {
            Self::RleDictionary(block) => block.decode_row(row_id, out),
            Self::DeltaByteArray(block) => block.decode_row(row_id, out),
            Self::DeltaLengthByteArray(block) => block.decode_row(row_id, out),
            Self::PlainLz4(block) => block.decode_row(row_id, out),
            Self::PlainZstd3(block) => block.decode_row(row_id, out),
            Self::RleDictZstd3(block) => block.decode_row(row_id, out),
            Self::DeltaByteArrayZstd3(block) => block.decode_row(row_id, out),
            Self::DeltaLengthByteArrayZstd3(block) => block.decode_row(row_id, out),
        }
    }
}
