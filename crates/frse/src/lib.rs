//! FRSE (Framed Residual String Encoding): adaptive, queryable string-column compression for
//! analytical engines and file formats.
//!
//! Strict `O(1)` random access, compressed-domain query execution, SQL `NULL` validity bitmaps,
//! flat-buffer columnar I/O, optional CRC32C integrity checksums, zero-copy borrowed views, and
//! portable SIMD via `fearless_simd`.
//!
//! Public API: [`FrseCodec`], [`FrseBlock`], [`FrseBlockRef`], [`SeedDictionary`],
//! [`CodecConfig`], [`EncodeInput`], [`EncodeOptions`], [`ReadOptions`], [`DecodeLimits`],
//! [`CodecScratch`], [`release_thread_scratch`], [`CodecError`], [`RowError`],
//! [`BLOCK_ROWS_MAX`], [`BLOCK_UNCOMPRESSED_BYTES_MAX`], [`BlockDecoder`], [`BlockFilter`],
//! [`AsciiCiBlockFilter`], [`RowQueries`], [`BlockPruner`], [`AnchorMode`], [`ResidualMode`],
//! [`SymbolWidth`], [`ColumnOffset`], [`WholeDictionaryExport`], [`CompareOp`], [`InSet`],
//! [`Collation`], [`BinaryCollation`], [`AsciiCaseInsensitiveCollation`], and
//! [`verify_block_checksum`].
//!
//! For Apache Arrow integration (`StringArray`, `LargeStringArray`, `StringViewArray`,
//! `DictionaryArray`, etc.), see the companion `frse-arrow` crate.
//!
//! Requires a 64-bit (or wider) target: the crate refuses to compile where `usize` is narrower
//! than 64 bits (for example `wasm32`).
//!
//! Internal architecture is organized in three strict dependency tiers (plus leaf `config` and
//! `errors` modules):
//! - `util`: Pure byte/bitmap/CRC32C/input-source primitives and `FRSE` wire I/O
//!   (`WireSink`/`WireReader`).
//! - `codecs`: Self-contained compression building blocks (`mini_block`, `radix`, `symbol`), each
//!   owning its encoding, decoding, wire format, and compressed-domain queries.
//! - `block`: Top-level columnar block orchestrating 1-hop anchor framing, MDL mode selection,
//!   block serialization, borrowed zero-copy views, 4-quarter ILP batch decoding, columnar I/O,
//!   random access, pruning, and query execution.
//!
//! # Example
//!
//! ```
//! use frse::{FrseBlock, FrseCodec, ReadOptions};
//!
//! let rows: Vec<&[u8]> = vec![b"https://example.com/a", b"https://example.com/b"];
//! let block = FrseCodec::default().encode(&rows)?;
//! let wire = block.to_bytes();
//! assert_eq!(wire.len() as u64, block.compressed_bytes());
//!
//! let decoded = FrseBlock::from_bytes(&wire, &ReadOptions::default())?;
//! assert!(decoded.rows().starts_with(0, b"https://example.com/")?);
//! assert!(decoded.rows().contains(1, b"/b")?);
//! # Ok::<(), frse::CodecError>(())
//! ```

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod block;
mod codecs;
mod config;
mod errors;
mod util;

pub use block::{
    AnchorMode, AsciiCaseInsensitiveCollation, AsciiCiBlockFilter, BinaryCollation, BlockDecoder,
    BlockFilter, BlockPruner, CodecScratch, Collation, CompareOp, EncodeInput, EncodeOptions,
    FrseBlock, FrseBlockRef, FrseCodec, InSet, ReadOptions, ResidualMode, RowQueries,
    WholeDictionaryExport, release_thread_scratch, verify_block_checksum,
};
pub use codecs::symbol::{SeedDictionary, SymbolWidth};
pub use config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX, CodecConfig, DecodeLimits};
pub use errors::{CodecError, RowError};
pub use util::input::ColumnOffset;
