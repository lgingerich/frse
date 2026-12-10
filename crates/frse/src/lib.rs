//! FRSE (Framed Residual String Encoding): adaptive, queryable string-column compression for
//! analytical engines and file formats.
//!
//! Strict `O(1)` random access, compressed-domain query execution, SQL `NULL` validity bitmaps,
//! flat-buffer columnar I/O, optional CRC32C integrity checksums, zero-copy borrowed views, and
//! portable SIMD via `fearless_simd`.
//!
//! # API Overview
//!
//! ## 1. Core Encode / Decode API
//!
//! Most callers only need [`FrseCodec`] (with optional [`CodecConfig`]), [`FrseBlock`],
//! [`DecodeOptions`], and [`BlockDecoder`] (`block.decode()`):
//!
//! ```
//! use frse::{FrseBlock, FrseCodec, DecodeOptions};
//!
//! let rows: Vec<&[u8]> = vec![b"https://example.com/a", b"https://example.com/b"];
//! let block = FrseCodec::default().encode(&rows)?;
//! let wire = block.to_bytes();
//! assert_eq!(wire.len() as u64, block.compressed_bytes());
//!
//! let decoded = FrseBlock::from_bytes(&wire, &DecodeOptions::default())?;
//!
//! // Full-block decode into reusable flat buffers.
//! let (mut data, mut offsets) = (Vec::new(), Vec::new());
//! decoded.decode().all(&mut data, &mut offsets);
//! assert_eq!(&data[offsets[0] as usize..offsets[1] as usize], b"https://example.com/a");
//!
//! // Strict O(1) single-row random access.
//! let mut row = Vec::new();
//! assert!(decoded.decode().row(1, &mut row)?);
//! assert_eq!(row, b"https://example.com/b");
//! # Ok::<(), frse::FrseError>(())
//! ```
//!
//! ## 2. Compressed-Domain Queries & Pruning
//!
//! Evaluate SQL predicates directly on compressed blocks without materializing columns:
//! - [`BlockFilter`] (`block.filter()`): vectorized 64-bit bitmap filters (`eq`, `ne`, `lt`,
//!   `le`, `gt`, `ge`, `between`, `in_values`, `starts_with`, `ends_with`, `contains`,
//!   `*_ignore_ascii_case`, `is_null`, `is_not_null`, `predicate`, plus `with_selection_mask`
//!   pushdown).
//! - [`FrseBlock`] pruning methods: lazy zone-map bounds (`value_min`, `value_max`) and
//!   zero-false-negative block pruning (`might_contain*`).
//! - [`RowQueries`] (`block.rows()`): `O(1)` / early-exit single-row predicates, row comparisons,
//!   and custom batch hashing (`hash_all_with`).
//!
//! ```
//! use frse::FrseCodec;
//!
//! let codec = FrseCodec::default();
//! let urls = codec.encode(&[
//!     b"https://shop.example.com/checkout/cart".as_slice(),
//!     b"https://shop.example.com/products/4410",
//!     b"https://shop.example.com/checkout/pay",
//! ])?;
//!
//! let mut hits = Vec::new();
//! urls.filter().starts_with(b"https://shop.example.com/checkout/", &mut hits)?;
//! assert_eq!(hits[0], 0b101); // rows 0 and 2
//! assert!(urls.rows().contains(2, b"/pay")?);
//! # Ok::<(), frse::FrseError>(())
//! ```
//!
//! ## 3. Engine Integration API
//!
//! For columnar engines (Arrow, Vortex, DuckDB, DataFusion) and `mmap` page caches:
//! - [`EncodeInput`] + [`ColumnOffset`]: zero-staging encoding directly from Arrow/DuckDB flat
//!   value + offset buffers (`i32`, `u32`, `i64`) and LSB-first validity bitmaps.
//! - [`FrseBlockRef`]: zero-copy cold-page handle (`from_bytes_checksummed`, `from_bytes_trusted`)
//!   for `O(1)` metadata, `total_raw_bytes`, and radix pruning before materializing via `as_block`.
//! - [`WholeDictionaryExport`] (`block.as_whole_dictionary()`): zero-expansion dictionary export
//!   for Arrow `DictionaryArray` / `StringViewArray` construction.
//!
//! ## Limits & Errors
//!
//! - [`BLOCK_ROWS_MAX`], [`BLOCK_UNCOMPRESSED_BYTES_MAX`]: wire-format per-block ceilings.
//! - [`FrseError`]: `#[non_exhaustive]` typed error.
//!
//! For Apache Arrow integration (`StringArray`, `LargeStringArray`, `StringViewArray`,
//! `DictionaryArray`, etc.), see the companion `frse-arrow` crate.
//!
//! Requires a 64-bit (or wider) target: the crate refuses to compile where `usize` is narrower
//! than 64 bits (for example `wasm32`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod block;
mod codecs;
mod config;
mod errors;
mod util;

#[doc(hidden)]
pub use block::{AnchorMode, ResidualMode};
pub use block::{
    BlockDecoder, BlockFilter, DecodeOptions, EncodeInput, FrseBlock, FrseBlockRef, FrseCodec,
    RowQueries, WholeDictionaryExport,
};
#[doc(hidden)]
pub use codecs::symbol::SymbolWidth;
pub use config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX, CodecConfig};
pub use errors::FrseError;
pub use util::input::ColumnOffset;
