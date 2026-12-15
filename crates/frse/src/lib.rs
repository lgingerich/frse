//! FRSE (Framed Residual String Encoding): adaptive, queryable string-column compression for
//! analytical engines and file formats.
//!
//! Strict `O(1)` random access, compressed-domain query execution, SQL `NULL` validity bitmaps,
//! flat-buffer columnar I/O, optional CRC32C integrity checksums, zero-copy borrowed pages, and
//! portable SIMD via `fearless_simd`.
//!
//! # API Overview
//!
//! ## 1. Core Encode / Decode API
//!
//! Most callers only need [`FrseCodec`] (with optional [`CodecConfig`]), [`FrseBuf`],
//! [`FrsePage`], [`DecodeOptions`], and [`PageDecoder`] (`page.decode()`):
//!
//! ```
//! use frse::{DecodeOptions, FrseCodec, FrsePage};
//!
//! let rows: Vec<&[u8]> = vec![b"https://example.com/a", b"https://example.com/b"];
//! let buf = FrseCodec::default().encode(&rows)?;
//! let wire = buf.as_bytes();
//! assert_eq!(wire.len(), buf.compressed_bytes());
//!
//! let page = FrsePage::open(wire, &DecodeOptions::default())?;
//!
//! // Full-page decode into reusable flat buffers.
//! let (mut data, mut offsets) = (Vec::new(), Vec::new());
//! page.decode().all(&mut data, &mut offsets);
//! assert_eq!(&data[offsets[0] as usize..offsets[1] as usize], b"https://example.com/a");
//!
//! // Strict O(1) single-row random access.
//! let mut row = Vec::new();
//! assert!(page.decode().row(1, &mut row)?);
//! assert_eq!(row, b"https://example.com/b");
//! # Ok::<(), frse::FrseError>(())
//! ```
//!
//! ## 2. Compressed-Domain Queries & Pruning
//!
//! Evaluate SQL predicates directly on zero-copy compressed pages without materializing columns:
//! - [`PageFilter`] (`page.filter()`): vectorized 64-bit bitmap filters (`eq`, `ne`, `lt`, `le`,
//!   `gt`, `ge`, `between`, `in_values`, `starts_with`, `ends_with`, `contains`, `like`,
//!   `*_ignore_ascii_case`, `is_null`, `is_not_null`, `predicate`, plus `with_selection_mask`
//!   pushdown).
//! - [`PagePruner`] (`page.prune()`): strictly `O(1)` / `O(log D)` zero-false-negative page
//!   pruning (`might_contain*`), plus explicit [`FrsePage::compute_min_max`].
//! - [`PageRows`] (`page.rows()`): `O(1)` / early-exit single-row metadata and predicates.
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
//! let page = urls.as_page();
//!
//! let mut hits = Vec::new();
//! page.filter().starts_with(b"https://shop.example.com/checkout/", &mut hits)?;
//! assert_eq!(hits[0], 0b101); // rows 0 and 2
//! assert!(page.rows().eq(2, b"https://shop.example.com/checkout/pay")?);
//! # Ok::<(), frse::FrseError>(())
//! ```
//!
//! ## 3. Engine Integration API
//!
//! For columnar engines (Arrow, Vortex, DuckDB, DataFusion) and `mmap` page caches:
//! - [`EncodeInput`] + [`ColumnOffset`]: zero-staging encoding directly from Arrow/DuckDB flat
//!   value + offset buffers (`i32`, `u32`, `i64`), 16-byte German-string views, and LSB-first
//!   validity bitmaps.
//! - [`FrseBuf<B>`] & [`FrsePage<'a>`]: zero-copy page handles (`open`, `open_trusted`,
//!   `open_with_dict`, `open_trusted_with_dict`, `verify_checksum`) with `O(1)` trusted open and
//!   zero payload copies.
//! - [`FrseSharedDict`]: pure byte-serializable `"FRSD"` v1 external symbol dictionary amortizing
//!   symbol-table bytes and BPE training across multiple pages (`train_shared_dict`,
//!   `encode_with_dict`, `open_with_dict`).
//! - [`WholeDictView`] (`page.whole_dictionary()`): zero-expansion dictionary export for Arrow
//!   `DictionaryArray` / `StringViewArray` construction and zero-copy buffer slicing.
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
    DecodeOptions, EncodeInput, FrseBuf, FrseCodec, FrseEncoder, FrsePage, FrseSharedDict,
    PageDecoder, PageFilter, PagePruner, PageRows, SizeEstimate, WholeDictView,
};
#[doc(hidden)]
pub use codecs::symbol::SymbolWidth;
pub use config::{BLOCK_ROWS_MAX, BLOCK_UNCOMPRESSED_BYTES_MAX, CodecConfig, CompressionLevel};
pub use errors::FrseError;
pub use util::input::ColumnOffset;
