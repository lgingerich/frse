//! FRSE (Framed Residual String Encoding) — portable-SIMD columnar string compression
//! (`fearless_simd`) with strict `O(1)` random access and compressed-domain query execution.
//!
//! Public API: [`FrseCodec`], [`FrseBlock`], [`SeedDictionary`], [`CodecConfig`], [`CodecScratch`],
//! [`release_thread_scratch`], [`CodecError`], [`AnchorMode`], [`ResidualMode`], and [`SymWidth`].
//!
//! Internal architecture is organized in three strict dependency tiers (plus leaf `config` and
//! `errors` modules):
//! - `util`: Pure byte/bitmap primitives and `FRSE` wire I/O (`WireSink`/`WireReader`).
//! - `codecs`: Self-contained compression building blocks (`mini_block`, `radix`, `sym`), each
//!   owning its encoding, decoding, wire format, and compressed-domain queries.
//! - `block`: Top-level columnar block orchestrating 1-hop anchor framing, MDL mode selection,
//!   block serialization, 4-quarter ILP batch decoding, random access, and query execution.
//!
//! # Example
//!
//! ```
//! use frse::{FrseBlock, FrseCodec};
//!
//! let rows: Vec<&[u8]> = vec![b"https://example.com/a", b"https://example.com/b"];
//! let block = FrseCodec::default().encode(&rows);
//! let wire = block.to_bytes();
//! assert_eq!(wire.len(), block.compressed_bytes());
//!
//! let decoded = FrseBlock::from_bytes(&wire, None)?;
//! assert!(decoded.starts_with(0, b"https://example.com/"));
//! assert!(decoded.contains(1, b"/b"));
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
    AnchorMode, CodecScratch, FrseBlock, FrseCodec, ResidualMode, release_thread_scratch,
};
pub use codecs::sym::{SeedDictionary, SymWidth};
pub use config::CodecConfig;
pub use errors::CodecError;
