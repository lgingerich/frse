//! Unified portable-SIMD columnar string codec (`fearless_simd`).
//!
//! Provides [`VectraCodec`] and [`VectraBlock`] for compressing arbitrary byte-string columns with
//! strict `O(1)` random access (`<= 1` anchor hop), exact `VCT1` wire roundtrip, and first-class
//! compressed-domain queries (`byte_len`, `eq`, `row_eq`, `hash_row`, `starts_with`, `cmp_bound`,
//! `lt`, `gt`, `cmp_rows`, `contains`, and vectorized `filter_*` bitmaps).
//!
//! # Example
//!
//! ```
//! use vectra::{VectraBlock, VectraCodec};
//!
//! let rows: Vec<&[u8]> = vec![b"https://example.com/a", b"https://example.com/b"];
//! let block = VectraCodec::default().encode(&rows);
//! let wire = block.to_bytes();
//! assert_eq!(wire.len(), block.compressed_bytes());
//!
//! let decoded = VectraBlock::from_bytes(&wire, None)?;
//! assert!(decoded.starts_with(0, b"https://example.com/"));
//! assert!(decoded.contains(1, b"/b"));
//! # Ok::<(), vectra::CodecError>(())
//! ```

#![deny(unsafe_code)]
#![warn(missing_docs)]

mod block;
mod config;
mod mini_block;
mod profiler;
mod radix;
mod sym;
mod wire;

pub use block::{AnchorMode, ResidualMode, VectraBlock, VectraCodec};
pub use config::{AblationFlags, CodecConfig, CodecError, Preset, SlaObjective};
pub use profiler::{CalibrationReport, ColumnTelemetry, WarehouseProfiler};
pub use sym::{SeedDictionary, SymWidth};
