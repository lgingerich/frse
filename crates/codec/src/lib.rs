//! Unified portable-SIMD columnar string codec (`fearless_simd`).

#![deny(unsafe_code)]

pub mod block;
pub mod config;
pub mod profiler;
pub mod radix;
pub mod sym_engine;

pub use block::{AnchorMode, ResidualMode, VectraBlock, VectraCodec};
pub use config::{AblationFlags, CodecConfig, CodecError, Preset, SlaObjective};
pub use profiler::{CalibrationReport, ColumnTelemetry, WarehouseProfiler};
pub use sym_engine::SeedDictionary;
