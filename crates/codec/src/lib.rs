//! Unified portable-SIMD columnar string codec (`fearless_simd`).

pub mod block;
pub mod config;
pub mod profiler;
pub mod prototypes;
pub mod radix;
pub mod simd_kernels;
pub mod sym_engine;

pub use block::{AnchorMode, ResidualMode, VectraBlock, VectraCodec};
pub use config::{AblationFlags, CodecConfig, CodecError, Preset, SlaObjective};
pub use profiler::{CalibrationReport, ColumnTelemetry, WarehouseProfiler};
pub use sym_engine::SeedDictionary;
