#![expect(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "integration tests intentionally group multi-mode assertions in single test functions"
)]
#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helpers panic on bad fixtures; clippy's allow-*-in-tests stopped covering \
              them once this crate moved under crates/"
)]

// Bench-support modules shared with `benches/frse`: the synthetic corpus feeds the codec tests,
// and the Parquet/block baselines are roundtrip-tested here. The tests use only part of them.
#[expect(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/baselines.rs"]
mod baselines;
#[expect(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/corpus.rs"]
mod corpus;
#[expect(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/parquet_codecs.rs"]
mod parquet_codecs;

mod baselines_roundtrip;
mod codec_invariants;
mod columnar_io;
mod complexity_invariants;
mod memory_bounds;
mod nullability;
mod property_differential;
mod query_surface;
mod roundtrip;
mod row_bounds;
mod wire_golden;
mod wire_safety;

/// Build a [`frse::CodecConfig`] from values the test knows are in range.
#[cfg(feature = "ablation")]
fn test_config(symbols_max: u16, train_rounds: u8) -> frse::CodecConfig {
    frse::CodecConfig::default()
        .with_symbols_max(symbols_max)
        .and_then(|config| config.with_train_rounds(train_rounds))
        .unwrap()
}

/// Build a [`frse::CodecConfig`] mapped to the closest [`frse::CompressionLevel`] preset when
/// `ablation` overrides are disabled.
#[cfg(not(feature = "ablation"))]
fn test_config(symbols_max: u16, train_rounds: u8) -> frse::CodecConfig {
    let level = if symbols_max <= 256 {
        frse::CompressionLevel::Fast
    } else if train_rounds >= 5 {
        frse::CompressionLevel::Best
    } else {
        frse::CompressionLevel::Balanced
    };
    frse::CodecConfig::default().with_compression_level(level)
}
