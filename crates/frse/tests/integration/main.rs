#![allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "integration tests intentionally group multi-mode assertions in single test functions"
)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helpers panic on bad fixtures; clippy's allow-*-in-tests stopped covering them once this crate moved under crates/"
)]

// Bench-support modules shared with `benches/frse`: the synthetic corpus feeds the codec tests,
// and the Parquet/block baselines are roundtrip-tested here. The tests use only part of them.
#[allow(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/baselines.rs"]
mod baselines;
#[allow(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/corpus.rs"]
mod corpus;
#[allow(dead_code, reason = "shared with benches/frse")]
#[path = "../../benches/frse/parquet_codecs.rs"]
mod parquet_codecs;

mod baselines_roundtrip;
mod codec_invariants;
mod columnar_io;
mod memory_bounds;
mod nullability;
mod property_differential;
mod query_surface;
mod repo_rules;
mod roundtrip;
mod row_bounds;
mod wire_golden;
mod wire_safety;

/// Build a [`frse::CodecConfig`] from values the test knows are in range.
fn test_config(max_symbols: usize, train_rounds: u8) -> frse::CodecConfig {
    frse::CodecConfig::default()
        .with_max_symbols(max_symbols)
        .and_then(|config| config.with_train_rounds(train_rounds))
        .unwrap()
}
