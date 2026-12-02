// Bench-support modules shared with `benches/vectra`: the synthetic corpus feeds the codec tests,
// and the Parquet/block baselines are roundtrip-tested here. The tests use only part of them.
#[allow(dead_code, reason = "shared with benches/vectra")]
#[path = "../../benches/vectra/baselines.rs"]
mod baselines;
#[allow(dead_code, reason = "shared with benches/vectra")]
#[path = "../../benches/vectra/corpus.rs"]
mod corpus;
#[allow(dead_code, reason = "shared with benches/vectra")]
#[path = "../../benches/vectra/parquet_codecs.rs"]
mod parquet_codecs;

mod baselines_roundtrip;
mod roundtrip;
mod wire_safety;
