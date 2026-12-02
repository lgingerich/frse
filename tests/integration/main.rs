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
mod roundtrip;
mod wire_safety;
