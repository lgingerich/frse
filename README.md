# Vectra (`super-dollop`)

Unified, 100% safe, portable-SIMD (`fearless_simd`) columnar string codec with strict `O(1)` random access and compressed-domain query execution.

## Workspace Layout

- [`crates/codec`](crates/codec): Core `VectraCodec` / `VectraBlock` implementation (`#![deny(unsafe_code)]`, zero `core::arch` / `std::arch` / `asm!` / FFI).
  - `block.rs`: Self-describing `VCT1` block format, 1-hop Anchor Frame (`WholeDict`, `Stride8Prefix`, `MinedPrefix`, `Direct`), per-row residual dispatch, 4-quarter ILP SIMD decoding, `O(1)` random access, and compressed-domain queries (`eq`, `starts_with`, `lt`, `gt`, `contains`, `filter_*`, `row_eq`, `cmp_rows`, `hash_row`).
  - `sym_engine.rs`: Zero-escape triple-width phrase engine (`Sym8`, `U12`, `Sym16Wide` / `BitPacked`), OptFSST-inspired generation trainer, lossless 4-way Hash3 + L1d Short2 encoder, power-of-2 padded fixed-stride `table16`/`table32` decoders, `SeedDictionary`, and homomorphic Shift-And `NfaFilter`.
  - `radix.rs`: Pure `fearless_simd` algebraic radix & skeleton micro-codecs (`Nibble16`, `SkeletonNibble16`, `Radix64`) and compressed-domain nibble search.
  - `config.rs`: Orthogonal 3-knob `CodecConfig` (`decode_vs_ratio`, `encode_effort`, `max_dict_bytes`), named `Preset`s (`FastestDecode`, `BalancedDefault`, `HighRatio`, `FastestIngest`), `SlaObjective`, `AblationFlags`, and `CodecError`.
  - `profiler.rs`: Single-pass `WarehouseProfiler` (`ColumnTelemetry`, `CalibrationReport`) and column-level `SeedDictionary` builder for amortizing dictionary overhead across 64 KB pages.
- [`crates/official_baselines`](crates/official_baselines): Thin FFI wrappers (isolated strictly outside `crates/codec`) around official upstream C++ implementations (`cwida/fsst` FSST-8/12, `Hedi-Chehaidar/optfsst` OptFSST-8/12, `gargiulofrancesco/onpair_cpp` OnPair16).
- [`crates/baselines`](crates/baselines): Deterministic 8-regime synthetic corpus (`corpus.rs`) and Parquet/block baselines (`RLE_DICT`, `DELTA_BA`, `DELTA_LEN`, `PLAIN+LZ4`, `PLAIN+Zstd3`, `RLE_DICT+Zstd3`, `DELTA_BA+Zstd3`).
- [`crates/benchmarks`](crates/benchmarks): Head-to-head benchmark CLI comparing `VectraCodec` against official C++ and Parquet/block baselines across real-world and synthetic suites.
- [`.datasets/`](.datasets/): Real-world 92-column benchmark corpus (`.datasets/real92/`), downloader (`.datasets/fetch_real92.py`), and reference baseline CSV (`.datasets/final_real92.csv`).

## Building & Testing

> Note: `.cargo/config.toml` configures `kache` as `rustc-wrapper`. Prefix commands with `RUSTC_WRAPPER=""` if `kache` is not installed.

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release --all-targets
```

## Running Benchmarks

```bash
# 8 synthetic regimes vs official C++ (FSST-8/12, OptFSST-8/12, OnPair16) & Parquet baselines
cargo run --release -p benchmarks -- official_synth

# 92 real-world string columns (.datasets/real92/)
cargo run --release -p benchmarks -- real92
cargo run --release -p benchmarks -- real92 --filter url --csv /tmp/urls.csv
cargo run --release -p benchmarks -- real92 --full

# Compressed-domain queries (eq, starts_with, lt, contains) vs official C++ FSST-8 & OnPair16
cargo run --release -p benchmarks -- queries

# Named presets & WarehouseProfiler + SeedDictionary (@ 64 KB pages)
cargo run --release -p benchmarks -- presets

# Mechanism ablation study (anchors, radix, 4-quarter ILP, wide phrases, compressed queries)
cargo run --release -p benchmarks -- ablation

# Run official_synth, queries, presets, and ablation in sequence
cargo run --release -p benchmarks -- all
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries and hard invariants, and [RESEARCH_LOG.md](RESEARCH_LOG.md) for detailed experimental logs.

## License

MIT. See [LICENSE](LICENSE).
