# Vectra (`super-dollop`)

Unified, 100% safe, portable-SIMD (`fearless_simd`) columnar string codec with strict `O(1)` random access and compressed-domain query execution.

## Layout

One Rust package, `vectra`. The library is the whole of `src/`; everything else exists to test or benchmark it.

- [`src/`](src): Core `VectraCodec` / `VectraBlock` implementation (`#![deny(unsafe_code)]`, zero `core::arch` / `std::arch` / `asm!` / FFI). See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map.
- [`tests/integration/`](tests/integration): Roundtrip, query and wire-safety integration tests.
- [`benches/vectra/`](benches/vectra): Head-to-head benchmark CLI comparing `VectraCodec` against official C++ and Parquet/block baselines across real-world and synthetic suites, plus the deterministic 8-regime synthetic corpus (`corpus.rs`, shared with the tests) and the Parquet/block baselines (`RLE_DICT`, `DELTA_BA`, `DELTA_LEN`, `PLAIN+LZ4`, `PLAIN+Zstd3`, `RLE_DICT+Zstd3`, `DELTA_BA+Zstd3`).
- [`benches/ffi/`](benches/ffi): `official_baselines`, a separate dev-only crate of thin FFI wrappers around official upstream C++ implementations (`cwida/fsst` FSST-8/12, `Hedi-Chehaidar/optfsst` OptFSST-8/12, `gargiulofrancesco/onpair_cpp` OnPair16). It keeps all `unsafe` and C++ behind a crate boundary. Its build script links prebuilt libraries from the untracked `.bench_vendor/`; without that directory it builds nothing, so tests still pass but the `vectra` bench fails to link.
- [`.datasets/`](.datasets/): Real-world 92-column benchmark corpus (`.datasets/real92/`), downloader (`.datasets/fetch_real92.py`), and reference baseline CSV (`.datasets/final_real92.csv`).

## Building & Testing

> Note: `.cargo/config.toml` configures `kache` as `rustc-wrapper`. Prefix commands with `RUSTC_WRAPPER=""` if `kache` is not installed.

```bash
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo nextest run --all-targets --all-features   # needs .bench_vendor/; CI runs --lib --tests
```

## Running Benchmarks

`cargo bench` builds with the `release` profile settings (fat LTO, one codegen unit). Use `--profile release-profiling` to keep symbols for a profiler.

```bash
# 8 synthetic regimes vs official C++ (FSST-8/12, OptFSST-8/12, OnPair16) & Parquet baselines
cargo bench --bench vectra -- official_synth

# 92 real-world string columns (.datasets/real92/)
cargo bench --bench vectra -- real92
cargo bench --bench vectra -- real92 --filter url --csv /tmp/urls.csv
cargo bench --bench vectra -- real92 --full

# Compressed-domain queries (eq, starts_with, lt, contains) vs official C++ FSST-8 & OnPair16
cargo bench --bench vectra -- queries

# Named presets & WarehouseProfiler + SeedDictionary (@ 64 KB pages)
cargo bench --bench vectra -- presets

# Mechanism ablation study (anchors, radix, 4-quarter ILP, wide phrases, compressed queries)
cargo bench --bench vectra -- ablation

# Run official_synth, queries, presets, and ablation in sequence
cargo bench --bench vectra -- all
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries and hard invariants, and [RESEARCH_LOG.md](RESEARCH_LOG.md) for detailed experimental logs.

## License

MIT. See [LICENSE](LICENSE).
