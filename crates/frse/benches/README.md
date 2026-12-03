# Benchmarks

`cargo bench --bench frse` compares FRSE against the official C++ string codecs (FSST, OptFSST, OnPair16) and Parquet/block baselines (`RLE_DICT`, `DELTA_BA`, `DELTA_LEN`, `PLAIN+LZ4`, `PLAIN+Zstd3`, and others).

- [`frse/`](frse): the benchmark CLI.
- [`ffi/`](ffi): dev-only FFI wrappers (`official_baselines`) around the upstream C++ codecs, linked against prebuilt libraries in `.bench_vendor/`. Not needed to build or test the library.
- [`.datasets/`](../../../.datasets): the 92-column real-world string corpus, its downloader, and a baseline reference CSV.

`cargo bench` builds with the `release` profile settings (fat LTO, one codegen unit). Use `--profile release-profiling` to keep symbols for a profiler.

```bash
# 8 synthetic regimes vs official C++ (FSST-8/12, OptFSST-8/12, OnPair16) & Parquet baselines
cargo bench --bench frse -- official_synth

# 92 real-world string columns (.datasets/real92/)
cargo bench --bench frse -- real92
cargo bench --bench frse -- real92 --filter url --csv /tmp/urls.csv
cargo bench --bench frse -- real92 --full

# Compressed-domain queries (eq, starts_with, lt, contains) vs official C++ FSST-8 & OnPair16
cargo bench --bench frse -- queries

# CodecConfig (max_symbols / train_rounds) sweep & cross-page SeedDictionary (@ 64 KB pages)
cargo bench --bench frse -- configs

# Run official_synth, queries, and configs in sequence
cargo bench --bench frse -- all
```
