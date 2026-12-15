# Benchmarks

`cargo bench --bench frse` compares FRSE against the official C++ string codecs (FSST, OptFSST, OnPair16) and Parquet/block baselines (`RLE_DICT`, `DELTA_BA`, `DELTA_LEN`, `DELTA_LEN+Zstd3`, `Zstd-CDict`, `PLAIN+LZ4`, `PLAIN+Zstd3`, `RLE_DICT+Zstd3`, `DELTA_BA+Zstd3`), using a fair SIMD two-byte `Dec+Scan` substring baseline (`simd_contains`).

- [`frse/`](frse): the benchmark CLI (`real.rs` is the canonical runner for all real-world and synthetic suites).
- [`ffi/`](ffi): dev-only FFI wrappers (`official_baselines`) around the upstream C++ codecs, linked against prebuilt libraries in `.bench_vendor/`. Not needed to build or test the library.
- [`scripts/`](../../../scripts):
  - `setup_bench_vendor.sh`: fetches pinned upstream C++ revisions (`cwida/fsst`, `Hedi-Chehaidar/optfsst`, `gargiulofrancesco/onpair_cpp`) and builds `.bench_vendor/`.
  - `fetch_corpus.py`: builds the canonical Parquet-native analytical corpus (`.datasets/corpus/`) with exact Arrow NULL bitmaps, multiline UTF-8, real Public BI Tableau SQL predicates, and a strict workbook/source-level **Dev vs Held-Out** split (`dev/` vs `heldout/`).
  - `fetch_real92.py`: fetches the 92-column OptFSST-paper real-world string corpus (`.datasets/real92/`), selectable via `--split real92` for paper comparability.

`cargo bench` builds with the `release` profile settings (fat LTO, one codegen unit). Use `--profile release-profiling` to keep symbols for a profiler.

```bash
# 0. One-time setup: build pinned upstream C++ baselines into .bench_vendor/
./scripts/setup_bench_vendor.sh

# 8 synthetic regimes vs official C++ (FSST-8/12, OptFSST-8/12, OnPair16) & Parquet baselines
cargo bench --bench frse -- official_synth

# Canonical real-world corpus (.datasets/corpus/) — defaults to --split dev (keeps heldout sealed!)
python3 scripts/fetch_corpus.py --split all
cargo bench --bench frse -- real --split dev --block-kb 1024 --queries
cargo bench --bench frse -- real --split dev --block-kb 64
cargo bench --bench frse -- real --split dev --max-symbols 256
cargo bench --bench frse --features ablation -- real --split dev --no-whole-dict
cargo bench --bench frse --features ablation -- real --split dev --no-prefix
cargo bench --bench frse --features ablation -- real --split dev --no-radix
cargo bench --bench frse -- real --split heldout --block-kb 1024 --queries

# Legacy 92-column OptFSST-paper corpus (.datasets/real92/)
python3 scripts/fetch_real92.py
cargo bench --bench frse -- real --split real92
cargo bench --bench frse -- real --split real92 --filter url --csv /tmp/urls.csv

# Compressed-domain queries (eq, starts_with, lt, contains) vs official C++ FSST-8 & OnPair16
cargo bench --bench frse -- queries

# Predicate-pushdown selectivity sweep (0.1%..100%): pushdown + late materialization vs full decode+scan
cargo bench --bench frse -- selectivity
cargo bench --bench frse -- selectivity --block-kb 64

# CodecConfig sweep (@ 64 KB pages)
cargo bench --bench frse -- configs

# Public query APIs that `queries` skips: scalar row calls (`eq`, `ne`, `byte_len`),
# `might_contain_prefix`, block filters (`filter_eq`, `filter_starts_with`, `filter_ends_with`,
# `filter_between`, `filter_contains_ignore_ascii_case`, `filter_lt`), and `filter_in` at 4..200
# needles (best of 5 rounds per cell).
# Small blocks expose per-call costs that 1 MiB blocks hide.
cargo bench --bench frse -- apis
cargo bench --bench frse -- apis --block-kb 4

# 4D adversarial stress matrix (size, row length, nullability, entropy, skew)
cargo bench --bench frse -- stress_4d

# Planner-vs-Oracle regret, granular feature ablation, and worst-20 error analysis
cargo bench --bench frse --features ablation -- oracle --split dev --block-kb 1024

# Cross-page FrseSharedDict vs self-contained FRSE, DL+Zstd3, and Zstd-CDict (32 KiB)
cargo bench --bench frse -- shared_dict --split dev --block-kb 64

# frse-arrow (crates/frse-arrow/benches/arrow.rs): encode_arrow, decode_all, and every
# FrsePageArrowExt decode (binary/string/view/dictionary arrays, range and take) on the same
# 8 synthetic regimes. `-` marks a decode the regime can't do (non-UTF-8 rows, no dictionary).
cargo bench -p frse-arrow --bench arrow
cargo bench -p frse-arrow --bench arrow -- --block-kb 4

# Run official_synth, queries, selectivity, configs, and apis in sequence
cargo bench --bench frse -- all
```

## Planned Scenarios

- **Pre-materialization filter pushdown cost across encodings (FRSE vs FSST vs OnPair vs Parquet/Arrow baselines):** Today Parquet (`arrow-rs`/`parquet`) and many columnar readers fully materialize string columns into Arrow arrays before evaluating filters and pruning rows. Proposals exist to push filters down directly into compressed/encoded data prior to materialization (not yet implemented in `arrow-rs`/`parquet`). Once/as that architecture is evaluated, a key tradeoff is how cheap vs. expensive pre-materialization filter pushdown actually is per encoding. Benchmark the end-to-end cost (filter evaluation + surviving-row materialization vs. full materialize-then-filter) across encodings (`FRSE`, `FSST`, `OnPair`, and Parquet baselines) across selectivity regimes and predicate types.

