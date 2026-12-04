#!/usr/bin/env bash
# The CI `check` job, runnable locally. CI and agents both run this file, so it cannot drift.
set -euo pipefail
cd "$(dirname "$0")/.."

# Lints are mostly `warn` so local builds keep going; this fails on any warning, including
# Cargo's own lints, which `-D warnings` does not reach.
export CARGO_BUILD_WARNINGS=deny RUSTDOCFLAGS="-D warnings"
# kache is a local-only build cache.
command -v kache >/dev/null || export RUSTC_WRAPPER=""

cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo doc --locked --workspace --exclude official_baselines --no-deps --all-features
cargo test --locked --doc --workspace --exclude official_baselines
# Not `--all-targets`: the `frse` bench links C++ baselines from the untracked `.bench_vendor/`.
# Clippy above still type-checks it.
cargo nextest run --locked --workspace --exclude official_baselines --lib --tests --all-features --no-tests pass
