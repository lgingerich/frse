# AGENTS.md

Read `docs/ARCHITECTURE.md` before non-trivial changes.

## Workflow & Behavior
- Ask before assuming when requirements, architecture, or intent are unclear.
- Think before coding on design or debugging; surface tradeoffs first.
- Stay strictly in scope: only edit files required by the task. Mention unrelated follow-ups instead of making them.
- **Pre-1.0 / breaking changes OK:** Breaking public API changes are fine—update callers directly instead of adding compatibility shims.
- **Autonomy & scope:** No ceremony on local ops (tests, builds, dead-code cleanup). Ask only before weakening lints/CI/profiles, adding dependencies, or destructive actions.
- **Small increments & doc hygiene:** Work in small chunks and commit per verified increment; delete completed temporary audit/plan `.md` files in the final commit.
- Admit uncertainty instead of guessing.
- No filler openers ("Great question", "Certainly"). Start with the answer or action; end with what changed and how it was verified.

## Design Invariants: Full-Domain Robustness
FRSE's singular goal is to be the best string encoding across **all** string workloads and **all** columnar file formats (Parquet, Vortex, Lance, DuckDB, Polars, Velox, Arrow). Never locally scope a design, sampler, heuristic, or optimization to one "typical" workload—stress-test every design against the full 4D domain:
- **Block sizes:** 1 row / tiny blocks (< 256 B) → 4–64 KiB pages → 1 MiB Parquet pages → 122K-row DuckDB groups → multi-hundred-MiB / 4 GiB (`BLOCK_UNCOMPRESSED_BYTES_MAX`) arrays (watching peak RAM and per-thread TLS).
- **Row lengths & skew:** 0 B all-empty → 1–3 B codes → 16–128 B strings → 64 KiB JSON/HTML → 10 MiB+ single blobs → bimodal mixtures (e.g., 99% 8 B + 1% 1 MiB outliers).
- **Nullability:** 0% NULL → 1 NULL in 1M+ rows (must not degrade O(sample) to O(N)) → 50% scattered → 99.9% clustered at start/middle/end → 100% NULL, under both `store_validity(true)` and `store_validity(false)`.
- **Distributions & entropy:** constant, low-cardinality enum, sorted/clustered runs, periodic (stride-8/32/64), bimodal (hot + unique), distribution shifts (first half ≠ second half), structured (UUID, URL, log, JSON, CJK/multibyte UTF-8), and high-entropy (hex, ULID/Base32, Base64, random/encrypted/compressed 256-byte binary).
- **Derive thresholds, never guess:** Prefer algorithms that eliminate thresholds altogether. Where a bound is irreducible, derive it from wire-format break-even algebra, information theory, or cache geometry, document the derivation in a brief comment, and lock it with a test or `const`/`assert!` so it cannot drift.

## Minimum Code That Works
Understand the problem and trace the real flow first, then stop at the first rung that holds:
1. Does this need to be built at all? (YAGNI)
2. Does a helper or pattern already exist in this repo? Reuse it.
3. Does `std`, the platform, or an existing dependency cover it? Use it.
4. Can it be one line? Make it one line.
5. Otherwise, write the minimum code that works.

- Deletion over addition; boring over clever; fewest files possible.
- Fix root causes, not symptoms: grep all callers of any shared function you touch and fix it once.
- Question overbuilt requests ("Do you need X, or does Y cover it?").
- When two stdlib options are the same size, pick the edge-case-correct one.
- Mark deliberate simplifications that cut a corner with a known ceiling (e.g., global lock, O(n^2) scan) with a comment naming the ceiling and upgrade path.
- Never cut corners on trust-boundary validation, data-loss prevention, security, or explicitly requested behavior. Non-trivial logic must leave one minimal runnable check behind.

## Rust & API Rules
`Cargo.toml` and `clippy.toml` enforce formatting, `unsafe` bans, docs, panics, complexity, and common perf lints. Beyond those:
- **Pure by default**: a function's result should depend only on its arguments. Reject invalid input with a typed error where the value is constructed; never silently clamp, default, or repair it. This is a default, not a ban: caches and scratch buffers that change speed but not results are fine.
- **No internal back-compat**: when internal semantics change, update the method/type and migrate callers. Never add parallel `*_trusted`/`*_unchecked` helpers or duplicate constructors.
- **Conversions on the type**: implement `Display`/`FromStr`, `From`/`TryFrom`/`AsRef`/`Borrow` rather than one-off `to_*`/`from_*` free functions.
- **Public APIs**: private fields with `pub fn` accessors; accept borrowed inputs (`&str`, `&[T]`) and return owned values unless zero-copy is explicit; keep external/wire types at crate boundaries; use identical accessor names across sibling types.
- **Integer types**: use fixed-width integers (`u8`–`u64`) for structs we define, wire formats, and public APIs (`u32` where a named block limit bounds the value, `u64` where it can exceed 4 GiB). Never put `usize` in a struct field we define. Validate external and wire inputs at the boundary with `try_from` returning a typed error (never clamp). Use `usize` naturally for locals, parameters, Rust slicing, indexing, SIMD, and internal algorithms, widening once at hot-path boundaries. A 64-bit `usize` is required (`const _: () = assert!(usize::BITS >= 64)` in `config.rs`).
- **Casts**: retype first so no cast is needed. Where a `Result` already exists, use `try_from(..)?`. Otherwise use one panicking helper that asserts the value fits (`u64 -> usize` is lossless under the 64-bit requirement). No silent `as` truncation.
- **Assertions**: internal invariants (programmer errors) get always-on `assert!` or `.expect("why")` with a message saying why the property must hold; `.unwrap()` stays banned. Untrusted or caller input (wire bytes, encode input, row ids, output buffers) returns a typed error, never a panic. `debug_assert!` is only for checks that cost O(n) or more on a hot path, with a comment saying why it is debug-only. Don't paper over an invariant with `unwrap_or`, `saturating_*`, `.ok()`, `let _ =`, or `.max(1)`; any fallback that stays carries a comment saying why it is correct.
- **Errors**: typed enums with hand-written `Display` and `std::error::Error` in libraries (no derive-macro dependency), `anyhow` in binaries/tests/examples, no `Box<dyn Error>`. Layer bottom-up with `From` impls (`leaf -> domain -> boundary`); leaf errors name the bad input/constraint. Avoid `map_err` unless injecting boundary-only context or crossing orphan-rule limits.
- **Performance**: measure a release-with-symbols build before optimizing, and keep the benchmark justifying any custom hasher. Keep hot paths zero-allocation, bounded, contiguous, and statically dispatched (`dyn Trait`/`Arc`/`Box` at boundaries). Never add `unsafe` for speed without measurements and sign-off.
- **Macro before micro**: profile cumulatively across representative workloads before tuning. When a hotspot appears, trace the full path into it and inspect surrounding/sibling code to ask *why* the work happens—prefer architectural fixes that eliminate work (zero-copy, lazy materialization, upstream selection/pushdown, or refactoring shared paths) over local micro-tweaks. Reserve local fixes for clear algorithmic wins (e.g., linear to binary search) or simple, contained improvements rather than layering micro-optimizations into spaghetti.

## TigerStyle Qualitative Rules
Principles that complement mechanical CI checks (`clippy`, `cargo xtask arch-check`) by keeping code readable, unit-safe, and invariant-obvious:
- **Verbose, unit-bearing names**: Prefer descriptive names with explicit units (`row_count`, `byte_offset`, `payload_len_bytes`, `bit_width`, `group_index`, `token_count`) over cryptic abbreviations (`n`, `off`, `len`, `w`, `cnt`, `idx`, `sz`) whenever units or roles could be confused—especially when byte offsets, row indices, token indices, and bit offsets sit side by side. Use big-endian noun/unit ordering (`src_byte_offset`, `dst_byte_offset`, `page_row_count`).
- **Paired assertions**: Assert non-trivial invariants at *both* producer and consumer (or precondition + postcondition). Use always-on `assert!` for cheap `O(1)` invariants and `debug_assert!` for hot inner-loop invariants (with a brief comment explaining why it is debug-only).
- **Explicit upper bounds**: Every loop, queue, scratch buffer, and wire scan must have an explicit, obvious upper bound.
- **Shallow control flow**: Prefer early returns, guard clauses, and flat `match` arms over deep nested `if`/`else` ladders.
- **"Why" comments, not "what" comments**: Every non-obvious bit-twiddle, SIMD swizzle, endian trick, or wire-layout invariant gets a 1–2 line comment explaining *why* it is sound.

## Tests
- Group integration tests under `tests/integration/main.rs` (plus `tests/live/main.rs` only for network/credentials) with submodules. Never place `.rs` files directly in `tests/` and never set `autotests = false`. Build fixture paths from `env!("CARGO_MANIFEST_DIR")`.
- Test observable contracts, invariants, edge cases, and failure isolation—not implementation details or incidental formatting.
- Prefer real fixtures for formats/parsers and small local fakes over mocks. Write a behavior-named regression test before fixing a reproducible bug; use property tests for parsers and round-trips.
- No arbitrary sleeps in async tests; use explicit synchronization or time control.

## Verification
After code changes, run the CI-equivalent checks (prefix with `RUSTC_WRAPPER=""` if `kache` is not installed):

```bash
cargo fmt --check
cargo xtask arch-check
CARGO_BUILD_WARNINGS=deny cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo test --doc
cargo check --release --all-features # when touching #[cfg(debug_assertions)] or hot paths
cargo nextest run --workspace --all-targets --all-features --no-tests pass # or: cargo test --workspace --all-targets --all-features
```
