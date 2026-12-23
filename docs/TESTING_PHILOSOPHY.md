# FRSE Testing Philosophy & Verification Architecture

This document defines the long-term testing, fuzzing, memory-safety, and formal-verification architecture for `frse` and `frse-arrow`. Its purpose is to catch real correctness, soundness, wire-safety, and boundary bugs across the full 4D string-encoding domain (block sizes × row lengths × nullability × distributions/entropy) without brittle tests or false-positive noise.

---

## Core Principle: Differential Oracle First, Zero Fabricated Bugs

Every fast path, specialized wire representation, SIMD kernel, and Arrow zero-copy adapter in FRSE is an optimization over a tiny, obviously-correct semantic model:

- A page represents `Vec<Option<Vec<u8>>>` (ordered rows, each either SQL `NULL` or an arbitrary byte slice `&[u8]`).
- Every encode/decode/view/random-access/filter/prune/Arrow operation MUST be byte-exact against a naive scalar oracle over `Vec<Option<Vec<u8>>>` (or, for `PagePruner`, satisfy the strict zero-false-negative invariant: `match_exists => might_contain == true`).
- Untrusted wire bytes passed to `FrsePage::open` MUST either return a typed `FrseError` or yield a `FrsePage` on which **every** downstream operation (`decode`, `into_pinned`, `filter`, `prune`, `rows`, `compute_min_max`, `whole_dictionary`, `frse-arrow` conversions) is panic-free, OOM-bounded by `O(wire_bytes)`, and free of undefined behavior.

---

## Current Coverage Audit & Blind Spots (Baseline at PR #15)

Before PR #15, FRSE already had strong integration test foundations (`crates/frse/tests/integration/`), a `proptest` differential harness (`property_differential.rs`), unit tests in `crates/frse-arrow/src/tests.rs`, and two `cargo-fuzz` targets (`frse_page_open`, `roundtrip`).

However, inspecting the suite against PR #15 (`FrsePinnedPage`, zero-expansion `WholeDictionary` views, `FLAG_CONSTANT`, `FLAG_FOLDED_VALIDITY`, `FLAG_LEX_SORTED_SYMS`, `SHARED_POOL_FLAG`, 4-quarter `SymbolTokIndexView`) exposes concrete blind spots:

| Area | Already Covered | Blind Spots to Close |
|---|---|---|
| **Differential `proptest`** | `FrsePage::decode()` (`all`, `row`, `row_into`, `range`, `indices`), basic filters (`eq`, `ne`, `lt`, `le`, `starts_with`, `ends_with`, `contains`, `is_null`) with/without `selection_mask` | Missing `FrsePinnedPage` (`all`, `all_into`, `all_views`, `row`, `row_into`, `range`, `range_views`, `indices`, `indices_views`, `mask`, `mask_range`); missing `all_views`/`range_views`/`indices_views`/`mask`/`mask_range`/`append_range` on `PageDecoder`; missing `gt`/`ge`/`between`/`in_values`/`like`/`ilike`/`ignore_ascii_case` filters & `row_range`; missing `FLAG_CONSTANT` + `FLAG_FOLDED_VALIDITY` explicit generators; missing 64-row `block_dir` boundary row counts (`63/64/65/127/128/129`) and `11/12/13B` view inline cutoffs in randomized fuzz/prop cases; missing `WholeDictView` zero-expansion & `EncodeInput::views` parity |
| **`frse-arrow` testing** | Hand-crafted unit tests in `crates/frse-arrow/src/tests.rs` | Zero `proptest` differential coverage of `frse-arrow` (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, `DictionaryArray`, sliced `NullBuffer`s, `range_to_*`, `take_to_*`, `mask_to_*`, `FLAG_CONSTANT` & `FLAG_FOLDED_VALIDITY` pages, non-UTF-8 rejection) |
| **Fuzzing (`fuzz/`)** | `frse_page_open` (raw bytes) and `roundtrip` (encode/decode only) | `frse_page_open` does not exercise `into_pinned()`, `all_views`/`range_views`/`indices_views`, `mask`/`mask_range`, `like`/`ilike`, or `frse-arrow` decoders; `roundtrip` does not test `FrsePinnedPage`, views, `PageFilter`, `PagePruner`, `WholeDictView` views, or `frse-arrow`; **no wire-mutation fuzzer** that starts from real encoded pages (covering all PR #15 flags/sections) and mutates them to reach deep validation/decode paths |
| **Memory safety (Miri)** | `#![deny(unsafe_code)]` in `crates/frse/src/` | No documented Miri command/scope covering `crates/frse` (safe + `fearless_simd` fallback) and `crates/frse-arrow`'s two audited `unsafe` `new_unchecked` Arrow constructors |
| **Formal verification (Kani)** | None | No bounded proofs for high-risk integer/offset/bounds arithmetic in `ValidatedLayout`, `FoldedValidityView`, and `SymbolTokIndexView` |

---

## The 6-Layer Testing Architecture

### Layer 1 — Differential Oracle First
Every public API and internal fast path is checked against a minimal scalar reference over `Vec<Option<Vec<u8>>>`:
- **Page & Decode parity:** `FrsePage::open` == `FrsePage::open_trusted` == `FrseBuf::as_page()` == `FrsePinnedPage` across:
  - `decode().all`, `all_into` (with dirty trailing slack), `all_views`
  - `decode().range`, `append_range`, `range_views`, `validity_range`
  - `decode().indices`, `indices_views`, `validity_indices`
  - `decode().mask`, `mask_range`
  - `decode().row`, `row_into` (exact-fit and padded buffers)
  - `rows().is_valid`, `byte_len`, `byte_lengths`, `byte_lengths_range`, `eq`, `ne`
  - `whole_dictionary()` (`id_at`, `unpack_ids*`, `try_for_each_id_chunk`, `materialize_dict`, `flat_bytes_range`, zero-expansion views)
  - `compute_min_max()`
- **Filter & Prune parity:** Every predicate (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `between`, `in_values`, `starts_with`, `ends_with`, `contains`, `like`, `is_null`, `is_not_null`) in both case-sensitive and `ignore_ascii_case()` (`ILIKE`) modes, across:
  - Full page, `with_selection_mask(...)`, and `with_row_range(...)`
  - Every physical layout: `PageKind::Constant`, `WholeDictionary` (flat & recursive `Delta16`/`Symbol`/`Radix`), `Direct`/`Delta16` × `Empty`/`Raw`/`Symbol(U8, U12, LongPrefix, SHARED_POOL_FLAG, FLAG_LEX_SORTED_SYMS)`/`Nibble16`/`SkeletonNibble16`/`Radix64`/`RowLz`
  - Zero-false-negative invariant for `PagePruner::might_contain*`
- **Arrow Adapter parity (`frse-arrow`):** Every Arrow encode (`StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, full & sliced with unaligned/aligned `NullBuffer`s) and decode (`to_*`, `range_to_*`, `take_to_*`, `mask_to_*`, `to_dictionary_string_array`) checked against scalar ground truth, including UTF-8 rejection on invalid bytes and split multibyte codepoints.

### Layer 2 — Adversarial Property-Based Testing (`proptest`)
Property tests use shrinking and deterministic replay seeds to explore the cross-product of:
- **Row counts & block boundaries:** `0, 1, 2, 7, 8, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257` (exercising 16-row `Delta16` groups, 64-row `MiniBlockIds` / `SymbolTokIndexView` `block_dir` / validity word boundaries, and partial tails).
- **Nullability shapes:** 0% NULL, 100% NULL, single non-null at start/middle/end, single NULL at start/middle/end, scattered NULLs, clustered NULL runs, and `FLAG_FOLDED_VALIDITY` (low-NULL pages where NULLs fold into `ROW_LENS` / `DICT_IDS`), under both `store_validity(true)` and `store_validity(false)`.
- **String length & content shapes:** `0, 1, 11, 12, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 272, 273` bytes (covering the `12B` German-string / Arrow `ByteView` inline threshold, 16B SIMD lanes, `LongPrefix` `17..=272B` bounds, and `RowLz` long strings); all-constant (`FLAG_CONSTANT`) with/without NULLs; non-UTF-8 binary & NUL (`0x00`/`0xFF`) bytes; multi-byte UTF-8 (`é`, `🦀`, `İ`/`K` for ASCII-only `ILIKE` boundary checks); SQL `LIKE` metacharacters (`%`, `_`, `\`, trailing `\`, consecutive `%%%`, `_` over multibyte UTF-8); high-entropy hex/Base64/random bytes; and sorted/prefix-heavy inputs triggering `FLAG_LEX_SORTED_SYMS` and `SHARED_POOL_FLAG`.
- **Encoder/decoder option combinations:** `checksum ∈ {false, true}`, `store_validity ∈ {false, true}`, `whole_dictionary ∈ {false, true}`, `EncodeInput::{slices, offsets, views}`, and reusable `FrseEncoder` across heterogeneous pages (testing cached `SymbolTable` invalidation/retraining).

### Layer 3 — Coverage-Guided Fuzzing (`fuzz/`)
Fuzzing runs with `debug-assertions = true` and `overflow-checks = true` (pinned in `fuzz/Cargo.toml`) across three complementary targets:
1. **`frse_page_open` (Untrusted Raw Bytes):** Feeds arbitrary bytes to `FrsePage::open` and, on `Ok(page)`, exercises **all** downstream surfaces (`open_trusted`, `verify_checksum`, `into_pinned`, `decode` including `views`/`mask`/`mask_range`/`range`/`indices`/`row`/`row_into`, `whole_dictionary`, `filter` including `like`/`ilike`/`in_values`/`between`/`with_selection_mask`, `prune`, `rows`, `compute_min_max`, and `frse-arrow` binary/string decoders) with strict panic-free and OOM-bounded invariants.
2. **`wire_mutate` (Structure-Aware Wire Mutation):** Generates a valid encoded page spanning all PR #15 modes/flags (`FLAG_CONSTANT`, `FLAG_FOLDED_VALIDITY`, `FLAG_LEX_SORTED_SYMS`, `SHARED_POOL_FLAG`, 4-quarter `tok_index`, `WholeDictionary` flat & recursive, `Radix` + PFOR, `RowLz`, `Symbol` U8/U12/LongPrefix, checksummed & unchecksummed), applies fuzzer-driven byte/bit/length/section mutations, and feeds the mutated wire to `FrsePage::open` + full downstream exercise. This bypasses magic/header rejection and drives libFuzzer directly into deep section validators and decoders.
3. **`roundtrip` (Structure-Aware Differential):** Generates diverse columns (including constant, folded-validity, 64-row boundary, LIKE/ILIKE, non-UTF-8, and multi-page reused-encoder sequences) and differentially verifies `FrsePage`, `FrsePinnedPage`, zero-expansion views, `PageFilter`, `PagePruner`, `WholeDictView`, and `frse-arrow` against the scalar oracle.

### Layer 4 — Memory Safety & UB Verification (Miri & Sanitizers)
- `crates/frse/src/` enforces `#![deny(unsafe_code)]`; `crates/frse-arrow/src/decode.rs` isolates two audited `unsafe` blocks (`GenericByteViewArray::new_unchecked` and `GenericByteArray::new_unchecked`).
- **Miri (`cargo +nightly miri test`):** Run against `crates/frse` unit tests (exercising `fearless_simd` scalar fallback under Miri, pointer-free slice/bitmap/wire logic) and `crates/frse-arrow` tests (directly checking the two `unsafe` Arrow constructors under Stacked Borrows / Tree Borrows, uninitialized-memory, and bounds checks). Use `MIRIFLAGS="-Zmiri-disable-isolation"` only if a test touches env/clock; prefer pure isolated tests.
- **Sanitizers (ASan / UBSan):** On x86_64/aarch64 Linux/macOS where native SIMD intrinsics execute (`fearless_simd` NEON/AVX2/AVX-512), run `RUSTFLAGS="-Zsanitizer=address"` on nightly to verify SIMD-dispatched paths that Miri executes via scalar fallback.

### Layer 5 — Surgical Formal Verification (Kani)
Bounded model checking via `cargo kani` is reserved for small, pure, high-leverage arithmetic and bounds-validation kernels where an off-by-one or integer overflow could cause a panic or soundness violation in untrusted-wire handling:
- `ValidatedLayout::parse` header/directory arithmetic (no overflow, exact section coverage, reserved-flag rejection).
- `FoldedValidityView` word/bit extraction and `valid_count` bounds.
- `SymbolTokIndexView` `block_dir` and linear-slope `row_tok_span` bounds (proving `start <= end <= total_tokens` for any validated index).
Every Kani proof harness MUST be gated under `#[cfg(kani)]`, stay strictly bounded, and complete in **< 3 minutes** (target: < 30 seconds).

### Layer 6 — Regression Permanence, Unit-Test Discipline & CI Tiers
- **Role of Unit Tests (Strict Scope):**
  - **Do NOT** use unit tests to try to prove general correctness via redundant happy-path boilerplate or brittle internal-mirror tests — differential `proptest` and coverage-guided fuzzers own state-space exploration.
  - **DO** use unit tests strictly for:
    1. **Permanent `< 1 ms` regression locks** distilled from every shrunk `proptest`, fuzzer, Miri, or static-audit bug (committed before or atomically with the fix, locked permanently in `crates/frse/tests/integration/` or `crates/frse-arrow/src/tests.rs`).
    2. **Exact boundary & wire-golden pinning** (`0`-row pages, `63/64/65` block boundaries, `12`-byte inline view threshold, `u32::MAX` overflow guards, `WIRE_VERSION = 1` golden bytes).
    3. **Fast-path & exact error-contract assertions** — things differential oracles do not check (e.g., confirming `FLAG_CONSTANT` / `FLAG_LEX_SORTED_SYMS` / `WholeDictionary` fast paths actually fired, and asserting exact `FrseError` variants on malformed inputs).
    4. **Sub-second inner-loop dev feedback.**
- **Tier 1 — PR CI (`.github/workflows/ci.yml`):**
  - `check` (`ubuntu-24.04`, x86_64):
    - `cargo fmt --all -- --check`
    - `CARGO_BUILD_WARNINGS=deny cargo clippy --locked --workspace --all-targets --all-features -- -D warnings`
    - `RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --exclude official_baselines --no-deps --all-features`
    - `cargo test --locked --doc --workspace --exclude official_baselines`
    - `cargo nextest run --locked --workspace --exclude official_baselines --lib --tests --all-features --no-tests pass`
    - x86_64 AVX2 SIMD tier (`RUSTFLAGS="-C target-cpu=x86-64-v3"`) and scalar fallback (`RUSTFLAGS="-C target-feature=-avx2,-sse4.2"`) across `frse` and `frse-arrow`
  - `macos-neon` (`macos-latest`, ARM64 NEON): lean fast `cargo nextest run --locked -p frse -p frse-arrow --lib --tests --all-features --no-tests pass` (with `Swatinem/rust-cache`, skipping redundant `fmt`/`clippy`/`doc`)
  - `msrv` (`ubuntu-24.04`, Rust `1.89.0`): verifies declared MSRV compiles and passes all unit/integration/doc tests
- **Tier 2 — Nightly & Manual Deep Verification (`.github/workflows/nightly.yml`, `cron: "0 6 * * *"` + `workflow_dispatch`):**
  - `deep-proptest`: `PROPTEST_CASES=512` differential runs across `frse` and `frse-arrow`
  - `fuzz`: cached 10-minute (`-max_total_time=600`) libFuzzer campaigns across `frse_page_open`, `wire_mutate`, and `roundtrip` (with `actions/cache` on `fuzz/corpus/` and crash artifact upload)
  - `miri`: `cargo +nightly miri test` on `frse-arrow` (`unsafe` Arrow constructors) and `frse` (`layout`, `bitmap`, `tok_index`, `symbol::wire`)
  - `kani`: `cargo kani -p frse --lib --no-default-features` on the bounded `#[cfg(kani)]` harnesses
