# TigerStyle review of `frse`

A review of this repository against [TIGER_STYLE.md](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md).

It describes `main` at commit `a41e93b`, on Dec 2, 2026 at 10:05 PM CT.

## 1. Summary

The repo matches TigerStyle on dependencies, tooling, formatting, error handling at its boundaries, and hot-loop shape. It is far from the two rules TigerStyle makes most concrete: assertion density, and small functions with few parameters.

Priorities, in order:

1. Stop discarding the `decode_range` result in the two batch loops.
2. Name the remaining bare constants and assert their relationships at compile time.
3. Add assertions per block and per 64-row group, and `debug_assert!` inside kernels.
4. Add a round-trip fuzz target and run fuzzing in CI.
5. Shrink parameter lists, then lower the function-length limit toward 70.

## 2. Scorecard

Counts cover non-test code in `src/`: 18,290 lines and 657 functions.

| TigerStyle rule | Status | Evidence |
|---|---|---|
| Assertions, at least 2 per function | Far off | 7 assertions; 653 functions have none |
| Check arguments | Met for caller input | Every per-row call checks its row id and buffer and returns an error (section 4) |
| 70-line function limit | Partial | 62 functions over 70 lines; the lint limit is 120 |
| Few parameters | Off | 41 `too_many_arguments` exemptions |
| All errors handled | Mostly | Two discarded `decode_range` results |
| Limits on everything | Partial | Block and config limits are named and enforced; four probe loops are unbounded |
| Compile-time assertions | Minimal | Two |
| Explicitly sized types | Partial | 416 `as usize` casts and 176 narrowing casts |
| No recursion | Met | None |
| Strictest warnings | Partial | `clippy::all` plus function-size lints; no cast lints |
| Zero dependencies | Met in spirit | One, `fearless_simd`, which is what removes the need for `unsafe` |
| 100 columns, 4 spaces, formatter | Met | 25 lines over 100, in comments and strings |
| Static allocation at startup | Not applicable | A library; caller-owned buffers are the analogue |

## 3. What already fits

- **Hot loops** are standalone functions that take primitive arguments and no `self`.
- **Untrusted input** returns typed errors, uses checked arithmetic, and bounds allocation by wire size.
- **Memory safety is structural.** `unsafe` is denied, so every slice index is already an implicit assertion.
- **One dependency.** `CodecError` has hand-written `Display` and `Error` impls, so users of the crate build two crates and run no derive macro.
- **`CodecError` is `#[non_exhaustive]`,** so adding a variant is not a breaking change. Callers need a catch-all arm when they `match` on it.
- **No caller-supplied row id or buffer can cause a panic or a wrong answer.** Per-row calls return `RowError`, which is small enough to return in registers (section 4).
- **Configuration is validated where it is constructed.** `CodecConfig` rejects out-of-range values with `InvalidConfig` and is used exactly as written; nothing is clamped. `AGENTS.md` states the rule as "Pure by default".
- **Tests:** fuzz targets, a property-based differential suite and golden wire vectors.
- **Tooling:** the benchmark driver is Rust, CI is pinned, and Cargo skips crate versions newer than three days.

## 4. Row ids: errors, not panics

### The rule

Every per-row call returns a `Result` and rejects a bad row id with `RowError::OutOfBounds`. A too-small output buffer is rejected with `RowError::BufferTooSmall`. No id or buffer a caller passes in can cause a panic or return another row's data.

This covers 19 methods on `FrseBlock` (`byte_len`, `is_valid`, `is_null`, `decode_row`, `decode_row_into_slice`, `decode_row_exact`, `eq`, `ne`, `row_eq`, `cmp_rows`, `hash_row`, `starts_with`, `ends_with`, `contains`, `cmp_bound`, `lt`, `le`, `gt`, `ge`), `is_valid` and `is_null` on `FrseBlockRef`, and `value`, `id_at`, `unpack_ids` and `unpack_ids_range` on `WholeDictExport`.

Batch calls (`decode_range`, `decode_indices`, `copy_validity_range`, `copy_validity_indices`, `decode_all_into`) and the two fallible row calls on `FrseBlockRef` can fail in other ways too, so they return `CodecError`. They report a bad id, range or buffer as the same `RowError`, wrapped in `CodecError::Row`. There is no second spelling of these conditions.

The guarantee is about caller input. A bug inside `frse` can still trip an internal invariant check, and those stay loud. A probe of 10,528 filter, pruning and hashing calls with short or oversized selection masks and empty, 10 KB and binary needles produced no panics.

### Why it matters here

`WholeDict` stores ids in 64-row groups. An unchecked row id just past the end of the block lands in the last group's padding and finds a valid dictionary entry, so the call returns a real-looking value for a row that does not exist. Slice bounds checks do not catch it. `tests/integration/row_bounds.rs` pins the behavior on every layout, with row counts that are not multiples of 64.

### Where bad row ids come from

| Source | Example | Kind of error |
|---|---|---|
| Derived from the block itself | `0..num_rows`, or bits set in a filter bitmap this block produced | In range unless the caller has a bug |
| Rebased from a wider coordinate | A file row number minus the page's first row | Caller bug: off-by-one, or the wrong page |
| Carried across blocks | A selection vector applied to a page with fewer rows | Caller bug |
| Integer conversion | A `u64` row number truncated to `u32` | Caller bug |
| Read from storage or the network | Position-delete files, index postings, join indices | Bad data: can be corrupt or hostile |

### What other systems do

Parquet mostly avoids the question: its encodings decode a page sequentially, so the encoding layer never receives a row id. The question arises in systems that offer random access.

| System | Bad bytes from storage | Bad index from the caller |
|---|---|---|
| Arrow (Rust) | Error | `array.value(i)` panics. `take` panics by default and returns an error when `check_bounds` is set |
| Vortex (hosts FSST and ALP) | Error | Returns an error; nearly every call returns a result |
| DuckDB | Error | Internal error; the database is marked invalid until restart |
| `fsst-rs` | Not applicable | No row concept; the caller owns the offsets |

`frse` follows Vortex. It runs inside someone else's process, where a panic unwinds the host's query and, with `panic = "abort"`, ends the host's process. TigerStyle's "programmer errors crash" fits an application that owns its process; the part that transfers to a library is the rule underneath it, never continue with a wrong answer.

Sources: [Arrow `take` kernel](https://arrow.apache.org/rust/src/arrow_select/take.rs.html), [Arrow `TakeOptions`](https://docs.rs/arrow/latest/arrow/compute/struct.TakeOptions.html), [Vortex `scalar_at`](https://docs.rs/crate/vortex-array/0.23.0/source/src/compute/scalar_at.rs), [Vortex operations vtable](https://docs.rs/crate/vortex-array/0.59.4/source/src/vtable/operations.rs), [DuckDB internal errors](https://duckdb.org/docs/current/dev/internal_errors), [`fsst-rs` `Decompressor`](https://docs.rs/fsst-rs/0.5.10/fsst/struct.Decompressor.html). The Vortex row describes the versions linked.

### The error type

`RowError` has two variants, each carrying one `u32`: `OutOfBounds { index }` and `BufferTooSmall { required }`. It is 8 bytes, sized so that every result a per-row call returns fits in registers. A compile-time assertion pins that.

| Return type | Size with `RowError` | Size with `CodecError` |
|---|---|---|
| `Result<bool, _>` | 8 bytes | 48 bytes |
| `Result<usize, _>` | 16 bytes | 48 bytes |
| `Result<Option<usize>, _>` | 16 bytes | 48 bytes |

`RowError` converts into `CodecError` with `?`, as `CodecError::Row`, and the number survives into the message: "row or dictionary index 100 out of bounds". `CodecError` has no other variant for these conditions, so a host matches one pattern.

Two `u32` values per variant would not fit: `Result<Option<usize>, _>` grows to 24 bytes and is returned through memory. That is why the error names the index but not the block's row count, which the caller already has.

### Measured cost

Five per-row calls were timed against the previous commit, in one binary, on identical blocks. Figures are the median change across five block layouts and two row orders, averaged over two runs.

| Call | Before, ns per row | Inlined | Not inlined |
|---|---|---|---|
| `byte_len` | 0.4 to 2.6 | +14% | +6% |
| `eq` | 2 to 13 | +4% | +2% |
| `starts_with` | 7 to 17 | +2% | +1% |
| `cmp_bound` | 7 to 19 | +1% | +2% |
| `decode_row_into_slice` | 3 to 15 | +5% | +9% |
| All cells | | +4% | +2% |

How to read it:

- **The typical cost is about 0.2 ns per row.**
- **`byte_len` is the exception because it was almost free.** On framed blocks a sequential loop ran at 0.40 ns per row and now runs at 0.60 ns, which is +50% in that one case. This is the bounds check itself; an unconditional panic costs the same.
- **`decode_row_into_slice` also pays for the buffer check.** The check is folded into each decode path, where the row length is already known. Layering it on top instead cost +75% on dictionary blocks, because it looked the id up twice.
- **Below "fits in registers", the error's size does not matter.** A code-only one-byte enum, this 8-byte enum and an 8-byte struct all measured the same. A 48-byte error cost +89% in one not-inlined case.
- **The vectorized filters and batch decoders are untouched.** They do not go through these calls.

**Other calls, measured separately against the commit before they changed:**

| Call | Change | Note |
|---|---|---|
| `decode_row_exact`, inlined | +2% | Result shrank from 48 to 16 bytes; no measurable gain |
| `decode_row_exact`, not inlined | +1% | Dictionary blocks +4%, others flat |
| `decode_range` | 0% | Error path only |
| `decode_indices` | +1% | Error path only |

Marking the error constructors `#[cold]` was tried and not kept: it moved cells in both directions with no net change.

Single cells move by 10% to 20% in either direction between builds from code layout alone: one `cmp_bound` cell was +38% with the code-only enum and is within 5% with this one. The medians are the reliable figures.

Limits of the measurement: one machine (Apple M3 Max), synthetic 65,536-row blocks, release build with link-time optimization, no x86 run. A control that timed the previous commit against itself stayed within 2.1%.

## 5. Other findings

**Two discarded errors reuse buffers.** `src/block/query/scalar.rs:362` and `src/block/query/prune.rs:136` write `let _ = self.decode_range(...)`, then index `buf` and `offs`, which are reused across loop iterations. The errors look impossible there. If one ever fired, the loop would hash or compare the previous batch's bytes without any signal.

**Assertions cover almost nothing.** There are seven: five `debug_assert!` and two compile-time checks. Nothing asserts that offsets are monotonic, that a prefix length fits its anchor, or that bytes written equal bytes expected. The 31 `unreachable!()` calls encode real invariants, but most carry no message.

**Some limits are still implicit.**

- `Short2Map::build` and `FlatPhraseSet::insert_if_new` probe with a bare `loop` that ends only if the table has a free slot. Sizing makes that true today; nothing asserts it.
- The header length `11` is a bare literal at four code sites.
- `DECODE_BUFFER_PADDING` exists and is used in 20 places, but about 29 bare `+ 64` sites remain, and they mix the SIMD pad with the 64-row group size.
- `MAX_PHRASE_LEN` is defined twice, as `u8` in `sym/mod.rs` and as `usize` in `sym/train.rs`.

**Functions were kept short by widening their signatures.** Only two functions are exempt from the 120-line lint (three more exceed it in the in-progress edits), but 41 carry a `too_many_arguments` exemption, and `filter.rs` is 2,653 lines. TigerStyle asks for few parameters and much logic inside.

**Row ids have no single type.** The API takes `usize` ids and `&[u32]` index lists, and `RowError` reports a `u32` index that saturates for larger values.

**Hidden latency.** The zone map is computed on first use (`prune.rs`, `zone_map_bounds`) by decoding the block. A pruning call meant to avoid a decode can cost one.

**Inline attributes contradict `AGENTS.md`.** There are 367 `#[inline]` attributes, 177 of them `always`. The rule asks for a benchmark justifying each.

**Fuzzing is narrow and manual.** The three targets cover deserialization only, and CI does not run them. The property suite runs 48 cases.

## 6. What not to adopt

- **Banning `usize`.** Rust indexing needs it. Fix the public row-id type and enable `clippy::cast_possible_truncation` instead.
- **Dropping `fearless_simd`.** It is what makes the no-`unsafe` guarantee possible.
- **Static allocation at startup.** A library cannot own the process. Keep the caller-owned buffer and scratch APIs.
- **A mass rename.** Abbreviations are heavy (`vw`, `l`, `nc`, `anc`, `ps`, `pe`), but fix them as functions are touched, and use index, count and size naming in new code.

## 7. Suggested order

1. Handle the two discarded `decode_range` results.
2. Named constants for the header length and the row-group size, one `MAX_PHRASE_LEN`, and `const` assertions relating them.
3. Assertions per block and per 64-row group; `debug_assert!` in kernels. I believe cargo-fuzz enables debug assertions unless run with `-O`, so fuzzing would exercise them; confirm before relying on it.
4. Round-trip fuzz target; fuzzing in CI on a schedule.
5. Group decode state into small structs to shrink parameter lists, then lower the line limit from 120 toward 70. This is a restructuring and needs sign-off.

## 8. Open decisions

- **Function size:** stay at 120 lines, or ratchet toward 70 once parameter lists shrink?

## Appendix: how the numbers were produced

- **Function and assertion counts:** a brace-matching script over `src/`, cutting each file at its `#[cfg(test)] mod`. Lengths are raw line counts, so they run higher than clippy's, which skips comments and blank lines. Treat the counts as close, not exact.
- **Benchmark:** a separate crate linking the commit before each change and the commit after it side by side (`f3883ca` for the per-row calls, `2e0b4c0` for `decode_row_exact` and the batch calls). Five layouts (`WholeDict`, nullable `WholeDict`, `PrefixDict` with `Sym`, `Direct` with `Sym`, `Direct` with `Nibble16`), sequential and shuffled row ids, 31 samples per cell with the variant order rotated each sample. The error-type comparison was an earlier run against a scratch copy with the variants added.
- **TigerStyle rules:** read from the document's source on Dec 2, 2026.

The benchmark and its scratch copies were in `/tmp` and are not part of the repo.
