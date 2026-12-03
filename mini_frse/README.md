# `mini_frse` — Minimal Educational FRSE in Python

A small, zero-dependency, pure-Python package implementing the core algorithms of **FRSE** (*Framed Residual String Encoding*), structured into bite-sized modules that mirror [`../src/`](../src/).

## What's Simplified vs. Production Rust (`src/`)

- **Algorithms intact:** All 4 Stage-1 anchor frames (`WholeDictionary`, `Stride8Prefix`, `PrefixDictionary`, `Direct`), all 6 Stage-2 residual codecs (`Empty`, `SkeletonNibble16`, `Nibble16`, `Radix64`, `Symbol`, `Raw`), PFOR sparse radix exceptions, 4-round conflict-aware `SymbolTable` training, monotone-stack LCP prefix mining, and **sample-based MDL selection** (32-row aligned chunk sampling, Chao2 cardinality extrapolation, and holdout prefix evaluation).
- **Systems machinery intentionally omitted:** Zero SIMD (`fearless_simd`), no scratch workspaces (`SymbolTrainScratch`), no custom hash tables (`PhraseIndex`, `Short2Map`), no wire deserialization hardening, no SQL `NULL` bitmaps or CRC32C, and no compressed-domain query kernels.
- **Simplified data layout:** Strings are stored as Python `list[bytes]` rather than the contiguous flat `Vec<u8>` + prefix-sum `offsets: Vec<u32>` buffers used in `src/`. That keeps the focus strictly on *how the compression and selection algorithms work*.

## Module Layout (Strictly Acyclic, Mirrors `src/`)

Start at [`main.py`](main.py) for the runnable 8-regime walkthrough and pipeline reading order:

```text
mini_frse/
├── main.py        # Start here: runnable 8-regime walkthrough + roundtrip verifier
├── block.py       # AnchorTable, MiniFrseBlock (O(1) decode_row), encode_block
├── select.py      # Phase 1 sample-based MDL: 32-row chunks, Chao2 extrapolation, holdout LCP mining
├── residual.py    # Phase 2 ResidualData + rate-ordered / MDL residual encoder
├── symbol.py      # Zero-escape U8 / U12 SymbolTable + 4-round conflict-aware pair-merge trainer
├── radix.py       # SkeletonTemplate, Nibble16 / Radix64 bit-packing, PFOR exception collector
├── mini_block.py  # 64-row O(1) MiniBlockIds (Constant RLE or minimal bit-packed)
└── common.py      # Mode enums (AnchorMode, ResidualMode, SymbolWidth) + lcp_len / compact_width
```

## Quickstart

Run `main.py` directly or as a module:

```bash
python3 mini_frse/main.py
# or:
python3 -m mini_frse
```

Or explore interactively in a Python REPL and force specific `AnchorMode × ResidualMode` combinations:

```python
from mini_frse import AnchorMode, ResidualMode, encode_block

rows = [f"https://api.example.com/v1/users/{row_idx:06d}".encode() for row_idx in range(128)]

auto = encode_block(rows)
print("Auto   :", auto.summary())
print(
    "Stride8:",
    encode_block(rows, force_anchor=AnchorMode.STRIDE8_PREFIX, force_residual=ResidualMode.NIBBLE16).summary(),
)
print(
    "Symbol :",
    encode_block(rows, force_anchor=AnchorMode.DIRECT, force_residual=ResidualMode.SYMBOL).summary(),
)

# Strict O(1) 1-hop random access:
assert auto.decode_row(42) == rows[42]
```

## Rosetta Stone: `mini_frse/` ↔ Production `src/`

| Concept | `mini_frse/` | Production Rust (`src/`) | What production adds |
| :--- | :--- | :--- | :--- |
| Entrypoint & 8-regime walkthrough | [`main.py`](main.py) | [`benches/`](../benches/), [`tests/`](../tests/) | Criterion benchmarks, property tests, adversarial fuzzers |
| Phase 1 × Phase 2 block & `O(1)` random access | [`block.py`](block.py) | [`src/block/mod.rs`](../src/block/mod.rs), [`src/block/decode/`](../src/block/decode/mod.rs) | `PrefixFrame`, flat `AnchorTable`, 4-quarter ILP SIMD batch decode, `RowError` bounds checks |
| Sample-based MDL, Chao2 & holdout prefix mining | [`select.py`](select.py) | [`src/block/encode/select.rs`](../src/block/encode/select.rs) | 4-byte head-bucket `O(m)` pre-filter, `NULL`-aware sampling, trained-table handoff |
| Phase 2 uniform residual coding | [`residual.py`](residual.py) | [`src/block/encode/mod.rs`](../src/block/encode/mod.rs), [`src/block/mod.rs`](../src/block/mod.rs) | Flat-buffer `RowSource`, zero-copy `FrseBlockRef`, `SeedDictionary` reuse |
| Zero-escape `U8`/`U12` `SymbolTable` & trainer | [`symbol.py`](symbol.py) | [`src/codecs/sym/`](../src/codecs/sym/mod.rs) | `SymbolEncoder`, `SymbolTrainScratch`, 4-way `PhraseIndex`, 64K LUT, 4-quarter `u8x16` SIMD decode |
| Constant-delimiter skeleton, 4b/6b radix & PFOR | [`radix.py`](radix.py) | [`src/codecs/radix/`](../src/codecs/radix/mod.rs) | `Alphabet16`/`Alphabet64`, SIMD shuffle LUT decode, bigram-entropy bypass, `RadixExceptions` |
| 64-row RLE / bit-packed IDs | [`mini_block.py`](mini_block.py) | [`src/codecs/mini_block.rs`](../src/codecs/mini_block.rs) | +8B branchless padded loads, canonical wire validation, `GroupKind` |
| Mode enums & helpers | [`common.py`](common.py) | [`src/block/mod.rs`](../src/block/mod.rs), [`src/util/`](../src/util/mod.rs) | `#[repr(u8)]` wire tags, `TryFrom<u8>`, `CodecError::InvalidTag` |
