# Python reference

A small, pure-Python version of [FRSE](../../README.md), written for learning. It implements the core two-stage `AnchorMode × ResidualMode` model (`Direct`, `Delta16`, `WholeDictionary`, `const_prefix`, `Radix`, `Symbol`, `Raw`) from [`crates/frse/src/`](../../crates/frse/src/) and intentionally omits Rust-only production extensions: `RowLz`, Token-0 `LongPrefix`, recursive compressed `DICT_PAGE`s, SIMD, NULLs, checksums, wire-format hardening, and query kernels. It is not meant for real use.

```bash
cd docs/python_reference
uv run main.py   # encodes 10 kinds of string columns and verifies every row decodes back
```

## How it maps to the Rust code

| Concept | Python | Rust |
|---|---|---|
| Block: frame + residual, `O(1)` row decode | [`frse_block.py`](frse_block.py) | [`src/page/mod.rs`](../../crates/frse/src/page/mod.rs), [`src/page/decode/mod.rs`](../../crates/frse/src/page/decode/mod.rs) |
| Choosing the frame and residual from a sample | [`selection.py`](selection.py) | [`src/page/encode/plan.rs`](../../crates/frse/src/page/encode/plan.rs) |
| Encoding residuals | [`residual.py`](residual.py) | [`src/page/encode/residual.rs`](../../crates/frse/src/page/encode/residual.rs) |
| Phrase compression (`Symbol`) | [`symbol.py`](symbol.py) | [`src/codecs/symbol/`](../../crates/frse/src/codecs/symbol/mod.rs) |
| Templates and bit-packing (`SkeletonNibble16`, `Nibble16`, `Radix64`) | [`radix.py`](radix.py) | [`src/codecs/radix/`](../../crates/frse/src/codecs/radix/mod.rs) |
| Dictionary ids per row | [`mini_block.py`](mini_block.py) | [`src/codecs/mini_block.rs`](../../crates/frse/src/codecs/mini_block.rs) |
| Mode enums and helpers | [`common.py`](common.py) | [`src/page/layout.rs`](../../crates/frse/src/page/layout.rs), [`src/util/`](../../crates/frse/src/util/mod.rs) |

Start with [`main.py`](main.py), then read the files in the order above.
