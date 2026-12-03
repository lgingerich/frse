# FRSE — Framed Residual String Encoding

> [!NOTE]
> FRSE is in active development and is not production-ready yet.

**FRSE** *(pronounced "freeze")* is adaptive, queryable string-column compression for analytical engines and file formats. One encoding fits itself to whatever each column holds, and the data stays filterable and randomly accessible while compressed.

## Why

Strings are the hardest column type to compress well, and there is no single best way to do it. Columnar formats ship a menu of string encodings instead, each strong in one situation and weak in the others:

| Approach | Encodings | Strong on | Weak on |
|---|---|---|---|
| Dictionary | Parquet `RLE_DICTIONARY`, Arrow `DictionaryArray` | Low-cardinality columns (`status`, `country`) | Mostly-unique values: IDs, URLs, free text |
| Prefix / delta | Parquet `DELTA_BYTE_ARRAY` (front coding) | Sorted keys, URLs, and file paths with shared prefixes | Unsorted data; reading one value means decoding the values before it |
| Symbol tables | FSST (DuckDB, Vortex) | Free-form text with repeated substrings | Random-looking tokens, hashes, UUIDs |
| Block compression | Parquet `PLAIN` + Snappy, LZ4, or Zstd | Good ratio on almost anything | Reading one value means decompressing the whole block; no filtering without decompressing |

So someone has to pick an encoding per column, ahead of time, and a wrong pick costs space or speed. Real columns also rarely fit one box: a UUID column with a few `"N/A"` rows, or a URL column that is half shared prefix and half unique path.

FRSE is one encoding meant to cover all of these cases. It inspects each block and combines the techniques above as the data warrants, so a status column, a URL column, a UUID column, and a free-text column each get a fitting layout with no tuning. Whatever layout it picks, two guarantees hold:

- **Read any row in `O(1)`**, without decompressing the rest of the block. Point lookups, joins, and fetching the handful of rows a filter matched stay cheap, instead of paying to decompress a whole block for one value.
- **Filter on compressed data.** Comparisons, prefix/suffix/substring matches, `IN`, `BETWEEN`, and `IS NULL` run directly on the encoded bytes.

## Highlights

- **Adaptive per block:** whole-value dictionaries, sorted or unsorted prefix sharing, fixed-shape templates (UUIDs, timestamps), small-alphabet packing (hex, Base64), or learned phrase compression, chosen automatically.
- **Outlier-tolerant:** rare values that break a block's pattern are stored on the side, so one `"N/A"` doesn't spoil a UUID column.
- **Fast filters:** `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `BETWEEN`, `starts_with`, `ends_with`, `contains`, `IS NULL`, and ASCII case-insensitive variants, with selection masks and block-level pruning.
- **Database-ready:** SQL `NULL` kept distinct from `""`, optional CRC32C checksums, zero-copy reads from borrowed bytes, and a decoder hardened against untrusted input.
- **Arrow support:** encode and decode Apache Arrow string, binary, view, and dictionary arrays directly.

## Usage

FRSE is implemented as a Rust library, `frse`, in safe Rust with no C or C++ dependencies. Its only dependency is [`fearless_simd`](https://crates.io/crates/fearless_simd), for portable SIMD.

```rust
use frse::FrseCodec;

// Two columns of a page-view log, each compressed into its own block.
let codec = FrseCodec::default();
let country = codec.encode(&[b"US", b"DE", b"CA", b"US"])?;
let url = codec.encode(&[
    b"https://shop.example.com/checkout/cart".as_slice(),
    b"https://shop.example.com/checkout/pay",
    b"https://shop.example.com/products/4410",
    b"https://shop.example.com/checkout/pay",
])?;

// WHERE country IN ('US', 'CA') AND url LIKE 'https://shop.example.com/checkout/%'
// Filters run on the compressed data and return one bit per row; the first narrows the second.
let (mut in_country, mut hits) = (Vec::new(), Vec::new());
country.filter_in(&[b"US", b"CA"], None, &mut in_country);
url.filter_starts_with(b"https://shop.example.com/checkout/", Some(&in_country), &mut hits);
assert_eq!(hits[0], 0b1001); // rows 0 and 3

// Read a matching row directly: O(1), no scan.
let mut row = Vec::new();
url.decode_row(3, &mut row)?;
assert_eq!(row, b"https://shop.example.com/checkout/pay");
```

### Apache Arrow

The companion [`frse-arrow`](crates/frse-arrow) crate encodes and decodes `StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, and `DictionaryArray` directly:

```rust
use arrow_array::StringArray;
use frse::FrseCodec;
use frse_arrow::{FrseBlockArrowExt, FrseCodecArrowExt};

let input = StringArray::from(vec![Some("alpha"), None, Some("beta")]);
let block = FrseCodec::default().encode_arrow(&input)?;
let roundtrip = block.to_string_array()?;
assert_eq!(roundtrip, input);
```

## How It Works

The name describes the design: each value is split into a shared **frame** and a per-row **residual**, and each half gets its own encoding.

```text
 rows                                      frame (shared)                 residual (per row)
 ───────────────────────────────────────   ────────────────────────────   ───────────────────────
 https://shop.example.com/checkout/cart  ┐                                checkout/cart
 https://shop.example.com/products/4410  ├─▶  https://shop.example.com/   products/4410
 https://shop.example.com/search?q=boots ┘                                search?q=boots

 US                                      ┐
 DE                                      ├─▶  dictionary: US, DE, CA      (none; each row is an id)
 US                                      │
 CA                                      ┘

 3f2a9c1e-7b4d-4e21-9a0c-5d8e1f6a04b7    ──▶  (none)                      fixed dashes + 4 bits per hex digit
```

1. **Frame:** what rows share. Repeated whole values go into a dictionary (`WholeDictionary`); common prefixes are factored out across sorted runs (`Stride8Prefix`) or unsorted rows (`PrefixDictionary`); or there is no frame at all (`Direct`).
2. **Residual:** what is left of each row, compressed with the tightest fit for the block: a fixed-delimiter template for UUIDs and timestamps (`SkeletonNibble16`), 4-bit or 6-bit packing for small alphabets like hex and Base64 (`Nibble16`, `Radix64`), learned phrase compression for text (`Symbol`), or stored as-is (`Raw`).

The encoder picks both halves by trying candidates on a sample of the block. Reading a row takes at most one frame lookup plus that row's own residual, which is why random access stays `O(1)` for every combination. See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for details.

## Development

```bash
cargo test --lib --tests                    # library and integration tests
cargo bench --bench frse -- real92          # benchmark on 92 real-world columns (needs .bench_vendor/)
```

`.cargo/config.toml` uses `kache` as the compiler wrapper; prefix commands with `RUSTC_WRAPPER=""` if it isn't installed. The full benchmark suite, including comparisons against FSST, OnPair, and Parquet encodings, is described in [crates/frse/benches/README.md](crates/frse/benches/README.md). The Arrow adapter lives in [`crates/frse-arrow/`](crates/frse-arrow).

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — Module boundaries, internal design, and invariants.
- [WIRE_FORMAT.md](docs/WIRE_FORMAT.md) — Normative binary format specification and golden test vectors.
- [RESEARCH_LOG.md](docs/RESEARCH_LOG.md) — Experimental logs and benchmark history.
- [python_reference/](docs/python_reference) — A small Python version of FRSE, for learning how it works.

## License

Apache-2.0. See [LICENSE](LICENSE).
