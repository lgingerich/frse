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
| Symbol tables | FSST, OnPair (DuckDB, Vortex) | Free-form text with repeated substrings | Random-looking tokens, hashes, UUIDs, Base58/Base64 keys |
| Block compression | Parquet `PLAIN` + Snappy, LZ4, or Zstd | Good ratio on almost anything | Reading one value means decompressing the whole block; no filtering without decompressing |

So someone has to pick an encoding per column, ahead of time, and a wrong pick costs space or speed. Real columns also rarely fit one box: a UUID column with a few `"N/A"` rows, a URL column that is half shared prefix and half unique path, or a ledger table mixing country codes, EVM hex hashes, and Base58 addresses.

FRSE is one encoding meant to cover all of these cases. It inspects each block and combines the techniques above as the data warrants, so a status column, a URL column, a UUID column, a Base58/Base64 column, and a free-text column each get a fitting layout with no tuning. Whatever layout it picks, two guarantees hold:

- **Read any row in `O(1)`**, without decompressing the rest of the block. Point lookups, joins, and fetching the handful of rows a filter matched stay cheap, instead of paying to decompress a whole block for one value.
- **Filter on compressed data.** Comparisons, prefix/suffix/substring matches, `IN`, `BETWEEN`, and `IS NULL` run directly on the encoded bytes.

## Highlights

- **Adaptive per block:** whole-value dictionaries, sorted or unsorted prefix sharing, fixed-shape templates (UUIDs, timestamps), small-alphabet packing (hex, Base58, Base62, Base64), or learned phrase compression, chosen automatically.
- **Outlier-tolerant:** rare values that break a block's pattern are stored on the side, so one `"N/A"` doesn't spoil a UUID or Base58 column.
- **Fast filters:** `=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `BETWEEN`, `starts_with`, `ends_with`, `contains`, `IS NULL`, and ASCII case-insensitive variants, with selection masks and block-level pruning.
- **Database-ready:** SQL `NULL` kept distinct from `""`, optional CRC32C checksums, zero-copy reads from borrowed bytes, and a decoder hardened against untrusted input.
- **Arrow support:** encode and decode Apache Arrow string, binary, view, and dictionary arrays directly.

## Usage

FRSE is implemented as a Rust library, `frse`, in 100% safe Rust with no C or C++ dependencies. Its only dependency is [`fearless_simd`](https://crates.io/crates/fearless_simd), for portable SIMD.

The API is organized into three layers: **Core Encode/Decode**, **Compressed-Domain Queries & Pruning**, and **Lower-Level Engine Integration**.

### 1. Core Encode & Decode

Most callers only need `FrseCodec`, `FrseBlock`, `ReadOptions`, and `block.decode()`:

```rust
use frse::{FrseBlock, FrseCodec, ReadOptions};

// Encode a column of strings into a self-describing block.
let rows: &[&[u8]] = &[
    b"https://shop.example.com/checkout/cart",
    b"https://shop.example.com/checkout/pay",
    b"https://shop.example.com/products/4410",
];
let block = FrseCodec::default().encode(rows)?;
let wire: Vec<u8> = block.to_bytes();

// Deserialize (enforce row / byte ceilings on untrusted inputs via ReadOptions).
let block = FrseBlock::from_bytes(&wire, &ReadOptions::default())?;

// Full-block decode into reusable flat buffers.
let (mut data, mut offsets) = (Vec::new(), Vec::new());
block.decode().all(&mut data, &mut offsets);

// Strict O(1) random access for a single row (no block scan).
let mut row = Vec::new();
block.decode().row(1, &mut row)?;
assert_eq!(row, b"https://shop.example.com/checkout/pay");
```

### 2. Compressed-Domain Queries & Pruning

Filter, compare, and prune directly on compressed blocks without decoding:

```rust
use frse::FrseCodec;

let codec = FrseCodec::default();
let country = codec.encode(&[b"US", b"DE", b"CA", b"US"])?;
let url = codec.encode(&[
    b"https://shop.example.com/checkout/cart".as_slice(),
    b"https://shop.example.com/checkout/pay",
    b"https://shop.example.com/products/4410",
    b"https://shop.example.com/checkout/pay",
])?;

// WHERE country IN ('US', 'CA') AND url LIKE 'https://shop.example.com/checkout/%'
// Filters write 64-bit bitmaps; pass upstream bitmaps via `with_selection_mask`.
let (mut in_country, mut hits) = (Vec::new(), Vec::new());
country.filter().in_values(&[b"US", b"CA"], &mut in_country)?;
url.filter()
    .with_selection_mask(&in_country)
    .starts_with(b"https://shop.example.com/checkout/", &mut hits)?;
assert_eq!(hits[0], 0b1001); // rows 0 and 3

// Case-insensitive (`ILIKE`), range (`lt`/`le`/`gt`/`ge`/`between`), `IS [NOT] NULL`,
// reusable `InSet`, block pruning (`block.prune()`), and scalar lookups (`block.rows()`):
let mut ci_hits = Vec::new();
url.filter().ignore_ascii_case().contains(b"CHECKOUT", &mut ci_hits)?;
assert!(url.prune().might_contain_prefix(b"https://shop.example.com/"));
assert!(url.rows().ends_with(3, b"/pay")?);
```

### 3. Lower-Level & Engine Integration

For columnar engines (Arrow, Vortex, DuckDB, DataFusion), `mmap` page caches, and memory-pooled runtimes:

- **Zero-staging flat buffers & SQL `NULL`s:** `EncodeInput::offsets(values, offsets).with_optional_validity(nulls)` encodes directly from `i32` / `u32` / `i64` offset arrays without staging `&[&[u8]]`.
- **Zero-copy cold-page views (`FrseBlockRef`):** `FrseBlockRef::from_bytes_trusted` / `from_bytes_checksummed` open borrowed `mmap` pages in `O(1)` for header inspection, `total_raw_bytes()`, and radix pruning before materializing via `as_block()`.
- **Shared cross-page dictionaries (`SeedDictionary`):** train once per column (`SeedDictionary::train`) and share across small pages via `EncodeOptions::with_seed` / `ReadOptions::with_seed`.
- **Direct dictionary export (`WholeDictionaryExport`):** `block.as_whole_dictionary()` exposes sorted dictionary bytes and `u32` IDs without expanding rows.
- **Explicit scratch & slice targets:** `CodecScratch` (via `EncodeOptions::with_scratch` / `BlockDecoder::with_scratch`), `decode().all_into` / `row_into` / `range` / `indices`, `release_thread_scratch()`, and `verify_block_checksum()`.

### Apache Arrow

The companion [`frse-arrow`](crates/frse-arrow) crate encodes and decodes `StringArray`, `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, `StringViewArray`, `BinaryViewArray`, and `DictionaryArray` directly:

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

Every FRSE block factors each string into **two orthogonal stages**:

```text
row[i]  =  Stage 1: AnchorPrefix(i)  ||  Stage 2: Residual(i)
           ────────────────────────      ────────────────────
           cross-row redundancy          within-row redundancy
```

- **Stage 1 (`AnchorMode`) — Cross-row structure:** Factors out what rows share with *other* rows (repeated whole values, sorted run prefixes, or unsorted frequent prefixes), using at most **1 lookup hop** so random access stays `O(1)`.
- **Stage 2 (`ResidualMode`) — Within-row structure:** Packs whatever bytes remain in each row using one of **3 codec families**: bounded-alphabet SIMD bit-packing (**Radix**), learned zero-escape phrase compression (**Symbol**), or uncompressed (**Raw** / **Empty**).

### Worked examples

```text
column / rows                                 Stage 1 (AnchorMode)                  Stage 2 (ResidualMode)
────────────────────────────────────────────  ────────────────────────────────────  ──────────────────────────────────────
country: "US", "DE", "US", "CA"          ──▶  WholeDictionary: ["CA","DE","US"]     Empty (rows are compact integer IDs)

urls:    https://shop.example.com/cart   ──▶  PrefixDictionary (or Stride8Prefix)   Symbol (learned phrase codes on
         https://shop.example.com/pay         shared: "https://shop.example.com/"   "cart", "pay", "products/4410")

uuid:    3f2a9c1e-7b4d-4e21-9a0c-5d8e... ──▶  Direct (no shared prefix)             SkeletonNibble16 (fixed '-' + 4b/hex)

wallet:  5eykt4UsFv8P8NJdTREpY1vzqKqZKv  ──▶  Direct (no shared prefix)             Radix64 (6-bit SIMD Base58 packing)
```

### The `AnchorMode × ResidualMode` matrix

Every block takes one of two physical layouts—**`WholeDictionary`** (whole-string deduplication; Stage 2 is always `Empty`) or **`Framed`** (`Stride8Prefix`, `PrefixDictionary`, or `Direct` paired with any Stage 2 residual family):

| Stage 1: Anchor Frame (cross-row) | Stage 2: Residual Family (within-row) | Best for |
|---|---|---|
| **`WholeDictionary`** *(sorted + front-coded/Symbol-compressed entries, 64-row RLE/bitpacked/sparse IDs)* | **`Empty`** | Repeated strings (`country`, `status`, tags, foreign keys) |
| **`Stride8Prefix`** *(every 8th row is an anchor; 1-hop sorted prefix)* | **Radix** / **Symbol** / **Raw** | Sorted keys, URLs, file paths, timestamps |
| **`PrefixDictionary`** *(up to 255 mined hot prefixes, 1 byte/row)* | **Radix** / **Symbol** / **Raw** | Unsorted URLs, paths, ARNs, namespaces |
| **`Direct`** *(no prefix framing)* | **Radix** (`SkeletonNibble16`, `Nibble16`, `Radix64`) | UUIDs, ISO dates, hex hashes, Base58/Base62/Base64 tokens |
| **`Direct`** *(no prefix framing)* | **Symbol** (`U8` / `U12` zero-escape phrases) | Free text, JSON, logs, descriptions |
| **`Direct`** *(no prefix framing)* | **Raw** | Incompressible binary / arbitrary high-entropy UTF-8 |

> [!TIP]
> **Don't confuse the three "dictionaries":**
> - **`WholeDictionary`** (Stage 1) deduplicates *entire repeated strings* (like Parquet `RLE_DICTIONARY`).
> - **`PrefixDictionary`** (Stage 1) stores *shared leading prefixes* across unsorted rows (`https://.../`).
> - **`Symbol`** (Stage 2) is a *substring phrase table* (like FSST / OnPair) that compresses individual rows byte-by-byte.

The encoder selects both stages automatically via holdout MDL wire-byte scoring on a contiguous sample of the block. For a readable pure-Python implementation of both stages and the core algorithms, see the [Python reference](docs/python_reference) alongside [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Development

```bash
cargo test --lib --tests                    # library and integration tests
cargo bench --bench frse -- real --split dev # benchmark on the canonical real-world corpus (needs .bench_vendor/)
```

`.cargo/config.toml` uses `kache` as the compiler wrapper; prefix commands with `RUSTC_WRAPPER=""` if it isn't installed. The full benchmark suite, including comparisons against FSST, OnPair, and Parquet encodings, is described in [crates/frse/benches/README.md](crates/frse/benches/README.md). The Arrow adapter lives in [`crates/frse-arrow/`](crates/frse-arrow).

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — Two-stage design, module boundaries, and core invariants.
- [FUNDAMENTALS.md](docs/FUNDAMENTALS.md) — First-principles walkthrough, visual examples, and SIMD/ILP decode internals.
- [WIRE_FORMAT.md](docs/WIRE_FORMAT.md) — Normative binary format specification and golden test vectors.
- [python_reference/](docs/python_reference) — Readable pure-Python implementation of the FRSE two-stage algorithms.
- [RESEARCH_LOG.md](docs/RESEARCH_LOG.md) — Historical prototyping logs and early benchmark history.

## License

Apache-2.0. See [LICENSE](LICENSE).
