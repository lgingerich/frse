#![no_main]

//! Encode a fuzzer-shaped column, then check that every decode path returns exactly that column.
//!
//! An input is a [`HEADER_LEN`]-byte header of settings, then an optional body. With the first
//! header bit set, the body is the column itself, rows split on [`ROW_SEPARATOR`], so a seed file
//! can be a realistic column (see `fuzz/seeds/roundtrip.py`). Otherwise the header picks a
//! synthetic shape (bounded alphabets, skeletons, shared prefixes, a small dictionary, word text)
//! that a seeded generator fills in, so every anchor and residual mode is reachable from short
//! inputs.

use frse::{
    CodecConfig, DecodeOptions, EncodeInput, FrseBuf, FrseCodec, FrseEncoder, FrsePage,
};
use frse_arrow::FrsePageArrowExt;
use libfuzzer_sys::arbitrary::{Result, Unstructured};
use libfuzzer_sys::fuzz_target;

/// Settings bytes at the start of every input; the rest is the literal column, if any.
const HEADER_LEN: usize = 48;
/// Splits a literal column into rows: ASCII record separator, which real strings almost never hold.
const ROW_SEPARATOR: u8 = 0x1E;
/// Keeps one run in milliseconds while spanning 32 mini-block groups and 256 `Stride8` anchors.
const MAX_ROWS: usize = 2048;
/// Longest synthetic row: longer than the 64-byte SIMD stride and the 16-byte phrase width.
const MAX_ROW_LEN: usize = 200;

const ALPHABETS: [&[u8]; 5] = [
    b"0123456789",
    b"0123456789abcdef",
    b"ACGT",
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
    b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz",
];

fuzz_target!(|data: &[u8]| {
    if let Ok(case) = Case::generate(data) {
        case.check();
    }
});

/// Width of the offsets passed to `encode_offsets`.
#[derive(Clone, Copy)]
enum OffsetWidth {
    I32,
    U32,
    I64,
}

struct Case {
    /// Row bytes as handed to the encoder. A `NULL` row keeps its bytes, which must be ignored.
    rows: Vec<Vec<u8>>,
    valid: Vec<bool>,
    /// Pass an all-ones bitmap instead of `None` when no row is `NULL`.
    all_valid_bitmap: bool,
    config: CodecConfig,
    offset_width: OffsetWidth,
    range: (u32, u32),
    indices: Vec<u32>,
}

impl Case {
    fn generate(data: &[u8]) -> Result<Self> {
        let (header, body) = data.split_at(data.len().min(HEADER_LEN));
        let u = &mut Unstructured::new(header);
        // First, so a seed generator can choose it by setting bit 0 of byte 0.
        let literal: bool = u.arbitrary()?;
        let config = CodecConfig::default()
            .with_whole_dictionary(u.arbitrary()?)
            .with_checksum(u.arbitrary()?);
        let offset_width = *u.choose(&[OffsetWidth::I32, OffsetWidth::U32, OffsetWidth::I64])?;
        let all_valid_bitmap = u.arbitrary()?;

        let null_one_in = *u.choose(&[0, 0, 64, 8, 2, 1])?;
        let sorted = u.ratio(1, 3)?;
        let row_count = u.int_in_range(0..=MAX_ROWS)?;
        let mut rng = Rng(u.arbitrary()?);

        let mut rows = if literal {
            literal_rows(u, &mut rng, body, row_count)?
        } else {
            synthetic_rows(u, &mut rng, row_count)?
        };
        if sorted {
            rows.sort_unstable();
        }
        let row_count = u32::try_from(rows.len()).expect("rows are capped at MAX_ROWS");
        let valid = (0..row_count).map(|_| !rng.one_in(null_one_in)).collect();
        let start = u.int_in_range(0..=row_count)?;
        let end = u.int_in_range(start..=row_count)?;
        let indices = if row_count == 0 {
            Vec::new()
        } else {
            (0..u.int_in_range(0..=64)?)
                .map(|_| u32::try_from(rng.below(row_count as usize)).expect("below row_count"))
                .collect()
        };
        Ok(Self {
            rows,
            valid,
            all_valid_bitmap,
            config,
            offset_width,
            range: (start, end),
            indices,
        })
    }

    /// The column the decoder must return: `None` for `NULL`.
    fn expected(&self) -> Vec<Option<&[u8]>> {
        self.rows
            .iter()
            .zip(&self.valid)
            .map(|(row, &valid)| valid.then_some(row.as_slice()))
            .collect()
    }

    fn validity(&self) -> Option<Vec<u8>> {
        let has_nulls = self.valid.iter().any(|&valid| !valid);
        (has_nulls || self.all_valid_bitmap).then(|| {
            let mut bitmap = vec![0u8; self.valid.len().div_ceil(8)];
            for (row_id, _) in self.valid.iter().enumerate().filter(|(_, valid)| **valid) {
                bitmap[row_id >> 3] |= 1 << (row_id & 7);
            }
            bitmap
        })
    }

    fn check(&self) {
        let codec = FrseCodec::with_config(self.config);
        let row_slices: Vec<&[u8]> = self.rows.iter().map(Vec::as_slice).collect();
        let validity = self.validity();
        let expected = self.expected();

        // Every encode entry point must produce the same bytes for the same column.
        let mut input = EncodeInput::slices(&row_slices);
        if let Some(v) = validity.as_deref() {
            input = input.with_validity(v);
        }
        let buf = codec
            .encode_with(input)
            .expect("column is within block limits");
        let wire = buf.as_bytes();
        let flat = self.encode_offsets(validity.as_deref());
        assert_eq!(
            flat.as_bytes(),
            wire,
            "encode_offsets disagrees with encode_with(slices)"
        );
        if self.valid.iter().all(|&valid| valid) {
            let plain = codec
                .encode(&row_slices)
                .expect("column is within block limits");
            assert_eq!(
                plain.as_bytes(),
                wire,
                "encode disagrees with encode_with(slices)"
            );
        }
        check_buf(&buf, &expected, &DecodeOptions::new(), self);
    }

    fn encode_offsets(&self, validity: Option<&[u8]>) -> FrseBuf<Vec<u8>> {
        let data = self.rows.concat();
        let mut ends = vec![0usize];
        ends.extend(self.rows.iter().scan(0, |end, row| {
            *end += row.len();
            Some(*end)
        }));
        // Use a reusable `FrseEncoder` here vs stateless `FrseCodec` in `check` to verify parity.
        let mut encoder = FrseEncoder::with_config(self.config);
        let result = match self.offset_width {
            OffsetWidth::I32 => {
                let offsets: Vec<i32> = ends.iter().map(|&end| end as i32).collect();
                let mut input = EncodeInput::offsets(&data, &offsets);
                if let Some(v) = validity {
                    input = input.with_validity(v);
                }
                encoder.encode(input)
            }
            OffsetWidth::U32 => {
                let offsets: Vec<u32> = ends.iter().map(|&end| end as u32).collect();
                let mut input = EncodeInput::offsets(&data, &offsets);
                if let Some(v) = validity {
                    input = input.with_validity(v);
                }
                encoder.encode(input)
            }
            OffsetWidth::I64 => {
                let offsets: Vec<i64> = ends.iter().map(|&end| end as i64).collect();
                let mut input = EncodeInput::offsets(&data, &offsets);
                if let Some(v) = validity {
                    input = input.with_validity(v);
                }
                encoder.encode(input)
            }
        };
        result.expect("column is within block limits")
    }
}

/// Check the encoded buffer, its wire round trip and its trusted view against `expected`.
fn check_buf(
    buf: &FrseBuf<Vec<u8>>,
    expected: &[Option<&[u8]>],
    options: &DecodeOptions,
    case: &Case,
) {
    let wire = buf.as_bytes();
    assert_eq!(buf.compressed_bytes(), wire.len());
    let page = FrsePage::open(wire, options).expect("encoder output must parse");
    if case.config.checksum() {
        page.verify_checksum()
            .expect("encoder output must pass checksum check");
    }
    assert_eq!(page.anchor_mode(), buf.as_page().anchor_mode());
    assert_eq!(page.residual_mode(), buf.as_page().residual_mode());

    check_decodes(buf.as_page(), expected, case);
    check_decodes(page, expected, case);

    if let Some(export) = page.whole_dictionary() {
        let mut val_buf = Vec::new();
        for (row_id, row) in (0u32..).zip(expected) {
            if let Some(row) = row {
                let id = export.id_at(row_id).expect("row id in range");
                export
                    .dictionary_entry_into(id, &mut val_buf)
                    .expect("id in dictionary");
                assert_eq!(val_buf.as_slice(), *row);
            }
        }
    }

    let trusted = FrsePage::open_trusted(wire).expect("encoder output must open_trusted");
    assert_eq!(trusted.row_count() as usize, expected.len());
    assert_eq!(trusted.has_nulls(), page.has_nulls());
    let mut exact = vec![0u8; longest_row(expected)];
    for (row_id, row) in (0u32..).zip(expected) {
        assert_eq!(trusted.rows().is_valid(row_id).unwrap(), row.is_some());
        assert_eq!(
            trusted.rows().byte_len(row_id).unwrap() as usize,
            row.map_or(0, <[u8]>::len)
        );
        let written = trusted.decode().row_into(row_id, &mut exact).unwrap();
        assert_eq!(
            written.map(|len| &exact[..len as usize]),
            *row,
            "open_trusted row {row_id}"
        );
    }
}

/// Every decode path on `page` must return `expected`, with `NULL` rows as zero bytes.
fn check_decodes(page: FrsePage<'_>, expected: &[Option<&[u8]>], case: &Case) {
    assert_eq!(page.row_count() as usize, expected.len());
    assert_eq!(page.has_nulls(), expected.iter().any(Option::is_none));
    let bytes_of = |row_id: u32| expected[row_id as usize].unwrap_or_default();

    let mut output = Vec::new();
    let mut offsets = Vec::new();
    page.decode().all(&mut output, &mut offsets);
    assert_rows(
        &output,
        &offsets,
        (0..page.row_count()).map(bytes_of),
        "decode_all",
    );

    // Dirty-buffer `decode().all_into` check: bulk decode preserves trailing slack bytes untouched.
    let total_raw = page.total_raw_bytes() as usize;
    let padded_len = total_raw + 64;
    let mut dirty_out = vec![0xAAu8; padded_len];
    let mut dirty_offsets = vec![u32::MAX; page.row_count() as usize + 1];
    let written = page
        .decode()
        .all_into(&mut dirty_out, &mut dirty_offsets)
        .expect("buffers are sized to total_raw_bytes and row_count + 1");
    assert_eq!(written as usize, total_raw);
    assert!(
        dirty_out[total_raw..padded_len]
            .iter()
            .all(|&byte| byte == 0xAA),
        "decode().all_into clobbered trailing slack bytes"
    );
    assert_rows(
        &dirty_out,
        &dirty_offsets,
        (0..page.row_count()).map(bytes_of),
        "decode_all_into",
    );

    let (start, end) = case.range;
    page.decode()
        .range(start..end, &mut output, &mut offsets)
        .unwrap();
    assert_rows(
        &output,
        &offsets,
        (start..end).map(bytes_of),
        "decode_range",
    );

    page.decode()
        .indices(&case.indices, &mut output, &mut offsets)
        .unwrap();
    let selected = case.indices.iter().map(|&row_id| bytes_of(row_id));
    assert_rows(&output, &offsets, selected, "decode_indices");

    let mut row_buf = Vec::new();
    let mut padded = vec![0u8; longest_row(expected) + 64];
    for (row_id, row) in (0u32..).zip(expected) {
        let len = row.map_or(0, <[u8]>::len);
        assert_eq!(page.rows().is_valid(row_id).unwrap(), row.is_some());
        assert_eq!(page.rows().byte_len(row_id).unwrap() as usize, len);

        assert_eq!(
            page.decode().row(row_id, &mut row_buf).unwrap(),
            row.is_some()
        );
        assert_eq!(row_buf, bytes_of(row_id), "decode_row {row_id}");

        // Exactly `len` bytes must be enough, with no padding.
        let mut exact = vec![0u8; len];
        let written = page.decode().row_into(row_id, &mut exact).unwrap();
        assert_eq!(
            written.map(|len| &exact[..len as usize]),
            *row,
            "decode_row_exact {row_id}"
        );

        let written = page.decode().row_into(row_id, &mut padded).unwrap();
        assert_eq!(
            written.map(|len| &padded[..len as usize]),
            *row,
            "decode_row_into_slice {row_id}"
        );
    }

    // Pinned decoder + views parity.
    let pinned = page
        .into_pinned()
        .expect("valid page must open into_pinned");
    pinned.all(&mut output, &mut offsets);
    assert_rows(
        &output,
        &offsets,
        (0..page.row_count()).map(bytes_of),
        "pinned_all",
    );
    pinned.range(start..end, &mut output, &mut offsets).unwrap();
    assert_rows(
        &output,
        &offsets,
        (start..end).map(bytes_of),
        "pinned_range",
    );
    pinned
        .indices(&case.indices, &mut output, &mut offsets)
        .unwrap();
    assert_rows(
        &output,
        &offsets,
        case.indices.iter().map(|&row_id| bytes_of(row_id)),
        "pinned_indices",
    );

    let (mut vdata, mut views) = (Vec::new(), Vec::new());
    let has_ool = pinned.all_views(0, &mut vdata, &mut views);
    assert_eq!(views.len(), expected.len());
    let mut saw_ool = false;
    for (i, (&v, opt)) in views.iter().zip(expected).enumerate() {
        let want = opt.unwrap_or_default();
        let b = v.to_le_bytes();
        let len = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
        assert_eq!(len, want.len(), "pinned_all_views len row {i}");
        if len <= 12 {
            assert_eq!(&b[4..4 + len], want, "pinned_all_views inline row {i}");
            assert!(b[4 + len..16].iter().all(|&x| x == 0), "inline padding row {i}");
        } else {
            saw_ool = true;
            let off = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
            assert_eq!(&vdata[off..off + len], want, "pinned_all_views ool row {i}");
            assert_eq!(&b[4..8], &want[..4], "pinned_all_views prefix row {i}");
        }
    }
    assert_eq!(has_ool, saw_ool);

    // Filter parity on a representative probe (first non-null row or b"a").
    let probe = expected
        .iter()
        .flatten()
        .next()
        .copied()
        .unwrap_or(b"a");
    let mut bm = Vec::new();
    page.filter().eq(probe, &mut bm).unwrap();
    for (i, opt) in expected.iter().enumerate() {
        let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
        assert_eq!(got, *opt == Some(probe), "filter eq row {i}");
    }
    let prefix = &probe[..probe.len().min(4)];
    page.filter().starts_with(prefix, &mut bm).unwrap();
    for (i, opt) in expected.iter().enumerate() {
        let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
        assert_eq!(
            got,
            opt.is_some_and(|r| r.starts_with(prefix)),
            "filter starts_with row {i}"
        );
    }
    page.filter().contains(prefix, &mut bm).unwrap();
    for (i, opt) in expected.iter().enumerate() {
        let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
        let want = opt.is_some_and(|r| {
            prefix.is_empty() || r.windows(prefix.len()).any(|w| w == prefix)
        });
        assert_eq!(got, want, "filter contains row {i}");
    }

    // Arrow adapter parity (BinaryArray & BinaryViewArray always succeed).
    let ba = page.to_binary_array().expect("to_binary_array");
    assert!(ba.iter().eq(expected.iter().copied()));
    let bva = page.to_binary_view_array().expect("to_binary_view_array");
    assert!(bva.iter().eq(expected.iter().copied()));
}

fn longest_row(expected: &[Option<&[u8]>]) -> usize {
    expected
        .iter()
        .flatten()
        .map(|row| row.len())
        .max()
        .unwrap_or(0)
}

fn assert_rows<'a>(
    output: &[u8],
    offsets: &[u32],
    expected: impl ExactSizeIterator<Item = &'a [u8]>,
    path: &str,
) {
    assert_eq!(offsets.len(), expected.len() + 1, "{path}: offset count");
    for (index, row) in expected.enumerate() {
        let actual = &output[offsets[index] as usize..offsets[index + 1] as usize];
        assert_eq!(actual, row, "{path}: row {index}");
    }
}

/// The body's rows, optionally padded out to `row_count` by repeating them at random, which turns
/// a list of distinct values into a column with the repetition real columns have.
fn literal_rows(
    u: &mut Unstructured<'_>,
    rng: &mut Rng,
    body: &[u8],
    row_count: usize,
) -> Result<Vec<Vec<u8>>> {
    let mut rows: Vec<Vec<u8>> = body
        .split(|&byte| byte == ROW_SEPARATOR)
        .take(MAX_ROWS)
        .map(<[u8]>::to_vec)
        .collect();
    let distinct = rows.len();
    if u.ratio(1, 4)? {
        while rows.len() < row_count {
            rows.push(rows[rng.below(distinct)].clone());
        }
    }
    Ok(rows)
}

/// Row contents come from `rng`, so a short input can still describe a large, varied column; the
/// fuzzer steers the parameters that pick the encoding modes.
fn synthetic_rows(
    u: &mut Unstructured<'_>,
    rng: &mut Rng,
    row_count: usize,
) -> Result<Vec<Vec<u8>>> {
    let max_len = u.int_in_range(0..=MAX_ROW_LEN)?;
    let fixed_len = u.arbitrary()?;
    let len = |rng: &mut Rng| {
        if fixed_len {
            max_len
        } else {
            rng.below(max_len + 1)
        }
    };
    let alphabet = *u.choose(&ALPHABETS)?;
    // Rare rows outside the alphabet or skeleton become radix exceptions; frequent ones should
    // push the encoder to another mode.
    let outlier_one_in = *u.choose(&[0, 0, 64, 16, 3])?;
    let outlier_or = |rng: &mut Rng, row: Vec<u8>| {
        if rng.one_in(outlier_one_in) {
            let len = rng.below(17);
            rng.bytes(len)
        } else {
            row
        }
    };

    let shape = u.int_in_range(1..=5u8)?;
    let mut rows = Vec::with_capacity(row_count);
    match shape {
        // A bounded alphabet (radix residuals).
        1 => {
            for _ in 0..row_count {
                let row_len = len(rng);
                let row = rng.from(alphabet, row_len);
                rows.push(outlier_or(rng, row));
            }
        }
        // Fixed delimiters around hex digits, like UUIDs or timestamps (skeleton residuals).
        2 => {
            let delimiter_one_in = u.int_in_range(2..=8)?;
            let template: Vec<Option<u8>> = (0..max_len)
                .map(|_| rng.one_in(delimiter_one_in).then(|| *rng.pick(b"-:T. /")))
                .collect();
            for _ in 0..row_count {
                let row = template
                    .iter()
                    .map(|slot| slot.unwrap_or_else(|| *rng.pick(ALPHABETS[1])))
                    .collect();
                rows.push(outlier_or(rng, row));
            }
        }
        // A few shared prefixes with varied suffixes (prefix anchors).
        3 => {
            let prefixes: Vec<Vec<u8>> = (0..u.int_in_range(1..=255)?)
                .map(|_| {
                    let prefix_len = 8 + rng.below(48);
                    rng.from(alphabet, prefix_len)
                })
                .collect();
            for _ in 0..row_count {
                let mut row = rng.pick(&prefixes).clone();
                let suffix_len = len(rng).min(64);
                row.extend(rng.from(alphabet, suffix_len));
                rows.push(outlier_or(rng, row));
            }
        }
        // Few distinct values (whole-value dictionary).
        4 => {
            let values: Vec<Vec<u8>> = (0..u.int_in_range(1..=300)?)
                .map(|_| {
                    let value_len = len(rng);
                    rng.bytes(value_len)
                })
                .collect();
            for _ in 0..row_count {
                rows.push(rng.pick(&values).clone());
            }
        }
        // Words from a vocabulary (symbol phrases); a large vocabulary favors 12-bit symbols.
        _ => {
            let words: Vec<Vec<u8>> = (0..u.int_in_range(1..=2000)?)
                .map(|_| {
                    let word_len = 1 + rng.below(12);
                    rng.from(ALPHABETS[3], word_len)
                })
                .collect();
            for _ in 0..row_count {
                let target_len = len(rng);
                let mut row = Vec::new();
                while row.len() < target_len {
                    row.extend_from_slice(rng.pick(&words));
                    row.push(b' ');
                }
                row.truncate(max_len);
                rows.push(outlier_or(rng, row));
            }
        }
    }
    Ok(rows)
}

/// SplitMix64: deterministic, so a crashing input replays exactly.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `0..bound`; `bound` must be nonzero.
    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    /// True with probability `1 / n`; never when `n == 0`.
    fn one_in(&mut self, n: usize) -> bool {
        n != 0 && self.below(n) == 0
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }

    fn from(&mut self, alphabet: &[u8], len: usize) -> Vec<u8> {
        (0..len).map(|_| *self.pick(alphabet)).collect()
    }
}
