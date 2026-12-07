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
    CodecConfig, CodecScratch, EncodeOptions, FrseBlock, FrseBlockRef, FrseCodec, ReadOptions,
    SeedDictionary, verify_block_checksum,
};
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
/// Seed training is the slowest step, so it sees at most this many rows.
const MAX_SEED_SAMPLE_ROWS: usize = 256;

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
    use_seed: bool,
    range: (u32, u32),
    indices: Vec<u32>,
}

impl Case {
    fn generate(data: &[u8]) -> Result<Self> {
        let (header, body) = data.split_at(data.len().min(HEADER_LEN));
        let u = &mut Unstructured::new(header);
        // First, so a seed generator can choose it by setting bit 0 of byte 0.
        let literal: bool = u.arbitrary()?;
        let symbols_max = u.int_in_range(CodecConfig::SYMBOLS_MAX_RANGE)?;
        let train_rounds = u.int_in_range(CodecConfig::TRAIN_ROUNDS_RANGE)?;
        let config = CodecConfig::default()
            .with_symbols_max(symbols_max)
            .and_then(|config| config.with_train_rounds(train_rounds))
            .expect("values come from the documented ranges")
            .with_checksum(u.arbitrary()?);
        let offset_width = *u.choose(&[OffsetWidth::I32, OffsetWidth::U32, OffsetWidth::I64])?;
        let use_seed = u.ratio(1, 4)?;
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
            use_seed,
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
        let block = codec
            .encode_with(frse::EncodeInput::slices(&row_slices).with_optional_validity(validity.as_deref()), frse::EncodeOptions::new())
            .expect("column is within block limits");
        let wire = block.to_bytes();
        let flat = self.encode_with(frse::EncodeInput::offsets(&codec, validity.as_deref()), frse::EncodeOptions::new());
        assert_eq!(
            flat.to_bytes(),
            wire,
            "encode_offsets disagrees with encode_nullable"
        );
        if self.valid.iter().all(|&valid| valid) {
            let plain = codec
                .encode(&row_slices)
                .expect("column is within block limits");
            assert_eq!(
                plain.to_bytes(),
                wire,
                "encode disagrees with encode_nullable"
            );
        }
        check_block(&block, &expected, &ReadOptions::new(), self);

        if self.use_seed {
            let sample: Vec<&[u8]> = expected
                .iter()
                .flatten()
                .take(MAX_SEED_SAMPLE_ROWS)
                .copied()
                .collect();
            let trained = SeedDictionary::train(&sample, &self.config);
            // Read with the deserialized seed so its wire form is what decoding depends on.
            let seed = SeedDictionary::from_bytes(&trained.to_bytes()).expect("seed round-trips");
            assert_eq!(seed.fingerprint(), trained.fingerprint());
            let seeded = self.encode_with(frse::EncodeInput::offsets(&codec, validity.as_deref()).with_validity(&trained), frse::EncodeOptions::new());
            let mut scratch = CodecScratch::new();
            let seeded_slices = codec
                .encode_with(frse::EncodeInput::slices(&row_slices).with_optional_validity(validity.as_deref()), EncodeOptions::new()
                        .with_seed(&trained)
                        .with_scratch(&mut scratch))
                .expect("column is within block limits");
            assert_eq!(seeded.to_bytes(), seeded_slices.to_bytes());
            check_block(
                &seeded,
                &expected,
                &ReadOptions::new().with_seed(&seed),
                self,
            );
        }
    }

    fn encode_offsets(
        &self,
        codec: &FrseCodec,
        validity: Option<&[u8]>,
        seed: Option<&SeedDictionary>,
    ) -> FrseBlock {
        let data = self.rows.concat();
        let mut ends = vec![0usize];
        ends.extend(self.rows.iter().scan(0, |end, row| {
            *end += row.len();
            Some(*end)
        }));
        // A fresh scratch here and none in `encode_nullable` checks that scratch reuse is
        // invisible.
        let mut scratch = CodecScratch::new();
        let mut options = EncodeOptions::new().with_scratch(&mut scratch);
        if let Some(seed) = seed {
            options = options.with_seed(seed);
        }
        let result = match self.offset_width {
            OffsetWidth::I32 => {
                let offsets: Vec<i32> = ends.iter().map(|&end| end as i32).collect();
                codec.encode_with(frse::EncodeInput::offsets(&data, &offsets).with_optional_validity(validity), options)
            }
            OffsetWidth::U32 => {
                let offsets: Vec<u32> = ends.iter().map(|&end| end as u32).collect();
                codec.encode_with(frse::EncodeInput::offsets(&data, &offsets).with_optional_validity(validity), options)
            }
            OffsetWidth::I64 => {
                let offsets: Vec<i64> = ends.iter().map(|&end| end as i64).collect();
                codec.encode_with(frse::EncodeInput::offsets(&data, &offsets).with_optional_validity(validity), options)
            }
        };
        result.expect("column is within block limits")
    }
}

/// Check the encoded block, its wire round trip and its borrowed view against `expected`.
fn check_block(
    block: &FrseBlock,
    expected: &[Option<&[u8]>],
    options: &ReadOptions<'_>,
    case: &Case,
) {
    let wire = block.to_bytes();
    assert_eq!(block.compressed_bytes(), wire.len() as u64);
    assert_eq!(
        verify_block_checksum(&wire).expect("encoder output must pass checksum check"),
        case.config.checksum()
    );
    let decoded = FrseBlock::from_bytes(&wire, options).expect("encoder output must parse");
    assert_eq!(decoded.to_bytes(), wire, "wire form is not canonical");
    assert_eq!(decoded.anchor_mode(), block.anchor_mode());
    assert_eq!(decoded.residual_mode(), block.residual_mode());

    check_decodes(block, expected, case);
    check_decodes(&decoded, expected, case);

    if let Some(export) = decoded.as_whole_dictionary() {
        for (row_id, row) in (0u32..).zip(expected) {
            if let Some(row) = row {
                let id = export.id_at(row_id).expect("row id in range");
                assert_eq!(export.value(id).expect("id in dictionary"), *row);
            }
        }
    }

    let block_ref = if case.config.checksum() {
        FrseBlockRef::from_bytes_checksummed(&wire, options)
    } else {
        FrseBlockRef::from_bytes_trusted(&wire, options)
    }
    .expect("encoder output must open");
    assert_eq!(block_ref.row_count() as usize, expected.len());
    assert_eq!(block_ref.null_count(), decoded.null_count());
    let mut exact = vec![0u8; longest_row(expected)];
    for (row_id, row) in (0u32..).zip(expected) {
        assert_eq!(block_ref.is_valid(row_id).unwrap(), row.is_some());
        assert_eq!(
            block_ref.rows().byte_len(row_id).unwrap() as usize,
            row.map_or(0, <[u8]>::len)
        );
        let written = block_ref.decode().row_into(row_id, &mut exact).unwrap();
        assert_eq!(
            written.map(|len| &exact[..len as usize]),
            *row,
            "FrseBlockRef row {row_id}"
        );
    }
    if case.config.checksum() {
        assert_eq!(
            verify_block_checksum(block_ref.wire_bytes()),
            Ok(true),
            "checksummed block_ref must verify"
        );
    }
    assert_eq!(block_ref.as_block().unwrap().to_bytes(), wire);
    assert_eq!(block_ref.to_owned_block().unwrap().to_bytes(), wire);
}

/// Every decode path on `block` must return `expected`, with `NULL` rows as zero bytes.
fn check_decodes(block: &FrseBlock, expected: &[Option<&[u8]>], case: &Case) {
    assert_eq!(block.row_count() as usize, expected.len());
    assert_eq!(
        block.null_count() as usize,
        expected.iter().filter(|row| row.is_none()).count()
    );
    let bytes_of = |row_id: u32| expected[row_id as usize].unwrap_or_default();

    let mut output = Vec::new();
    let mut offsets = Vec::new();
    block.decode().all(&mut output, &mut offsets);
    assert_rows(
        &output,
        &offsets,
        (0..block.row_count()).map(bytes_of),
        "decode_all",
    );

    // Dirty-buffer `decode().all_into` check: bulk decode preserves trailing slack bytes untouched.
    let total_raw = block.total_raw_bytes() as usize;
    let padded_len = total_raw + 64;
    let mut dirty_out = vec![0xAAu8; padded_len];
    let mut dirty_offsets = vec![u32::MAX; block.row_count() as usize + 1];
    let written = block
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
        (0..block.row_count()).map(bytes_of),
        "decode_all_into",
    );

    let (start, end) = case.range;
    block
        .decode().range(start..end, &mut output, &mut offsets)
        .unwrap();
    assert_rows(
        &output,
        &offsets,
        (start..end).map(bytes_of),
        "decode_range",
    );

    block
        .decode().indices(&case.indices, &mut output, &mut offsets)
        .unwrap();
    let selected = case.indices.iter().map(|&row_id| bytes_of(row_id));
    assert_rows(&output, &offsets, selected, "decode_indices");

    let mut row_buf = Vec::new();
    let mut padded = vec![0u8; longest_row(expected) + 64];
    for (row_id, row) in (0u32..).zip(expected) {
        let len = row.map_or(0, <[u8]>::len);
        assert_eq!(block.is_valid(row_id).unwrap(), row.is_some());
        assert_eq!(block.rows().byte_len(row_id).unwrap() as usize, len);

        assert_eq!(
            block.decode().row(row_id, &mut row_buf).unwrap(),
            row.is_some()
        );
        assert_eq!(row_buf, bytes_of(row_id), "decode_row {row_id}");

        // Exactly `len` bytes must be enough, with no padding.
        let mut exact = vec![0u8; len];
        let written = block.decode().row_into(row_id, &mut exact).unwrap();
        assert_eq!(
            written.map(|len| &exact[..len as usize]),
            *row,
            "decode_row_exact {row_id}"
        );

        let written = block.decode().row_into(row_id, &mut padded).unwrap();
        assert_eq!(
            written.map(|len| &padded[..len as usize]),
            *row,
            "decode_row_into_slice {row_id}"
        );
    }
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
