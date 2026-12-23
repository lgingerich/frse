//! `frse-arrow` benchmark: Arrow encode, decode, and late-materialization paths on the 8
//! synthetic regimes of `crates/frse/tests/integration/corpus.rs`.
//!
//! Run with `cargo bench -p frse-arrow --bench arrow [-- --block-kb N]` (1 MiB blocks by
//! default). Each cell is effective GB/s (raw column bytes per second), the best of [`ROUNDS`]
//! timed rounds; `FRSE decode_all` is the core decode into flat buffers, for comparison with the
//! Arrow builders. Decodes into `StringArray` validate UTF-8, so they print `-` for the regime
//! with random binary rows (`8_HeteroMix`); `to_dictionary_array` prints `-` for blocks that are
//! not `WholeDictionary`. Code layout moves cells between builds, so compare two builds with
//! interleaved runs.

// Shared with `crates/frse/tests/integration/corpus.rs`.
#[path = "../../frse/tests/integration/corpus.rs"]
mod corpus;

use std::hint::black_box;
use std::time::Instant;

use arrow_array::{Array, BinaryArray};
use corpus::{Regime, generate_column};
use frse::{FrseBuf, FrseCodec};
use frse_arrow::{FrseCodecArrowExt, FrsePageArrowExt};

/// Timed rounds per cell; the cell reports the fastest.
const ROUNDS: usize = 5;
/// Each round runs at least this long and at least [`ROUND_ITERS_MIN`] passes.
const ROUND_SECS_MIN: f64 = 0.02;
const ROUND_ITERS_MIN: usize = 3;
/// Raw bytes generated per regime (the same 4 MiB as the `frse` bench's synthetic modes).
const COLUMN_BYTES: usize = 4 * 1024 * 1024;
const COLUMNS: [&str; 9] = [
    "`encode_arrow`",
    "FRSE `decode_all`",
    "`to_binary_array`",
    "`to_binary_view_array`",
    "`to_string_array`",
    "`to_string_view_array`",
    "`to_dictionary_array`",
    "`range_to_string_array`",
    "`take_to_string_array`",
];

fn main() {
    // `cargo bench` always appends `--bench`. Test runners run bench targets without it,
    // expecting a libtest binary: report no tests and exit.
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.iter().any(|arg| arg == "--bench") {
        return;
    }
    let block_kb: usize =
        args.windows(2)
            .find(|pair| pair[0] == "--block-kb")
            .map_or(1024, |pair| {
                pair[1]
                    .parse()
                    .unwrap_or_else(|err| panic!("--block-kb takes a number: {err}"))
            });
    println!(
        "=== frse-arrow encode and decode ({} MiB/regime, {block_kb} KiB blocks, best of \
         {ROUNDS} rounds, effective GB/s) ===",
        COLUMN_BYTES >> 20
    );
    println!("| Regime | {} |", COLUMNS.join(" | "));
    println!("|---|{}", "---:|".repeat(COLUMNS.len()));
    for regime in Regime::ALL {
        let column = generate_column(regime, COLUMN_BYTES);
        let blocks = column.slice_blocks(block_kb * 1024);
        let arrays: Vec<BinaryArray> = blocks
            .iter()
            .map(|rows| BinaryArray::from_iter_values(rows.iter().copied()))
            .collect();
        let rates = regime_rates(&arrays, column.raw_bytes() as f64 / 1e9);
        let cells: Vec<String> = rates
            .iter()
            .map(|rate| rate.map_or_else(|| "-".to_string(), format_rate))
            .collect();
        println!("| {} | {} |", regime.name(), cells.join(" | "));
    }
}

/// Three significant digits for rates under 100, so sub-GB/s cells keep their resolution.
fn format_rate(rate: f64) -> String {
    if rate < 1.0 {
        format!("{rate:.3}")
    } else if rate < 10.0 {
        format!("{rate:.2}")
    } else if rate < 100.0 {
        format!("{rate:.1}")
    } else {
        format!("{rate:.0}")
    }
}

/// Best-of-[`ROUNDS`] rate of `pass`, which processes `raw_gb` GB per call.
fn best_rate(raw_gb: f64, mut pass: impl FnMut() -> u64) -> f64 {
    let mut best = 0.0f64;
    let mut checksum = 0u64;
    for _ in 0..ROUNDS {
        let mut iters = 0usize;
        let start = Instant::now();
        while iters < ROUND_ITERS_MIN || start.elapsed().as_secs_f64() < ROUND_SECS_MIN {
            checksum = checksum.wrapping_add(pass());
            iters += 1;
        }
        best = best.max(raw_gb * iters as f64 / start.elapsed().as_secs_f64());
    }
    black_box(checksum);
    best
}

/// Rate of `decode(block_index, block)` over every block, or `None` if any block fails (a
/// `StringArray` decode of rows that are not UTF-8, or a dictionary export of a block that is not
/// `WholeDictionary`).
fn decode_rate<T: Array>(
    blocks: &[FrseBuf<Vec<u8>>],
    raw_gb: f64,
    decode: impl Fn(usize, &FrseBuf<Vec<u8>>) -> Option<T>,
) -> Option<f64> {
    let decode_all = || {
        blocks
            .iter()
            .enumerate()
            .try_fold(0u64, |sum, (index, block)| {
                Some(sum.wrapping_add(decode(index, block)?.len() as u64))
            })
    };
    decode_all()?;
    Some(best_rate(raw_gb, || {
        decode_all().expect("checked before timing")
    }))
}

/// Raw GB of the rows of `array` at `rows`.
fn rows_gb(array: &BinaryArray, rows: impl Iterator<Item = u32>) -> f64 {
    let bytes: usize = rows.map(|row| array.value(row as usize).len()).sum();
    bytes as f64 / 1e9
}

fn regime_rates(arrays: &[BinaryArray], raw_gb: f64) -> [Option<f64>; COLUMNS.len()] {
    let codec = FrseCodec::default();
    let encode = |array: &BinaryArray| {
        codec
            .encode_arrow(array)
            .unwrap_or_else(|err| panic!("bench encode failed: {err}"))
    };
    let encode_rate = best_rate(raw_gb, || {
        arrays.iter().fold(0u64, |sum, array| {
            sum.wrapping_add(encode(array).compressed_bytes() as u64)
        })
    });
    let blocks: Vec<FrseBuf<Vec<u8>>> = arrays.iter().map(encode).collect();
    let (mut bytes, mut offsets) = (Vec::new(), Vec::new());
    let decode_all_rate = best_rate(raw_gb, || {
        blocks.iter().fold(0u64, |sum, block| {
            block.as_page().decode().all(&mut bytes, &mut offsets);
            sum.wrapping_add(offsets.len() as u64)
        })
    });
    // `range` decodes the middle half of each block and `take` every 16th row; their rates count
    // only the raw bytes of the rows they decode.
    let ranges: Vec<_> = blocks
        .iter()
        .map(|block| {
            let rc = block.as_page().row_count();
            rc / 4..rc * 3 / 4
        })
        .collect();
    let take_indices: Vec<Vec<u32>> = blocks
        .iter()
        .map(|block| (0..block.as_page().row_count()).step_by(16).collect())
        .collect();
    let range_gb: f64 = arrays
        .iter()
        .zip(&ranges)
        .map(|(array, range)| rows_gb(array, range.clone()))
        .sum();
    let take_gb: f64 = arrays
        .iter()
        .zip(&take_indices)
        .map(|(array, indices)| rows_gb(array, indices.iter().copied()))
        .sum();
    [
        Some(encode_rate),
        Some(decode_all_rate),
        decode_rate(&blocks, raw_gb, |_, block| block.to_binary_array().ok()),
        decode_rate(&blocks, raw_gb, |_, block| {
            block.to_binary_view_array().ok()
        }),
        decode_rate(&blocks, raw_gb, |_, block| block.to_string_array().ok()),
        decode_rate(&blocks, raw_gb, |_, block| {
            block.to_string_view_array().ok()
        }),
        decode_rate(&blocks, raw_gb, |_, block| {
            block.to_dictionary_string_array().ok().flatten()
        }),
        decode_rate(&blocks, range_gb, |index, block| {
            block.range_to_string_array(ranges[index].clone()).ok()
        }),
        decode_rate(&blocks, take_gb, |index, block| {
            block.take_to_string_array(&take_indices[index]).ok()
        }),
    ]
}
