//! `apis` mode: public query APIs that the `queries` mode does not time.
//!
//! Covers the scalar per-row calls (`eq`, `lt`, `contains`, `row_eq`, `compare_rows`),
//! `might_contain_prefix`, the block filters `filter_ends_with`, `filter_between`,
//! `filter_contains_ignore_ascii_case`, and `hash_all_with`, and `filter_in` at several needle counts
//! (a linear scan up to 8 needles, binary search up to 64, SipHash above), both as `filter_in`,
//! which prepares the needles on every block, and as `filter_in_set` with one `InSet` prepared
//! outside the timed loop. `filter_eq` and
//! `filter_starts_with` are repeated here so that `--block-kb 4` shows per-call costs, such as a
//! needle buffer allocated per call, that 1 MiB blocks hide.
//!
//! Each cell is the best of [`ROUNDS`] timed rounds, which removes most run-to-run noise. Code
//! layout still moves cells between builds (up to about ±9% on unchanged source), so compare two
//! builds with interleaved runs of both binaries.

use std::cmp::Ordering;
use std::hint::black_box;
use std::ops::Bound;
use std::time::Instant;

use frse::{FrseBlock, FrseCodec, InSet};

use crate::corpus::{Regime, generate_column};
use crate::pick_query_probes;

/// Timed rounds per cell; the cell reports the fastest.
const ROUNDS: usize = 5;
/// Each round runs at least this long and at least [`ROUND_ITERS_MIN`] passes.
const ROUND_SECS_MIN: f64 = 0.02;
const ROUND_ITERS_MIN: usize = 3;
/// Raw bytes generated per regime (the same 4 MiB as `official_synth` and `queries`).
const COLUMN_BYTES: usize = 4 * 1024 * 1024;
/// `filter_in` needle counts: around the linear-scan cutoff (8) and up to 200.
const IN_NEEDLE_COUNTS: [usize; 6] = [4, 8, 16, 32, 64, 200];

/// Needles and bounds for one regime.
struct Probes {
    eq: Vec<u8>,
    prefix: Vec<u8>,
    bound: Vec<u8>,
    contains: Vec<u8>,
    /// `contains` in ASCII upper case, so the case-insensitive filter has to fold.
    contains_upper: Vec<u8>,
    /// The last (up to) 4 bytes of the `eq` row.
    suffix: Vec<u8>,
    /// Two column rows a quarter and three quarters in, ordered, as the inclusive `[lower, upper]`
    /// (inclusive, so equal rows on low-cardinality columns do not make the interval empty).
    between: (Vec<u8>, Vec<u8>),
    /// One needle list per [`IN_NEEDLE_COUNTS`] entry, spread evenly over the column's rows.
    in_lists: Vec<Vec<Vec<u8>>>,
}

impl Probes {
    fn new(regime: Regime, first_block: &[&[u8]], column_rows: &[&[u8]]) -> Self {
        let (eq, prefix, bound, contains) = pick_query_probes(regime, first_block);
        let suffix = eq[eq.len().saturating_sub(4)..].to_vec();
        let quarter = column_rows[column_rows.len() / 4];
        let three_quarters = column_rows[column_rows.len() * 3 / 4];
        let between = if quarter <= three_quarters {
            (quarter.to_vec(), three_quarters.to_vec())
        } else {
            (three_quarters.to_vec(), quarter.to_vec())
        };
        let in_lists = IN_NEEDLE_COUNTS
            .iter()
            .map(|&count| {
                (0..count)
                    .map(|index| column_rows[index * column_rows.len() / count].to_vec())
                    .collect()
            })
            .collect();
        Self {
            contains_upper: contains.to_ascii_uppercase(),
            eq,
            prefix,
            bound,
            contains,
            suffix,
            between,
            in_lists,
        }
    }
}

/// One regime's results: scalar calls in M calls/s, filters in effective GB/s.
struct RegimeRates {
    scalar: [f64; 6],
    filters: [f64; 6],
    filter_in: [f64; IN_NEEDLE_COUNTS.len()],
    filter_in_set: [f64; IN_NEEDLE_COUNTS.len()],
}

/// Entrypoint for `cargo bench --bench frse -- apis [--block-kb N]`.
pub fn run_apis(args: &[String]) {
    let block_kb: usize =
        args.windows(2)
            .find(|pair| pair[0] == "--block-kb")
            .map_or(1024, |pair| {
                pair[1]
                    .parse()
                    .unwrap_or_else(|err| panic!("--block-kb takes a number: {err}"))
            });
    println!(
        "=== Public query APIs not timed by `queries` ({} MiB/regime, {block_kb} KiB blocks, \
         best of {ROUNDS} rounds) ===",
        COLUMN_BYTES >> 20
    );
    let codec = FrseCodec::default();
    let mut results = Vec::with_capacity(Regime::ALL.len());
    for regime in Regime::ALL {
        let column = generate_column(regime, COLUMN_BYTES);
        let column_rows = column.rows();
        let blocks = column.slice_blocks(block_kb * 1024);
        let probes = Probes::new(regime, &blocks[0], &column_rows);
        let frse_blocks: Vec<FrseBlock> = blocks
            .iter()
            .map(|block| {
                codec
                    .encode(block)
                    .unwrap_or_else(|err| panic!("bench encode failed: {err}"))
            })
            .collect();
        let raw_gb = column.raw_bytes() as f64 / 1e9;
        results.push(RegimeRates {
            scalar: scalar_rates(&frse_blocks, &probes),
            filters: filter_rates(&frse_blocks, &probes, raw_gb),
            filter_in: filter_in_rates(&frse_blocks, &probes, raw_gb, InPath::Unprepared),
            filter_in_set: filter_in_rates(&frse_blocks, &probes, raw_gb, InPath::Prepared),
        });
    }
    print_tables(&results);
}

fn print_tables(results: &[RegimeRates]) {
    println!("\nScalar calls (M calls/s; `might_contain_prefix` runs once per row)");
    println!(
        "| Regime | `eq` | `lt` | `contains` | `row_eq` | `compare_rows` | `might_contain_prefix` |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (regime, rates) in Regime::ALL.iter().zip(results) {
        print_row(regime.name(), &rates.scalar);
    }
    println!("\nBlock filters (effective GB/s)");
    println!(
        "| Regime | `filter_eq` | `filter_starts_with` | `filter_ends_with` | `filter_between` | \
         `filter_contains_ignore_ascii_case` | `hash_all_with` |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for (regime, rates) in Regime::ALL.iter().zip(results) {
        print_row(regime.name(), &rates.filters);
    }
    let counts: Vec<String> = IN_NEEDLE_COUNTS.iter().map(usize::to_string).collect();
    for (title, rates_of) in [
        (
            "`filter_in`",
            (|rates| &rates.filter_in) as fn(&RegimeRates) -> &[f64],
        ),
        ("`filter_in_set` (one `InSet` per query)", |rates| {
            &rates.filter_in_set
        }),
    ] {
        println!("\n{title} by needle count (effective GB/s)");
        println!("| Regime | {} |", counts.join(" | "));
        println!("|---|{}", "---:|".repeat(IN_NEEDLE_COUNTS.len()));
        for (regime, rates) in Regime::ALL.iter().zip(results) {
            print_row(regime.name(), rates_of(rates));
        }
    }
}

fn print_row(name: &str, rates: &[f64]) {
    // Three significant digits for rates under 100, so sub-GB/s cells keep their resolution.
    let cells: Vec<String> = rates
        .iter()
        .map(|&rate| {
            if rate < 10.0 {
                format!("{rate:.2}")
            } else if rate < 100.0 {
                format!("{rate:.1}")
            } else {
                format!("{rate:.0}")
            }
        })
        .collect();
    println!("| {name} | {} |", cells.join(" | "));
}

/// Best-of-[`ROUNDS`] rate of `pass`, which does `units` units of work per call.
fn best_rate(units: f64, mut pass: impl FnMut()) -> f64 {
    let mut best = 0.0f64;
    for _ in 0..ROUNDS {
        let mut iters = 0usize;
        let start = Instant::now();
        while iters < ROUND_ITERS_MIN || start.elapsed().as_secs_f64() < ROUND_SECS_MIN {
            pass();
            iters += 1;
        }
        best = best.max(units * iters as f64 / start.elapsed().as_secs_f64());
    }
    best
}

/// M calls/s of `call(block, row_id)` over every row of every block.
fn per_row_rate(blocks: &[FrseBlock], mut call: impl FnMut(&FrseBlock, u32) -> u64) -> f64 {
    let row_count: u64 = blocks
        .iter()
        .map(|block| u64::from(block.row_count()))
        .sum();
    let mut checksum = 0u64;
    let rate = best_rate(row_count as f64 / 1e6, || {
        for block in blocks {
            for row_id in 0..block.row_count() {
                checksum = checksum.wrapping_add(call(block, row_id));
            }
        }
    });
    black_box(checksum);
    rate
}

fn scalar_rates(blocks: &[FrseBlock], probes: &Probes) -> [f64; 6] {
    const IN_RANGE: &str = "row ids come from 0..row_count";
    // `row_eq` and `compare_rows` pair each row with its mirror, so most pairs differ.
    let mirror = |block: &FrseBlock, row_id: u32| block.row_count() - 1 - row_id;
    [
        per_row_rate(blocks, |block, row_id| {
            u64::from(block.rows().eq(row_id, &probes.eq).expect(IN_RANGE))
        }),
        per_row_rate(blocks, |block, row_id| {
            u64::from(block.rows().lt(row_id, &probes.bound).expect(IN_RANGE))
        }),
        per_row_rate(blocks, |block, row_id| {
            u64::from(
                block
                    .rows()
                    .contains(row_id, &probes.contains)
                    .expect(IN_RANGE),
            )
        }),
        per_row_rate(blocks, |block, row_id| {
            u64::from(
                block
                    .rows()
                    .row_eq(row_id, mirror(block, row_id))
                    .expect(IN_RANGE),
            )
        }),
        per_row_rate(blocks, |block, row_id| {
            let ordering = block.rows().compare(row_id, mirror(block, row_id));
            u64::from(ordering.expect(IN_RANGE) == Some(Ordering::Less))
        }),
        per_row_rate(blocks, |block, _| {
            u64::from(
                block
                    .prune()
                    .might_contain_prefix(black_box(&probes.prefix)),
            )
        }),
    ]
}

/// Effective GB/s (raw column bytes per second) of `filter` over every block.
fn filter_rate(
    blocks: &[FrseBlock],
    raw_gb: f64,
    filter: impl Fn(&FrseBlock, &mut Vec<u64>),
) -> f64 {
    let mut output = Vec::new();
    let mut checksum = 0u64;
    let rate = best_rate(raw_gb, || {
        for block in blocks {
            filter(block, &mut output);
            checksum ^= output.first().copied().unwrap_or_default();
        }
    });
    black_box(checksum);
    rate
}

fn filter_rates(blocks: &[FrseBlock], probes: &Probes, raw_gb: f64) -> [f64; 6] {
    const MASK: &str = "no selection mask is passed";
    let (lower, upper) = (probes.between.0.as_slice(), probes.between.1.as_slice());
    [
        filter_rate(blocks, raw_gb, |block, output| {
            block.filter().eq(&probes.eq, output).expect(MASK);
        }),
        filter_rate(blocks, raw_gb, |block, output| {
            block
                .filter()
                .starts_with(&probes.prefix, output)
                .expect(MASK);
        }),
        filter_rate(blocks, raw_gb, |block, output| {
            block
                .filter()
                .ends_with(&probes.suffix, output)
                .expect(MASK);
        }),
        filter_rate(blocks, raw_gb, |block, output| {
            block
                .filter()
                .between(Bound::Included(lower), Bound::Included(upper), output)
                .expect(MASK);
        }),
        filter_rate(blocks, raw_gb, |block, output| {
            block
                .filter()
                .ignore_ascii_case()
                .contains(&probes.contains_upper, output)
                .expect(MASK);
        }),
        filter_rate(blocks, raw_gb, |block, output| {
            block.rows().hash_all_with(output, |row| {
                let mut hash = 0xCBF2_9CE4_8422_2325u64;
                for &byte in row {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                }
                hash
            });
        }),
    ]
}

/// How a `filter_in` cell passes its needles.
#[derive(Clone, Copy)]
enum InPath {
    /// `filter_in`, which prepares the needles on every block.
    Unprepared,
    /// `filter_in_set` with one [`InSet`] built before timing.
    Prepared,
}

fn filter_in_rates(
    blocks: &[FrseBlock],
    probes: &Probes,
    raw_gb: f64,
    path: InPath,
) -> [f64; IN_NEEDLE_COUNTS.len()] {
    const MASK: &str = "no selection mask is passed";
    let mut rates = [0.0; IN_NEEDLE_COUNTS.len()];
    for (rate, needles) in rates.iter_mut().zip(&probes.in_lists) {
        let needle_refs: Vec<&[u8]> = needles.iter().map(Vec::as_slice).collect();
        let in_set = InSet::new(&needle_refs);
        *rate = match path {
            InPath::Unprepared => filter_rate(blocks, raw_gb, |block, output| {
                block.filter().in_values(&needle_refs, output).expect(MASK);
            }),
            InPath::Prepared => filter_rate(blocks, raw_gb, |block, output| {
                block.filter().in_set(&in_set, output).expect(MASK);
            }),
        };
    }
    rates
}
