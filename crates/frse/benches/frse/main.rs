//! Benchmark harness for `FrseCodec` against official upstream C++ baselines
//! (`cwida/fsst`, `Hedi-Chehaidar/optfsst`, `gargiulofrancesco/onpair_cpp`) and Parquet/block
//! baselines across the 92-dataset real-world corpus and 8 synthetic regimes.

#![expect(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "benchmark harness drivers intentionally group table reporting and mode dispatch"
)]

mod apis;
#[expect(dead_code, reason = "shared with tests/integration")]
mod baselines;
mod corpus;
mod parquet_codecs;
mod real;
mod selectivity;

use std::hint::black_box;
use std::time::Instant;

use crate::corpus::{Regime, generate_column};
use fearless_simd::{Level, Simd, SimdBase, dispatch, u8x16};
use frse::{CodecConfig, EncodeOptions, FrseBlock, FrseCodec, SeedDictionary};
use official_baselines::{OfficialFsst8, OfficialOnPair, flatten_rows};

fn main() {
    // `cargo bench` always appends `--bench`. Test runners (`cargo test --all-targets`, nextest)
    // run bench targets without it, expecting a libtest binary: report no tests and exit.
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let Some(bench_flag) = args.iter().position(|arg| arg == "--bench") else {
        return;
    };
    args.remove(bench_flag);
    let mode = args.first().map_or("official_synth", String::as_str);
    match mode {
        "official_synth" => real::run_official_synth(),
        "real" => real::run_real(&args[1..]),
        "real92" => {
            let mut forwarded = vec!["--split".to_string(), "real92".to_string()];
            forwarded.extend_from_slice(&args[1..]);
            real::run_real(&forwarded);
        }
        "queries" => run_queries(),
        "configs" => run_configs(),
        "apis" => apis::run_apis(&args[1..]),
        "selectivity" => selectivity::run_selectivity(&args[1..]),
        "all" => {
            real::run_official_synth();
            println!();
            run_queries();
            println!();
            selectivity::run_selectivity(&[]);
            println!();
            run_configs();
            println!();
            apis::run_apis(&[]);
        }
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("Unknown mode: {other}");
            print_usage();
            std::process::exit(2);
        }
    }
}

fn print_usage() {
    eprintln!(concat!(
        "Usage: cargo bench --bench frse -- <mode> [options]\n\n",
        "Modes:\n",
        "  official_synth          8 synthetic regimes vs official C++ & Parquet (default)\n",
        "  real [--split dev|heldout|all|real92] [--block-kb N] [--max-symbols N]\n",
        "       [--train-rounds N] [--seed] [--checksum] [--queries] [--csv <path>]\n",
        "       [--no-whole-dict] [--no-prefix] [--no-radix] (requires --features ablation)\n",
        "                          Canonical real-world corpus (Parquet dev/heldout or real92)\n",
        "  queries                 Compressed-domain queries vs official C++ FSST-8 & OnPair16\n",
        "  selectivity [--block-kb N]\n",
        "                          Predicate-pushdown selectivity sweep (0.1%..100%) vs Dec+Scan\n",
        "  configs                 CodecConfig & SeedDictionary @ 64 KB pages\n",
        "  apis [--block-kb N]     Scalar row APIs, filters, filter_in by needle count\n",
        "  all                     Run official_synth, queries, selectivity, configs, and apis"
    ));
}

/// Fast `fearless_simd` byte checksum (4-way unrolled lane accumulation) used to prevent
/// dead-code elimination and expose CPU store-to-load forwarding stalls after decompression.
#[must_use]
pub(crate) fn simd_checksum(bytes: &[u8]) -> u64 {
    dispatch!(Level::new(), simd => simd_checksum_impl(simd, bytes))
}

#[inline(always)]
fn simd_checksum_impl<S: Simd>(simd: S, bytes: &[u8]) -> u64 {
    let mut acc0 = u8x16::splat(simd, 0);
    let mut acc1 = u8x16::splat(simd, 0);
    let mut acc2 = u8x16::splat(simd, 0);
    let mut acc3 = u8x16::splat(simd, 0);

    let (chunks64, remainder) = bytes.as_chunks::<64>();
    for chunk in chunks64 {
        let vec0 = u8x16::from_slice(simd, &chunk[0..16]);
        let vec1 = u8x16::from_slice(simd, &chunk[16..32]);
        let vec2 = u8x16::from_slice(simd, &chunk[32..48]);
        let vec3 = u8x16::from_slice(simd, &chunk[48..64]);
        acc0 += vec0;
        acc1 += vec1;
        acc2 += vec2;
        acc3 += vec3;
    }

    let (chunks16, tail) = remainder.as_chunks::<16>();
    for chunk in chunks16 {
        let vec = u8x16::from_slice(simd, chunk);
        acc0 += vec;
    }

    let combined = acc0 + acc1 + acc2 + acc3;
    let lanes: [u8; 16] = *combined;
    let mut out = u64::from_le_bytes([
        lanes[0], lanes[1], lanes[2], lanes[3], lanes[4], lanes[5], lanes[6], lanes[7],
    ]) ^ u64::from_le_bytes([
        lanes[8], lanes[9], lanes[10], lanes[11], lanes[12], lanes[13], lanes[14], lanes[15],
    ]);
    for &byte in tail {
        out = out
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(u64::from(byte));
    }
    out
}

fn pick_query_probes(regime: Regime, rows: &[&[u8]]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let sample = rows[rows.len() / 2];
    let eq_needle = sample.to_vec();
    let prefix_needle = match regime {
        Regime::SortedUrls | Regime::UnsortedUrls => b"https://api.service-0".to_vec(),
        Regime::JsonLogs => b"{\"ts\":\"2026-0".to_vec(),
        Regime::NaturalText => b"The ".to_vec(),
        Regime::LowCardEnums => sample[..sample.len().min(6)].to_vec(),
        Regime::UuidsHashes => sample[..sample.len().min(4)].to_vec(),
        Regime::Utf8Multibyte => sample[..sample.len().min(6)].to_vec(),
        Regime::HeterogeneousMix => b"ERR-".to_vec(),
    };
    let lt_bound = sample.to_vec();
    let contains_needle = match regime {
        Regime::LowCardEnums => b"us-west-2".to_vec(),
        Regime::SortedUrls | Regime::UnsortedUrls => b"/v2/orders/".to_vec(),
        Regime::JsonLogs => b"\"status\":500".to_vec(),
        Regime::NaturalText => b"compression".to_vec(),
        Regime::UuidsHashes => b"deadbeef".to_vec(),
        Regime::Utf8Multibyte => "東京".as_bytes().to_vec(),
        Regime::HeterogeneousMix => b"critical".to_vec(),
    };
    (eq_needle, prefix_needle, lt_bound, contains_needle)
}

fn run_queries() {
    println!(
        "=== Compressed-Domain Query Execution (Effective GB/s vs Official C++ Baselines) ==="
    );
    println!(concat!(
        "| Regime | Off-FSST8 (Dec+Scan) | Off-OnPair16 (Contains) ",
        "| FRSE `eq` | FRSE `starts_with` | FRSE `lt` | FRSE `contains` |"
    ));
    println!("|---|---:|---:|---:|---:|---:|---:|");

    let default_codec = FrseCodec::default();
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut bitmap = Vec::with_capacity(16_384);
    let mut checksum = 0u64;

    for regime in Regime::ALL {
        let column = generate_column(regime, 4 * 1024 * 1024);
        let blocks = column.slice_blocks(1024 * 1024);
        let raw_bytes = column.raw_bytes();
        let (eq_needle, prefix_needle, lt_bound, contains_needle) =
            pick_query_probes(regime, &blocks[0]);

        let flat_blocks: Vec<_> = blocks.iter().map(|block| flatten_rows(block)).collect();
        let fsst_blocks: Vec<_> = flat_blocks
            .iter()
            .map(|(flat, row_offsets, max_len)| {
                OfficialFsst8::encode_flat(flat, row_offsets, *max_len, false)
            })
            .collect();
        let onpair_blocks: Vec<_> = flat_blocks
            .iter()
            .map(|(flat, row_offsets, max_len)| {
                OfficialOnPair::encode_flat(flat, row_offsets, *max_len, 16)
            })
            .collect();
        let frse_blocks: Vec<_> = blocks
            .iter()
            .map(|block| {
                default_codec
                    .encode(block)
                    .unwrap_or_else(|err| panic!("bench encode failed: {err}"))
            })
            .collect();

        // Official C++ FSST-8 decode + substring scan
        let fsst_gbps = {
            let mut iters = 0usize;
            let start = Instant::now();
            while iters < 3 || start.elapsed().as_secs_f64() < 0.04 {
                for block in &fsst_blocks {
                    block.decode_all(&mut out, &mut offsets);
                    let mut hits = 0u64;
                    for pair in offsets.windows(2) {
                        let row = &out[pair[0] as usize..pair[1] as usize];
                        if row
                            .windows(contains_needle.len())
                            .any(|window| window == contains_needle.as_slice())
                        {
                            hits += 1;
                        }
                    }
                    checksum ^= hits;
                }
                iters += 1;
            }
            (raw_bytes as f64 * iters as f64) / start.elapsed().as_secs_f64() / 1e9
        };

        // Official C++ OnPair16 native contains
        let onpair_gbps = {
            let mut iters = 0usize;
            let start = Instant::now();
            while iters < 3 || start.elapsed().as_secs_f64() < 0.04 {
                for block in &onpair_blocks {
                    checksum ^= block.contains_count(&contains_needle) as u64;
                }
                iters += 1;
            }
            (raw_bytes as f64 * iters as f64) / start.elapsed().as_secs_f64() / 1e9
        };

        let mut bench_query = |query_fn: &dyn Fn(&FrseBlock, &mut Vec<u64>)| -> f64 {
            let mut iters = 0usize;
            let start = Instant::now();
            while iters < 5 || start.elapsed().as_secs_f64() < 0.04 {
                for block in &frse_blocks {
                    query_fn(block, &mut bitmap);
                    checksum ^= bitmap.first().copied().unwrap_or(0);
                }
                iters += 1;
            }
            (raw_bytes as f64 * iters as f64) / start.elapsed().as_secs_f64() / 1e9
        };
        let frse_eq_gbps = bench_query(&|block, output_bitmap| {
            block
                .filter()
                .eq(&eq_needle, output_bitmap)
                .expect("selection mask covers every row");
        });
        let frse_starts_with_gbps = bench_query(&|block, output_bitmap| {
            block
                .filter()
                .starts_with(&prefix_needle, output_bitmap)
                .expect("selection mask covers every row");
        });
        let frse_lt_gbps = bench_query(&|block, output_bitmap| {
            block
                .filter()
                .lt(&lt_bound, output_bitmap)
                .expect("selection mask covers every row");
        });
        let frse_contains_gbps = bench_query(&|block, output_bitmap| {
            block
                .filter()
                .contains(&contains_needle, output_bitmap)
                .expect("selection mask covers every row");
        });

        println!(
            "| {} | {:.2} | {:.2} | **{:.1}** | **{:.1}** | **{:.1}** | **{:.1}** |",
            regime.name(),
            fsst_gbps,
            onpair_gbps,
            frse_eq_gbps,
            frse_starts_with_gbps,
            frse_lt_gbps,
            frse_contains_gbps
        );
    }
    black_box(checksum);
}

/// Build a sweep [`CodecConfig`] from values known to be in range.
fn sweep_config(symbols_max: u16, train_rounds: u8) -> CodecConfig {
    CodecConfig::default()
        .with_symbols_max(symbols_max)
        .and_then(|config| config.with_train_rounds(train_rounds))
        .unwrap_or_else(|err| panic!("bench config out of range: {err}"))
}

fn run_configs() {
    println!("=== CodecConfig (symbols_max / train_rounds) & SeedDictionary (@ 64 KB pages) ===");
    println!("| Regime | Config | Train us | CF@64K (w/ seed amort.) | Enc MB/s | Dec+RB GB/s |");
    println!("|---|---|---:|---:|---:|---:|");

    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut checksum = 0u64;

    for regime in [
        Regime::SortedUrls,
        Regime::UnsortedUrls,
        Regime::JsonLogs,
        Regime::NaturalText,
        Regime::UuidsHashes,
        Regime::Utf8Multibyte,
    ] {
        let column = generate_column(regime, 2 * 1024 * 1024);
        let blocks_64k = column.slice_blocks(64 * 1024);
        let raw_bytes = column.raw_bytes();
        let all_rows = column.rows();
        let sample = &all_rows[..all_rows.len().min(2048)];

        for (label, config) in [
            ("256s/2r (U8 fast)", sweep_config(256, 2)),
            ("1024s/3r", sweep_config(1024, 3)),
            ("4096s/4r (default)", CodecConfig::default()),
        ] {
            let codec = FrseCodec::with_config(config);
            let encode_start = Instant::now();
            let encoded_blocks: Vec<_> = blocks_64k
                .iter()
                .map(|block| {
                    codec
                        .encode(block)
                        .unwrap_or_else(|err| panic!("bench encode failed: {err}"))
                })
                .collect();
            let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
            let compressed_bytes: u64 =
                encoded_blocks.iter().map(FrseBlock::compressed_bytes).sum();
            let compression_factor = raw_bytes as f64 / compressed_bytes as f64;
            let mut iters = 0usize;
            let readback_start = Instant::now();
            while iters < 5 || readback_start.elapsed().as_secs_f64() < 0.04 {
                for block in &encoded_blocks {
                    block.decode().all(&mut out, &mut offsets);
                    checksum ^= simd_checksum(&out);
                }
                iters += 1;
            }
            let readback_gbps =
                (raw_bytes as f64 * iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;
            println!(
                "| {} | {} | 0 | {:.2}x | {:.1} | {:.2} |",
                regime.name(),
                label,
                compression_factor,
                encode_mb_per_sec,
                readback_gbps
            );
        }

        let config = CodecConfig::default();
        let train_start = Instant::now();
        let seed = SeedDictionary::train(sample, &config);
        let train_us = train_start.elapsed().as_micros();
        let codec = FrseCodec::with_config(config);
        let encode_start = Instant::now();
        let encoded_blocks: Vec<_> = blocks_64k
            .iter()
            .map(|block| {
                codec
                    .encode_with(
                        frse::EncodeInput::slices(block),
                        EncodeOptions::new().with_seed(&seed),
                    )
                    .unwrap_or_else(|err| panic!("bench encode failed: {err}"))
            })
            .collect();
        let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
        let compressed_bytes: u64 = encoded_blocks
            .iter()
            .map(FrseBlock::compressed_bytes)
            .sum::<u64>()
            + seed.compressed_bytes();
        let compression_factor = raw_bytes as f64 / compressed_bytes as f64;
        let mut iters = 0usize;
        let readback_start = Instant::now();
        while iters < 5 || readback_start.elapsed().as_secs_f64() < 0.04 {
            for block in &encoded_blocks {
                block.decode().all(&mut out, &mut offsets);
                checksum ^= simd_checksum(&out);
            }
            iters += 1;
        }
        let readback_gbps =
            (raw_bytes as f64 * iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;
        println!(
            "| {} | default+Seed | {} | {:.2}x | {:.1} | {:.2} |",
            regime.name(),
            train_us,
            compression_factor,
            encode_mb_per_sec,
            readback_gbps
        );
    }
    black_box(checksum);
}
