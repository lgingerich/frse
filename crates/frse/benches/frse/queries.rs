//! `queries` and `configs` benchmark modes: compressed-domain query throughput vs official C++
//! baselines and `CodecConfig` sweep at 64 KiB pages.

use std::hint::black_box;
use std::time::Instant;

use frse::{CodecConfig, FrseBuf, FrseCodec};
use official_baselines::{OfficialFsst8, OfficialOnPair, flatten_rows};

use crate::corpus::{Regime, generate_column};
use crate::{simd_checksum, sweep_config};

pub(crate) fn pick_query_probes(
    regime: Regime,
    rows: &[&[u8]],
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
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

pub(crate) fn run_queries() {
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

        type OwnedFrseBuf = FrseBuf<Vec<u8>>;
        let mut bench_query = |query_fn: &dyn Fn(&OwnedFrseBuf, &mut Vec<u64>)| -> f64 {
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
                .as_page()
                .filter()
                .eq(&eq_needle, output_bitmap)
                .expect("selection mask covers every row");
        });
        let frse_starts_with_gbps = bench_query(&|block, output_bitmap| {
            block
                .as_page()
                .filter()
                .starts_with(&prefix_needle, output_bitmap)
                .expect("selection mask covers every row");
        });
        let frse_lt_gbps = bench_query(&|block, output_bitmap| {
            block
                .as_page()
                .filter()
                .lt(&lt_bound, output_bitmap)
                .expect("selection mask covers every row");
        });
        let frse_contains_gbps = bench_query(&|block, output_bitmap| {
            block
                .as_page()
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

pub(crate) fn run_configs() {
    println!("=== CodecConfig Sweep (@ 64 KB pages) ===");
    println!("| Regime | Config | CF@64K | Enc MB/s | Dec+RB GB/s |");
    println!("|---|---|---:|---:|---:|");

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
            let compressed_bytes: usize =
                encoded_blocks.iter().map(FrseBuf::compressed_bytes).sum();
            let compression_factor = raw_bytes as f64 / compressed_bytes as f64;
            let mut iters = 0usize;
            let readback_start = Instant::now();
            while iters < 5 || readback_start.elapsed().as_secs_f64() < 0.04 {
                for block in &encoded_blocks {
                    block.as_page().decode().all(&mut out, &mut offsets);
                    checksum ^= simd_checksum(&out);
                }
                iters += 1;
            }
            let readback_gbps =
                (raw_bytes as f64 * iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;
            println!(
                "| {} | {} | {:.2}x | {:.1} | {:.2} |",
                regime.name(),
                label,
                compression_factor,
                encode_mb_per_sec,
                readback_gbps
            );
        }
    }
    black_box(checksum);
}
