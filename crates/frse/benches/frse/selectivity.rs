//! Predicate-pushdown selectivity sensitivity benchmark.
//!
//! Measures how compressed-domain filter pushdown (`filter` alone and `filter + decode.mask` late
//! materialization) scales from 0.1% to 100% row selectivity compared to full decode-then-filter
//! (`FRSE Dec+Scan`, `Off-FSST8 Dec+Scan`) and `Off-OnPair16` native `contains`.
//!
//! Run with: `cargo bench --bench frse -- selectivity [--block-kb N]`

use std::hint::black_box;
use std::time::Instant;

use frse::{FrseBuf, FrseCodec};
use official_baselines::{OfficialFsst8, OfficialOnPair, flatten_rows};

use crate::corpus::{Regime, generate_column};

/// Target selectivities in basis points (`10_000 == 100.0%`, `10 == 0.1%`).
const TARGET_SELECTIVITIES_BPS: [u64; 8] = [10, 100, 1_000, 2_500, 5_000, 7_500, 9_000, 10_000];

const SWEEP_REGIMES: [Regime; 4] = [
    Regime::LowCardEnums,
    Regime::UnsortedUrls,
    Regime::JsonLogs,
    Regime::UuidsHashes,
];

fn parse_block_kb(args: &[String]) -> usize {
    let mut block_kb = 1024usize;
    let mut idx = 0usize;
    while idx < args.len() {
        if args[idx] == "--block-kb" {
            idx += 1;
            let val = args.get(idx).expect("--block-kb requires a value");
            block_kb = val.parse::<usize>().expect("--block-kb must be an integer");
            assert!(block_kb > 0, "--block-kb must be > 0");
        } else {
            panic!("unknown selectivity option: {}", args[idx]);
        }
        idx += 1;
    }
    block_kb
}

/// Deterministic fast PRNG for uniform row selection without external crates.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len();
    let mut pos = 0usize;
    while pos <= limit {
        if haystack[pos] == first && &haystack[pos..pos + needle.len()] == needle {
            return true;
        }
        pos += 1;
    }
    false
}

/// Pick a lexicographic upper bound `bound` such that `row < bound` matches approximately
/// `target_bps / 100.0`% of `rows`.
fn percentile_lt_bound(rows: &[&[u8]], target_bps: u64) -> Vec<u8> {
    let mut sorted: Vec<&[u8]> = rows.to_vec();
    sorted.sort_unstable();
    if target_bps >= 10_000 {
        let mut max_plus = sorted.last().copied().unwrap_or(b"").to_vec();
        max_plus.push(0xFF);
        return max_plus;
    }
    let count = usize::try_from(
        (u128::try_from(sorted.len()).expect("len fits u128") * u128::from(target_bps) + 5_000)
            / 10_000,
    )
    .expect("percentile fits usize");
    let idx = count.min(sorted.len().saturating_sub(1));
    sorted[idx].to_vec()
}

fn count_bitmap_hits(bitmap: &[u64]) -> usize {
    bitmap.iter().map(|w| w.count_ones() as usize).sum()
}

fn bench_gbps(raw_bytes: usize, mut f: impl FnMut() -> u64) -> (f64, u64) {
    let mut iters = 0usize;
    let mut acc = 0u64;
    let start = Instant::now();
    while iters < 3 || start.elapsed().as_secs_f64() < 0.04 {
        acc ^= f();
        iters += 1;
    }
    let gbps = (raw_bytes as f64 * iters as f64) / start.elapsed().as_secs_f64() / 1e9;
    (gbps, acc)
}

/// Inject a realistic domain token into a uniform `target_bps / 100.0`% of rows for controlled
/// `contains` selectivity without changing row count or breaking the regime's structure.
fn build_contains_dataset(
    regime: Regime,
    base_rows: &[&[u8]],
    target_bps: u64,
) -> (Vec<Vec<u8>>, &'static [u8]) {
    let needle: &'static [u8] = match regime {
        Regime::LowCardEnums => b"-canary",
        Regime::UnsortedUrls => b"/v2/canary/",
        Regime::JsonLogs => b"\"canary\":1",
        Regime::UuidsHashes => b"deadbeef",
        _ => b"canary",
    };
    let mut out = Vec::with_capacity(base_rows.len());
    for (row_idx, &row) in base_rows.iter().enumerate() {
        let pick = target_bps >= 10_000
            || (splitmix64((row_idx as u64) ^ 0xA5A5_5A5A_1234_5678) % 10_000) < target_bps;
        if !pick {
            out.push(row.to_vec());
            continue;
        }
        let mut owned = row.to_vec();
        match regime {
            Regime::UuidsHashes if owned.len() >= 16 => {
                // Keep hex/UUID skeleton intact by replacing 8 hex digits inside the payload.
                let start = owned.len().saturating_sub(8);
                owned[start..start + 8].copy_from_slice(needle);
            }
            Regime::JsonLogs if owned.len() > 2 && owned.last() == Some(&b'}') => {
                owned.pop();
                owned.push(b',');
                owned.extend_from_slice(needle);
                owned.push(b'}');
            }
            _ => {
                owned.extend_from_slice(needle);
            }
        }
        out.push(owned);
    }
    (out, needle)
}

fn slice_owned_blocks(rows: &[Vec<u8>], block_bytes: usize) -> Vec<Vec<&[u8]>> {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    let mut acc = 0usize;
    for row in rows {
        if !current.is_empty() && acc + row.len() > block_bytes {
            blocks.push(current);
            current = Vec::new();
            acc = 0;
        }
        acc += row.len();
        current.push(row.as_slice());
    }
    if !current.is_empty() {
        blocks.push(current);
    }
    blocks
}

pub(crate) fn run_selectivity(args: &[String]) {
    let block_kb = parse_block_kb(args);
    let block_bytes = block_kb * 1024;
    let codec = FrseCodec::default();

    let mut dec_buf = Vec::with_capacity(block_bytes + 65_536);
    let mut dec_offsets = Vec::with_capacity(131_072);
    let mut mat_buf = Vec::with_capacity(block_bytes + 65_536);
    let mut mat_offsets = Vec::with_capacity(131_072);
    let mut bitmap = Vec::with_capacity(16_384);
    let mut checksum = 0u64;

    println!(
        "=== Selectivity Sensitivity: Range (`lt`) Pushdown vs Full Decode+Scan (block = {block_kb} KiB) ==="
    );
    println!(
        "| Regime (Mode) | Sel % | FRSE Push (GB/s) | FRSE Push+Mat (GB/s) | FRSE Dec+Scan (GB/s) | Off-FSST8 Dec+Scan (GB/s) | Push+Mat vs Dec+Scan |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    for regime in SWEEP_REGIMES {
        let column = generate_column(regime, 4 * 1024 * 1024);
        let blocks = column.slice_blocks(block_bytes);
        let raw_bytes = column.raw_bytes();
        let all_rows = column.rows();
        let total_rows = all_rows.len();

        let frse_blocks: Vec<FrseBuf<Vec<u8>>> = blocks
            .iter()
            .map(|b| codec.encode(b).expect("bench encode failed"))
            .collect();
        let fsst_blocks: Vec<OfficialFsst8> = blocks
            .iter()
            .map(|b| {
                let (flat, offs, max_len) = flatten_rows(b);
                OfficialFsst8::encode_flat(&flat, &offs, max_len, false)
            })
            .collect();
        let mode_label = format!(
            "{:?}+{:?}",
            frse_blocks[0].as_page().anchor_mode(),
            frse_blocks[0].as_page().residual_mode()
        );

        for &target_bps in &TARGET_SELECTIVITIES_BPS {
            let bound = percentile_lt_bound(&all_rows, target_bps);

            // Compute actual selectivity once.
            let mut matched_rows = 0usize;
            for block in &frse_blocks {
                block
                    .as_page()
                    .filter()
                    .lt(&bound, &mut bitmap)
                    .expect("filter lt failed");
                matched_rows += count_bitmap_hits(&bitmap);
            }
            let actual_pct = (matched_rows as f64) * 100.0 / (total_rows as f64);

            let (push_gbps, c1) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &frse_blocks {
                    block
                        .as_page()
                        .filter()
                        .lt(&bound, &mut bitmap)
                        .expect("filter lt failed");
                    acc ^= bitmap.first().copied().unwrap_or(0);
                }
                acc
            });
            checksum ^= c1;

            let (push_mat_gbps, c2) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &frse_blocks {
                    let page = block.as_page();
                    page.filter()
                        .lt(&bound, &mut bitmap)
                        .expect("filter lt failed");
                    page.decode()
                        .mask(&bitmap, &mut mat_buf, &mut mat_offsets)
                        .expect("decode mask failed");
                    acc ^= mat_buf.len() as u64;
                }
                acc
            });
            checksum ^= c2;

            let (dec_scan_gbps, c3) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &frse_blocks {
                    block.as_page().decode().all(&mut dec_buf, &mut dec_offsets);
                    mat_buf.clear();
                    mat_offsets.clear();
                    mat_offsets.push(0);
                    for pair in dec_offsets.windows(2) {
                        let row = &dec_buf[pair[0] as usize..pair[1] as usize];
                        if row < bound.as_slice() {
                            mat_buf.extend_from_slice(row);
                            mat_offsets
                                .push(u32::try_from(mat_buf.len()).expect("bench block fits u32"));
                        }
                    }
                    acc ^= mat_buf.len() as u64;
                }
                acc
            });
            checksum ^= c3;

            let (fsst_gbps, c4) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &fsst_blocks {
                    block.decode_all(&mut dec_buf, &mut dec_offsets);
                    mat_buf.clear();
                    mat_offsets.clear();
                    mat_offsets.push(0);
                    for pair in dec_offsets.windows(2) {
                        let row = &dec_buf[pair[0] as usize..pair[1] as usize];
                        if row < bound.as_slice() {
                            mat_buf.extend_from_slice(row);
                            mat_offsets
                                .push(u32::try_from(mat_buf.len()).expect("bench block fits u32"));
                        }
                    }
                    acc ^= mat_buf.len() as u64;
                }
                acc
            });
            checksum ^= c4;

            let speedup = push_mat_gbps / dec_scan_gbps;
            println!(
                "| {} ({}) | {:5.1}% | {:6.2} | {:6.2} | {:6.2} | {:6.2} | **{:.2}x** |",
                regime.name(),
                mode_label,
                actual_pct,
                push_gbps,
                push_mat_gbps,
                dec_scan_gbps,
                fsst_gbps,
                speedup
            );
        }
    }

    println!();
    println!(
        "=== Selectivity Sensitivity: Substring (`contains`) Pushdown vs Full Decode+Scan (block = {block_kb} KiB) ==="
    );
    println!(
        "| Regime (Mode) | Sel % | FRSE Push (GB/s) | FRSE Push+Mat (GB/s) | FRSE Dec+Scan (GB/s) | Off-FSST8 Dec+Scan (GB/s) | Off-OnPair16 Push (GB/s) | Push+Mat vs Dec+Scan |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");

    for regime in [Regime::UnsortedUrls, Regime::JsonLogs, Regime::UuidsHashes] {
        let column = generate_column(regime, 2 * 1024 * 1024);
        let base_rows = column.rows();
        let total_rows = base_rows.len();

        for &target_bps in &TARGET_SELECTIVITIES_BPS {
            let (owned_rows, needle) = build_contains_dataset(regime, &base_rows, target_bps);
            let raw_bytes: usize = owned_rows.iter().map(Vec::len).sum();
            let blocks = slice_owned_blocks(&owned_rows, block_bytes);

            let frse_blocks: Vec<FrseBuf<Vec<u8>>> = blocks
                .iter()
                .map(|b| codec.encode(b).expect("bench encode failed"))
                .collect();
            let flat_blocks: Vec<_> = blocks.iter().map(|b| flatten_rows(b)).collect();
            let fsst_blocks: Vec<OfficialFsst8> = flat_blocks
                .iter()
                .map(|(flat, offs, max_len)| {
                    OfficialFsst8::encode_flat(flat, offs, *max_len, false)
                })
                .collect();
            let onpair_blocks: Vec<OfficialOnPair> = flat_blocks
                .iter()
                .map(|(flat, offs, max_len)| OfficialOnPair::encode_flat(flat, offs, *max_len, 16))
                .collect();
            let mode_label = format!(
                "{:?}+{:?}",
                frse_blocks[0].as_page().anchor_mode(),
                frse_blocks[0].as_page().residual_mode()
            );

            let mut matched_rows = 0usize;
            for block in &frse_blocks {
                block
                    .as_page()
                    .filter()
                    .contains(needle, &mut bitmap)
                    .expect("filter contains failed");
                matched_rows += count_bitmap_hits(&bitmap);
            }
            let actual_pct = (matched_rows as f64) * 100.0 / (total_rows as f64);

            let (push_gbps, c1) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &frse_blocks {
                    block
                        .as_page()
                        .filter()
                        .contains(needle, &mut bitmap)
                        .expect("filter contains failed");
                    acc ^= bitmap.first().copied().unwrap_or(0);
                }
                acc
            });
            checksum ^= c1;

            let (push_mat_gbps, c2) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &frse_blocks {
                    let page = block.as_page();
                    page.filter()
                        .contains(needle, &mut bitmap)
                        .expect("filter contains failed");
                    page.decode()
                        .mask(&bitmap, &mut mat_buf, &mut mat_offsets)
                        .expect("decode mask failed");
                    acc ^= mat_buf.len() as u64;
                }
                acc
            });
            checksum ^= c2;

            let (dec_scan_gbps, c3) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &frse_blocks {
                    block.as_page().decode().all(&mut dec_buf, &mut dec_offsets);
                    mat_buf.clear();
                    mat_offsets.clear();
                    mat_offsets.push(0);
                    for pair in dec_offsets.windows(2) {
                        let row = &dec_buf[pair[0] as usize..pair[1] as usize];
                        if contains_bytes(row, needle) {
                            mat_buf.extend_from_slice(row);
                            mat_offsets
                                .push(u32::try_from(mat_buf.len()).expect("bench block fits u32"));
                        }
                    }
                    acc ^= mat_buf.len() as u64;
                }
                acc
            });
            checksum ^= c3;

            let (fsst_gbps, c4) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &fsst_blocks {
                    block.decode_all(&mut dec_buf, &mut dec_offsets);
                    mat_buf.clear();
                    mat_offsets.clear();
                    mat_offsets.push(0);
                    for pair in dec_offsets.windows(2) {
                        let row = &dec_buf[pair[0] as usize..pair[1] as usize];
                        if contains_bytes(row, needle) {
                            mat_buf.extend_from_slice(row);
                            mat_offsets
                                .push(u32::try_from(mat_buf.len()).expect("bench block fits u32"));
                        }
                    }
                    acc ^= mat_buf.len() as u64;
                }
                acc
            });
            checksum ^= c4;

            let (onpair_gbps, c5) = bench_gbps(raw_bytes, || {
                let mut acc = 0u64;
                for block in &onpair_blocks {
                    acc ^= block.contains_count(needle) as u64;
                }
                acc
            });
            checksum ^= c5;

            let speedup = push_mat_gbps / dec_scan_gbps;
            println!(
                "| {} ({}) | {:5.1}% | {:6.2} | {:6.2} | {:6.2} | {:6.2} | {:6.2} | **{:.2}x** |",
                regime.name(),
                mode_label,
                actual_pct,
                push_gbps,
                push_mat_gbps,
                dec_scan_gbps,
                fsst_gbps,
                onpair_gbps,
                speedup
            );
        }
    }

    black_box(checksum);
}
