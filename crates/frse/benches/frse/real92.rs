//! Official C++ baseline benchmarks (`cwida/fsst`, `Hedi-Chehaidar/optfsst`,
//! `gargiulofrancesco/onpair_cpp`) on both the 8 synthetic regimes and the
//! 92-dataset real-world corpus (`.datasets/real92/`).

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::baselines::{BaselineBlock, BaselineKind};
use crate::corpus::{Regime, generate_column};
use frse::{FrseBlock, FrseCodec};
use official_baselines::{OfficialFsst8, OfficialFsst12, OfficialOnPair, flatten_rows};

#[derive(Clone, Copy, Debug, Default)]
struct Metric {
    compression_factor: f64,
    encode_mb_per_sec: f64,
    decode_gb_per_sec: f64,
    readback_gb_per_sec: f64,
    random_access_ns: f64,
}

#[derive(Clone, Debug)]
struct DatasetRow {
    suite: String,
    name: String,
    num_rows: usize,
    raw_bytes: usize,
    frse_mode: String,
    frse: Metric,
    fsst8: Metric,
    optfsst8: Metric,
    fsst12: Metric,
    optfsst12: Metric,
    onpair16: Metric,
    rle_dict: Metric,
    delta_ba: Metric,
    lz4: Metric,
    zstd3: Metric,
    frse_contains_gbps: f64,
    onpair_contains_gbps: f64,
}

fn gen_random_access_indices(num_rows: usize, num_queries: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(num_queries);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let bound = num_rows.max(1);
    for _ in 0..num_queries {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ids.push((state as usize % bound) as u32);
    }
    ids
}

fn slice_blocks<'a>(rows: &'a [&'a [u8]], block_bytes: usize) -> Vec<Vec<&'a [u8]>> {
    let mut blocks = Vec::new();
    let mut current_block = Vec::new();
    let mut current_bytes = 0usize;
    for &row in rows {
        if !current_block.is_empty() && current_bytes + row.len() > block_bytes {
            blocks.push(current_block);
            current_block = Vec::new();
            current_bytes = 0;
        }
        current_block.push(row);
        current_bytes += row.len();
    }
    if !current_block.is_empty() {
        blocks.push(current_block);
    }
    blocks
}

fn pick_needle(rows: &[&[u8]]) -> Vec<u8> {
    // Pick a deterministic 4-byte substring from the middle of a representative non-empty row.
    for &row in rows.iter().step_by((rows.len() / 32).max(1)) {
        if row.len() >= 8 {
            let mid = row.len() / 2;
            let start = mid.saturating_sub(2);
            return row[start..start + 4].to_vec();
        }
    }
    for &row in rows {
        if !row.is_empty() {
            return row[..row.len().min(4)].to_vec();
        }
    }
    b"a".to_vec()
}

fn verify_flat(name: &str, expected: &[&[u8]], flat: &[u8], offsets: &[u32]) {
    assert_eq!(
        offsets.len(),
        expected.len() + 1,
        "{name}: offset len mismatch"
    );
    for (row_idx, &expected_row) in expected.iter().enumerate() {
        let start = offsets[row_idx] as usize;
        let end = offsets[row_idx + 1] as usize;
        assert_eq!(
            &flat[start..end],
            expected_row,
            "{name}: row {row_idx} decode mismatch"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_frse(
    blocks: &[Vec<&[u8]>],
    raw_bytes: usize,
    random_access_ids: &[u32],
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    checksum: &mut u64,
    min_bench_secs: f64,
) -> (Metric, Vec<FrseBlock>, String) {
    let codec = FrseCodec::default();
    let encode_start = Instant::now();
    let mut encoded_blocks = Vec::with_capacity(blocks.len());
    let mut compressed_bytes = 0usize;
    for raw_block in blocks {
        let encoded = codec
            .encode(raw_block)
            .unwrap_or_else(|err| panic!("bench encode failed: {err}"));
        compressed_bytes += encoded.compressed_bytes();
        encoded_blocks.push(encoded);
    }
    let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
    let compression_factor = raw_bytes as f64 / compressed_bytes.max(1) as f64;

    // Verify exact roundtrip on block 0
    if let (Some(first_encoded), Some(first_raw)) = (encoded_blocks.first(), blocks.first()) {
        first_encoded.decode_all(out, offsets);
        verify_flat("FRSE", first_raw, out, offsets);
    }

    let mut decode_iters = 0usize;
    let decode_start = Instant::now();
    while decode_iters < 2 || decode_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            black_box(&out);
        }
        decode_iters += 1;
    }
    let decode_gb_per_sec =
        (raw_bytes as f64 * decode_iters as f64) / decode_start.elapsed().as_secs_f64() / 1e9;

    let mut readback_iters = 0usize;
    let readback_start = Instant::now();
    while readback_iters < 2 || readback_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            *checksum ^= crate::simd_checksum(out);
        }
        readback_iters += 1;
    }
    let readback_gb_per_sec =
        (raw_bytes as f64 * readback_iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;

    // Random access on block 0 (zero-alloc slice API, exact parity with Official C++ OnPair/FSST)
    let first_block = &encoded_blocks[0];
    let needed_len = first_block.max_row_len() + 64;
    if row_buf.len() < needed_len {
        row_buf.resize(needed_len, 0);
    }
    // Verify exact random-access roundtrip on first 64 queries
    if let Some(first_raw) = blocks.first() {
        for &row_id in &random_access_ids[..random_access_ids.len().min(64)] {
            let len = first_block
                .decode_row_into_slice(row_id as usize, row_buf)
                .unwrap_or_else(|err| panic!("FRSE decode_row_into_slice failed: {err}"))
                .unwrap_or(0);
            assert_eq!(
                &row_buf[..len],
                first_raw[row_id as usize],
                "FRSE decode_row_into_slice mismatch"
            );
        }
    }
    let random_access_start = Instant::now();
    let mut acc = 0u64;
    for &row_id in random_access_ids {
        let len = first_block
            .decode_row_into_slice(row_id as usize, row_buf)
            .unwrap_or_else(|err| panic!("FRSE decode_row_into_slice failed: {err}"))
            .unwrap_or(0);
        acc += len as u64;
        if len > 0 {
            acc ^= u64::from(row_buf[0]);
        }
    }
    *checksum ^= acc;
    let random_access_ns =
        (random_access_start.elapsed().as_secs_f64() * 1e9) / random_access_ids.len() as f64;

    let mode = format!(
        "{:?}/{:?}/{:?}({})",
        first_block.anchor_mode(),
        first_block.residual_mode(),
        first_block.symbol_width(),
        first_block.symbol_count()
    );

    (
        Metric {
            compression_factor,
            encode_mb_per_sec,
            decode_gb_per_sec,
            readback_gb_per_sec,
            random_access_ns,
        },
        encoded_blocks,
        mode,
    )
}

#[allow(clippy::too_many_arguments)]
fn bench_official_fsst8(
    flat_blocks: &[(Vec<u8>, Vec<u32>, usize)],
    raw_bytes: usize,
    random_access_ids: &[u32],
    use_opt: bool,
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    scratch: &mut Vec<u8>,
    checksum: &mut u64,
    min_bench_secs: f64,
) -> Metric {
    let encode_start = Instant::now();
    let mut encoded_blocks = Vec::with_capacity(flat_blocks.len());
    let mut compressed_bytes = 0usize;
    for (flat, row_offsets, max_len) in flat_blocks {
        let encoded = OfficialFsst8::encode_flat(flat, row_offsets, *max_len, use_opt);
        compressed_bytes += encoded.compressed_bytes();
        encoded_blocks.push(encoded);
    }
    let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
    let compression_factor = raw_bytes as f64 / compressed_bytes.max(1) as f64;

    let mut decode_iters = 0usize;
    let decode_start = Instant::now();
    while decode_iters < 2 || decode_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            black_box(&out);
        }
        decode_iters += 1;
    }
    let decode_gb_per_sec =
        (raw_bytes as f64 * decode_iters as f64) / decode_start.elapsed().as_secs_f64() / 1e9;

    let mut readback_iters = 0usize;
    let readback_start = Instant::now();
    while readback_iters < 2 || readback_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            *checksum ^= crate::simd_checksum(out);
        }
        readback_iters += 1;
    }
    let readback_gb_per_sec =
        (raw_bytes as f64 * readback_iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;

    let first_block = &encoded_blocks[0];
    let _ = first_block.bench_random_access(
        &random_access_ids[..random_access_ids.len().min(64)],
        scratch,
    );
    let random_access_start = Instant::now();
    *checksum ^= first_block.bench_random_access(random_access_ids, scratch);
    let random_access_ns =
        (random_access_start.elapsed().as_secs_f64() * 1e9) / random_access_ids.len() as f64;

    Metric {
        compression_factor,
        encode_mb_per_sec,
        decode_gb_per_sec,
        readback_gb_per_sec,
        random_access_ns,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_official_fsst12(
    flat_blocks: &[(Vec<u8>, Vec<u32>, usize)],
    raw_bytes: usize,
    random_access_ids: &[u32],
    use_opt: bool,
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    scratch: &mut Vec<u8>,
    checksum: &mut u64,
    min_bench_secs: f64,
) -> Metric {
    let encode_start = Instant::now();
    let mut encoded_blocks = Vec::with_capacity(flat_blocks.len());
    let mut compressed_bytes = 0usize;
    for (flat, row_offsets, max_len) in flat_blocks {
        let encoded = OfficialFsst12::encode_flat(flat, row_offsets, *max_len, use_opt);
        compressed_bytes += encoded.compressed_bytes();
        encoded_blocks.push(encoded);
    }
    let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
    let compression_factor = raw_bytes as f64 / compressed_bytes.max(1) as f64;

    let mut decode_iters = 0usize;
    let decode_start = Instant::now();
    while decode_iters < 2 || decode_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            black_box(&out);
        }
        decode_iters += 1;
    }
    let decode_gb_per_sec =
        (raw_bytes as f64 * decode_iters as f64) / decode_start.elapsed().as_secs_f64() / 1e9;

    let mut readback_iters = 0usize;
    let readback_start = Instant::now();
    while readback_iters < 2 || readback_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            *checksum ^= crate::simd_checksum(out);
        }
        readback_iters += 1;
    }
    let readback_gb_per_sec =
        (raw_bytes as f64 * readback_iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;

    let first_block = &encoded_blocks[0];
    let _ = first_block.bench_random_access(
        &random_access_ids[..random_access_ids.len().min(64)],
        scratch,
    );
    let random_access_start = Instant::now();
    *checksum ^= first_block.bench_random_access(random_access_ids, scratch);
    let random_access_ns =
        (random_access_start.elapsed().as_secs_f64() * 1e9) / random_access_ids.len() as f64;

    Metric {
        compression_factor,
        encode_mb_per_sec,
        decode_gb_per_sec,
        readback_gb_per_sec,
        random_access_ns,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_official_onpair16(
    flat_blocks: &[(Vec<u8>, Vec<u32>, usize)],
    raw_bytes: usize,
    random_access_ids: &[u32],
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    scratch: &mut Vec<u8>,
    checksum: &mut u64,
    min_bench_secs: f64,
) -> (Metric, Vec<OfficialOnPair>) {
    let encode_start = Instant::now();
    let mut encoded_blocks = Vec::with_capacity(flat_blocks.len());
    let mut compressed_bytes = 0usize;
    for (flat, row_offsets, max_len) in flat_blocks {
        let encoded = OfficialOnPair::encode_flat(flat, row_offsets, *max_len, 16);
        compressed_bytes += encoded.compressed_bytes();
        encoded_blocks.push(encoded);
    }
    let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
    let compression_factor = raw_bytes as f64 / compressed_bytes.max(1) as f64;

    let mut decode_iters = 0usize;
    let decode_start = Instant::now();
    while decode_iters < 2 || decode_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            black_box(&out);
        }
        decode_iters += 1;
    }
    let decode_gb_per_sec =
        (raw_bytes as f64 * decode_iters as f64) / decode_start.elapsed().as_secs_f64() / 1e9;

    let mut readback_iters = 0usize;
    let readback_start = Instant::now();
    while readback_iters < 2 || readback_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            *checksum ^= crate::simd_checksum(out);
        }
        readback_iters += 1;
    }
    let readback_gb_per_sec =
        (raw_bytes as f64 * readback_iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;

    let first_block = &encoded_blocks[0];
    let _ = first_block.bench_random_access(
        &random_access_ids[..random_access_ids.len().min(64)],
        scratch,
    );
    let random_access_start = Instant::now();
    *checksum ^= first_block.bench_random_access(random_access_ids, scratch);
    let random_access_ns =
        (random_access_start.elapsed().as_secs_f64() * 1e9) / random_access_ids.len() as f64;

    (
        Metric {
            compression_factor,
            encode_mb_per_sec,
            decode_gb_per_sec,
            readback_gb_per_sec,
            random_access_ns,
        },
        encoded_blocks,
    )
}

#[allow(clippy::too_many_arguments)]
fn bench_rust_baseline(
    kind: BaselineKind,
    blocks: &[Vec<&[u8]>],
    raw_bytes: usize,
    random_access_ids: &[u32],
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    checksum: &mut u64,
    min_bench_secs: f64,
) -> Metric {
    let encode_start = Instant::now();
    let mut encoded_blocks = Vec::with_capacity(blocks.len());
    let mut compressed_bytes = 0usize;
    for raw_block in blocks {
        let encoded = BaselineBlock::encode(kind, raw_block);
        compressed_bytes += encoded.compressed_bytes();
        encoded_blocks.push(encoded);
    }
    let encode_mb_per_sec = (raw_bytes as f64 / 1e6) / encode_start.elapsed().as_secs_f64();
    let compression_factor = raw_bytes as f64 / compressed_bytes.max(1) as f64;

    let mut decode_iters = 0usize;
    let decode_start = Instant::now();
    while decode_iters < 2 || decode_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            black_box(&out);
        }
        decode_iters += 1;
    }
    let decode_gb_per_sec =
        (raw_bytes as f64 * decode_iters as f64) / decode_start.elapsed().as_secs_f64() / 1e9;

    let mut readback_iters = 0usize;
    let readback_start = Instant::now();
    while readback_iters < 2 || readback_start.elapsed().as_secs_f64() < min_bench_secs {
        for encoded in &encoded_blocks {
            encoded.decode_all(out, offsets);
            *checksum ^= crate::simd_checksum(out);
        }
        readback_iters += 1;
    }
    let readback_gb_per_sec =
        (raw_bytes as f64 * readback_iters as f64) / readback_start.elapsed().as_secs_f64() / 1e9;

    let is_whole_block_codec = matches!(
        kind,
        BaselineKind::PlainLz4 | BaselineKind::PlainZstd3 | BaselineKind::DeltaByteArray
    );
    let query_ids = if is_whole_block_codec {
        &random_access_ids[..random_access_ids.len().min(32)]
    } else {
        random_access_ids
    };
    let first_block = &encoded_blocks[0];
    let random_access_start = Instant::now();
    let mut acc = 0u64;
    for &row_id in query_ids {
        first_block.decode_row(row_id as usize, row_buf);
        acc += row_buf.len() as u64;
        if let Some(&first) = row_buf.first() {
            acc ^= u64::from(first);
        }
    }
    *checksum ^= acc;
    let random_access_ns =
        (random_access_start.elapsed().as_secs_f64() * 1e9) / query_ids.len().max(1) as f64;

    Metric {
        compression_factor,
        encode_mb_per_sec,
        decode_gb_per_sec,
        readback_gb_per_sec,
        random_access_ns,
    }
}

fn geomean(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum_ln = 0.0f64;
    let mut count = 0usize;
    for value in values {
        if value.is_finite() && value > 0.0 {
            sum_ln += value.ln();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_ln / count as f64).exp()
    }
}

/// Head-to-head benchmark on the 8 synthetic regimes against OFFICIAL C++ baselines.
pub fn run_official_synth() {
    println!(
        "=== OFFICIAL C++ BASELINES vs FrseCodec::default() (8 Synthetic Regimes, 4 MB/regime, 1 MB blocks) ==="
    );
    let column_bytes = 4 * 1024 * 1024;
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut scratch = Vec::with_capacity(65_536);
    let mut bitmap = Vec::with_capacity(16_384);
    let mut checksum = 0u64;

    let mut rows_out: Vec<DatasetRow> = Vec::new();

    for regime in Regime::ALL {
        let column = generate_column(regime, column_bytes);
        let blocks = column.slice_blocks(1024 * 1024);
        let raw_bytes = column.raw_bytes();
        let flat_blocks: Vec<_> = blocks.iter().map(|block| flatten_rows(block)).collect();
        let random_access_ids = gen_random_access_indices(blocks[0].len(), 10_000);
        let needle = pick_needle(&blocks[0]);

        let (frse_metric, frse_blocks, frse_mode) = bench_frse(
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.03,
        );
        let fsst8_metric = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            false,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.03,
        );
        let optfsst8_metric = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            true,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.03,
        );
        let fsst12_metric = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            false,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.03,
        );
        let optfsst12_metric = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            true,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.03,
        );
        let (onpair_metric, onpair_blocks) = bench_official_onpair16(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.03,
        );
        let rle_metric = bench_rust_baseline(
            BaselineKind::RleDictionary,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.02,
        );
        let delta_ba_metric = bench_rust_baseline(
            BaselineKind::DeltaByteArray,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.02,
        );
        let lz4_metric = bench_rust_baseline(
            BaselineKind::PlainLz4,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.02,
        );
        let zstd_metric = bench_rust_baseline(
            BaselineKind::PlainZstd3,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.02,
        );

        // Compressed contains comparison vs Official OnPair16 (verify match counts equal!)
        let mut frse_matches = 0usize;
        let mut onpair_matches = 0usize;
        for (frse_block, onpair_block) in frse_blocks.iter().zip(&onpair_blocks) {
            frse_block.filter_contains(&needle, None, &mut bitmap);
            frse_matches += bitmap
                .iter()
                .map(|word| word.count_ones() as usize)
                .sum::<usize>();
            onpair_matches += onpair_block.contains_count(&needle);
        }
        assert_eq!(
            frse_matches,
            onpair_matches,
            "contains count mismatch on {} for {:?}",
            regime.name(),
            String::from_utf8_lossy(&needle)
        );

        let mut query_iters = 0usize;
        let frse_contains_start = Instant::now();
        while query_iters < 3 || frse_contains_start.elapsed().as_secs_f64() < 0.03 {
            for frse_block in &frse_blocks {
                frse_block.filter_contains(&needle, None, &mut bitmap);
                checksum ^= bitmap.first().copied().unwrap_or(0);
            }
            query_iters += 1;
        }
        let frse_contains_gbps = (raw_bytes as f64 * query_iters as f64)
            / frse_contains_start.elapsed().as_secs_f64()
            / 1e9;

        let mut query_iters = 0usize;
        let onpair_contains_start = Instant::now();
        while query_iters < 3 || onpair_contains_start.elapsed().as_secs_f64() < 0.03 {
            for onpair_block in &onpair_blocks {
                checksum ^= onpair_block.contains_count(&needle) as u64;
            }
            query_iters += 1;
        }
        let onpair_contains_gbps = (raw_bytes as f64 * query_iters as f64)
            / onpair_contains_start.elapsed().as_secs_f64()
            / 1e9;

        println!(
            "\n--- {} ({} rows, {:.2} MB raw) | FRSE: {} ---",
            regime.name(),
            column.len(),
            raw_bytes as f64 / 1e6,
            frse_mode
        );
        println!(
            "{:<14} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9}",
            "Codec", "CF@1M", "Enc MB/s", "Dec GB/s", "Dec+RB", "RA ns/op"
        );
        println!("{}", "-".repeat(70));
        for (label, metric) in [
            ("FRSE", frse_metric),
            ("Off-FSST8", fsst8_metric),
            ("Off-OptFSST8", optfsst8_metric),
            ("Off-FSST12", fsst12_metric),
            ("Off-OptFSST12", optfsst12_metric),
            ("Off-OnPair16", onpair_metric),
            ("RLE_DICT", rle_metric),
            ("DELTA_BA", delta_ba_metric),
            ("PLAIN+LZ4", lz4_metric),
            ("PLAIN+Zstd3", zstd_metric),
        ] {
            println!(
                "{:<14} | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
                label,
                metric.compression_factor,
                metric.encode_mb_per_sec,
                metric.decode_gb_per_sec,
                metric.readback_gb_per_sec,
                metric.random_access_ns
            );
        }
        println!(
            "  Compressed contains({:?}, matches={}): FRSE={:.2} GB/s vs Off-OnPair16={:.2} GB/s",
            String::from_utf8_lossy(&needle),
            frse_matches,
            frse_contains_gbps,
            onpair_contains_gbps
        );

        rows_out.push(DatasetRow {
            suite: "synthetic".to_string(),
            name: regime.name().to_string(),
            num_rows: column.len(),
            raw_bytes,
            frse_mode,
            frse: frse_metric,
            fsst8: fsst8_metric,
            optfsst8: optfsst8_metric,
            fsst12: fsst12_metric,
            optfsst12: optfsst12_metric,
            onpair16: onpair_metric,
            rle_dict: rle_metric,
            delta_ba: delta_ba_metric,
            lz4: lz4_metric,
            zstd3: zstd_metric,
            frse_contains_gbps,
            onpair_contains_gbps,
        });
    }

    print_aggregate_summary("SYNTHETIC 8 REGIMES (GEOMETRIC MEAN)", &rows_out);
    black_box(checksum);
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read_dir) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

/// Full evaluation on all 92 real-world string columns in `.datasets/real92/`.
pub fn run_real92(args: &[String]) {
    let full_cap = args.iter().any(|arg| arg == "--full");
    let cap_bytes: usize = if full_cap {
        usize::MAX
    } else {
        4 * 1024 * 1024 // 4 MB per column (4x 1MB blocks) for rapid yet exact VLDB evaluation
    };
    let csv_path = args
        .windows(2)
        .find(|pair| pair[0] == "--csv")
        .map(|pair| pair[1].clone());
    let filter_sub = args
        .windows(2)
        .find(|pair| pair[0] == "--filter")
        .map(|pair| pair[1].clone());

    let root = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../.datasets/real92"
    ));
    let mut files = Vec::new();
    collect_files(root, &mut files);
    if let Some(ref filter) = filter_sub {
        files.retain(|path| path.to_string_lossy().contains(filter));
    }

    println!(
        "=== REAL-WORLD 92-DATASET CORPUS BENCHMARK ({} datasets, cap={} MB/col, 1 MB blocks) ===",
        files.len(),
        if full_cap {
            "none".to_string()
        } else {
            format!("{}", cap_bytes / (1024 * 1024))
        }
    );

    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut scratch = Vec::with_capacity(65_536);
    let mut bitmap = Vec::with_capacity(16_384);
    let mut checksum = 0u64;
    let mut results: Vec<DatasetRow> = Vec::with_capacity(files.len());

    let total_start = Instant::now();
    for (file_idx, path) in files.iter().enumerate() {
        let rel_path = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .to_string();
        let suite = rel_path.split('/').next().unwrap_or("unknown").to_string();
        let Ok(raw_file) = fs::read(path) else {
            eprintln!("WARN: failed to read {}", path.display());
            continue;
        };
        let mut rows: Vec<&[u8]> = Vec::new();
        let mut acc_bytes = 0usize;
        for line in raw_file.split(|&byte| byte == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if acc_bytes + line.len() > cap_bytes && !rows.is_empty() {
                break;
            }
            rows.push(line);
            acc_bytes += line.len();
        }
        // Drop trailing empty line caused by final '\n'
        if rows.len() > 1 && rows.last().is_some_and(|row| row.is_empty()) {
            rows.pop();
        }
        let raw_bytes: usize = rows.iter().map(|row| row.len()).sum();
        if rows.is_empty() || raw_bytes == 0 {
            continue;
        }

        let blocks = slice_blocks(&rows, 1024 * 1024);
        let flat_blocks: Vec<_> = blocks.iter().map(|block| flatten_rows(block)).collect();
        let random_access_ids = gen_random_access_indices(blocks[0].len(), 4_000);
        let needle = pick_needle(&blocks[0]);

        let (frse_metric, frse_blocks, frse_mode) = bench_frse(
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.01,
        );
        let fsst8_metric = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            false,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.01,
        );
        let optfsst8_metric = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            true,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.01,
        );
        let fsst12_metric = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            false,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.01,
        );
        let optfsst12_metric = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            true,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.01,
        );
        let (onpair_metric, onpair_blocks) = bench_official_onpair16(
            &flat_blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut scratch,
            &mut checksum,
            0.01,
        );
        let rle_metric = bench_rust_baseline(
            BaselineKind::RleDictionary,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.008,
        );
        let delta_ba_metric = bench_rust_baseline(
            BaselineKind::DeltaByteArray,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.008,
        );
        let lz4_metric = bench_rust_baseline(
            BaselineKind::PlainLz4,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.008,
        );
        let zstd_metric = bench_rust_baseline(
            BaselineKind::PlainZstd3,
            &blocks,
            raw_bytes,
            &random_access_ids,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
            0.008,
        );

        // Compressed contains throughput
        let mut query_iters = 0usize;
        let frse_contains_start = Instant::now();
        while query_iters < 2 || frse_contains_start.elapsed().as_secs_f64() < 0.008 {
            for frse_block in &frse_blocks {
                frse_block.filter_contains(&needle, None, &mut bitmap);
                checksum ^= bitmap.first().copied().unwrap_or(0);
            }
            query_iters += 1;
        }
        let frse_contains_gbps = (raw_bytes as f64 * query_iters as f64)
            / frse_contains_start.elapsed().as_secs_f64()
            / 1e9;

        let mut query_iters = 0usize;
        let onpair_contains_start = Instant::now();
        while query_iters < 2 || onpair_contains_start.elapsed().as_secs_f64() < 0.008 {
            for onpair_block in &onpair_blocks {
                checksum ^= onpair_block.contains_count(&needle) as u64;
            }
            query_iters += 1;
        }
        let onpair_contains_gbps = (raw_bytes as f64 * query_iters as f64)
            / onpair_contains_start.elapsed().as_secs_f64()
            / 1e9;

        let short_name: String = rel_path.chars().take(40).collect();
        println!(
            "[{:>2}/{}] {:<40} | CF: V={:>5.2} F8={:>5.2} OF8={:>5.2} OF12={:>5.2} OP16={:>5.2} | Enc: V={:>5.0} F8={:>5.0} | RA(ns): V={:>5.1} OP={:>5.1} | {}",
            file_idx + 1,
            files.len(),
            short_name,
            frse_metric.compression_factor,
            fsst8_metric.compression_factor,
            optfsst8_metric.compression_factor,
            optfsst12_metric.compression_factor,
            onpair_metric.compression_factor,
            frse_metric.encode_mb_per_sec,
            fsst8_metric.encode_mb_per_sec,
            frse_metric.random_access_ns,
            onpair_metric.random_access_ns,
            frse_mode
        );

        results.push(DatasetRow {
            suite,
            name: rel_path,
            num_rows: rows.len(),
            raw_bytes,
            frse_mode,
            frse: frse_metric,
            fsst8: fsst8_metric,
            optfsst8: optfsst8_metric,
            fsst12: fsst12_metric,
            optfsst12: optfsst12_metric,
            onpair16: onpair_metric,
            rle_dict: rle_metric,
            delta_ba: delta_ba_metric,
            lz4: lz4_metric,
            zstd3: zstd_metric,
            frse_contains_gbps,
            onpair_contains_gbps,
        });
    }

    println!(
        "\nCompleted {} datasets in {:.1}s.",
        results.len(),
        total_start.elapsed().as_secs_f64()
    );

    // Per-suite geometric means
    let mut by_suite: BTreeMap<String, Vec<DatasetRow>> = BTreeMap::new();
    for result in &results {
        by_suite
            .entry(result.suite.clone())
            .or_default()
            .push(result.clone());
    }
    for (suite, list) in &by_suite {
        print_aggregate_summary(&format!("SUITE: {} ({} columns)", suite, list.len()), list);
    }

    print_aggregate_summary(
        &format!("ALL {} REAL-WORLD COLUMNS (GEOMETRIC MEAN)", results.len()),
        &results,
    );

    // Worst-case diagnostics for FRSE vs OptFSST12 (CF), vs OnPair16 (RA), vs FSST8 (Enc)
    println!("\n--- Top 8 Datasets Where FRSE Trails Off-OptFSST12 on CF ---");
    let mut by_cf = results.clone();
    by_cf.sort_by(|left, right| {
        (left.frse.compression_factor / left.optfsst12.compression_factor)
            .partial_cmp(&(right.frse.compression_factor / right.optfsst12.compression_factor))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for row in by_cf.iter().take(8) {
        println!(
            "  {:<52} | V={:>5.2}x vs OF12={:>5.2}x ({:>5.2}x) | {}",
            row.name.chars().take(52).collect::<String>(),
            row.frse.compression_factor,
            row.optfsst12.compression_factor,
            row.frse.compression_factor / row.optfsst12.compression_factor,
            row.frse_mode
        );
    }

    println!("\n--- Top 8 Datasets Where FRSE Trails Off-OnPair16 on RA (ns/op) ---");
    let mut by_ra = results.clone();
    by_ra.sort_by(|left, right| {
        (right.frse.random_access_ns / right.onpair16.random_access_ns)
            .partial_cmp(&(left.frse.random_access_ns / left.onpair16.random_access_ns))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for row in by_ra.iter().take(8) {
        println!(
            "  {:<52} | V={:>5.1}ns vs OP16={:>5.1}ns ({:>4.2}x slower) | {}",
            row.name.chars().take(52).collect::<String>(),
            row.frse.random_access_ns,
            row.onpair16.random_access_ns,
            row.frse.random_access_ns / row.onpair16.random_access_ns,
            row.frse_mode
        );
    }

    println!("\n--- Top 8 Datasets Where FRSE Trails Off-FSST8 on Enc (MB/s) ---");
    let mut by_enc = results.clone();
    by_enc.sort_by(|left, right| {
        (left.frse.encode_mb_per_sec / left.fsst8.encode_mb_per_sec)
            .partial_cmp(&(right.frse.encode_mb_per_sec / right.fsst8.encode_mb_per_sec))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for row in by_enc.iter().take(8) {
        println!(
            "  {:<52} | V={:>6.1} vs F8={:>6.1} MB/s ({:>4.2}x) | {}",
            row.name.chars().take(52).collect::<String>(),
            row.frse.encode_mb_per_sec,
            row.fsst8.encode_mb_per_sec,
            row.frse.encode_mb_per_sec / row.fsst8.encode_mb_per_sec,
            row.frse_mode
        );
    }

    // Mode breakdown
    let mut modes: BTreeMap<String, usize> = BTreeMap::new();
    for row in &results {
        let key = row
            .frse_mode
            .split('(')
            .next()
            .unwrap_or(&row.frse_mode)
            .to_string();
        *modes.entry(key).or_default() += 1;
    }
    println!(
        "\n--- FRSE Mode Breakdown Across {} Columns ---",
        results.len()
    );
    for (mode_name, count) in &modes {
        println!("  {mode_name:<36}: {count:>3} columns");
    }

    if let Some(csv) = csv_path {
        let mut csv_content = String::from(
            "suite,name,n_rows,raw_bytes,mode,frse_cf,frse_enc,frse_dec,frse_rb,frse_ra,f8_cf,f8_enc,f8_rb,f8_ra,of8_cf,of8_enc,of8_rb,of8_ra,f12_cf,f12_enc,f12_rb,f12_ra,of12_cf,of12_enc,of12_rb,of12_ra,op16_cf,op16_enc,op16_rb,op16_ra,rle_cf,dba_cf,lz4_cf,zstd3_cf,frse_ct,op_ct\n",
        );
        for row in &results {
            csv_content.push_str(&format!(
                "{},{},{},{},{},{:.4},{:.2},{:.3},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3}\n",
                row.suite,
                row.name.replace(',', "_"),
                row.num_rows,
                row.raw_bytes,
                row.frse_mode.replace(',', "_"),
                row.frse.compression_factor, row.frse.encode_mb_per_sec, row.frse.decode_gb_per_sec, row.frse.readback_gb_per_sec, row.frse.random_access_ns,
                row.fsst8.compression_factor, row.fsst8.encode_mb_per_sec, row.fsst8.readback_gb_per_sec, row.fsst8.random_access_ns,
                row.optfsst8.compression_factor, row.optfsst8.encode_mb_per_sec, row.optfsst8.readback_gb_per_sec, row.optfsst8.random_access_ns,
                row.fsst12.compression_factor, row.fsst12.encode_mb_per_sec, row.fsst12.readback_gb_per_sec, row.fsst12.random_access_ns,
                row.optfsst12.compression_factor, row.optfsst12.encode_mb_per_sec, row.optfsst12.readback_gb_per_sec, row.optfsst12.random_access_ns,
                row.onpair16.compression_factor, row.onpair16.encode_mb_per_sec, row.onpair16.readback_gb_per_sec, row.onpair16.random_access_ns,
                row.rle_dict.compression_factor, row.delta_ba.compression_factor, row.lz4.compression_factor, row.zstd3.compression_factor,
                row.frse_contains_gbps, row.onpair_contains_gbps
            ));
        }
        if let Err(err) = fs::write(&csv, csv_content) {
            eprintln!("WARN: failed to write CSV {csv}: {err}");
        } else {
            println!("\nSaved CSV to {csv}");
        }
    }

    black_box(checksum);
}

fn print_aggregate_summary(title: &str, rows: &[DatasetRow]) {
    let num_datasets = rows.len();
    if num_datasets == 0 {
        return;
    }
    println!("\n=== {title} ===");
    println!(
        "{:<14} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Codec", "CF", "Enc MB/s", "Dec GB/s", "Dec+RB", "RA ns/op"
    );
    println!("{}", "-".repeat(70));
    type MetricFn = fn(&DatasetRow) -> Metric;
    let codecs: [(&str, MetricFn); 10] = [
        ("FRSE", |row| row.frse),
        ("Off-FSST8", |row| row.fsst8),
        ("Off-OptFSST8", |row| row.optfsst8),
        ("Off-FSST12", |row| row.fsst12),
        ("Off-OptFSST12", |row| row.optfsst12),
        ("Off-OnPair16", |row| row.onpair16),
        ("RLE_DICT", |row| row.rle_dict),
        ("DELTA_BA", |row| row.delta_ba),
        ("PLAIN+LZ4", |row| row.lz4),
        ("PLAIN+Zstd3", |row| row.zstd3),
    ];
    for (name, metric_fn) in codecs {
        println!(
            "{:<14} | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
            name,
            geomean(rows.iter().map(|row| metric_fn(row).compression_factor)),
            geomean(rows.iter().map(|row| metric_fn(row).encode_mb_per_sec)),
            geomean(rows.iter().map(|row| metric_fn(row).decode_gb_per_sec)),
            geomean(rows.iter().map(|row| metric_fn(row).readback_gb_per_sec)),
            geomean(rows.iter().map(|row| metric_fn(row).random_access_ns)),
        );
    }

    let geomean_frse_contains = geomean(rows.iter().map(|row| row.frse_contains_gbps));
    let geomean_onpair_contains = geomean(rows.iter().map(|row| row.onpair_contains_gbps));
    println!(
        "  Compressed contains geomean: FRSE={geomean_frse_contains:.2} GB/s vs Off-OnPair16={geomean_onpair_contains:.2} GB/s ({:.2}x)",
        geomean_frse_contains / geomean_onpair_contains.max(1e-9)
    );

    // Win counts
    let win_cf_fsst8 = rows
        .iter()
        .filter(|row| row.frse.compression_factor > row.fsst8.compression_factor)
        .count();
    let win_cf_optfsst8 = rows
        .iter()
        .filter(|row| row.frse.compression_factor > row.optfsst8.compression_factor)
        .count();
    let win_cf_fsst12 = rows
        .iter()
        .filter(|row| row.frse.compression_factor > row.fsst12.compression_factor)
        .count();
    let win_cf_optfsst12 = rows
        .iter()
        .filter(|row| row.frse.compression_factor > row.optfsst12.compression_factor)
        .count();
    let win_cf_onpair16 = rows
        .iter()
        .filter(|row| row.frse.compression_factor > row.onpair16.compression_factor)
        .count();
    let win_enc_fsst8 = rows
        .iter()
        .filter(|row| row.frse.encode_mb_per_sec > row.fsst8.encode_mb_per_sec)
        .count();
    let win_rb_onpair16 = rows
        .iter()
        .filter(|row| row.frse.readback_gb_per_sec > row.onpair16.readback_gb_per_sec)
        .count();
    let win_ra_onpair16 = rows
        .iter()
        .filter(|row| row.frse.random_access_ns < row.onpair16.random_access_ns)
        .count();
    let win_contains_onpair16 = rows
        .iter()
        .filter(|row| row.frse_contains_gbps > row.onpair_contains_gbps)
        .count();

    println!(
        "  FRSE wins (/{num_datasets}): CF vs [F8:{win_cf_fsst8}, OF8:{win_cf_optfsst8}, F12:{win_cf_fsst12}, OF12:{win_cf_optfsst12}, OP16:{win_cf_onpair16}] | Enc>F8:{win_enc_fsst8} | Dec+RB>OP16:{win_rb_onpair16} | RA<OP16:{win_ra_onpair16} | Contains>OP16:{win_contains_onpair16}"
    );
}
