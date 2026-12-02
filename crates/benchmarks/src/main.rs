//! Comprehensive benchmark suite for `fearless_simd` micro-kernels, baselines, prototypes,
//! flagship unified codec, WarehouseProfiler, and ablations.

mod real92;

use std::hint::black_box;
use std::time::Instant;

use baselines::corpus::{Regime, generate_column};
use baselines::{BaselineBlock, BaselineKind};
use codec::prototypes::proto1_foq::FoqBlock;
use codec::prototypes::proto2_swizzle_pack::SwizzlePackBlock;
use codec::prototypes::proto3_hop_frame::HopFrameBlock;
use codec::{
    AblationFlags, CodecConfig, Preset, SlaObjective, VectraBlock, VectraCodec, WarehouseProfiler,
};

fn main() {
    let arg = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "prototypes".to_string());
    match arg.as_str() {
        "micro" => run_micro_benchmarks(),
        "baselines" => {
            run_micro_benchmarks();
            println!();
            run_baseline_suite();
        }
        "prototypes" => run_prototype_tournament(),
        "flagship" => run_flagship_diag(),
        "full" => run_full_phase5_report(),
        "official_synth" => real92::run_official_synth(),
        "real92" => {
            let rest: Vec<String> = std::env::args().skip(2).collect();
            real92::run_real92(&rest);
        }
        other => {
            eprintln!(
                "Unknown mode: {other}. Supported: micro, baselines, prototypes, flagship, full, official_synth, real92"
            );
        }
    }
}

fn run_micro_benchmarks() {
    let n_bytes = 4 * 1024 * 1024;
    let codes = vec![7u8; n_bytes / 4];
    let mut out = vec![0u8; n_bytes];
    let luts16 = [[b'a'; 16], [b'b'; 16], [b'c'; 16], [b'd'; 16]];
    let luts64 = [[b'e'; 64], [b'f'; 64], [b'g'; 64], [b'h'; 64]];
    let alpha16 = *b"0123456789abcdef";
    let alpha64 = *b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let packed_nib = vec![0x3Au8; n_bytes / 2];
    let packed_6b = vec![0x55u8; (n_bytes / 4) * 3];
    let iters = 150;
    let mut cs = 0u64;

    println!("=== Phase 1: fearless_simd Hardware Speed-of-Light (4 MB buffer, Apple Silicon) ===");

    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_swizzle16_expand_4b(black_box(&codes), &luts16, &mut out);
        black_box(&out);
    }
    let gbps = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_swizzle16_expand_4b(black_box(&codes), &luts16, &mut out);
        cs ^= codec::simd_kernels::simd_checksum(&out);
    }
    let gbps_rb = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    println!("Swizzle16 (4B/code): {gbps:6.2} GB/s pure | {gbps_rb:6.2} GB/s +readback");

    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_swizzle64_expand_4b(black_box(&codes), &luts64, &mut out);
        black_box(&out);
    }
    let gbps = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_swizzle64_expand_4b(black_box(&codes), &luts64, &mut out);
        cs ^= codec::simd_kernels::simd_checksum(&out);
    }
    let gbps_rb = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    println!("Swizzle64 (4B/code): {gbps:6.2} GB/s pure | {gbps_rb:6.2} GB/s +readback");

    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_nibble16_unpack(black_box(&packed_nib), &alpha16, &mut out);
        black_box(&out);
    }
    let gbps = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_nibble16_unpack(black_box(&packed_nib), &alpha16, &mut out);
        cs ^= codec::simd_kernels::simd_checksum(&out);
    }
    let gbps_rb = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    println!("Nibble16  (2:1 hex): {gbps:6.2} GB/s pure | {gbps_rb:6.2} GB/s +readback");

    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_radix64_unpack(black_box(&packed_6b), &alpha64, &mut out);
        black_box(&out);
    }
    let gbps = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    let t0 = Instant::now();
    for _ in 0..iters {
        codec::simd_kernels::micro_radix64_unpack(black_box(&packed_6b), &alpha64, &mut out);
        cs ^= codec::simd_kernels::simd_checksum(&out);
    }
    let gbps_rb = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    println!("Radix64 (1.33x b64): {gbps:6.2} GB/s pure | {gbps_rb:6.2} GB/s +readback");

    let src = vec![0x42u8; n_bytes];
    let t0 = Instant::now();
    for _ in 0..iters {
        out.copy_from_slice(black_box(&src));
        black_box(&out);
    }
    let gbps = (n_bytes as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    println!("memcpy    (raw 1x) : {gbps:6.2} GB/s (cs={cs:#x})");
}

fn verify_roundtrip(name: &str, regime: Regime, rows: &[&[u8]], out: &[u8], offsets: &[u32]) {
    assert_eq!(
        offsets.len(),
        rows.len() + 1,
        "offset count mismatch {name} on {regime:?}"
    );
    for (i, &expected) in rows.iter().enumerate() {
        let s = offsets[i] as usize;
        let e = offsets[i + 1] as usize;
        assert_eq!(
            &out[s..e],
            expected,
            "decode_all mismatch {name} on {regime:?} row {i}"
        );
    }
}

fn run_prototype_tournament() {
    println!(
        "=== Phase 2: Multi-Paradigm Prototyping Tournament (3 Prototypes vs Top Baselines) ==="
    );
    let col_bytes = 2 * 1024 * 1024;
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(65536);
    let mut row_buf = Vec::with_capacity(8192);
    let mut cs = 0u64;

    for regime in Regime::ALL {
        let col = generate_column(regime, col_bytes);
        let blocks_1m = col.slice_blocks(1024 * 1024);
        let blocks_64k = col.slice_blocks(64 * 1024);
        let raw_bytes = col.raw_bytes();

        println!(
            "\n--- {} ({} rows, {:.2} MB raw) ---",
            regime.name(),
            col.len(),
            raw_bytes as f64 / 1e6
        );
        println!(
            "{:<18} | {:>7} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9}",
            "Codec / Proto", "CF@64K", "CF@1M", "Enc MB/s", "Dec GB/s", "Dec+RB", "RA ns/op"
        );
        println!("{}", "-".repeat(84));

        // 1. Key Baselines (FSST-8, OnPair16, RLE_DICT, DELTA_BA)
        for kind in [
            BaselineKind::Fsst8,
            BaselineKind::OnPair16,
            BaselineKind::RleDictionary,
            BaselineKind::DeltaByteArray,
        ] {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += BaselineBlock::encode(kind, blk).compressed_bytes();
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;

            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = BaselineBlock::encode(kind, blk);
                comp_1m += enc.compressed_bytes();
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            let mut iters = 0usize;
            let t_dec = Instant::now();
            while iters < 5 || t_dec.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                iters += 1;
            }
            let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = BaselineBlock::encode(kind, &blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            let n_lookups = if kind == BaselineKind::DeltaByteArray {
                300
            } else {
                5000
            };
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..n_lookups {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / n_lookups as f64;

            println!(
                "{:<18} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
                kind.name(),
                cf_64k,
                cf_1m,
                enc_mbs,
                dec_gbps,
                rb_gbps,
                ra_ns
            );
        }

        // 2. Prototype 1: FOQ-Swizzle
        {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += FoqBlock::encode(blk).serialized_bytes;
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;

            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = FoqBlock::encode(blk);
                comp_1m += enc.serialized_bytes;
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            // Verify byte-exact roundtrip!
            for (enc, blk) in enc_1m.iter().zip(&blocks_1m) {
                enc.decode_all(&mut out, &mut offsets);
                verify_roundtrip("Proto1_FOQ", regime, blk, &out, &offsets);
            }

            let mut iters = 0usize;
            let t_dec = Instant::now();
            while iters < 5 || t_dec.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                iters += 1;
            }
            let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = FoqBlock::encode(&blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            // Verify random access exactness
            for &idx in &[0, nrows / 2, nrows - 1] {
                ra_blk.decode_row(idx, &mut row_buf);
                assert_eq!(row_buf.as_slice(), blocks_64k[0][idx], "Proto1 RA mismatch");
            }
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..5000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / 5000.0;

            println!(
                "{:<18} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
                "Proto1: FOQ-Swiz", cf_64k, cf_1m, enc_mbs, dec_gbps, rb_gbps, ra_ns
            );
        }

        // 3. Prototype 2: SwizzlePack-VL
        {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += SwizzlePackBlock::encode(blk).serialized_bytes;
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;

            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = SwizzlePackBlock::encode(blk);
                comp_1m += enc.serialized_bytes;
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            for (enc, blk) in enc_1m.iter().zip(&blocks_1m) {
                enc.decode_all(&mut out, &mut offsets);
                verify_roundtrip("Proto2_SwizzlePack", regime, blk, &out, &offsets);
            }

            let mut iters = 0usize;
            let t_dec = Instant::now();
            while iters < 5 || t_dec.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                iters += 1;
            }
            let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = SwizzlePackBlock::encode(&blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            for &idx in &[0, nrows / 2, nrows - 1] {
                ra_blk.decode_row(idx, &mut row_buf);
                assert_eq!(row_buf.as_slice(), blocks_64k[0][idx], "Proto2 RA mismatch");
            }
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..5000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / 5000.0;

            println!(
                "{:<18} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
                "Proto2: SwizPack", cf_64k, cf_1m, enc_mbs, dec_gbps, rb_gbps, ra_ns
            );
        }

        // 4. Prototype 3: HopFrame
        {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += HopFrameBlock::encode(blk).serialized_bytes;
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;

            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = HopFrameBlock::encode(blk);
                comp_1m += enc.serialized_bytes;
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            for (enc, blk) in enc_1m.iter().zip(&blocks_1m) {
                enc.decode_all(&mut out, &mut offsets);
                verify_roundtrip("Proto3_HopFrame", regime, blk, &out, &offsets);
            }

            let mut iters = 0usize;
            let t_dec = Instant::now();
            while iters < 5 || t_dec.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                iters += 1;
            }
            let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = HopFrameBlock::encode(&blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            for &idx in &[0, nrows / 2, nrows - 1] {
                ra_blk.decode_row(idx, &mut row_buf);
                assert_eq!(row_buf.as_slice(), blocks_64k[0][idx], "Proto3 RA mismatch");
            }
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..5000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / 5000.0;

            println!(
                "{:<18} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}  [{:?}]",
                "Proto3: HopFrame",
                cf_64k,
                cf_1m,
                enc_mbs,
                dec_gbps,
                rb_gbps,
                ra_ns,
                enc_1m[0].anchor_mode
            );
        }
    }
    black_box(cs);
}

fn run_baseline_suite() {
    println!("=== Phase 1: Full Baseline Matrix across 8 Regimes (1 MB blocks & 64 KB blocks) ===");
    let col_bytes = 2 * 1024 * 1024;
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(65536);
    let mut row_buf = Vec::with_capacity(8192);
    let mut checksum_acc = 0u64;

    for regime in Regime::ALL {
        let col = generate_column(regime, col_bytes);
        let blocks_1m = col.slice_blocks(1024 * 1024);
        let blocks_64k = col.slice_blocks(64 * 1024);
        let raw_bytes = col.raw_bytes();

        println!(
            "\n--- {} ({} rows, {:.2} MB raw) ---",
            regime.name(),
            col.len(),
            raw_bytes as f64 / 1e6
        );
        println!(
            "{:<15} | {:>7} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9}",
            "Codec", "CF@64K", "CF@1M", "Enc MB/s", "Dec GB/s", "Dec+RB", "RA ns/op"
        );
        println!("{}", "-".repeat(80));

        for kind in BaselineKind::ALL {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += BaselineBlock::encode(kind, blk).compressed_bytes();
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;

            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = BaselineBlock::encode(kind, blk);
                comp_1m += enc.compressed_bytes();
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            let mut dec_iters = 0usize;
            let t_dec = Instant::now();
            while dec_iters < 5 || t_dec.elapsed().as_secs_f64() < 0.05 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                dec_iters += 1;
            }
            let dec_gbps =
                (raw_bytes as f64 * dec_iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.05 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    checksum_acc ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = BaselineBlock::encode(kind, &blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            let is_whole_block = matches!(
                kind,
                BaselineKind::PlainLz4
                    | BaselineKind::PlainZstd3
                    | BaselineKind::FsstLz4
                    | BaselineKind::RleDictZstd3
                    | BaselineKind::DeltaByteArrayZstd3
                    | BaselineKind::DeltaByteArray
            );
            let n_lookups = if is_whole_block { 200 } else { 5000 };
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..n_lookups {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                checksum_acc ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / n_lookups as f64;

            println!(
                "{:<15} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
                kind.name(),
                cf_64k,
                cf_1m,
                enc_mbs,
                dec_gbps,
                rb_gbps,
                ra_ns
            );
        }
    }
    black_box(checksum_acc);
}

fn pick_query_probes(regime: Regime, rows: &[&[u8]]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    // Returns (eq_needle, prefix_needle, lt_bound, contains_needle) — realistic selective queries
    let sample = rows[rows.len() / 2];
    let eq_n = sample.to_vec();
    let pref_n = match regime {
        Regime::SortedUrls | Regime::UnsortedUrls => b"https://api.service-0".to_vec(),
        Regime::JsonLogs => b"{\"ts\":\"2026-0".to_vec(),
        Regime::NaturalText => b"The ".to_vec(),
        Regime::LowCardEnums => sample[..sample.len().min(6)].to_vec(),
        Regime::UuidsHashes => sample[..sample.len().min(4)].to_vec(),
        Regime::Utf8Multibyte => sample[..sample.len().min(6)].to_vec(),
        Regime::HeterogeneousMix => b"ERR-".to_vec(),
    };
    let lt_b = sample.to_vec();
    let cont_n = match regime {
        Regime::LowCardEnums => b"us-west-2".to_vec(),
        Regime::SortedUrls | Regime::UnsortedUrls => b"/v2/orders/".to_vec(),
        Regime::JsonLogs => b"\"status\":500".to_vec(),
        Regime::NaturalText => b"compression".to_vec(),
        Regime::UuidsHashes => b"deadbeef".to_vec(),
        Regime::Utf8Multibyte => "東京".as_bytes().to_vec(),
        Regime::HeterogeneousMix => b"critical".to_vec(),
    };
    (eq_n, pref_n, lt_b, cont_n)
}

fn run_flagship_diag() {
    println!("=== Phase 3/4 Diagnostic: VectraCodec::default() vs Key Baselines (2 MB cols) ===");
    let col_bytes = 2 * 1024 * 1024;
    let mut out = Vec::with_capacity(col_bytes + 4096);
    let mut offsets = Vec::with_capacity(131_072);
    let mut row_buf = Vec::with_capacity(8192);
    let mut bm = Vec::with_capacity(4096);
    let mut cs = 0u64;

    let key_baselines = [
        BaselineKind::Fsst8,
        BaselineKind::OnPair16,
        BaselineKind::RleDictionary,
        BaselineKind::DeltaByteArray,
        BaselineKind::PlainLz4,
    ];

    for regime in Regime::ALL {
        let col = generate_column(regime, col_bytes);
        let blocks_1m = col.slice_blocks(1024 * 1024);
        let blocks_64k = col.slice_blocks(64 * 1024);
        let raw_bytes = col.raw_bytes();
        let (eq_n, pref_n, lt_b, cont_n) = pick_query_probes(regime, &blocks_1m[0]);

        println!(
            "\n--- {} ({} rows, {:.2} MB raw) ---",
            regime.name(),
            col.len(),
            raw_bytes as f64 / 1e6
        );
        println!(
            "{:<18} | {:>7} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9} | Info",
            "Codec", "CF@64K", "CF@1M", "Enc MB/s", "Dec GB/s", "Dec+RB", "RA ns/op"
        );
        println!("{}", "-".repeat(98));

        for kind in key_baselines {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += BaselineBlock::encode(kind, blk).compressed_bytes();
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;
            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = BaselineBlock::encode(kind, blk);
                comp_1m += enc.compressed_bytes();
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            let mut iters = 0usize;
            let t_dec = Instant::now();
            while iters < 5 || t_dec.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                iters += 1;
            }
            let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = BaselineBlock::encode(kind, &blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            let n_lookups = if matches!(kind, BaselineKind::PlainLz4 | BaselineKind::DeltaByteArray)
            {
                200
            } else {
                5000
            };
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..n_lookups {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / n_lookups as f64;

            println!(
                "{:<18} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1} |",
                kind.name(),
                cf_64k,
                cf_1m,
                enc_mbs,
                dec_gbps,
                rb_gbps,
                ra_ns
            );
        }

        // VectraCodec::default()
        let codec_def = VectraCodec::default();
        let mut comp_64k = 0usize;
        for blk in &blocks_64k {
            comp_64k += codec_def.encode(blk).compressed_bytes();
        }
        let cf_64k = raw_bytes as f64 / comp_64k as f64;

        let t_enc = Instant::now();
        let mut enc_1m = Vec::with_capacity(blocks_1m.len());
        let mut comp_1m = 0usize;
        for blk in &blocks_1m {
            let enc = codec_def.encode(blk);
            comp_1m += enc.compressed_bytes();
            enc_1m.push(enc);
        }
        let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
        let cf_1m = raw_bytes as f64 / comp_1m as f64;

        for (enc, blk) in enc_1m.iter().zip(&blocks_1m) {
            enc.decode_all(&mut out, &mut offsets);
            verify_roundtrip("VectraDefault", regime, blk, &out, &offsets);
        }

        let mut iters = 0usize;
        let t_dec = Instant::now();
        while iters < 5 || t_dec.elapsed().as_secs_f64() < 0.04 {
            for enc in &enc_1m {
                enc.decode_all(&mut out, &mut offsets);
                black_box(&out);
            }
            iters += 1;
        }
        let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

        let mut rb_iters = 0usize;
        let t_rb = Instant::now();
        while rb_iters < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
            for enc in &enc_1m {
                enc.decode_all(&mut out, &mut offsets);
                cs ^= codec::simd_kernels::simd_checksum(&out);
            }
            rb_iters += 1;
        }
        let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

        let ra_blk = codec_def.encode(&blocks_64k[0]);
        let nrows = blocks_64k[0].len();
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let t_ra = Instant::now();
        for _ in 0..5000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
            cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
        }
        let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / 5000.0;

        // Compressed-domain query speeds
        let mut q_iters = 0usize;
        let t_eq = Instant::now();
        while q_iters < 5 || t_eq.elapsed().as_secs_f64() < 0.03 {
            for enc in &enc_1m {
                enc.filter_eq(&eq_n, &mut bm);
                cs ^= bm[0];
            }
            q_iters += 1;
        }
        let eq_gbps = (raw_bytes as f64 * q_iters as f64) / t_eq.elapsed().as_secs_f64() / 1e9;

        let mut q_iters = 0usize;
        let t_sw = Instant::now();
        while q_iters < 5 || t_sw.elapsed().as_secs_f64() < 0.03 {
            for enc in &enc_1m {
                enc.filter_starts_with(&pref_n, &mut bm);
                cs ^= bm[0];
            }
            q_iters += 1;
        }
        let sw_gbps = (raw_bytes as f64 * q_iters as f64) / t_sw.elapsed().as_secs_f64() / 1e9;

        let mut q_iters = 0usize;
        let t_lt = Instant::now();
        while q_iters < 5 || t_lt.elapsed().as_secs_f64() < 0.03 {
            for enc in &enc_1m {
                enc.filter_lt(&lt_b, &mut bm);
                cs ^= bm[0];
            }
            q_iters += 1;
        }
        let lt_gbps = (raw_bytes as f64 * q_iters as f64) / t_lt.elapsed().as_secs_f64() / 1e9;

        let mut q_iters = 0usize;
        let t_ct = Instant::now();
        while q_iters < 5 || t_ct.elapsed().as_secs_f64() < 0.03 {
            for enc in &enc_1m {
                enc.filter_contains(&cont_n, &mut bm);
                cs ^= bm[0];
            }
            q_iters += 1;
        }
        let ct_gbps = (raw_bytes as f64 * q_iters as f64) / t_ct.elapsed().as_secs_f64() / 1e9;

        let b0 = &enc_1m[0];
        println!(
            "{:<18} | {:>6.2}x | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1} | {:?} {:?} sym={:?}({})",
            "Vectra::default()",
            cf_64k,
            cf_1m,
            enc_mbs,
            dec_gbps,
            rb_gbps,
            ra_ns,
            b0.anchor_mode,
            b0.uniform_mode,
            b0.sym_dict.width,
            b0.sym_dict.n_syms
        );
        println!(
            "  -> Queries (eff GB/s): eq={eq_gbps:.1} | starts_with={sw_gbps:.1} | lt={lt_gbps:.1} | contains={ct_gbps:.1}"
        );
    }
    black_box(cs);
}

fn run_full_phase5_report() {
    println!("=== PHASE 5 FULL HEAD-TO-HEAD BENCHMARK SUITE ===");
    let col_bytes = 8 * 1024 * 1024; // 8 MB per regime
    let mut out = Vec::with_capacity(col_bytes + 4096);
    let mut offsets = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut bm = Vec::with_capacity(8192);
    let mut cs = 0u64;

    println!(
        "\n### PART 1: VectraCodec::default() vs All 12 Baselines (8 Regimes, 64 KB & 1 MB Blocks)"
    );
    for regime in Regime::ALL {
        let col = generate_column(regime, col_bytes);
        let blocks_1m = col.slice_blocks(1024 * 1024);
        let blocks_64k = col.slice_blocks(64 * 1024);
        let raw_bytes = col.raw_bytes();

        println!(
            "\n#### {} ({} rows, {:.2} MB raw)",
            regime.name(),
            col.len(),
            raw_bytes as f64 / 1e6
        );
        println!("| Codec | CF@64K | CF@1M | Enc MB/s | Dec GB/s | Dec+RB GB/s | RA ns/op |");
        println!("|---|---:|---:|---:|---:|---:|---:|");

        for kind in BaselineKind::ALL {
            let mut comp_64k = 0usize;
            for blk in &blocks_64k {
                comp_64k += BaselineBlock::encode(kind, blk).compressed_bytes();
            }
            let cf_64k = raw_bytes as f64 / comp_64k as f64;

            let t_enc = Instant::now();
            let mut enc_1m = Vec::with_capacity(blocks_1m.len());
            let mut comp_1m = 0usize;
            for blk in &blocks_1m {
                let enc = BaselineBlock::encode(kind, blk);
                comp_1m += enc.compressed_bytes();
                enc_1m.push(enc);
            }
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let cf_1m = raw_bytes as f64 / comp_1m as f64;

            let mut iters = 0usize;
            let t_dec = Instant::now();
            while iters < 3 || t_dec.elapsed().as_secs_f64() < 0.05 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    black_box(&out);
                }
                iters += 1;
            }
            let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

            let mut rb_iters = 0usize;
            let t_rb = Instant::now();
            while rb_iters < 3 || t_rb.elapsed().as_secs_f64() < 0.05 {
                for enc in &enc_1m {
                    enc.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                rb_iters += 1;
            }
            let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

            let ra_blk = BaselineBlock::encode(kind, &blocks_64k[0]);
            let nrows = blocks_64k[0].len();
            let is_whole = matches!(
                kind,
                BaselineKind::PlainLz4
                    | BaselineKind::PlainZstd3
                    | BaselineKind::FsstLz4
                    | BaselineKind::RleDictZstd3
                    | BaselineKind::DeltaByteArrayZstd3
                    | BaselineKind::DeltaByteArray
            );
            let n_lookups = if is_whole { 200 } else { 5000 };
            let mut x = 0x1234_5678_9ABC_DEF0u64;
            let t_ra = Instant::now();
            for _ in 0..n_lookups {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
                cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
            }
            let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / n_lookups as f64;

            println!(
                "| {} | {:.2}x | {:.2}x | {:.1} | {:.2} | {:.2} | {:.1} |",
                kind.name(),
                cf_64k,
                cf_1m,
                enc_mbs,
                dec_gbps,
                rb_gbps,
                ra_ns
            );
        }

        // VectraCodec::default()
        let codec_def = VectraCodec::default();
        let mut comp_64k = 0usize;
        for blk in &blocks_64k {
            comp_64k += codec_def.encode(blk).compressed_bytes();
        }
        let cf_64k = raw_bytes as f64 / comp_64k as f64;

        let t_enc = Instant::now();
        let mut enc_1m = Vec::with_capacity(blocks_1m.len());
        let mut comp_1m = 0usize;
        for blk in &blocks_1m {
            let enc = codec_def.encode(blk);
            comp_1m += enc.compressed_bytes();
            enc_1m.push(enc);
        }
        let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
        let cf_1m = raw_bytes as f64 / comp_1m as f64;

        let mut iters = 0usize;
        let t_dec = Instant::now();
        while iters < 3 || t_dec.elapsed().as_secs_f64() < 0.05 {
            for enc in &enc_1m {
                enc.decode_all(&mut out, &mut offsets);
                black_box(&out);
            }
            iters += 1;
        }
        let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

        let mut rb_iters = 0usize;
        let t_rb = Instant::now();
        while rb_iters < 3 || t_rb.elapsed().as_secs_f64() < 0.05 {
            for enc in &enc_1m {
                enc.decode_all(&mut out, &mut offsets);
                cs ^= codec::simd_kernels::simd_checksum(&out);
            }
            rb_iters += 1;
        }
        let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

        let ra_blk = codec_def.encode(&blocks_64k[0]);
        let nrows = blocks_64k[0].len();
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let t_ra = Instant::now();
        for _ in 0..5000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ra_blk.decode_row((x as usize) % nrows, &mut row_buf);
            cs ^= u64::from(row_buf.first().copied().unwrap_or(0));
        }
        let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / 5000.0;

        println!(
            "| **Vectra::default()** | **{:.2}x** | **{:.2}x** | **{:.1}** | **{:.2}** | **{:.2}** | **{:.1}** |",
            cf_64k, cf_1m, enc_mbs, dec_gbps, rb_gbps, ra_ns
        );
    }

    println!(
        "\n### PART 2: Compressed-Domain Query Execution (Effective GB/s vs Decode+Scan Baselines)"
    );
    println!(
        "| Regime | FSST-8 (Dec+Scan) | OnPair16 (Dec+Scan) | Vectra `eq` | Vectra `starts_with` | Vectra `lt` | Vectra `contains` |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    let codec_def = VectraCodec::default();
    for regime in Regime::ALL {
        let col = generate_column(regime, 4 * 1024 * 1024);
        let blocks = col.slice_blocks(1024 * 1024);
        let raw_bytes = col.raw_bytes();
        let (eq_n, pref_n, lt_b, cont_n) = pick_query_probes(regime, &blocks[0]);

        let fsst_blks: Vec<_> = blocks
            .iter()
            .map(|b| BaselineBlock::encode(BaselineKind::Fsst8, b))
            .collect();
        let onp_blks: Vec<_> = blocks
            .iter()
            .map(|b| BaselineBlock::encode(BaselineKind::OnPair16, b))
            .collect();
        let vec_blks: Vec<_> = blocks.iter().map(|b| codec_def.encode(b)).collect();

        // FSST-8 decode+contains scan
        let mut it = 0usize;
        let t = Instant::now();
        while it < 3 || t.elapsed().as_secs_f64() < 0.04 {
            for b in &fsst_blks {
                b.decode_all(&mut out, &mut offsets);
                let mut hits = 0u64;
                for w in offsets.windows(2) {
                    let s = &out[w[0] as usize..w[1] as usize];
                    if s.windows(cont_n.len()).any(|c| c == cont_n.as_slice()) {
                        hits += 1;
                    }
                }
                cs ^= hits;
            }
            it += 1;
        }
        let fsst_q = (raw_bytes as f64 * it as f64) / t.elapsed().as_secs_f64() / 1e9;

        // OnPair16 decode+contains scan
        let mut it = 0usize;
        let t = Instant::now();
        while it < 3 || t.elapsed().as_secs_f64() < 0.04 {
            for b in &onp_blks {
                b.decode_all(&mut out, &mut offsets);
                let mut hits = 0u64;
                for w in offsets.windows(2) {
                    let s = &out[w[0] as usize..w[1] as usize];
                    if s.windows(cont_n.len()).any(|c| c == cont_n.as_slice()) {
                        hits += 1;
                    }
                }
                cs ^= hits;
            }
            it += 1;
        }
        let onp_q = (raw_bytes as f64 * it as f64) / t.elapsed().as_secs_f64() / 1e9;

        let mut bench_q = |f: &dyn Fn(&VectraBlock, &mut Vec<u64>)| -> f64 {
            let mut it = 0usize;
            let t = Instant::now();
            while it < 5 || t.elapsed().as_secs_f64() < 0.04 {
                for b in &vec_blks {
                    f(b, &mut bm);
                    cs ^= bm.first().copied().unwrap_or(0);
                }
                it += 1;
            }
            (raw_bytes as f64 * it as f64) / t.elapsed().as_secs_f64() / 1e9
        };
        let v_eq = bench_q(&|b, bm| b.filter_eq(&eq_n, bm));
        let v_sw = bench_q(&|b, bm| b.filter_starts_with(&pref_n, bm));
        let v_lt = bench_q(&|b, bm| b.filter_lt(&lt_b, bm));
        let v_ct = bench_q(&|b, bm| b.filter_contains(&cont_n, bm));

        println!(
            "| {} | {:.2} | {:.2} | **{:.1}** | **{:.1}** | **{:.1}** | **{:.1}** |",
            regime.name(),
            fsst_q,
            onp_q,
            v_eq,
            v_sw,
            v_lt,
            v_ct
        );
    }

    println!(
        "\n### PART 3: Secondary Table — Presets & WarehouseProfiler + SeedDictionary (@ 64 KB pages)"
    );
    println!("| Regime | Profile | Prof us | CF@64K (w/ seed amort.) | Enc MB/s | Dec+RB GB/s |");
    println!("|---|---|---:|---:|---:|---:|");
    for regime in [
        Regime::SortedUrls,
        Regime::UnsortedUrls,
        Regime::JsonLogs,
        Regime::NaturalText,
        Regime::UuidsHashes,
        Regime::Utf8Multibyte,
    ] {
        let col = generate_column(regime, 2 * 1024 * 1024);
        let blocks_64k = col.slice_blocks(64 * 1024);
        let raw_bytes = col.raw_bytes();
        let all_rows = col.rows();
        let sample = &all_rows[..all_rows.len().min(2048)];

        for (label, cfg, use_seed, prof_us) in [
            (
                "Preset::FastestDecode",
                CodecConfig::from_preset(Preset::FastestDecode),
                false,
                0u64,
            ),
            (
                "Preset::BalancedDefault",
                CodecConfig::default(),
                false,
                0u64,
            ),
            (
                "Preset::HighRatio",
                CodecConfig::from_preset(Preset::HighRatio),
                false,
                0u64,
            ),
            (
                "Preset::FastestIngest",
                CodecConfig::from_preset(Preset::FastestIngest),
                false,
                0u64,
            ),
        ] {
            let c = VectraCodec::with_config(cfg);
            let t_enc = Instant::now();
            let blks: Vec<_> = blocks_64k.iter().map(|b| c.encode(b)).collect();
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let comp: usize = blks.iter().map(VectraBlock::compressed_bytes).sum();
            let cf = raw_bytes as f64 / comp as f64;
            let mut it = 0usize;
            let t_rb = Instant::now();
            while it < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for b in &blks {
                    b.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                it += 1;
            }
            let rb = (raw_bytes as f64 * it as f64) / t_rb.elapsed().as_secs_f64() / 1e9;
            let _ = use_seed;
            println!(
                "| {} | {} | {} | {:.2}x | {:.1} | {:.2} |",
                regime.name(),
                label,
                prof_us,
                cf,
                enc_mbs,
                rb
            );
        }

        for (label, obj) in [
            ("Profiler(MaxDecode)", SlaObjective::MaxDecodeSpeed),
            ("Profiler(Balanced+Seed)", SlaObjective::Balanced),
            ("Profiler(MaxRatio+Seed)", SlaObjective::MaxCompressionRatio),
            ("Profiler(MaxEncode+Seed)", SlaObjective::MaxEncodeSpeed),
        ] {
            let rep = WarehouseProfiler::analyze(sample, obj);
            let c = VectraCodec::with_config(rep.recommended_config);
            let t_enc = Instant::now();
            let blks: Vec<_> = blocks_64k
                .iter()
                .map(|b| {
                    if let Some(seed) = &rep.seed_dictionary {
                        c.encode_with_seed(b, seed)
                    } else {
                        c.encode(b)
                    }
                })
                .collect();
            let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
            let seed_bytes = rep
                .seed_dictionary
                .as_ref()
                .map_or(0, |s| s.dict.wire_bytes());
            let comp: usize = blks
                .iter()
                .map(VectraBlock::compressed_bytes)
                .sum::<usize>()
                + seed_bytes;
            let cf = raw_bytes as f64 / comp as f64;
            let mut it = 0usize;
            let t_rb = Instant::now();
            while it < 5 || t_rb.elapsed().as_secs_f64() < 0.04 {
                for b in &blks {
                    b.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                it += 1;
            }
            let rb = (raw_bytes as f64 * it as f64) / t_rb.elapsed().as_secs_f64() / 1e9;
            println!(
                "| {} | {} | {} | {:.2}x | {:.1} | {:.2} |",
                regime.name(),
                label,
                rep.telemetry.profile_time_us,
                cf,
                enc_mbs,
                rb
            );
        }
    }

    println!("\n### PART 4: Ablation Study (Disabling Each Core Mechanism One-by-One)");
    println!(
        "| Variant | LowCard CF/RB | SortedUrl CF/RB | NaturalText CF/RB | Uuids CF/RB | UnsortedUrl `contains` GB/s |"
    );
    println!("|---|---|---|---|---|---:|");
    let abl_variants = [
        ("Full Vectra::default()", AblationFlags::default()),
        (
            "- Anchors (no 1-Hop)",
            AblationFlags {
                enable_anchors: false,
                ..AblationFlags::default()
            },
        ),
        (
            "- Radix (no SIMD Nib/Skel/R64)",
            AblationFlags {
                enable_radix: false,
                ..AblationFlags::default()
            },
        ),
        (
            "- 4-Quarter ILP",
            AblationFlags {
                enable_ilp4: false,
                ..AblationFlags::default()
            },
        ),
        (
            "- Wide 32B Phrases (cap 8B)",
            AblationFlags {
                enable_wide_phrases: false,
                ..AblationFlags::default()
            },
        ),
        (
            "- Compressed Queries",
            AblationFlags {
                enable_compressed_queries: false,
                ..AblationFlags::default()
            },
        ),
    ];
    let c_lc = generate_column(Regime::LowCardEnums, 2 * 1024 * 1024);
    let c_su = generate_column(Regime::SortedUrls, 2 * 1024 * 1024);
    let c_nt = generate_column(Regime::NaturalText, 2 * 1024 * 1024);
    let c_uu = generate_column(Regime::UuidsHashes, 2 * 1024 * 1024);
    let c_uu_url = generate_column(Regime::UnsortedUrls, 2 * 1024 * 1024);
    let b_lc = c_lc.slice_blocks(1024 * 1024);
    let b_su = c_su.slice_blocks(1024 * 1024);
    let b_nt = c_nt.slice_blocks(1024 * 1024);
    let b_uu = c_uu.slice_blocks(1024 * 1024);
    let b_uurl = c_uu_url.slice_blocks(1024 * 1024);

    for (name, abl) in abl_variants {
        let cfg = CodecConfig {
            ablations: abl,
            ..CodecConfig::default()
        };
        let c = VectraCodec::with_config(cfg);

        let mut eval = |blks: &[Vec<&[u8]>], raw: usize| -> (f64, f64) {
            let enc: Vec<_> = blks.iter().map(|b| c.encode(b)).collect();
            let comp: usize = enc.iter().map(VectraBlock::compressed_bytes).sum();
            let cf = raw as f64 / comp as f64;
            let mut it = 0usize;
            let t = Instant::now();
            while it < 4 || t.elapsed().as_secs_f64() < 0.04 {
                for b in &enc {
                    b.decode_all(&mut out, &mut offsets);
                    cs ^= codec::simd_kernels::simd_checksum(&out);
                }
                it += 1;
            }
            let rb = (raw as f64 * it as f64) / t.elapsed().as_secs_f64() / 1e9;
            (cf, rb)
        };
        let (lc_cf, lc_rb) = eval(&b_lc, c_lc.raw_bytes());
        let (su_cf, su_rb) = eval(&b_su, c_su.raw_bytes());
        let (nt_cf, nt_rb) = eval(&b_nt, c_nt.raw_bytes());
        let (uu_cf, uu_rb) = eval(&b_uu, c_uu.raw_bytes());

        let enc_url: Vec<_> = b_uurl.iter().map(|b| c.encode(b)).collect();
        let mut it = 0usize;
        let t = Instant::now();
        while it < 4 || t.elapsed().as_secs_f64() < 0.04 {
            for b in &enc_url {
                b.filter_contains(b"/v2/orders/", &mut bm);
                cs ^= bm[0];
            }
            it += 1;
        }
        let q_ct = (c_uu_url.raw_bytes() as f64 * it as f64) / t.elapsed().as_secs_f64() / 1e9;

        println!(
            "| {} | {:.2}x / {:.2} | {:.2}x / {:.2} | {:.2}x / {:.2} | {:.2}x / {:.2} | {:.1} |",
            name, lc_cf, lc_rb, su_cf, su_rb, nt_cf, nt_rb, uu_cf, uu_rb, q_ct
        );
    }
    black_box(cs);
}
