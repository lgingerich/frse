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
    cf: f64,
    enc_mbs: f64,
    dec_gbps: f64,
    rb_gbps: f64,
    ra_ns: f64,
}

#[derive(Clone, Debug)]
struct DatasetRow {
    suite: String,
    name: String,
    n_rows: usize,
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

fn gen_ra_indices(n_rows: usize, n_queries: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(n_queries);
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let nr = n_rows.max(1);
    for _ in 0..n_queries {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ids.push((x as usize % nr) as u32);
    }
    ids
}

fn slice_blocks<'a>(rows: &'a [&'a [u8]], block_bytes: usize) -> Vec<Vec<&'a [u8]>> {
    let mut blocks = Vec::new();
    let mut cur = Vec::new();
    let mut cur_bytes = 0usize;
    for &r in rows {
        if !cur.is_empty() && cur_bytes + r.len() > block_bytes {
            blocks.push(cur);
            cur = Vec::new();
            cur_bytes = 0;
        }
        cur.push(r);
        cur_bytes += r.len();
    }
    if !cur.is_empty() {
        blocks.push(cur);
    }
    blocks
}

fn pick_needle(rows: &[&[u8]]) -> Vec<u8> {
    // Pick a deterministic 4-byte substring from the middle of a representative non-empty row.
    for &r in rows.iter().step_by((rows.len() / 32).max(1)) {
        if r.len() >= 8 {
            let mid = r.len() / 2;
            let start = mid.saturating_sub(2);
            return r[start..start + 4].to_vec();
        }
    }
    for &r in rows {
        if !r.is_empty() {
            return r[..r.len().min(4)].to_vec();
        }
    }
    b"a".to_vec()
}

fn verify_flat(name: &str, expected: &[&[u8]], flat: &[u8], offs: &[u32]) {
    assert_eq!(
        offs.len(),
        expected.len() + 1,
        "{name}: offset len mismatch"
    );
    for (i, &exp) in expected.iter().enumerate() {
        let s = offs[i] as usize;
        let e = offs[i + 1] as usize;
        assert_eq!(&flat[s..e], exp, "{name}: row {i} decode mismatch");
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_frse(
    blocks: &[Vec<&[u8]>],
    raw_bytes: usize,
    ra_ids: &[u32],
    out: &mut Vec<u8>,
    offs: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    cs: &mut u64,
    min_bench_secs: f64,
) -> (Metric, Vec<FrseBlock>, String) {
    let codec = FrseCodec::default();
    let t_enc = Instant::now();
    let mut enc_blocks = Vec::with_capacity(blocks.len());
    let mut comp_bytes = 0usize;
    for blk in blocks {
        let b = codec
            .encode(blk)
            .unwrap_or_else(|e| panic!("bench encode failed: {e}"));
        comp_bytes += b.compressed_bytes();
        enc_blocks.push(b);
    }
    let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
    let cf = raw_bytes as f64 / comp_bytes.max(1) as f64;

    // Verify exact roundtrip on block 0
    if let (Some(b0), Some(r0)) = (enc_blocks.first(), blocks.first()) {
        b0.decode_all(out, offs);
        verify_flat("FRSE", r0, out, offs);
    }

    let mut iters = 0usize;
    let t_dec = Instant::now();
    while iters < 2 || t_dec.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            black_box(&out);
        }
        iters += 1;
    }
    let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

    let mut rb_iters = 0usize;
    let t_rb = Instant::now();
    while rb_iters < 2 || t_rb.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            *cs ^= crate::simd_checksum(out);
        }
        rb_iters += 1;
    }
    let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

    // Random access on block 0 (zero-alloc slice API, exact parity with Official C++ OnPair/FSST)
    let b0 = &enc_blocks[0];
    let need = b0.max_row_len() + 64;
    if row_buf.len() < need {
        row_buf.resize(need, 0);
    }
    // Verify exact random-access roundtrip on first 64 queries
    if let Some(r0) = blocks.first() {
        for &r in &ra_ids[..ra_ids.len().min(64)] {
            let len = b0
                .decode_row_into_slice(r as usize, row_buf)
                .unwrap_or_else(|e| panic!("FRSE decode_row_into_slice failed: {e}"))
                .unwrap_or(0);
            assert_eq!(
                &row_buf[..len],
                r0[r as usize],
                "FRSE decode_row_into_slice mismatch"
            );
        }
    }
    let t_ra = Instant::now();
    let mut acc = 0u64;
    for &r in ra_ids {
        let len = b0
            .decode_row_into_slice(r as usize, row_buf)
            .unwrap_or_else(|e| panic!("FRSE decode_row_into_slice failed: {e}"))
            .unwrap_or(0);
        acc += len as u64;
        if len > 0 {
            acc ^= u64::from(row_buf[0]);
        }
    }
    *cs ^= acc;
    let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / ra_ids.len() as f64;

    let mode = format!(
        "{:?}/{:?}/{:?}({})",
        b0.anchor_mode(),
        b0.residual_mode(),
        b0.sym_width(),
        b0.sym_count()
    );

    (
        Metric {
            cf,
            enc_mbs,
            dec_gbps,
            rb_gbps,
            ra_ns,
        },
        enc_blocks,
        mode,
    )
}

#[allow(clippy::too_many_arguments)]
fn bench_official_fsst8(
    flat_blocks: &[(Vec<u8>, Vec<u32>, usize)],
    raw_bytes: usize,
    ra_ids: &[u32],
    use_opt: bool,
    out: &mut Vec<u8>,
    offs: &mut Vec<u32>,
    scratch: &mut Vec<u8>,
    cs: &mut u64,
    min_bench_secs: f64,
) -> Metric {
    let t_enc = Instant::now();
    let mut enc_blocks = Vec::with_capacity(flat_blocks.len());
    let mut comp_bytes = 0usize;
    for (flat, offsets, max_len) in flat_blocks {
        let b = OfficialFsst8::encode_flat(flat, offsets, *max_len, use_opt);
        comp_bytes += b.compressed_bytes();
        enc_blocks.push(b);
    }
    let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
    let cf = raw_bytes as f64 / comp_bytes.max(1) as f64;

    let mut iters = 0usize;
    let t_dec = Instant::now();
    while iters < 2 || t_dec.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            black_box(&out);
        }
        iters += 1;
    }
    let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

    let mut rb_iters = 0usize;
    let t_rb = Instant::now();
    while rb_iters < 2 || t_rb.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            *cs ^= crate::simd_checksum(out);
        }
        rb_iters += 1;
    }
    let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

    let b0 = &enc_blocks[0];
    let _ = b0.bench_random_access(&ra_ids[..ra_ids.len().min(64)], scratch);
    let t_ra = Instant::now();
    *cs ^= b0.bench_random_access(ra_ids, scratch);
    let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / ra_ids.len() as f64;

    Metric {
        cf,
        enc_mbs,
        dec_gbps,
        rb_gbps,
        ra_ns,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_official_fsst12(
    flat_blocks: &[(Vec<u8>, Vec<u32>, usize)],
    raw_bytes: usize,
    ra_ids: &[u32],
    use_opt: bool,
    out: &mut Vec<u8>,
    offs: &mut Vec<u32>,
    scratch: &mut Vec<u8>,
    cs: &mut u64,
    min_bench_secs: f64,
) -> Metric {
    let t_enc = Instant::now();
    let mut enc_blocks = Vec::with_capacity(flat_blocks.len());
    let mut comp_bytes = 0usize;
    for (flat, offsets, max_len) in flat_blocks {
        let b = OfficialFsst12::encode_flat(flat, offsets, *max_len, use_opt);
        comp_bytes += b.compressed_bytes();
        enc_blocks.push(b);
    }
    let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
    let cf = raw_bytes as f64 / comp_bytes.max(1) as f64;

    let mut iters = 0usize;
    let t_dec = Instant::now();
    while iters < 2 || t_dec.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            black_box(&out);
        }
        iters += 1;
    }
    let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

    let mut rb_iters = 0usize;
    let t_rb = Instant::now();
    while rb_iters < 2 || t_rb.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            *cs ^= crate::simd_checksum(out);
        }
        rb_iters += 1;
    }
    let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

    let b0 = &enc_blocks[0];
    let _ = b0.bench_random_access(&ra_ids[..ra_ids.len().min(64)], scratch);
    let t_ra = Instant::now();
    *cs ^= b0.bench_random_access(ra_ids, scratch);
    let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / ra_ids.len() as f64;

    Metric {
        cf,
        enc_mbs,
        dec_gbps,
        rb_gbps,
        ra_ns,
    }
}

#[allow(clippy::too_many_arguments)]
fn bench_official_onpair16(
    flat_blocks: &[(Vec<u8>, Vec<u32>, usize)],
    raw_bytes: usize,
    ra_ids: &[u32],
    out: &mut Vec<u8>,
    offs: &mut Vec<u32>,
    scratch: &mut Vec<u8>,
    cs: &mut u64,
    min_bench_secs: f64,
) -> (Metric, Vec<OfficialOnPair>) {
    let t_enc = Instant::now();
    let mut enc_blocks = Vec::with_capacity(flat_blocks.len());
    let mut comp_bytes = 0usize;
    for (flat, offsets, max_len) in flat_blocks {
        let b = OfficialOnPair::encode_flat(flat, offsets, *max_len, 16);
        comp_bytes += b.compressed_bytes();
        enc_blocks.push(b);
    }
    let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
    let cf = raw_bytes as f64 / comp_bytes.max(1) as f64;

    let mut iters = 0usize;
    let t_dec = Instant::now();
    while iters < 2 || t_dec.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            black_box(&out);
        }
        iters += 1;
    }
    let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

    let mut rb_iters = 0usize;
    let t_rb = Instant::now();
    while rb_iters < 2 || t_rb.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            *cs ^= crate::simd_checksum(out);
        }
        rb_iters += 1;
    }
    let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

    let b0 = &enc_blocks[0];
    let _ = b0.bench_random_access(&ra_ids[..ra_ids.len().min(64)], scratch);
    let t_ra = Instant::now();
    *cs ^= b0.bench_random_access(ra_ids, scratch);
    let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / ra_ids.len() as f64;

    (
        Metric {
            cf,
            enc_mbs,
            dec_gbps,
            rb_gbps,
            ra_ns,
        },
        enc_blocks,
    )
}

#[allow(clippy::too_many_arguments)]
fn bench_rust_baseline(
    kind: BaselineKind,
    blocks: &[Vec<&[u8]>],
    raw_bytes: usize,
    ra_ids: &[u32],
    out: &mut Vec<u8>,
    offs: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    cs: &mut u64,
    min_bench_secs: f64,
) -> Metric {
    let t_enc = Instant::now();
    let mut enc_blocks = Vec::with_capacity(blocks.len());
    let mut comp_bytes = 0usize;
    for blk in blocks {
        let b = BaselineBlock::encode(kind, blk);
        comp_bytes += b.compressed_bytes();
        enc_blocks.push(b);
    }
    let enc_mbs = (raw_bytes as f64 / 1e6) / t_enc.elapsed().as_secs_f64();
    let cf = raw_bytes as f64 / comp_bytes.max(1) as f64;

    let mut iters = 0usize;
    let t_dec = Instant::now();
    while iters < 2 || t_dec.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            black_box(&out);
        }
        iters += 1;
    }
    let dec_gbps = (raw_bytes as f64 * iters as f64) / t_dec.elapsed().as_secs_f64() / 1e9;

    let mut rb_iters = 0usize;
    let t_rb = Instant::now();
    while rb_iters < 2 || t_rb.elapsed().as_secs_f64() < min_bench_secs {
        for b in &enc_blocks {
            b.decode_all(out, offs);
            *cs ^= crate::simd_checksum(out);
        }
        rb_iters += 1;
    }
    let rb_gbps = (raw_bytes as f64 * rb_iters as f64) / t_rb.elapsed().as_secs_f64() / 1e9;

    let is_whole = matches!(
        kind,
        BaselineKind::PlainLz4 | BaselineKind::PlainZstd3 | BaselineKind::DeltaByteArray
    );
    let q_slice = if is_whole {
        &ra_ids[..ra_ids.len().min(32)]
    } else {
        ra_ids
    };
    let b0 = &enc_blocks[0];
    let t_ra = Instant::now();
    let mut acc = 0u64;
    for &r in q_slice {
        b0.decode_row(r as usize, row_buf);
        acc += row_buf.len() as u64;
        if let Some(&first) = row_buf.first() {
            acc ^= u64::from(first);
        }
    }
    *cs ^= acc;
    let ra_ns = (t_ra.elapsed().as_secs_f64() * 1e9) / q_slice.len().max(1) as f64;

    Metric {
        cf,
        enc_mbs,
        dec_gbps,
        rb_gbps,
        ra_ns,
    }
}

fn geomean(vals: impl Iterator<Item = f64>) -> f64 {
    let mut sum_ln = 0.0f64;
    let mut count = 0usize;
    for v in vals {
        if v.is_finite() && v > 0.0 {
            sum_ln += v.ln();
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
    let col_bytes = 4 * 1024 * 1024;
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offs = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut scratch = Vec::with_capacity(65_536);
    let mut bm = Vec::with_capacity(16_384);
    let mut cs = 0u64;

    let mut rows_out: Vec<DatasetRow> = Vec::new();

    for regime in Regime::ALL {
        let col = generate_column(regime, col_bytes);
        let blocks = col.slice_blocks(1024 * 1024);
        let raw_bytes = col.raw_bytes();
        let flat_blocks: Vec<_> = blocks.iter().map(|b| flatten_rows(b)).collect();
        let ra_ids = gen_ra_indices(blocks[0].len(), 10_000);
        let needle = pick_needle(&blocks[0]);

        let (m_vec, vec_blocks, vmode) = bench_frse(
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.03,
        );
        let m_fsst8 = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            false,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.03,
        );
        let m_opt8 = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            true,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.03,
        );
        let m_fsst12 = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            false,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.03,
        );
        let m_opt12 = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            true,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.03,
        );
        let (m_onpair, op_blocks) = bench_official_onpair16(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.03,
        );
        let m_rle = bench_rust_baseline(
            BaselineKind::RleDictionary,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.02,
        );
        let m_dba = bench_rust_baseline(
            BaselineKind::DeltaByteArray,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.02,
        );
        let m_lz4 = bench_rust_baseline(
            BaselineKind::PlainLz4,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.02,
        );
        let m_zstd = bench_rust_baseline(
            BaselineKind::PlainZstd3,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.02,
        );

        // Compressed contains comparison vs Official OnPair16 (verify match counts equal!)
        let mut vec_cnt = 0usize;
        let mut op_cnt = 0usize;
        for (vb, ob) in vec_blocks.iter().zip(&op_blocks) {
            vb.filter_contains(&needle, None, &mut bm);
            vec_cnt += bm.iter().map(|w| w.count_ones() as usize).sum::<usize>();
            op_cnt += ob.contains_count(&needle);
        }
        assert_eq!(
            vec_cnt,
            op_cnt,
            "contains count mismatch on {} for {:?}",
            regime.name(),
            String::from_utf8_lossy(&needle)
        );

        let mut q_iters = 0usize;
        let t_vc = Instant::now();
        while q_iters < 3 || t_vc.elapsed().as_secs_f64() < 0.03 {
            for vb in &vec_blocks {
                vb.filter_contains(&needle, None, &mut bm);
                cs ^= bm.first().copied().unwrap_or(0);
            }
            q_iters += 1;
        }
        let vec_ct = (raw_bytes as f64 * q_iters as f64) / t_vc.elapsed().as_secs_f64() / 1e9;

        let mut q_iters = 0usize;
        let t_oc = Instant::now();
        while q_iters < 3 || t_oc.elapsed().as_secs_f64() < 0.03 {
            for ob in &op_blocks {
                cs ^= ob.contains_count(&needle) as u64;
            }
            q_iters += 1;
        }
        let op_ct = (raw_bytes as f64 * q_iters as f64) / t_oc.elapsed().as_secs_f64() / 1e9;

        println!(
            "\n--- {} ({} rows, {:.2} MB raw) | FRSE: {} ---",
            regime.name(),
            col.len(),
            raw_bytes as f64 / 1e6,
            vmode
        );
        println!(
            "{:<14} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9}",
            "Codec", "CF@1M", "Enc MB/s", "Dec GB/s", "Dec+RB", "RA ns/op"
        );
        println!("{}", "-".repeat(70));
        for (lbl, m) in [
            ("FRSE", m_vec),
            ("Off-FSST8", m_fsst8),
            ("Off-OptFSST8", m_opt8),
            ("Off-FSST12", m_fsst12),
            ("Off-OptFSST12", m_opt12),
            ("Off-OnPair16", m_onpair),
            ("RLE_DICT", m_rle),
            ("DELTA_BA", m_dba),
            ("PLAIN+LZ4", m_lz4),
            ("PLAIN+Zstd3", m_zstd),
        ] {
            println!(
                "{:<14} | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
                lbl, m.cf, m.enc_mbs, m.dec_gbps, m.rb_gbps, m.ra_ns
            );
        }
        println!(
            "  Compressed contains({:?}, matches={}): FRSE={:.2} GB/s vs Off-OnPair16={:.2} GB/s",
            String::from_utf8_lossy(&needle),
            vec_cnt,
            vec_ct,
            op_ct
        );

        rows_out.push(DatasetRow {
            suite: "synthetic".to_string(),
            name: regime.name().to_string(),
            n_rows: col.len(),
            raw_bytes,
            frse_mode: vmode,
            frse: m_vec,
            fsst8: m_fsst8,
            optfsst8: m_opt8,
            fsst12: m_fsst12,
            optfsst12: m_opt12,
            onpair16: m_onpair,
            rle_dict: m_rle,
            delta_ba: m_dba,
            lz4: m_lz4,
            zstd3: m_zstd,
            frse_contains_gbps: vec_ct,
            onpair_contains_gbps: op_ct,
        });
    }

    print_aggregate_summary("SYNTHETIC 8 REGIMES (GEOMETRIC MEAN)", &rows_out);
    black_box(cs);
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.path());
    for e in entries {
        let p = e.path();
        if p.is_dir() {
            collect_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Full evaluation on all 92 real-world string columns in `.datasets/real92/`.
pub fn run_real92(args: &[String]) {
    let full_cap = args.iter().any(|a| a == "--full");
    let cap_bytes: usize = if full_cap {
        usize::MAX
    } else {
        4 * 1024 * 1024 // 4 MB per column (4x 1MB blocks) for rapid yet exact VLDB evaluation
    };
    let csv_path = args
        .windows(2)
        .find(|w| w[0] == "--csv")
        .map(|w| w[1].clone());
    let filter_sub = args
        .windows(2)
        .find(|w| w[0] == "--filter")
        .map(|w| w[1].clone());

    let root = Path::new(".datasets/real92");
    let mut files = Vec::new();
    collect_files(root, &mut files);
    if let Some(ref f) = filter_sub {
        files.retain(|p| p.to_string_lossy().contains(f));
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
    let mut offs = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut scratch = Vec::with_capacity(65_536);
    let mut bm = Vec::with_capacity(16_384);
    let mut cs = 0u64;
    let mut results: Vec<DatasetRow> = Vec::with_capacity(files.len());

    let t_total = Instant::now();
    for (idx, path) in files.iter().enumerate() {
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .to_string();
        let suite = rel.split('/').next().unwrap_or("unknown").to_string();
        let Ok(raw_file) = fs::read(path) else {
            eprintln!("WARN: failed to read {}", path.display());
            continue;
        };
        let mut rows: Vec<&[u8]> = Vec::new();
        let mut acc_bytes = 0usize;
        for line in raw_file.split(|&b| b == b'\n') {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if acc_bytes + line.len() > cap_bytes && !rows.is_empty() {
                break;
            }
            rows.push(line);
            acc_bytes += line.len();
        }
        // Drop trailing empty line caused by final '\n'
        if rows.len() > 1 && rows.last().is_some_and(|r| r.is_empty()) {
            rows.pop();
        }
        let raw_bytes: usize = rows.iter().map(|r| r.len()).sum();
        if rows.is_empty() || raw_bytes == 0 {
            continue;
        }

        let blocks = slice_blocks(&rows, 1024 * 1024);
        let flat_blocks: Vec<_> = blocks.iter().map(|b| flatten_rows(b)).collect();
        let ra_ids = gen_ra_indices(blocks[0].len(), 4_000);
        let needle = pick_needle(&blocks[0]);

        let (m_vec, vec_blocks, vmode) = bench_frse(
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.01,
        );
        let m_fsst8 = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            false,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.01,
        );
        let m_opt8 = bench_official_fsst8(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            true,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.01,
        );
        let m_fsst12 = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            false,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.01,
        );
        let m_opt12 = bench_official_fsst12(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            true,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.01,
        );
        let (m_onpair, op_blocks) = bench_official_onpair16(
            &flat_blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut scratch,
            &mut cs,
            0.01,
        );
        let m_rle = bench_rust_baseline(
            BaselineKind::RleDictionary,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.008,
        );
        let m_dba = bench_rust_baseline(
            BaselineKind::DeltaByteArray,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.008,
        );
        let m_lz4 = bench_rust_baseline(
            BaselineKind::PlainLz4,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.008,
        );
        let m_zstd = bench_rust_baseline(
            BaselineKind::PlainZstd3,
            &blocks,
            raw_bytes,
            &ra_ids,
            &mut out,
            &mut offs,
            &mut row_buf,
            &mut cs,
            0.008,
        );

        // Compressed contains throughput
        let mut q_iters = 0usize;
        let t_vc = Instant::now();
        while q_iters < 2 || t_vc.elapsed().as_secs_f64() < 0.008 {
            for vb in &vec_blocks {
                vb.filter_contains(&needle, None, &mut bm);
                cs ^= bm.first().copied().unwrap_or(0);
            }
            q_iters += 1;
        }
        let vec_ct = (raw_bytes as f64 * q_iters as f64) / t_vc.elapsed().as_secs_f64() / 1e9;

        let mut q_iters = 0usize;
        let t_oc = Instant::now();
        while q_iters < 2 || t_oc.elapsed().as_secs_f64() < 0.008 {
            for ob in &op_blocks {
                cs ^= ob.contains_count(&needle) as u64;
            }
            q_iters += 1;
        }
        let op_ct = (raw_bytes as f64 * q_iters as f64) / t_oc.elapsed().as_secs_f64() / 1e9;

        let short_name: String = rel.chars().take(40).collect();
        println!(
            "[{:>2}/{}] {:<40} | CF: V={:>5.2} F8={:>5.2} OF8={:>5.2} OF12={:>5.2} OP16={:>5.2} | Enc: V={:>5.0} F8={:>5.0} | RA(ns): V={:>5.1} OP={:>5.1} | {}",
            idx + 1,
            files.len(),
            short_name,
            m_vec.cf,
            m_fsst8.cf,
            m_opt8.cf,
            m_opt12.cf,
            m_onpair.cf,
            m_vec.enc_mbs,
            m_fsst8.enc_mbs,
            m_vec.ra_ns,
            m_onpair.ra_ns,
            vmode
        );

        results.push(DatasetRow {
            suite,
            name: rel,
            n_rows: rows.len(),
            raw_bytes,
            frse_mode: vmode,
            frse: m_vec,
            fsst8: m_fsst8,
            optfsst8: m_opt8,
            fsst12: m_fsst12,
            optfsst12: m_opt12,
            onpair16: m_onpair,
            rle_dict: m_rle,
            delta_ba: m_dba,
            lz4: m_lz4,
            zstd3: m_zstd,
            frse_contains_gbps: vec_ct,
            onpair_contains_gbps: op_ct,
        });
    }

    println!(
        "\nCompleted {} datasets in {:.1}s.",
        results.len(),
        t_total.elapsed().as_secs_f64()
    );

    // Per-suite geometric means
    let mut by_suite: BTreeMap<String, Vec<DatasetRow>> = BTreeMap::new();
    for r in &results {
        by_suite.entry(r.suite.clone()).or_default().push(r.clone());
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
    by_cf.sort_by(|a, b| {
        (a.frse.cf / a.optfsst12.cf)
            .partial_cmp(&(b.frse.cf / b.optfsst12.cf))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for r in by_cf.iter().take(8) {
        println!(
            "  {:<52} | V={:>5.2}x vs OF12={:>5.2}x ({:>5.2}x) | {}",
            r.name.chars().take(52).collect::<String>(),
            r.frse.cf,
            r.optfsst12.cf,
            r.frse.cf / r.optfsst12.cf,
            r.frse_mode
        );
    }

    println!("\n--- Top 8 Datasets Where FRSE Trails Off-OnPair16 on RA (ns/op) ---");
    let mut by_ra = results.clone();
    by_ra.sort_by(|a, b| {
        (b.frse.ra_ns / b.onpair16.ra_ns)
            .partial_cmp(&(a.frse.ra_ns / a.onpair16.ra_ns))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for r in by_ra.iter().take(8) {
        println!(
            "  {:<52} | V={:>5.1}ns vs OP16={:>5.1}ns ({:>4.2}x slower) | {}",
            r.name.chars().take(52).collect::<String>(),
            r.frse.ra_ns,
            r.onpair16.ra_ns,
            r.frse.ra_ns / r.onpair16.ra_ns,
            r.frse_mode
        );
    }

    println!("\n--- Top 8 Datasets Where FRSE Trails Off-FSST8 on Enc (MB/s) ---");
    let mut by_enc = results.clone();
    by_enc.sort_by(|a, b| {
        (a.frse.enc_mbs / a.fsst8.enc_mbs)
            .partial_cmp(&(b.frse.enc_mbs / b.fsst8.enc_mbs))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for r in by_enc.iter().take(8) {
        println!(
            "  {:<52} | V={:>6.1} vs F8={:>6.1} MB/s ({:>4.2}x) | {}",
            r.name.chars().take(52).collect::<String>(),
            r.frse.enc_mbs,
            r.fsst8.enc_mbs,
            r.frse.enc_mbs / r.fsst8.enc_mbs,
            r.frse_mode
        );
    }

    // Mode breakdown
    let mut modes: BTreeMap<String, usize> = BTreeMap::new();
    for r in &results {
        let key = r
            .frse_mode
            .split('(')
            .next()
            .unwrap_or(&r.frse_mode)
            .to_string();
        *modes.entry(key).or_default() += 1;
    }
    println!(
        "\n--- FRSE Mode Breakdown Across {} Columns ---",
        results.len()
    );
    for (k, v) in &modes {
        println!("  {:<36}: {:>3} columns", k, v);
    }

    if let Some(csv) = csv_path {
        let mut s = String::from(
            "suite,name,n_rows,raw_bytes,mode,frse_cf,frse_enc,frse_dec,frse_rb,frse_ra,f8_cf,f8_enc,f8_rb,f8_ra,of8_cf,of8_enc,of8_rb,of8_ra,f12_cf,f12_enc,f12_rb,f12_ra,of12_cf,of12_enc,of12_rb,of12_ra,op16_cf,op16_enc,op16_rb,op16_ra,rle_cf,dba_cf,lz4_cf,zstd3_cf,frse_ct,op_ct\n",
        );
        for r in &results {
            s.push_str(&format!(
                "{},{},{},{},{},{:.4},{:.2},{:.3},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.2},{:.3},{:.2},{:.4},{:.4},{:.4},{:.4},{:.3},{:.3}\n",
                r.suite,
                r.name.replace(',', "_"),
                r.n_rows,
                r.raw_bytes,
                r.frse_mode.replace(',', "_"),
                r.frse.cf, r.frse.enc_mbs, r.frse.dec_gbps, r.frse.rb_gbps, r.frse.ra_ns,
                r.fsst8.cf, r.fsst8.enc_mbs, r.fsst8.rb_gbps, r.fsst8.ra_ns,
                r.optfsst8.cf, r.optfsst8.enc_mbs, r.optfsst8.rb_gbps, r.optfsst8.ra_ns,
                r.fsst12.cf, r.fsst12.enc_mbs, r.fsst12.rb_gbps, r.fsst12.ra_ns,
                r.optfsst12.cf, r.optfsst12.enc_mbs, r.optfsst12.rb_gbps, r.optfsst12.ra_ns,
                r.onpair16.cf, r.onpair16.enc_mbs, r.onpair16.rb_gbps, r.onpair16.ra_ns,
                r.rle_dict.cf, r.delta_ba.cf, r.lz4.cf, r.zstd3.cf,
                r.frse_contains_gbps, r.onpair_contains_gbps
            ));
        }
        if let Err(e) = fs::write(&csv, s) {
            eprintln!("WARN: failed to write CSV {csv}: {e}");
        } else {
            println!("\nSaved CSV to {csv}");
        }
    }

    black_box(cs);
}

fn print_aggregate_summary(title: &str, rows: &[DatasetRow]) {
    let n = rows.len();
    if n == 0 {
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
        ("FRSE", |r| r.frse),
        ("Off-FSST8", |r| r.fsst8),
        ("Off-OptFSST8", |r| r.optfsst8),
        ("Off-FSST12", |r| r.fsst12),
        ("Off-OptFSST12", |r| r.optfsst12),
        ("Off-OnPair16", |r| r.onpair16),
        ("RLE_DICT", |r| r.rle_dict),
        ("DELTA_BA", |r| r.delta_ba),
        ("PLAIN+LZ4", |r| r.lz4),
        ("PLAIN+Zstd3", |r| r.zstd3),
    ];
    for (name, f) in codecs {
        println!(
            "{:<14} | {:>6.2}x | {:>9.1} | {:>9.2} | {:>9.2} | {:>9.1}",
            name,
            geomean(rows.iter().map(|r| f(r).cf)),
            geomean(rows.iter().map(|r| f(r).enc_mbs)),
            geomean(rows.iter().map(|r| f(r).dec_gbps)),
            geomean(rows.iter().map(|r| f(r).rb_gbps)),
            geomean(rows.iter().map(|r| f(r).ra_ns)),
        );
    }

    let gm_v_ct = geomean(rows.iter().map(|r| r.frse_contains_gbps));
    let gm_op_ct = geomean(rows.iter().map(|r| r.onpair_contains_gbps));
    println!(
        "  Compressed contains geomean: FRSE={gm_v_ct:.2} GB/s vs Off-OnPair16={gm_op_ct:.2} GB/s ({:.2}x)",
        gm_v_ct / gm_op_ct.max(1e-9)
    );

    // Win counts
    let win_cf_f8 = rows.iter().filter(|r| r.frse.cf > r.fsst8.cf).count();
    let win_cf_of8 = rows.iter().filter(|r| r.frse.cf > r.optfsst8.cf).count();
    let win_cf_f12 = rows.iter().filter(|r| r.frse.cf > r.fsst12.cf).count();
    let win_cf_of12 = rows.iter().filter(|r| r.frse.cf > r.optfsst12.cf).count();
    let win_cf_op16 = rows.iter().filter(|r| r.frse.cf > r.onpair16.cf).count();
    let win_enc_f8 = rows
        .iter()
        .filter(|r| r.frse.enc_mbs > r.fsst8.enc_mbs)
        .count();
    let win_rb_op16 = rows
        .iter()
        .filter(|r| r.frse.rb_gbps > r.onpair16.rb_gbps)
        .count();
    let win_ra_op16 = rows
        .iter()
        .filter(|r| r.frse.ra_ns < r.onpair16.ra_ns)
        .count();
    let win_ct_op16 = rows
        .iter()
        .filter(|r| r.frse_contains_gbps > r.onpair_contains_gbps)
        .count();

    println!(
        "  FRSE wins (/{n}): CF vs [F8:{win_cf_f8}, OF8:{win_cf_of8}, F12:{win_cf_f12}, OF12:{win_cf_of12}, OP16:{win_cf_op16}] | Enc>F8:{win_enc_f8} | Dec+RB>OP16:{win_rb_op16} | RA<OP16:{win_ra_op16} | Contains>OP16:{win_ct_op16}"
    );
}
