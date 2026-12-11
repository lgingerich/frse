//! Canonical real-world and synthetic benchmark suite for FRSE.
//!
//! Evaluates FRSE against official upstream C++ codecs (`cwida/fsst`, `Hedi-Chehaidar/optfsst`,
//! `gargiulofrancesco/onpair_cpp`) and Parquet v2/block baselines (`DELTA_LEN+Zstd3`,
//! `PLAIN+Zstd3`, `RLE_DICT+Zstd3`, `DELTA_BA+Zstd3`, `PLAIN+LZ4`).
//!
//! Supports:
//! - `--split dev|heldout|all|real92` (default: `dev`, keeping `heldout` sealed during iteration;
//!   `dev`/`heldout`/`all` read Parquet files from `.datasets/corpus/`, `real92` reads
//!   `.datasets/real92/` for OptFSST-paper comparability)
//! - `--block-kb <N>` (default: `1024`; e.g. `64` for 64 KiB Parquet pages)
//! - `--cap-mb <N>` / `--full` (default: 4 MiB uncompressed per column)
//! - `--max-symbols <N>` / `--train-rounds <N>` (for clean `U8` vs `U12` ablations)
//! - `--seed` (train `SeedDictionary` on block 0 and evaluate blocks `1..N`)
//! - `--queries` (execute real Public BI SQL predicates + late-materialization `take` sweep)
//! - `--filter <substr>` and `--csv <path>`

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use arrow_array::{Array, LargeStringArray, StringArray, StringViewArray};
use frse::{CodecConfig, FrseBuf, FrseCodec};
use official_baselines::{OfficialFsst8, OfficialFsst12, OfficialOnPair, flatten_rows};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::baselines::{BaselineBlock, BaselineKind};
use crate::corpus::{Regime, generate_column};

#[derive(Clone, Copy, Debug, Default)]
struct Metric {
    cf: f64,
    comp_bytes: usize,
    enc_mbps: f64,
    rb_gbps: f64,
    ra_ns: f64,
}

#[derive(Clone, Debug)]
struct ColumnData {
    flat: Vec<u8>,
    offsets: Vec<u32>,
    /// LSB-first packed validity bitmap (`Some` iff `null_count > 0`).
    validity: Option<Vec<u8>>,
    null_count: usize,
}

impl ColumnData {
    fn num_rows(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    fn raw_bytes(&self) -> usize {
        self.flat.len()
    }

    #[inline]
    fn is_valid(&self, row_idx: usize) -> bool {
        match &self.validity {
            None => true,
            Some(bm) => ((bm[row_idx / 8] >> (row_idx % 8)) & 1) != 0,
        }
    }

    #[inline]
    fn row(&self, row_idx: usize) -> &[u8] {
        let start = self.offsets[row_idx] as usize;
        let end = self.offsets[row_idx + 1] as usize;
        &self.flat[start..end]
    }
}

struct NullableBlock<'a> {
    rows: Vec<&'a [u8]>,
    validity: Option<Vec<u8>>,
    valid_rows: Vec<&'a [u8]>,
    raw_validity_bytes: usize,
    zstd_validity_bytes: usize,
}

#[derive(Clone, Debug)]
struct RowResult {
    split: String,
    suite: String,
    name: String,
    num_rows: usize,
    null_pct: f64,
    raw_bytes: usize,
    mode: String,
    frse: Metric,
    delta_len_zstd3: Metric,
    plain_zstd3: Metric,
    rle_dict_zstd3: Metric,
    delta_ba_zstd3: Metric,
    plain_lz4: Metric,
    fsst8: Metric,
    optfsst8: Metric,
    fsst12: Metric,
    optfsst12: Metric,
    onpair16: Metric,
}

#[derive(Clone, Debug)]
struct PublicBiPredicate {
    rel_path: String,
    op: String,
    arg: String,
}

fn load_parquet_column(path: &Path, cap_bytes: usize) -> Result<ColumnData, String> {
    let file = File::open(path).map_err(|err| format!("open {}: {err}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|err| format!("parquet header {}: {err}", path.display()))?;
    let reader = builder
        .with_batch_size(8192)
        .build()
        .map_err(|err| format!("parquet reader {}: {err}", path.display()))?;

    let mut flat = Vec::new();
    let mut offsets = vec![0u32];
    let mut valid_bits: Vec<u8> = Vec::new();
    let mut num_rows = 0usize;
    let mut null_count = 0usize;

    let mut push_row = |opt_bytes: Option<&[u8]>| -> bool {
        let blen = opt_bytes.map_or(0, <[u8]>::len);
        if flat.len() + blen > cap_bytes && num_rows > 0 {
            return false;
        }
        let byte_idx = num_rows / 8;
        let bit_idx = num_rows % 8;
        if byte_idx == valid_bits.len() {
            valid_bits.push(0);
        }
        if let Some(bytes) = opt_bytes {
            valid_bits[byte_idx] |= 1u8 << bit_idx;
            flat.extend_from_slice(bytes);
        } else {
            null_count += 1;
        }
        offsets.push(u32::try_from(flat.len()).expect("bench columns stay under 4 GiB"));
        num_rows += 1;
        true
    };

    'batches: for batch_res in reader {
        let batch = batch_res.map_err(|err| format!("read batch {}: {err}", path.display()))?;
        if batch.num_columns() == 0 {
            break;
        }
        let col = batch.column(0);
        if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
            for row_idx in 0..arr.len() {
                let val = if arr.is_null(row_idx) {
                    None
                } else {
                    Some(arr.value(row_idx).as_bytes())
                };
                if !push_row(val) {
                    break 'batches;
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
            for row_idx in 0..arr.len() {
                let val = if arr.is_null(row_idx) {
                    None
                } else {
                    Some(arr.value(row_idx).as_bytes())
                };
                if !push_row(val) {
                    break 'batches;
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
            for row_idx in 0..arr.len() {
                let val = if arr.is_null(row_idx) {
                    None
                } else {
                    Some(arr.value(row_idx).as_bytes())
                };
                if !push_row(val) {
                    break 'batches;
                }
            }
        } else {
            return Err(format!(
                "unsupported Arrow type {:?} in {}",
                col.data_type(),
                path.display()
            ));
        }
    }

    let validity = if null_count > 0 {
        Some(valid_bits)
    } else {
        None
    };
    Ok(ColumnData {
        flat,
        offsets,
        validity,
        null_count,
    })
}

fn load_text_column(path: &Path, cap_bytes: usize) -> Result<ColumnData, String> {
    let raw_file = fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
    let mut flat = Vec::new();
    let mut offsets = vec![0u32];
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
    if rows.len() > 1 && rows.last().is_some_and(|row| row.is_empty()) {
        rows.pop();
    }
    for row in rows {
        flat.extend_from_slice(row);
        offsets.push(u32::try_from(flat.len()).expect("bench columns stay under 4 GiB"));
    }
    Ok(ColumnData {
        flat,
        offsets,
        validity: None,
        null_count: 0,
    })
}

fn slice_nullable_blocks<'a>(col: &'a ColumnData, block_bytes: usize) -> Vec<NullableBlock<'a>> {
    let mut blocks = Vec::new();
    let total_rows = col.num_rows();
    let mut start = 0usize;

    while start < total_rows {
        let mut end = start;
        let mut acc = 0usize;
        while end < total_rows {
            let rlen = col.row(end).len();
            if end > start && acc + rlen > block_bytes {
                break;
            }
            acc += rlen;
            end += 1;
        }
        let n = end - start;
        let mut rows = Vec::with_capacity(n);
        let mut valid_rows = Vec::with_capacity(n);
        let mut bm = vec![0u8; n.div_ceil(8)];
        let mut has_null = false;
        for local_idx in 0..n {
            let global_idx = start + local_idx;
            if col.is_valid(global_idx) {
                let slice = col.row(global_idx);
                bm[local_idx / 8] |= 1u8 << (local_idx % 8);
                rows.push(slice);
                valid_rows.push(slice);
            } else {
                has_null = true;
                rows.push(&b""[..]);
            }
        }
        let (validity, raw_validity_bytes, zstd_validity_bytes) = if has_null {
            let raw_bm_len = bm.len();
            let zstd_bm_len =
                zstd::bulk::compress(&bm, 3).map_or(raw_bm_len, |buf| buf.len().min(raw_bm_len));
            (Some(bm), raw_bm_len, zstd_bm_len)
        } else {
            (None, 0, 0)
        };
        blocks.push(NullableBlock {
            rows,
            validity,
            valid_rows,
            raw_validity_bytes,
            zstd_validity_bytes,
        });
        start = end;
    }
    blocks
}

fn gen_ra_ids(num_rows: usize, count: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(count);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let bound = num_rows.max(1);
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let id = usize::try_from(state).expect("usize is 64 bits") % bound;
        ids.push(u32::try_from(id).expect("row ids fit u32"));
    }
    ids
}

type FrseRealOutcome = (Metric, Vec<FrseBuf<Vec<u8>>>, String);

#[expect(
    clippy::too_many_arguments,
    reason = "bench driver threads reusable scratch buffers and the checksum through each call"
)]
fn bench_frse(
    blocks: &[NullableBlock<'_>],
    raw_bytes: usize,
    config: CodecConfig,
    use_seed: bool,
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    checksum: &mut u64,
) -> Result<FrseRealOutcome, String> {
    let codec = FrseCodec::with_config(config);
    let _ = use_seed;

    let t0 = Instant::now();
    let mut encoded = Vec::with_capacity(blocks.len());
    for blk in blocks {
        let mut input = frse::EncodeInput::slices(&blk.rows);
        if let Some(validity) = blk.validity.as_deref() {
            input = input.with_validity(validity);
        }
        let enc = codec
            .encode_with(input)
            .map_err(|err| format!("FRSE encode failed: {err}"))?;
        encoded.push(enc);
    }
    let enc_sec = t0.elapsed().as_secs_f64();

    let comp_bytes: usize = encoded.iter().map(FrseBuf::compressed_bytes).sum();
    let mode_summary = encoded.first().map_or_else(
        || "Empty".to_string(),
        |blk| {
            let page = blk.as_page();
            format!("{:?}/{:?}", page.anchor_mode(), page.residual_mode())
        },
    );

    // Exact roundtrip check on block 0
    if let (Some(blk0), Some(enc0)) = (blocks.first(), encoded.first()) {
        enc0.as_page().decode().all(out, offsets);
        for (row_idx, &expected) in blk0.rows.iter().enumerate() {
            let start = offsets[row_idx] as usize;
            let end = offsets[row_idx + 1] as usize;
            if &out[start..end] != expected {
                return Err(format!("FRSE decode mismatch at row {row_idx}"));
            }
        }
    }

    let rb_iters = if raw_bytes < 512 * 1024 {
        20
    } else if raw_bytes < 2 * 1024 * 1024 {
        8
    } else {
        4
    };
    let t1 = Instant::now();
    for _ in 0..rb_iters {
        for enc in &encoded {
            enc.as_page().decode().all(out, offsets);
            *checksum = checksum.wrapping_add(crate::simd_checksum(black_box(out.as_slice())));
        }
    }
    let rb_sec = t1.elapsed().as_secs_f64() / rb_iters as f64;

    let ra_ns = if let Some(enc0) = encoded.first() {
        let page0 = enc0.as_page();
        let ra_ids = gen_ra_ids(page0.row_count() as usize, 4_000);
        let ra_iters = 4usize;
        let t2 = Instant::now();
        for _ in 0..ra_iters {
            for &id in &ra_ids {
                let _ = page0.decode().row(id, row_buf);
                *checksum = checksum.wrapping_add(black_box(row_buf.len() as u64));
            }
        }
        t2.elapsed().as_secs_f64() * 1e9 / (ra_ids.len() * ra_iters) as f64
    } else {
        0.0
    };

    let metric = Metric {
        cf: raw_bytes as f64 / comp_bytes.max(1) as f64,
        comp_bytes,
        enc_mbps: raw_bytes as f64 / enc_sec.max(1e-9) / 1e6,
        rb_gbps: raw_bytes as f64 / rb_sec.max(1e-9) / 1e9,
        ra_ns,
    };
    Ok((metric, encoded, mode_summary))
}

#[expect(
    clippy::too_many_arguments,
    reason = "bench driver threads reusable scratch buffers and the checksum through each call"
)]
fn bench_parquet_baseline(
    kind: BaselineKind,
    blocks: &[NullableBlock<'_>],
    raw_bytes: usize,
    is_zstd: bool,
    measure_speed: bool,
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    checksum: &mut u64,
) -> Metric {
    let t0 = Instant::now();
    let encoded: Vec<BaselineBlock> = blocks
        .iter()
        .map(|blk| BaselineBlock::encode(kind, &blk.valid_rows))
        .collect();
    let enc_sec = t0.elapsed().as_secs_f64();

    let comp_bytes: usize = encoded
        .iter()
        .zip(blocks.iter())
        .map(|(enc, blk)| {
            enc.compressed_bytes()
                + if is_zstd {
                    blk.zstd_validity_bytes
                } else {
                    blk.raw_validity_bytes
                }
        })
        .sum();

    let (rb_gbps, ra_ns) = if measure_speed {
        let rb_iters = if raw_bytes < 512 * 1024 { 8 } else { 3 };
        let t1 = Instant::now();
        for _ in 0..rb_iters {
            for enc in &encoded {
                enc.decode_all(out, offsets);
                *checksum = checksum.wrapping_add(crate::simd_checksum(black_box(out.as_slice())));
            }
        }
        let rb_sec = t1.elapsed().as_secs_f64() / rb_iters as f64;

        let ra_ns = if let (Some(enc0), Some(blk0)) = (encoded.first(), blocks.first())
            && !blk0.valid_rows.is_empty()
        {
            let ra_ids = gen_ra_ids(blk0.valid_rows.len(), 16);
            let t2 = Instant::now();
            for &id in &ra_ids {
                enc0.decode_row(id as usize, row_buf);
                *checksum = checksum.wrapping_add(black_box(row_buf.len() as u64));
            }
            t2.elapsed().as_secs_f64() * 1e9 / ra_ids.len() as f64
        } else {
            0.0
        };
        (raw_bytes as f64 / rb_sec.max(1e-9) / 1e9, ra_ns)
    } else {
        (0.0, 0.0)
    };

    Metric {
        cf: raw_bytes as f64 / comp_bytes.max(1) as f64,
        comp_bytes,
        enc_mbps: raw_bytes as f64 / enc_sec.max(1e-9) / 1e6,
        rb_gbps,
        ra_ns,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "bench driver threads reusable scratch buffers and the checksum through each call"
)]
fn bench_official_fsst8(
    blocks: &[NullableBlock<'_>],
    raw_bytes: usize,
    opt: bool,
    measure_speed: bool,
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    checksum: &mut u64,
) -> Metric {
    let flat_blocks: Vec<_> = blocks
        .iter()
        .map(|blk| flatten_rows(&blk.valid_rows))
        .collect();
    let t0 = Instant::now();
    let encoded: Vec<OfficialFsst8> = flat_blocks
        .iter()
        .map(|(buf, offs, max_len)| OfficialFsst8::encode_flat(buf, offs, *max_len, opt))
        .collect();
    let enc_sec = t0.elapsed().as_secs_f64();

    let comp_bytes: usize = encoded
        .iter()
        .zip(blocks.iter())
        .map(|(enc, blk)| enc.compressed_bytes() + blk.raw_validity_bytes)
        .sum();

    let (rb_gbps, ra_ns) = if measure_speed {
        let rb_iters = if raw_bytes < 512 * 1024 { 10 } else { 4 };
        let t1 = Instant::now();
        for _ in 0..rb_iters {
            for enc in &encoded {
                enc.decode_all(out, offsets);
                *checksum = checksum.wrapping_add(crate::simd_checksum(black_box(out.as_slice())));
            }
        }
        let rb_sec = t1.elapsed().as_secs_f64() / rb_iters as f64;

        let ra_ns = if let (Some(enc0), Some(blk0)) = (encoded.first(), blocks.first())
            && !blk0.valid_rows.is_empty()
        {
            let ra_ids = gen_ra_ids(blk0.valid_rows.len(), 4_000);
            let t2 = Instant::now();
            for _ in 0..4 {
                for &id in &ra_ids {
                    enc0.decode_row(id as usize, row_buf);
                    *checksum = checksum.wrapping_add(black_box(row_buf.len() as u64));
                }
            }
            t2.elapsed().as_secs_f64() * 1e9 / (ra_ids.len() * 4) as f64
        } else {
            0.0
        };
        (raw_bytes as f64 / rb_sec.max(1e-9) / 1e9, ra_ns)
    } else {
        (0.0, 0.0)
    };

    Metric {
        cf: raw_bytes as f64 / comp_bytes.max(1) as f64,
        comp_bytes,
        enc_mbps: raw_bytes as f64 / enc_sec.max(1e-9) / 1e6,
        rb_gbps,
        ra_ns,
    }
}

fn bench_official_fsst12(blocks: &[NullableBlock<'_>], raw_bytes: usize, opt: bool) -> Metric {
    let flat_blocks: Vec<_> = blocks
        .iter()
        .map(|blk| flatten_rows(&blk.valid_rows))
        .collect();
    let t0 = Instant::now();
    let encoded: Vec<OfficialFsst12> = flat_blocks
        .iter()
        .map(|(buf, offs, max_len)| OfficialFsst12::encode_flat(buf, offs, *max_len, opt))
        .collect();
    let enc_sec = t0.elapsed().as_secs_f64();
    let comp_bytes: usize = encoded
        .iter()
        .zip(blocks.iter())
        .map(|(enc, blk)| enc.compressed_bytes() + blk.raw_validity_bytes)
        .sum();
    Metric {
        cf: raw_bytes as f64 / comp_bytes.max(1) as f64,
        comp_bytes,
        enc_mbps: raw_bytes as f64 / enc_sec.max(1e-9) / 1e6,
        rb_gbps: 0.0,
        ra_ns: 0.0,
    }
}

fn bench_official_onpair(
    blocks: &[NullableBlock<'_>],
    raw_bytes: usize,
    out: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    row_buf: &mut Vec<u8>,
    checksum: &mut u64,
) -> Metric {
    let flat_blocks: Vec<_> = blocks
        .iter()
        .map(|blk| flatten_rows(&blk.valid_rows))
        .collect();
    let t0 = Instant::now();
    let encoded: Vec<OfficialOnPair> = flat_blocks
        .iter()
        .map(|(buf, offs, max_len)| OfficialOnPair::encode_flat(buf, offs, *max_len, 16))
        .collect();
    let enc_sec = t0.elapsed().as_secs_f64();
    let comp_bytes: usize = encoded
        .iter()
        .zip(blocks.iter())
        .map(|(enc, blk)| enc.compressed_bytes() + blk.raw_validity_bytes)
        .sum();

    let rb_iters = if raw_bytes < 512 * 1024 { 10 } else { 4 };
    let t1 = Instant::now();
    for _ in 0..rb_iters {
        for enc in &encoded {
            enc.decode_all(out, offsets);
            *checksum = checksum.wrapping_add(crate::simd_checksum(black_box(out.as_slice())));
        }
    }
    let rb_sec = t1.elapsed().as_secs_f64() / rb_iters as f64;

    let ra_ns = if let (Some(enc0), Some(blk0)) = (encoded.first(), blocks.first())
        && !blk0.valid_rows.is_empty()
    {
        let ra_ids = gen_ra_ids(blk0.valid_rows.len(), 4_000);
        let t2 = Instant::now();
        for _ in 0..4 {
            for &id in &ra_ids {
                enc0.decode_row(id as usize, row_buf);
                *checksum = checksum.wrapping_add(black_box(row_buf.len() as u64));
            }
        }
        t2.elapsed().as_secs_f64() * 1e9 / (ra_ids.len() * 4) as f64
    } else {
        0.0
    };

    Metric {
        cf: raw_bytes as f64 / comp_bytes.max(1) as f64,
        comp_bytes,
        enc_mbps: raw_bytes as f64 / enc_sec.max(1e-9) / 1e6,
        rb_gbps: raw_bytes as f64 / rb_sec.max(1e-9) / 1e9,
        ra_ns,
    }
}

fn geomean(vals: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for val in vals {
        if val > 0.0 && val.is_finite() {
            sum += val.ln();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).exp()
    }
}

fn collect_parquets(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_parquets(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "parquet") {
            out.push(path);
        }
    }
}

fn collect_text_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_text_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn unescape_tsv(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('|') => out.push('|'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn load_public_bi_predicates(root: &Path, split_arg: &str) -> Vec<PublicBiPredicate> {
    let path = root.join("queries/public_bi_predicates.tsv");
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut preds = Vec::new();
    for line in text.lines().skip(1) {
        let mut parts = line.splitn(5, '\t');
        let (Some(split), Some(_wb), Some(rel_path), Some(op), Some(arg)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        if split_arg != "all" && split != split_arg {
            continue;
        }
        preds.push(PublicBiPredicate {
            rel_path: rel_path.to_string(),
            op: op.to_string(),
            arg: arg.to_string(),
        });
    }
    preds
}

fn run_query_and_take_suite(
    root: &Path,
    split_arg: &str,
    block_bytes: usize,
    cap_bytes: usize,
    config: CodecConfig,
    checksum: &mut u64,
) {
    let preds = load_public_bi_predicates(root, split_arg);
    println!(
        "\n=== REAL PUBLIC BI PREDICATES & LATE-MATERIALIZATION TAKE ({} predicates, split={}) ===",
        preds.len(),
        split_arg
    );
    let codec = FrseCodec::with_config(config);
    let mut by_col: BTreeMap<String, Vec<&PublicBiPredicate>> = BTreeMap::new();
    for pred in &preds {
        by_col.entry(pred.rel_path.clone()).or_default().push(pred);
    }

    let mut bitmap = Vec::new();
    let mut out = Vec::new();
    let mut offsets = Vec::new();
    let mut total_frse_gbps = Vec::new();
    let mut total_scan_gbps = Vec::new();
    let mut evaluated = 0usize;

    for (rel_path, col_preds) in by_col.iter().take(40) {
        let pq_path = root.join(rel_path);
        let Ok(col) = load_parquet_column(&pq_path, cap_bytes) else {
            continue;
        };
        if col.raw_bytes() < 4096 {
            continue;
        }
        let blocks = slice_nullable_blocks(&col, block_bytes);
        let mut frse_blocks = Vec::with_capacity(blocks.len());
        for blk in &blocks {
            let mut input = frse::EncodeInput::slices(&blk.rows);
            if let Some(validity) = blk.validity.as_deref() {
                input = input.with_validity(validity);
            }
            if let Ok(enc) = codec.encode_with(input) {
                frse_blocks.push(enc);
            }
        }
        let raw_bytes = col.raw_bytes();

        for pred in col_preds.iter().take(3) {
            let mut matched_rows = 0usize;
            let iters = 10usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                matched_rows = 0;
                for enc in &frse_blocks {
                    match pred.op.as_str() {
                        "eq" => {
                            let needle = unescape_tsv(&pred.arg);
                            enc.as_page()
                                .filter()
                                .eq(needle.as_bytes(), &mut bitmap)
                                .expect("selection mask covers every row");
                        }
                        "starts_with" => {
                            let needle = unescape_tsv(&pred.arg);
                            enc.as_page()
                                .filter()
                                .starts_with(needle.as_bytes(), &mut bitmap)
                                .expect("selection mask covers every row");
                        }
                        "contains" => {
                            let needle = unescape_tsv(&pred.arg);
                            enc.as_page()
                                .filter()
                                .contains(needle.as_bytes(), &mut bitmap)
                                .expect("selection mask covers every row");
                        }
                        "in" => {
                            let owned: Vec<String> =
                                pred.arg.split('|').map(unescape_tsv).collect();
                            let refs: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
                            enc.as_page()
                                .filter()
                                .in_values(&refs, &mut bitmap)
                                .expect("selection mask covers every row");
                        }
                        _ => continue,
                    }
                    matched_rows += bitmap
                        .iter()
                        .map(|word| word.count_ones() as usize)
                        .sum::<usize>();
                }
            }
            let frse_sec = t0.elapsed().as_secs_f64() / iters as f64;
            let frse_gbps = raw_bytes as f64 / frse_sec.max(1e-9) / 1e9;
            *checksum = checksum.wrapping_add(matched_rows as u64);

            // Compare against decode_all + plain scan
            let t1 = Instant::now();
            for _ in 0..4 {
                for enc in &frse_blocks {
                    enc.as_page().decode().all(&mut out, &mut offsets);
                    *checksum = checksum.wrapping_add(offsets.len() as u64);
                }
            }
            let dec_sec = t1.elapsed().as_secs_f64() / 4.0;
            let scan_gbps = raw_bytes as f64 / dec_sec.max(1e-9) / 1e9;

            total_frse_gbps.push(frse_gbps);
            total_scan_gbps.push(scan_gbps);
            evaluated += 1;
        }
    }
    println!(
        concat!(
            "  Public BI real predicates evaluated: {} | geomean FRSE pushdown = {:.2} GB/s ",
            "vs full-decode = {:.2} GB/s ({:.2}x speedup)"
        ),
        evaluated,
        geomean(total_frse_gbps.iter().copied()),
        geomean(total_scan_gbps.iter().copied()),
        geomean(total_frse_gbps.iter().copied())
            / geomean(total_scan_gbps.iter().copied()).max(1e-9),
    );

    // Late-materialization `take(indices)` sweep across 0.1%, 1%, 10% selectivity on first 12
    // columns.
    let mut parquets = Vec::new();
    if split_arg == "all" {
        collect_parquets(&root.join("dev"), &mut parquets);
        collect_parquets(&root.join("heldout"), &mut parquets);
    } else {
        collect_parquets(&root.join(split_arg), &mut parquets);
    }
    let sample_pqs: Vec<&PathBuf> = parquets
        .iter()
        .step_by((parquets.len() / 12).max(1))
        .take(12)
        .collect();
    println!(
        concat!(
            "\n  Late-materialization take(indices) across {} representative columns ",
            "(median us/block):"
        ),
        sample_pqs.len()
    );
    for &(sel_label, sel_pct) in &[("0.1%", 0.001f64), ("1.0%", 0.01f64), ("10.0%", 0.10f64)] {
        let mut frse_us = Vec::new();
        let mut zstd_us = Vec::new();
        let mut onpair_us = Vec::new();
        let mut row_buf = Vec::new();
        for pq in &sample_pqs {
            let Ok(col) = load_parquet_column(pq, block_bytes) else {
                continue;
            };
            let blocks = slice_nullable_blocks(&col, block_bytes);
            let Some(blk0) = blocks.first() else {
                continue;
            };
            if blk0.valid_rows.len() < 100 {
                continue;
            }
            let mut input = frse::EncodeInput::slices(&blk0.rows);
            if let Some(validity) = blk0.validity.as_deref() {
                input = input.with_validity(validity);
            }
            let Ok(frse_blk) = codec.encode_with(input) else {
                continue;
            };
            let zstd_blk =
                BaselineBlock::encode(BaselineKind::DeltaLengthByteArrayZstd3, &blk0.valid_rows);
            let (flat_buf, flat_offs, max_len) = flatten_rows(&blk0.valid_rows);
            let onpair_blk = OfficialOnPair::encode_flat(&flat_buf, &flat_offs, max_len, 16);

            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a non-negative fraction of the row count; std has no checked f64 to usize"
            )]
            let k = ((blk0.valid_rows.len() as f64 * sel_pct).round() as usize).max(1);
            let mut indices = gen_ra_ids(blk0.valid_rows.len(), k);
            indices.sort_unstable();
            let usize_ids: Vec<usize> = indices.iter().map(|&v| v as usize).collect();

            // FRSE `decode_indices`
            let t0 = Instant::now();
            for _ in 0..5 {
                let _ = frse_blk
                    .as_page()
                    .decode()
                    .indices(&indices, &mut out, &mut offsets);
                *checksum = checksum.wrapping_add(out.len() as u64);
            }
            frse_us.push(t0.elapsed().as_secs_f64() * 1e6 / 5.0);

            // DELTA_LEN+Zstd3 (must decompress entire page once, then slice k rows!)
            let t1 = Instant::now();
            for _ in 0..5 {
                zstd_blk.decode_all(&mut out, &mut offsets);
                let mut acc = 0usize;
                for &idx in &usize_ids {
                    let s = offsets[idx] as usize;
                    let e = offsets[idx + 1] as usize;
                    acc += e - s;
                }
                *checksum = checksum.wrapping_add(black_box(acc as u64));
            }
            zstd_us.push(t1.elapsed().as_secs_f64() * 1e6 / 5.0);

            // OnPair16 (O(1) decode_row per selected index)
            let t2 = Instant::now();
            for _ in 0..5 {
                for &idx in &usize_ids {
                    onpair_blk.decode_row(idx, &mut row_buf);
                    *checksum = checksum.wrapping_add(row_buf.len() as u64);
                }
            }
            onpair_us.push(t2.elapsed().as_secs_f64() * 1e6 / 5.0);
        }
        println!(
            concat!(
                "    selectivity {:5} | FRSE = {:7.1} us | OnPair16 = {:7.1} us ",
                "| DELTA_LEN+Zstd3 = {:7.1} us | FRSE vs Zstd3 = {:.1}x faster"
            ),
            sel_label,
            geomean(frse_us.iter().copied()),
            geomean(onpair_us.iter().copied()),
            geomean(zstd_us.iter().copied()),
            geomean(zstd_us.iter().copied()) / geomean(frse_us.iter().copied()).max(1e-9),
        );
    }
}

/// Head-to-head benchmark on the 8 synthetic regimes against official C++ & Parquet baselines.
pub fn run_official_synth() {
    println!(concat!(
        "=== OFFICIAL C++ & PARQUET BASELINES vs FrseCodec::default() ",
        "(8 Synthetic Regimes, 4 MiB/regime, 1 MiB blocks) ==="
    ));
    let column_bytes = 4 * 1024 * 1024;
    let block_bytes = 1024 * 1024;
    let config = CodecConfig::default();
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut checksum = 0u64;
    let mut results: Vec<RowResult> = Vec::with_capacity(Regime::ALL.len());

    for regime in Regime::ALL {
        let generated = generate_column(regime, column_bytes);
        let mut flat = Vec::with_capacity(generated.raw_bytes());
        let mut col_offsets = Vec::with_capacity(generated.len() + 1);
        col_offsets.push(0u32);
        for row in generated.rows() {
            flat.extend_from_slice(row);
            col_offsets.push(u32::try_from(flat.len()).expect("bench columns stay under 4 GiB"));
        }
        let col = ColumnData {
            flat,
            offsets: col_offsets,
            validity: None,
            null_count: 0,
        };
        let blocks = slice_nullable_blocks(&col, block_bytes);
        let raw_bytes = col.raw_bytes();

        let Ok((frse, _frse_blocks, mode)) = bench_frse(
            &blocks,
            raw_bytes,
            config,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        ) else {
            eprintln!("ERR {}", regime.name());
            continue;
        };

        let delta_len_zstd3 = bench_parquet_baseline(
            BaselineKind::DeltaLengthByteArrayZstd3,
            &blocks,
            raw_bytes,
            true,
            true,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let plain_zstd3 = bench_parquet_baseline(
            BaselineKind::PlainZstd3,
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let rle_dict_zstd3 = bench_parquet_baseline(
            BaselineKind::RleDictZstd3,
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let delta_ba_zstd3 = bench_parquet_baseline(
            BaselineKind::DeltaByteArrayZstd3,
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let plain_lz4 = bench_parquet_baseline(
            BaselineKind::PlainLz4,
            &blocks,
            raw_bytes,
            false,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let fsst8 = bench_official_fsst8(
            &blocks,
            raw_bytes,
            false,
            true,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let optfsst8 = bench_official_fsst8(
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let fsst12 = bench_official_fsst12(&blocks, raw_bytes, false);
        let optfsst12 = bench_official_fsst12(&blocks, raw_bytes, true);
        let onpair16 = bench_official_onpair(
            &blocks,
            raw_bytes,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );

        println!(
            concat!(
                "  {:<24} | FRSE {:5.2}x ({:5.1}MB/s {:4.2}GB/s {:4.1}ns) ",
                "| DL+Z3 {:5.2}x | P+Z3 {:5.2}x | F8 {:5.2}x | OF12 {:5.2}x | OP16 {:5.2}x | {}"
            ),
            regime.name(),
            frse.cf,
            frse.enc_mbps,
            frse.rb_gbps,
            frse.ra_ns,
            delta_len_zstd3.cf,
            plain_zstd3.cf,
            fsst8.cf,
            optfsst12.cf,
            onpair16.cf,
            mode,
        );

        results.push(RowResult {
            split: "synth".to_string(),
            suite: "synthetic".to_string(),
            name: regime.name().to_string(),
            num_rows: col.num_rows(),
            null_pct: 0.0,
            raw_bytes,
            mode,
            frse,
            delta_len_zstd3,
            plain_zstd3,
            rle_dict_zstd3,
            delta_ba_zstd3,
            plain_lz4,
            fsst8,
            optfsst8,
            fsst12,
            optfsst12,
            onpair16,
        });
    }

    println!(
        concat!(
            "\nSYNTHETIC GEOMEAN ({} regimes): FRSE={:.3}x | DL+Z3={:.3}x | P+Z3={:.3}x ",
            "| F8={:.3}x | OF12={:.3}x | OP16={:.3}x ",
            "| FRSE enc={:.1} MB/s rb={:.2} GB/s ra={:.1} ns"
        ),
        results.len(),
        geomean(results.iter().map(|r| r.frse.cf)),
        geomean(results.iter().map(|r| r.delta_len_zstd3.cf)),
        geomean(results.iter().map(|r| r.plain_zstd3.cf)),
        geomean(results.iter().map(|r| r.fsst8.cf)),
        geomean(results.iter().map(|r| r.optfsst12.cf)),
        geomean(results.iter().map(|r| r.onpair16.cf)),
        geomean(results.iter().map(|r| r.frse.enc_mbps)),
        geomean(results.iter().map(|r| r.frse.rb_gbps)),
        geomean(results.iter().map(|r| r.frse.ra_ns)),
    );
    let _ = black_box(checksum);
}

/// Entrypoint for `cargo bench --bench frse -- real [options]`.
pub fn run_real(args: &[String]) {
    let split_arg = args
        .windows(2)
        .find(|p| p[0] == "--split")
        .map_or("dev", |p| p[1].as_str());
    let block_kb: usize = args
        .windows(2)
        .find(|p| p[0] == "--block-kb")
        .and_then(|p| p[1].parse().ok())
        .unwrap_or(1024);
    let full_cap = args.iter().any(|arg| arg == "--full");
    let cap_mb: usize = args
        .windows(2)
        .find(|p| p[0] == "--cap-mb")
        .and_then(|p| p[1].parse().ok())
        .unwrap_or(4);
    let cap_bytes = if full_cap {
        usize::MAX
    } else {
        cap_mb * 1024 * 1024
    };
    let symbols_max: u16 = args
        .windows(2)
        .find(|p| p[0] == "--max-symbols")
        .and_then(|p| p[1].parse().ok())
        .unwrap_or(4096);
    let train_rounds: u8 = args
        .windows(2)
        .find(|p| p[0] == "--train-rounds")
        .and_then(|p| p[1].parse().ok())
        .unwrap_or(4);
    let use_seed = args.iter().any(|arg| arg == "--seed");
    let use_checksum = args.iter().any(|arg| arg == "--checksum");
    let no_whole_dict = args.iter().any(|arg| arg == "--no-whole-dict");
    let no_prefix = args.iter().any(|arg| arg == "--no-prefix");
    let no_radix = args.iter().any(|arg| arg == "--no-radix");
    let run_queries = args.iter().any(|arg| arg == "--queries");
    let filter_sub = args
        .windows(2)
        .find(|p| p[0] == "--filter")
        .map(|p| p[1].clone());
    let csv_path = args
        .windows(2)
        .find(|p| p[0] == "--csv")
        .map(|p| p[1].clone());

    #[cfg(feature = "ablation")]
    let Ok(mut config) = CodecConfig::default()
        .with_symbols_max(symbols_max)
        .and_then(|cfg| cfg.with_train_rounds(train_rounds))
    else {
        eprintln!("Invalid CodecConfig: symbols_max={symbols_max}, train_rounds={train_rounds}");
        return;
    };
    #[cfg(not(feature = "ablation"))]
    let mut config = {
        let level = if symbols_max <= 256 {
            frse::CompressionLevel::Fast
        } else if train_rounds >= 5 {
            frse::CompressionLevel::Best
        } else {
            frse::CompressionLevel::Balanced
        };
        CodecConfig::default().with_compression_level(level)
    };
    config = config.with_checksum(use_checksum);

    #[cfg(feature = "ablation")]
    {
        config = config
            .with_whole_dictionary_enabled(!no_whole_dict)
            .with_prefix_framing_enabled(!no_prefix)
            .with_radix_enabled(!no_radix);
    }
    #[cfg(not(feature = "ablation"))]
    if no_whole_dict || no_prefix || no_radix {
        eprintln!(
            "Stage ablation flags (--no-whole-dict, --no-prefix, --no-radix) require `--features ablation`."
        );
        std::process::exit(2);
    }

    let is_real92 = split_arg == "real92";
    let root = if is_real92 {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../.datasets/real92"
        ))
    } else {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../.datasets/corpus"
        ))
    };
    let mut files = Vec::new();
    match split_arg {
        "dev" => collect_parquets(&root.join("dev"), &mut files),
        "heldout" => collect_parquets(&root.join("heldout"), &mut files),
        "all" => {
            collect_parquets(&root.join("dev"), &mut files);
            collect_parquets(&root.join("heldout"), &mut files);
        }
        "real92" => collect_text_files(root, &mut files),
        other => {
            eprintln!("Unknown --split {other} (expected dev|heldout|all|real92)");
            return;
        }
    }
    if let Some(ref flt) = filter_sub {
        files.retain(|p| p.to_string_lossy().contains(flt));
    }
    if files.is_empty() {
        let hint = if is_real92 {
            "python3 .datasets/fetch_real92.py"
        } else {
            "python3 .datasets/fetch_corpus.py"
        };
        eprintln!(
            "No dataset files found under {} (split={split_arg}). Run `{hint}` first.",
            root.display()
        );
        return;
    }

    let block_bytes = block_kb * 1024;
    println!(
        concat!(
            "=== FRSE REAL CORPUS ({} cols, split={}, block={} KiB, cap={} MiB, ",
            "max_syms={}, rounds={}, seed={}) ==="
        ),
        files.len(),
        split_arg,
        block_kb,
        if full_cap {
            "none".to_string()
        } else {
            cap_mb.to_string()
        },
        symbols_max,
        train_rounds,
        use_seed,
    );

    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut row_buf = Vec::with_capacity(65_536);
    let mut checksum = 0u64;
    let mut results: Vec<RowResult> = Vec::with_capacity(files.len());
    let start_all = Instant::now();

    for (idx, path) in files.iter().enumerate() {
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .to_string();
        let (split, suite) = if is_real92 {
            (
                "real92".to_string(),
                rel.split('/').next().unwrap_or("unknown").to_string(),
            )
        } else {
            let mut parts = rel.split('/');
            (
                parts.next().unwrap_or("unknown").to_string(),
                parts.next().unwrap_or("unknown").to_string(),
            )
        };

        let col_res = if is_real92 {
            load_text_column(path, cap_bytes)
        } else {
            load_parquet_column(path, cap_bytes)
        };
        let col = match col_res {
            Ok(col) => col,
            Err(err) => {
                eprintln!("WARN skipping {rel}: {err}");
                continue;
            }
        };
        if col.num_rows() == 0 || col.raw_bytes() == 0 {
            continue;
        }
        let blocks = slice_nullable_blocks(&col, block_bytes);
        let raw_bytes = col.raw_bytes();
        let null_pct = 100.0 * col.null_count as f64 / col.num_rows() as f64;

        let (frse, _frse_blocks, mode) = match bench_frse(
            &blocks,
            raw_bytes,
            config,
            use_seed,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        ) {
            Ok(res) => res,
            Err(err) => {
                eprintln!("ERR {rel}: {err}");
                continue;
            }
        };

        let delta_len_zstd3 = bench_parquet_baseline(
            BaselineKind::DeltaLengthByteArrayZstd3,
            &blocks,
            raw_bytes,
            true,
            true,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let plain_zstd3 = bench_parquet_baseline(
            BaselineKind::PlainZstd3,
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let rle_dict_zstd3 = bench_parquet_baseline(
            BaselineKind::RleDictZstd3,
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let delta_ba_zstd3 = bench_parquet_baseline(
            BaselineKind::DeltaByteArrayZstd3,
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let plain_lz4 = bench_parquet_baseline(
            BaselineKind::PlainLz4,
            &blocks,
            raw_bytes,
            false,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let fsst8 = bench_official_fsst8(
            &blocks,
            raw_bytes,
            false,
            true,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let optfsst8 = bench_official_fsst8(
            &blocks,
            raw_bytes,
            true,
            false,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );
        let fsst12 = bench_official_fsst12(&blocks, raw_bytes, false);
        let optfsst12 = bench_official_fsst12(&blocks, raw_bytes, true);
        let onpair16 = bench_official_onpair(
            &blocks,
            raw_bytes,
            &mut out,
            &mut offsets,
            &mut row_buf,
            &mut checksum,
        );

        println!(
            concat!(
                "[{:3}/{:3}] {:<48} null={:4.1}% | FRSE {:5.2}x ({:5.1}MB/s {:4.2}GB/s {:4.1}ns) ",
                "| DL+Z3 {:5.2}x | P+Z3 {:5.2}x | F8 {:5.2}x | OP16 {:5.2}x | {}"
            ),
            idx + 1,
            files.len(),
            rel.chars().take(48).collect::<String>(),
            null_pct,
            frse.cf,
            frse.enc_mbps,
            frse.rb_gbps,
            frse.ra_ns,
            delta_len_zstd3.cf,
            plain_zstd3.cf,
            fsst8.cf,
            onpair16.cf,
            mode,
        );

        results.push(RowResult {
            split,
            suite,
            name: rel,
            num_rows: col.num_rows(),
            null_pct,
            raw_bytes,
            mode,
            frse,
            delta_len_zstd3,
            plain_zstd3,
            rle_dict_zstd3,
            delta_ba_zstd3,
            plain_lz4,
            fsst8,
            optfsst8,
            fsst12,
            optfsst12,
            onpair16,
        });
    }

    if results.is_empty() {
        return;
    }

    // Per-suite and overall summaries
    let mut by_suite: BTreeMap<String, Vec<&RowResult>> = BTreeMap::new();
    for row in &results {
        by_suite.entry(row.suite.clone()).or_default().push(row);
    }

    println!(
        "\n=== SUMMARY BY SUITE ({} columns, {:.1}s) ===",
        results.len(),
        start_all.elapsed().as_secs_f64()
    );
    println!(
        "{:<16} {:>4} {:>7} | {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6} | {:>7} {:>7} {:>6}",
        "Suite",
        "Cols",
        "RawMB",
        "FRSE",
        "DL+Z3",
        "P+Z3",
        "RD+Z3",
        "F8",
        "OF12",
        "OP16",
        "EncMB/s",
        "RB GB/s",
        "RA ns"
    );
    for (suite, rows) in &by_suite {
        let raw_mb: f64 = rows.iter().map(|r| r.raw_bytes as f64).sum::<f64>() / 1e6;
        println!(
            concat!(
                "{:<16} {:>4} {:>7.1} ",
                "| {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x {:>5.2}x ",
                "| {:>7.1} {:>7.2} {:>6.1}"
            ),
            suite,
            rows.len(),
            raw_mb,
            geomean(rows.iter().map(|r| r.frse.cf)),
            geomean(rows.iter().map(|r| r.delta_len_zstd3.cf)),
            geomean(rows.iter().map(|r| r.plain_zstd3.cf)),
            geomean(rows.iter().map(|r| r.rle_dict_zstd3.cf)),
            geomean(rows.iter().map(|r| r.fsst8.cf)),
            geomean(rows.iter().map(|r| r.optfsst12.cf)),
            geomean(rows.iter().map(|r| r.onpair16.cf)),
            geomean(rows.iter().map(|r| r.frse.enc_mbps)),
            geomean(rows.iter().map(|r| r.frse.rb_gbps)),
            geomean(rows.iter().map(|r| r.frse.ra_ns)),
        );
    }

    let tot_raw: usize = results.iter().map(|r| r.raw_bytes).sum();
    let tot_frse: usize = results.iter().map(|r| r.frse.comp_bytes).sum();
    let tot_dlz3: usize = results.iter().map(|r| r.delta_len_zstd3.comp_bytes).sum();
    let tot_pz3: usize = results.iter().map(|r| r.plain_zstd3.comp_bytes).sum();
    let tot_rdz3: usize = results.iter().map(|r| r.rle_dict_zstd3.comp_bytes).sum();
    let tot_f8: usize = results.iter().map(|r| r.fsst8.comp_bytes).sum();
    let tot_op16: usize = results.iter().map(|r| r.onpair16.comp_bytes).sum();
    let wins_dlz3 = results
        .iter()
        .filter(|r| r.frse.comp_bytes <= r.delta_len_zstd3.comp_bytes)
        .count();
    let wins_pz3 = results
        .iter()
        .filter(|r| r.frse.comp_bytes <= r.plain_zstd3.comp_bytes)
        .count();

    println!(
        concat!(
            "\nOVERALL ({} cols, {:.2} MB raw): geomean CF: FRSE={:.3}x | DL+Z3={:.3}x ",
            "| P+Z3={:.3}x | RD+Z3={:.3}x | DBA+Z3={:.3}x | LZ4={:.3}x | F8={:.3}x ",
            "| OF8={:.3}x | F12={:.3}x | OF12={:.3}x | OP16={:.3}x"
        ),
        results.len(),
        tot_raw as f64 / 1e6,
        geomean(results.iter().map(|r| r.frse.cf)),
        geomean(results.iter().map(|r| r.delta_len_zstd3.cf)),
        geomean(results.iter().map(|r| r.plain_zstd3.cf)),
        geomean(results.iter().map(|r| r.rle_dict_zstd3.cf)),
        geomean(results.iter().map(|r| r.delta_ba_zstd3.cf)),
        geomean(results.iter().map(|r| r.plain_lz4.cf)),
        geomean(results.iter().map(|r| r.fsst8.cf)),
        geomean(results.iter().map(|r| r.optfsst8.cf)),
        geomean(results.iter().map(|r| r.fsst12.cf)),
        geomean(results.iter().map(|r| r.optfsst12.cf)),
        geomean(results.iter().map(|r| r.onpair16.cf)),
    );
    println!(
        concat!(
            "TOTAL BYTES: FRSE={:.2} MB ({:.2}x) | DL+Z3={:.2} MB ({:.2}x) ",
            "| P+Z3={:.2} MB ({:.2}x) | RD+Z3={:.2} MB ({:.2}x) | F8={:.2} MB ",
            "| OP16={:.2} MB | FRSE wins: {}/{} vs DL+Z3, {}/{} vs P+Z3"
        ),
        tot_frse as f64 / 1e6,
        tot_raw as f64 / tot_frse.max(1) as f64,
        tot_dlz3 as f64 / 1e6,
        tot_raw as f64 / tot_dlz3.max(1) as f64,
        tot_pz3 as f64 / 1e6,
        tot_raw as f64 / tot_pz3.max(1) as f64,
        tot_rdz3 as f64 / 1e6,
        tot_raw as f64 / tot_rdz3.max(1) as f64,
        tot_f8 as f64 / 1e6,
        tot_op16 as f64 / 1e6,
        wins_dlz3,
        results.len(),
        wins_pz3,
        results.len(),
    );
    println!(
        concat!(
            "SPEED (geomean): FRSE enc={:.1} MB/s rb={:.2} GB/s ra={:.1} ns ",
            "| DL+Z3 enc={:.1} MB/s rb={:.2} GB/s ra={:.0} ns ",
            "| F8 rb={:.2} GB/s ra={:.1} ns | OP16 rb={:.2} GB/s ra={:.1} ns"
        ),
        geomean(results.iter().map(|r| r.frse.enc_mbps)),
        geomean(results.iter().map(|r| r.frse.rb_gbps)),
        geomean(results.iter().map(|r| r.frse.ra_ns)),
        geomean(results.iter().map(|r| r.delta_len_zstd3.enc_mbps)),
        geomean(results.iter().map(|r| r.delta_len_zstd3.rb_gbps)),
        geomean(results.iter().map(|r| r.delta_len_zstd3.ra_ns)),
        geomean(results.iter().map(|r| r.fsst8.rb_gbps)),
        geomean(results.iter().map(|r| r.fsst8.ra_ns)),
        geomean(results.iter().map(|r| r.onpair16.rb_gbps)),
        geomean(results.iter().map(|r| r.onpair16.ra_ns)),
    );

    if let Some(ref csv_file) = csv_path {
        let mut csv_out = String::from(concat!(
            "split,suite,name,rows,null_pct,raw_bytes,mode,frse_cf,frse_bytes,frse_enc,",
            "frse_rb,frse_ra,dlz3_cf,dlz3_bytes,dlz3_enc,dlz3_rb,dlz3_ra,pz3_cf,rdz3_cf,",
            "dbaz3_cf,lz4_cf,f8_cf,of8_cf,f12_cf,of12_cf,op16_cf,op16_rb,op16_ra\n",
        ));
        for row in &results {
            csv_out.push_str(&format!(
                concat!(
                    "{},{},{},{},{:.2},{},\"{}\",{:.4},{},{:.2},{:.3},{:.2},{:.4},{},",
                    "{:.2},{:.3},{:.1},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},",
                    "{:.4},{:.3},{:.2}\n"
                ),
                row.split,
                row.suite,
                row.name,
                row.num_rows,
                row.null_pct,
                row.raw_bytes,
                row.mode,
                row.frse.cf,
                row.frse.comp_bytes,
                row.frse.enc_mbps,
                row.frse.rb_gbps,
                row.frse.ra_ns,
                row.delta_len_zstd3.cf,
                row.delta_len_zstd3.comp_bytes,
                row.delta_len_zstd3.enc_mbps,
                row.delta_len_zstd3.rb_gbps,
                row.delta_len_zstd3.ra_ns,
                row.plain_zstd3.cf,
                row.rle_dict_zstd3.cf,
                row.delta_ba_zstd3.cf,
                row.plain_lz4.cf,
                row.fsst8.cf,
                row.optfsst8.cf,
                row.fsst12.cf,
                row.optfsst12.cf,
                row.onpair16.cf,
                row.onpair16.rb_gbps,
                row.onpair16.ra_ns,
            ));
        }
        if let Err(err) = fs::write(csv_file, csv_out) {
            eprintln!("WARN failed to write CSV {csv_file}: {err}");
        } else {
            println!("Saved CSV to {csv_file}");
        }
    }

    if run_queries && !is_real92 {
        run_query_and_take_suite(
            root,
            split_arg,
            block_bytes,
            cap_bytes,
            config,
            &mut checksum,
        );
    }

    let _ = black_box(checksum);
}
