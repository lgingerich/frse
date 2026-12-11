//! 4D adversarial stress & benchmark harness for FRSE's sampler, mode selector, and trainer.
//!
//! Sweeps all 4 dimensions defined in `AGENTS.md`:
//! 1. **Block sizes:** 1 row → 10 rows (100 KiB) → 4 KiB → 64 KiB → 1 MiB → 122K DuckDB group.
//! 2. **Row lengths & skew:** 0 B empty → 1–4 B codes → 32 B → 16 KiB JSON → 4 MiB single blob →
//!    bimodal 99% 8 B + 1% 64 KiB outliers.
//! 3. **Nullability & `store_validity`:** 0% → 1-in-65K → 50% scattered → 95%/99.5% clustered →
//!    100% NULL, plus `store_validity(false)` on nullable UUIDs.
//! 4. **Entropy, structure & adversarial distributions:** constant, sparse enum, UUID, hex,
//!    zero-padded hex, repeating hex, hex token pairs, base-10 decimals, ULID, Base64 `"=="`,
//!    English prose, CJK UTF-8, 3K-token binary vocabulary, random 256-byte binary, sorted,
//!    periodic stride-64, bimodal 30% hot + 70% unique, and half-constant/half-unique shifts.
//!
//! Run with: `cargo bench --bench frse -- stress_4d [--csv <path>]`

#![expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "benchmark harness reporting and deterministic synthetic workload generators"
)]

use std::fmt::Write as _;
use std::fs::File;
use std::hint::black_box;
use std::io::Write as _;
use std::time::Instant;

use frse::{
    AnchorMode, CodecConfig, DecodeOptions, EncodeInput, FrseEncoder, FrsePage, ResidualMode,
};

/// Deterministic SplitMix64 PRNG so every sweep is 100% reproducible across runs and commits.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn fill_from(&mut self, alphabet: &[u8], out: &mut Vec<u8>, len: usize) {
        for _ in 0..len {
            out.push(alphabet[self.next_usize(alphabet.len())]);
        }
    }
}

struct Column {
    data: Vec<u8>,
    offsets: Vec<u32>,
    validity: Option<Vec<u8>>,
    raw_valid_bytes: usize,
    null_count: usize,
}

impl Column {
    fn from_rows(rows: &[Vec<u8>], validity: Option<Vec<u8>>) -> Self {
        let total: usize = rows.iter().map(Vec::len).sum();
        let mut data = Vec::with_capacity(total);
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0u32);
        let mut raw_valid_bytes = 0usize;
        let mut null_count = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let valid = validity
                .as_ref()
                .is_none_or(|bm| ((bm[i / 8] >> (i % 8)) & 1) != 0);
            if valid {
                data.extend_from_slice(row);
                raw_valid_bytes += row.len();
            } else {
                null_count += 1;
            }
            offsets.push(u32::try_from(data.len()).expect("synthetic column fits u32"));
        }
        Self {
            data,
            offsets,
            validity,
            raw_valid_bytes,
            null_count,
        }
    }

    fn row_count(&self) -> usize {
        self.offsets.len() - 1
    }

    fn as_input(&self) -> EncodeInput<'_> {
        let input = EncodeInput::offsets(&self.data, &self.offsets);
        match self.validity.as_deref() {
            Some(bm) => input.with_validity(bm),
            None => input,
        }
    }
}

struct CaseSpec {
    sweep: &'static str,
    name: &'static str,
    config: CodecConfig,
    col: Column,
}

struct CaseResult {
    sweep: &'static str,
    name: &'static str,
    rows: usize,
    null_pct: f64,
    raw_bytes: usize,
    comp_bytes: usize,
    ratio: f64,
    enc_us: f64,
    enc_mbs: f64,
    dec_mbs: f64,
    slack: f64,
    mode: String,
}

fn short_anchor(m: AnchorMode) -> &'static str {
    match m {
        AnchorMode::WholeDictionary => "WholeDict",
        AnchorMode::Stride8Prefix => "Stride8",
        AnchorMode::PrefixDictionary => "PrefixDict",
        AnchorMode::Direct => "Direct",
        _ => "Other",
    }
}

fn short_residual(m: ResidualMode) -> &'static str {
    match m {
        ResidualMode::Empty => "Empty",
        ResidualMode::Raw => "Raw",
        ResidualMode::Symbol => "Symbol",
        ResidualMode::Nibble16 => "Nib16",
        ResidualMode::SkeletonNibble16 => "Skel16",
        ResidualMode::Radix64 => "Radix64",
        _ => "Other",
    }
}

fn verify_roundtrip(col: &Column, bytes: &[u8], store_validity: bool) {
    let page = FrsePage::open(bytes, &DecodeOptions::new()).expect("valid FRSE page");
    assert_eq!(page.row_count() as usize, col.row_count());
    let mut dec_bytes = Vec::with_capacity(col.raw_valid_bytes);
    let mut dec_offsets = Vec::with_capacity(col.row_count() + 1);
    page.decode().all(&mut dec_bytes, &mut dec_offsets);
    assert_eq!(dec_offsets.len(), col.row_count() + 1);
    for i in 0..col.row_count() {
        let valid = col
            .validity
            .as_ref()
            .is_none_or(|bm| ((bm[i / 8] >> (i % 8)) & 1) != 0);
        let got = &dec_bytes[dec_offsets[i] as usize..dec_offsets[i + 1] as usize];
        if valid {
            let exp = &col.data[col.offsets[i] as usize..col.offsets[i + 1] as usize];
            assert_eq!(got, exp, "row {i} mismatch");
        } else if store_validity {
            let row_id = u32::try_from(i).expect("row index fits u32");
            assert!(
                !page.rows().is_valid(row_id).expect("valid row_id"),
                "row {i} should be NULL"
            );
        } else {
            assert!(
                got.is_empty(),
                "external-validity NULL row {i} should be empty"
            );
        }
    }
}

fn measure_case(spec: &CaseSpec) -> CaseResult {
    let mut encoder = FrseEncoder::with_config(spec.config);
    let input = spec.col.as_input();

    // Warmup + exact round-trip verification.
    let first = encoder.encode(input).expect("encode succeeds");
    let mode = format!(
        "{}+{}",
        short_anchor(first.as_page().anchor_mode()),
        short_residual(first.as_page().residual_mode())
    );
    let comp_bytes = first.compressed_bytes();
    verify_roundtrip(&spec.col, first.as_bytes(), spec.config.store_validity());
    let raw_vec = first.into_inner();
    let slack = if comp_bytes > 0 {
        (raw_vec.capacity() as f64) / (comp_bytes as f64)
    } else {
        1.0
    };

    // Adaptive iteration count: fast for tiny blocks, bounded (~150 ms) for huge blocks.
    let min_iters = if spec.col.raw_valid_bytes <= 64 * 1024 {
        15
    } else if spec.col.raw_valid_bytes <= 2 * 1024 * 1024 {
        5
    } else {
        2
    };
    let t0 = Instant::now();
    let mut iters = 0u32;
    while iters < min_iters || (t0.elapsed().as_millis() < 80 && iters < 200) {
        let buf = encoder.encode(input).expect("encode");
        black_box(buf.compressed_bytes());
        iters += 1;
    }
    let enc_secs = t0.elapsed().as_secs_f64() / f64::from(iters);
    let enc_us = enc_secs * 1e6;
    let enc_mbs = if spec.col.raw_valid_bytes > 0 && enc_secs > 0.0 {
        (spec.col.raw_valid_bytes as f64) / (1024.0 * 1024.0) / enc_secs
    } else {
        0.0
    };

    // Decode throughput.
    let page = FrsePage::open_trusted(&raw_vec).expect("open_trusted");
    let mut dec_bytes = Vec::with_capacity(spec.col.raw_valid_bytes);
    let mut dec_offsets = Vec::with_capacity(spec.col.row_count() + 1);
    let td0 = Instant::now();
    let mut dec_iters = 0u32;
    while dec_iters < min_iters || (td0.elapsed().as_millis() < 50 && dec_iters < 300) {
        page.decode().all(&mut dec_bytes, &mut dec_offsets);
        black_box(dec_bytes.len());
        dec_iters += 1;
    }
    let dec_secs = td0.elapsed().as_secs_f64() / f64::from(dec_iters);
    let dec_mbs = if spec.col.raw_valid_bytes > 0 && dec_secs > 0.0 {
        (spec.col.raw_valid_bytes as f64) / (1024.0 * 1024.0) / dec_secs
    } else {
        0.0
    };

    let ratio = if spec.col.raw_valid_bytes > 0 && comp_bytes > 0 {
        (spec.col.raw_valid_bytes as f64) / (comp_bytes as f64)
    } else {
        0.0
    };
    let null_pct = if spec.col.row_count() > 0 {
        100.0 * (spec.col.null_count as f64) / (spec.col.row_count() as f64)
    } else {
        0.0
    };

    CaseResult {
        sweep: spec.sweep,
        name: spec.name,
        rows: spec.col.row_count(),
        null_pct,
        raw_bytes: spec.col.raw_valid_bytes,
        comp_bytes,
        ratio,
        enc_us,
        enc_mbs,
        dec_mbs,
        slack,
        mode,
    }
}

// --- Synthetic Workload Generators ---

const HEX: &[u8] = b"0123456789abcdef";
const DEC: &[u8] = b"0123456789";
const CROCKFORD32: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const BASE64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn gen_urls(n: usize, sorted: bool, seed: u64) -> Vec<Vec<u8>> {
    const HOSTS: &[&str] = &[
        "https://api.analytics.example.com/v2/events/",
        "https://cdn.static.example.org/assets/2026/",
        "https://storage.us-east-1.cloud.internal/buckets/prod/",
        "https://metrics.telemetry.example.net/ingest/traces/",
    ];
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let host = HOSTS[rng.next_usize(HOSTS.len())];
        let mut s = String::with_capacity(host.len() + 24);
        s.push_str(host);
        let _ = write!(
            s,
            "p{:02}/item_{:08x}?v={}",
            rng.next_usize(32),
            (rng.next_u64() as u32) ^ (i as u32),
            rng.next_usize(9)
        );
        rows.push(s.into_bytes());
    }
    if sorted {
        rows.sort();
    }
    rows
}

fn gen_json_logs(n: usize, seed: u64) -> Vec<Vec<u8>> {
    const LEVELS: &[&str] = &["INFO", "WARN", "ERROR", "DEBUG"];
    const SVCS: &[&str] = &[
        "auth-gateway",
        "billing-worker",
        "query-planner",
        "ingest-edge",
    ];
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut s = String::with_capacity(140);
        let _ = write!(
            s,
            "{{\"ts\":\"2026-12-11T10:{:02}:{:02}.{:03}Z\",\"lvl\":\"{}\",\"svc\":\"{}\",\"req\":\"{:012x}\",\"ms\":{},\"ok\":true}}",
            (i / 3600) % 60,
            (i / 60) % 60,
            rng.next_usize(1000),
            LEVELS[rng.next_usize(LEVELS.len())],
            SVCS[rng.next_usize(SVCS.len())],
            rng.next_u64() & 0xFFFF_FFFF_FFFF,
            rng.next_usize(500),
        );
        rows.push(s.into_bytes());
    }
    rows
}

fn gen_uuids(n: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b = Vec::with_capacity(36);
        rng.fill_from(HEX, &mut b, 8);
        b.push(b'-');
        rng.fill_from(HEX, &mut b, 4);
        b.push(b'-');
        b.push(b'4');
        rng.fill_from(HEX, &mut b, 3);
        b.push(b'-');
        rng.fill_from(HEX, &mut b, 4);
        b.push(b'-');
        rng.fill_from(HEX, &mut b, 12);
        rows.push(b);
    }
    rows
}

fn gen_low_card_enum(n: usize, card: usize, seed: u64) -> Vec<Vec<u8>> {
    let pool: Vec<Vec<u8>> = (0..card)
        .map(|k| format!("region_us_east_{k:03}_prod_tier").into_bytes())
        .collect();
    let mut rng = Rng::new(seed);
    (0..n).map(|_| pool[rng.next_usize(card)].clone()).collect()
}

fn make_validity_scattered(n: usize, null_pct: u32, seed: u64) -> Vec<u8> {
    let mut bm = vec![0u8; n.div_ceil(8)];
    let mut rng = Rng::new(seed);
    for i in 0..n {
        if (rng.next_u64() % 100) >= u64::from(null_pct) {
            bm[i / 8] |= 1u8 << (i % 8);
        }
    }
    bm
}

fn make_validity_cluster(n: usize, valid_start: usize, valid_end: usize) -> Vec<u8> {
    let mut bm = vec![0u8; n.div_ceil(8)];
    for i in valid_start..valid_end.min(n) {
        bm[i / 8] |= 1u8 << (i % 8);
    }
    bm
}

fn build_all_cases() -> Vec<CaseSpec> {
    let def = CodecConfig::default();
    let mut cases = Vec::new();

    // --- SWEEP 1: Block Size Scaling (1 row -> 122K DuckDB group) ---
    for &(name, n) in &[
        ("urls_1row", 1usize),
        ("urls_256row", 256),
        ("urls_1k_64KiB", 1_024),
        ("urls_16k_1MiB", 16_384),
        ("urls_122k_duckdb", 122_880),
    ] {
        cases.push(CaseSpec {
            sweep: "1_block_size",
            name,
            config: def,
            col: Column::from_rows(&gen_urls(n, false, 101), None),
        });
    }
    {
        // 10 identical 10 KiB JSON documents (100 KiB total, < 16 rows!)
        let doc = gen_json_logs(80, 102).concat();
        let rows = vec![doc; 10];
        cases.push(CaseSpec {
            sweep: "1_block_size",
            name: "10row_10KiB_dup_json",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    for &(name, n) in &[
        ("enum32_256row", 256usize),
        ("enum32_16k", 16_384),
        ("enum32_122k_duckdb", 122_880),
    ] {
        cases.push(CaseSpec {
            sweep: "1_block_size",
            name,
            config: def,
            col: Column::from_rows(&gen_low_card_enum(n, 32, 103), None),
        });
    }

    // --- SWEEP 2: Row Length & Skew (0 B -> 4 MiB + bimodal outliers) ---
    cases.push(CaseSpec {
        sweep: "2_row_length",
        name: "0B_all_empty_4k",
        config: def,
        col: Column::from_rows(&vec![Vec::new(); 4_096], None),
    });
    {
        let mut rng = Rng::new(201);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| vec![BASE64[rng.next_usize(64)]])
            .collect();
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "1B_base64_16k",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        let mut rng = Rng::new(202);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(2);
                rng.fill_from(HEX, &mut v, 2);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "2B_hex_16k",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        let mut rng = Rng::new(203);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(3);
                rng.fill_from(BASE64, &mut v, 3);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "3B_base64_16k",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        let mut rng = Rng::new(204);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(4);
                rng.fill_from(HEX, &mut v, 4);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "4B_hex_16k",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        let rows: Vec<Vec<u8>> = (0u64..64)
            .map(|i| gen_json_logs(130, 205 + i).concat())
            .collect();
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "16KiB_json_64rows",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Single 4 MiB structured log blob (first 256 KiB differs from remaining 3.75 MiB!)
        let mut blob = Vec::with_capacity(4 * 1024 * 1024);
        let head = gen_urls(4_000, false, 206).concat();
        blob.extend_from_slice(&head);
        let tail = gen_json_logs(40_000, 207).concat();
        let target_len = 4usize * 1024 * 1024;
        let take = target_len.saturating_sub(blob.len()).min(tail.len());
        blob.extend_from_slice(&tail[..take]);
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "1row_4MiB_shifted_blob",
            config: def,
            col: Column::from_rows(&[blob], None),
        });
    }
    {
        // Bimodal: 99% 8-byte hex + 1% 64 KiB JSON outliers
        let mut rng = Rng::new(208);
        let outlier = gen_json_logs(500, 209).concat();
        let mut rows = Vec::with_capacity(4_096);
        for i in 0..4_096 {
            if i % 100 == 0 {
                rows.push(outlier.clone());
            } else {
                let mut v = Vec::with_capacity(8);
                rng.fill_from(HEX, &mut v, 8);
                rows.push(v);
            }
        }
        cases.push(CaseSpec {
            sweep: "2_row_length",
            name: "bimodal_99pct8B_1pct64K",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }

    // --- SWEEP 3: Nullability & store_validity ---
    {
        let uuids_65k = gen_uuids(65_536, 301);
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_0pct_null",
            config: def,
            col: Column::from_rows(&uuids_65k, None),
        });
        let mut one_null = vec![0xFFu8; 65_536 / 8];
        one_null[0] &= !1u8; // 1 NULL out of 65,536 rows
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_1_in_65k_null",
            config: def,
            col: Column::from_rows(&uuids_65k, Some(one_null)),
        });
        let scat50 = make_validity_scattered(65_536, 50, 302);
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_50pct_scattered",
            config: def,
            col: Column::from_rows(&uuids_65k, Some(scat50)),
        });
        let clust95 = make_validity_cluster(65_536, 31_000, 34_276);
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_95pct_clust_mid",
            config: def,
            col: Column::from_rows(&uuids_65k, Some(clust95)),
        });
        let clust995 = make_validity_cluster(65_536, 65_200, 65_536);
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_99.5pct_clust_tail",
            config: def,
            col: Column::from_rows(&uuids_65k, Some(clust995)),
        });
        let all_null = vec![0u8; 65_536 / 8];
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_100pct_null",
            config: def,
            col: Column::from_rows(&uuids_65k, Some(all_null)),
        });
        // Vortex/Parquet store_validity(false) with 20% NULLs!
        let scat20 = make_validity_scattered(65_536, 20, 303);
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "uuids_20pct_ext_val",
            config: def.with_store_validity(false),
            col: Column::from_rows(&uuids_65k, Some(scat20)),
        });
    }
    {
        // 1 NULL in 65K sorted URLs (exposes Stride8 + Symbol O(N) sampling)
        let urls_65k = gen_urls(65_536, true, 304);
        let mut one_null = vec![0xFFu8; 65_536 / 8];
        one_null[100] &= !1u8;
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "urls_1_in_65k_null",
            config: def,
            col: Column::from_rows(&urls_65k, Some(one_null)),
        });
        let scat50 = make_validity_scattered(65_536, 50, 305);
        cases.push(CaseSpec {
            sweep: "3_nullability",
            name: "urls_50pct_scattered",
            config: def,
            col: Column::from_rows(&urls_65k, Some(scat50)),
        });
    }

    // --- SWEEP 4: Entropy & String Types ---
    cases.push(CaseSpec {
        sweep: "4_entropy_types",
        name: "constant_16k",
        config: def,
        col: Column::from_rows(&vec![b"constant_status_ok".to_vec(); 16_384], None),
    });
    {
        // 98% constant + 2% scattered exceptions (tests MiniBlockIds sparse mask!)
        let mut rng = Rng::new(401);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                if rng.next_usize(50) == 0 {
                    format!("exception_val_{:02}", rng.next_usize(16)).into_bytes()
                } else {
                    b"common_default_value".to_vec()
                }
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "sparse_enum_98pct_const",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        let mut rng = Rng::new(402);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(64);
                rng.fill_from(HEX, &mut v, 64);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "hex_sha256_64B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Zero-padded 16B hex ("00" + 14 random hex)
        let mut rng = Rng::new(403);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(16);
                v.extend_from_slice(b"00");
                rng.fill_from(HEX, &mut v, 14);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "hex_zero_padded_16B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Repeating "0123456789abcdef" rotated (H0 == 4.0, H1 == 2.0!)
        let pat = b"0123456789abcdef0123456789abcdef";
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|i| {
                let mut v = pat.to_vec();
                v.rotate_left(i % 16);
                v.extend_from_slice(&pat[..(i % 16)]);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "hex_repeating_0123",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // tok_A + tok_B from 100 random 16B hex tokens (8,192 distinct rows, H0=4.0, H1~4.0!)
        let mut rng = Rng::new(404);
        let pool: Vec<Vec<u8>> = (0..100)
            .map(|_| {
                let mut v = Vec::with_capacity(16);
                rng.fill_from(HEX, &mut v, 16);
                v
            })
            .collect();
        let rows: Vec<Vec<u8>> = (0..8_192)
            .map(|i| {
                let mut v = pool[i % 100].clone();
                v.extend_from_slice(&pool[(i / 100) % 100]);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "hex_token_pairs_32B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        let mut rng = Rng::new(405);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(16);
                rng.fill_from(DEC, &mut v, 16);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "base10_decimals_16B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // ULIDs (26B Crockford Base32)
        let mut rng = Rng::new(406);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(26);
                rng.fill_from(CROCKFORD32, &mut v, 26);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "ulids_base32_26B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Standard 24B Base64 UUID/MD5 ending in "=="
        let mut rng = Rng::new(407);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(24);
                rng.fill_from(BASE64, &mut v, 22);
                v.extend_from_slice(b"==");
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "base64_24B_eq_pad",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // English prose (~110 B/row, <= 64 distinct ASCII chars -> exposes Radix64 uncapped bigram bug!)
        const WORDS: &[&str] = &[
            "the",
            "columnar",
            "storage",
            "engine",
            "compresses",
            "analytical",
            "string",
            "pages",
            "with",
            "fast",
            "random",
            "access",
            "and",
            "portable",
            "vectorized",
            "decoding",
            "across",
            "modern",
            "warehouse",
            "formats",
            "including",
            "parquet",
            "vortex",
            "lance",
            "duckdb",
            "polars",
            "velox",
            "arrow",
            "without",
            "sacrificing",
            "memory",
            "safety",
            "or",
            "query",
            "pushdown",
            "performance",
            "under",
            "skewed",
            "null",
            "distributions",
        ];
        let mut rng = Rng::new(408);
        let rows: Vec<Vec<u8>> = (0..8_192)
            .map(|_| {
                let mut s = String::with_capacity(120);
                for w in 0..14 {
                    if w > 0 {
                        s.push(' ');
                    }
                    s.push_str(WORDS[rng.next_usize(WORDS.len())]);
                }
                s.push('.');
                s.into_bytes()
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "english_prose_110B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // CJK 3-byte UTF-8 phrases (exposes U12 2x under-credit!)
        const CJK: &[&str] = &[
            "数据库",
            "列式存储",
            "压缩算法",
            "查询优化",
            "向量化",
            "字符串",
            "高性能",
            "分析引擎",
            "随机访问",
            "内存安全",
            "分布式",
            "索引结构",
            "实时计算",
            "数据仓库",
            "文件系统",
            "并行处理",
            "编码格式",
            "统计信息",
            "缓存命中",
            "吞吐量",
        ];
        let mut rng = Rng::new(409);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut s = String::with_capacity(64);
                for _ in 0..6 {
                    s.push_str(CJK[rng.next_usize(CJK.len())]);
                }
                s.into_bytes()
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "cjk_utf8_phrases",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // 3,000-token random 16B binary vocabulary (concatenated pairs = 32B rows, 256 distinct bytes, U12 ~10x win!)
        let mut rng = Rng::new(410);
        let pool: Vec<Vec<u8>> = (0..3_000)
            .map(|_| {
                let mut v = Vec::with_capacity(16);
                for _ in 0..16 {
                    v.push((rng.next_u64() & 0xFF) as u8);
                }
                v
            })
            .collect();
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = pool[rng.next_usize(3_000)].clone();
                v.extend_from_slice(&pool[rng.next_usize(3_000)]);
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "binary_3k_vocab_32B",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Pure random 256-byte binary (1 MiB) — incompressible!
        let mut rng = Rng::new(411);
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|_| {
                let mut v = Vec::with_capacity(64);
                for _ in 0..64 {
                    v.push((rng.next_u64() & 0xFF) as u8);
                }
                v
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "4_entropy_types",
            name: "random_256B_binary_1MiB",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }

    // --- SWEEP 5: Adversarial Distributions ---
    cases.push(CaseSpec {
        sweep: "5_distributions",
        name: "sorted_urls_16k",
        config: def,
        col: Column::from_rows(&gen_urls(16_384, true, 501), None),
    });
    {
        // Periodic stride-64: row % 64 == 0 is long JSON, others are 12B codes
        let mut rng = Rng::new(502);
        let json = gen_json_logs(1, 503).pop().expect("1 row");
        let rows: Vec<Vec<u8>> = (0..16_384)
            .map(|i| {
                if i % 64 == 0 {
                    json.clone()
                } else {
                    let mut v = Vec::with_capacity(12);
                    rng.fill_from(HEX, &mut v, 12);
                    v
                }
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "5_distributions",
            name: "periodic_stride64",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Bimodal: 30% hot (4 values) + 70% unique URLs
        let hot = gen_low_card_enum(4, 4, 504);
        let uniq = gen_urls(16_384, false, 505);
        let mut rng = Rng::new(506);
        let rows: Vec<Vec<u8>> = uniq
            .into_iter()
            .map(|u| {
                if rng.next_usize(10) < 3 {
                    hot[rng.next_usize(4)].clone()
                } else {
                    u
                }
            })
            .collect();
        cases.push(CaseSpec {
            sweep: "5_distributions",
            name: "bimodal_30hot_70uniq",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Distribution shift: first half constant, second half unique URLs
        let mut rows = vec![b"first_half_constant_value_string".to_vec(); 8_192];
        rows.extend(gen_urls(8_192, false, 507));
        cases.push(CaseSpec {
            sweep: "5_distributions",
            name: "shift_half_const_uniq",
            config: def,
            col: Column::from_rows(&rows, None),
        });
    }
    {
        // Parquet-style no-whole-dict mode on low-card enum (tests with_whole_dictionary(false))
        cases.push(CaseSpec {
            sweep: "5_distributions",
            name: "enum32_no_whole_dict",
            config: def.with_whole_dictionary(false),
            col: Column::from_rows(&gen_low_card_enum(16_384, 32, 508), None),
        });
    }

    cases
}

pub(crate) fn run_stress_4d(args: &[String]) {
    let mut csv_path: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--csv" && i + 1 < args.len() {
            csv_path = Some(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }

    let cases = build_all_cases();
    let mut results = Vec::with_capacity(cases.len());

    let mut current_sweep = "";
    for spec in &cases {
        if spec.sweep != current_sweep {
            if !current_sweep.is_empty() {
                println!();
            }
            current_sweep = spec.sweep;
            println!("=== {current_sweep} ===");
            println!(
                "{:<26} {:>7} {:>5} {:>8} {:>8} {:>6} {:>9} {:>8} {:>8} {:>6}  mode",
                "case",
                "rows",
                "null%",
                "raw_kb",
                "cmp_kb",
                "ratio",
                "enc_us",
                "enc_MB/s",
                "dec_MB/s",
                "slack"
            );
            println!("{}", "-".repeat(118));
        }
        let r = measure_case(spec);
        println!(
            "{:<26} {:>7} {:>5.1} {:>8.1} {:>8.1} {:>6.2}x {:>8.0}us {:>8.1} {:>8.1} {:>5.2}x  {}",
            r.name,
            r.rows,
            r.null_pct,
            (r.raw_bytes as f64) / 1024.0,
            (r.comp_bytes as f64) / 1024.0,
            r.ratio,
            r.enc_us,
            r.enc_mbs,
            r.dec_mbs,
            r.slack,
            r.mode,
        );
        results.push(r);
    }

    if let Some(path) = csv_path {
        let mut f = File::create(path).expect("create csv output");
        writeln!(
            f,
            "sweep,case,rows,null_pct,raw_bytes,comp_bytes,ratio,enc_us,enc_mbs,dec_mbs,slack,mode"
        )
        .expect("write csv header");
        for r in &results {
            writeln!(
                f,
                "{},{},{},{:.3},{},{},{:.4},{:.2},{:.2},{:.2},{:.4},{}",
                r.sweep,
                r.name,
                r.rows,
                r.null_pct,
                r.raw_bytes,
                r.comp_bytes,
                r.ratio,
                r.enc_us,
                r.enc_mbs,
                r.dec_mbs,
                r.slack,
                r.mode,
            )
            .expect("write csv row");
        }
        println!("\nWrote baseline CSV to {path}");
    }
}
