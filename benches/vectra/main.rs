//! Benchmark harness for `VectraCodec` against official upstream C++ baselines
//! (`cwida/fsst`, `Hedi-Chehaidar/optfsst`, `gargiulofrancesco/onpair_cpp`) and Parquet/block
//! baselines across the 92-dataset real-world corpus and 8 synthetic regimes.

#[allow(dead_code, reason = "shared with tests/integration")]
mod baselines;
#[allow(dead_code, reason = "shared with tests/integration")]
mod corpus;
#[allow(dead_code, reason = "shared with tests/integration")]
mod parquet_codecs;
mod real92;

use std::hint::black_box;
use std::time::Instant;

use crate::corpus::{Regime, generate_column};
use fearless_simd::{Level, Simd, SimdBase, dispatch, u8x16};
use official_baselines::{OfficialFsst8, OfficialOnPair, flatten_rows};
use vectra::{
    AblationFlags, CodecConfig, Preset, SlaObjective, VectraBlock, VectraCodec, WarehouseProfiler,
};

fn main() {
    // `cargo bench` always appends `--bench`. Test runners (`cargo test --all-targets`, nextest)
    // run bench targets without it, expecting a libtest binary: report no tests and exit.
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let Some(bench_flag) = args.iter().position(|a| a == "--bench") else {
        return;
    };
    args.remove(bench_flag);
    let mode = args.first().map_or("official_synth", String::as_str);
    match mode {
        "official_synth" => real92::run_official_synth(),
        "real92" => real92::run_real92(&args[1..]),
        "queries" => run_queries(),
        "presets" => run_presets(),
        "ablation" => run_ablation(),
        "all" => {
            real92::run_official_synth();
            println!();
            run_queries();
            println!();
            run_presets();
            println!();
            run_ablation();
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
    eprintln!(
        "Usage: cargo bench --bench vectra -- <mode> [options]\n\n\
         Modes:\n  \
         official_synth                  8 synthetic regimes vs official C++ & Parquet baselines (default)\n  \
         real92 [--full] [--csv <path>] [--filter <substr>]\n                                  \
         92 real-world string columns vs official C++ & Parquet baselines\n  \
         queries                         Compressed-domain queries vs official C++ FSST-8 & OnPair16\n  \
         presets                         Named presets & WarehouseProfiler + SeedDictionary @ 64 KB pages\n  \
         ablation                        Mechanism ablation study (anchors, radix, ILP4, wide phrases, queries)\n  \
         all                             Run official_synth, queries, presets, and ablation"
    );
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

    let (chunks64, rem) = bytes.as_chunks::<64>();
    for chunk in chunks64 {
        let v0 = u8x16::from_slice(simd, &chunk[0..16]);
        let v1 = u8x16::from_slice(simd, &chunk[16..32]);
        let v2 = u8x16::from_slice(simd, &chunk[32..48]);
        let v3 = u8x16::from_slice(simd, &chunk[48..64]);
        acc0 += v0;
        acc1 += v1;
        acc2 += v2;
        acc3 += v3;
    }

    let (chunks16, tail) = rem.as_chunks::<16>();
    for chunk in chunks16 {
        let v = u8x16::from_slice(simd, chunk);
        acc0 += v;
    }

    let combined = acc0 + acc1 + acc2 + acc3;
    let arr: [u8; 16] = *combined;
    let mut out = u64::from_le_bytes([
        arr[0], arr[1], arr[2], arr[3], arr[4], arr[5], arr[6], arr[7],
    ]) ^ u64::from_le_bytes([
        arr[8], arr[9], arr[10], arr[11], arr[12], arr[13], arr[14], arr[15],
    ]);
    for &b in tail {
        out = out
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(u64::from(b));
    }
    out
}

fn pick_query_probes(regime: Regime, rows: &[&[u8]]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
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

fn run_queries() {
    println!(
        "=== Compressed-Domain Query Execution (Effective GB/s vs Official C++ Baselines) ==="
    );
    println!(
        "| Regime | Off-FSST8 (Dec+Scan) | Off-OnPair16 (Contains) | Vectra `eq` | Vectra `starts_with` | Vectra `lt` | Vectra `contains` |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    let codec_def = VectraCodec::default();
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut bm = Vec::with_capacity(16_384);
    let mut cs = 0u64;

    for regime in Regime::ALL {
        let col = generate_column(regime, 4 * 1024 * 1024);
        let blocks = col.slice_blocks(1024 * 1024);
        let raw_bytes = col.raw_bytes();
        let (eq_n, pref_n, lt_b, cont_n) = pick_query_probes(regime, &blocks[0]);

        let flat_blocks: Vec<_> = blocks.iter().map(|b| flatten_rows(b)).collect();
        let fsst_blks: Vec<_> = flat_blocks
            .iter()
            .map(|(flat, offs, max_len)| OfficialFsst8::encode_flat(flat, offs, *max_len, false))
            .collect();
        let onp_blks: Vec<_> = flat_blocks
            .iter()
            .map(|(flat, offs, max_len)| OfficialOnPair::encode_flat(flat, offs, *max_len, 16))
            .collect();
        let vec_blks: Vec<_> = blocks.iter().map(|b| codec_def.encode(b)).collect();

        // Official C++ FSST-8 decode + substring scan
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

        // Official C++ OnPair16 native contains
        let mut it = 0usize;
        let t = Instant::now();
        while it < 3 || t.elapsed().as_secs_f64() < 0.04 {
            for b in &onp_blks {
                cs ^= b.contains_count(&cont_n) as u64;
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
    black_box(cs);
}

fn run_presets() {
    println!("=== Presets & WarehouseProfiler + SeedDictionary (@ 64 KB pages) ===");
    println!("| Regime | Profile | Prof us | CF@64K (w/ seed amort.) | Enc MB/s | Dec+RB GB/s |");
    println!("|---|---|---:|---:|---:|---:|");

    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut cs = 0u64;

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

        for (label, cfg) in [
            (
                "Preset::FastestDecode",
                CodecConfig::from(Preset::FastestDecode),
            ),
            ("Preset::BalancedDefault", CodecConfig::default()),
            ("Preset::HighRatio", CodecConfig::from(Preset::HighRatio)),
            (
                "Preset::FastestIngest",
                CodecConfig::from(Preset::FastestIngest),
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
                    cs ^= simd_checksum(&out);
                }
                it += 1;
            }
            let rb = (raw_bytes as f64 * it as f64) / t_rb.elapsed().as_secs_f64() / 1e9;
            println!(
                "| {} | {} | 0 | {:.2}x | {:.1} | {:.2} |",
                regime.name(),
                label,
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
                .map_or(0, vectra::SeedDictionary::wire_bytes);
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
                    cs ^= simd_checksum(&out);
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
    black_box(cs);
}

fn run_ablation() {
    println!("=== Ablation Study (Disabling Each Core Mechanism One-by-One) ===");
    println!(
        "| Variant | LowCard CF/RB | SortedUrl CF/RB | NaturalText CF/RB | Uuids CF/RB | UnsortedUrl `contains` GB/s |"
    );
    println!("|---|---|---|---|---|---:|");

    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut offsets = Vec::with_capacity(262_144);
    let mut bm = Vec::with_capacity(16_384);
    let mut cs = 0u64;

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
                    cs ^= simd_checksum(&out);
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
