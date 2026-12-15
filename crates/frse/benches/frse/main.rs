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
mod oracle;
mod parquet_codecs;
mod queries;
mod real;
mod selectivity;
mod stress_4d;

use fearless_simd::{Level, Simd, dispatch, prelude::*, u8x16};
use frse::CodecConfig;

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
        "queries" => queries::run_queries(),
        "configs" => queries::run_configs(),
        "apis" => apis::run_apis(&args[1..]),
        "selectivity" => selectivity::run_selectivity(&args[1..]),
        "stress_4d" => stress_4d::run_stress_4d(&args[1..]),
        "oracle" => oracle::run_oracle(&args[1..]),
        "shared_dict" => oracle::run_shared_dict(&args[1..]),
        "all" => {
            real::run_official_synth();
            println!();
            queries::run_queries();
            println!();
            selectivity::run_selectivity(&[]);
            println!();
            queries::run_configs();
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
        "       [--train-rounds N] [--checksum] [--queries] [--csv <path>]\n",
        "       [--no-whole-dict] [--no-prefix] [--no-radix] (requires --features ablation)\n",
        "                          Canonical real-world corpus (Parquet dev/heldout or real92)\n",
        "  queries                 Compressed-domain queries vs official C++ FSST-8 & OnPair16\n",
        "  selectivity [--block-kb N]\n",
        "                          Predicate-pushdown selectivity sweep (0.1%..100%) vs Dec+Scan\n",
        "  configs                 CodecConfig sweep @ 64 KB pages\n",
        "  apis [--block-kb N]     Scalar row APIs, filters, filter_in by needle count\n",
        "  stress_4d [--csv path]  4D adversarial stress matrix (size, length, nulls, entropy, skew)\n",
        "  oracle [--split dev|real92] [--block-kb N]\n",
        "                          Planner vs Oracle regret, granular ablation & worst-20 error analysis\n",
        "  shared_dict [--split dev|real92] [--block-kb N]\n",
        "                          Cross-page FrseSharedDict vs self-contained FRSE, Zstd-CDict & baselines\n",
        "  all                     Run official_synth, queries, selectivity, configs, and apis"
    ));
}

/// Parse `--block-kb <N>` from `args`, defaulting to `default_kb`.
#[must_use]
pub(crate) fn parse_block_kb(args: &[String], default_kb: usize) -> usize {
    let kb = args
        .windows(2)
        .find(|pair| pair[0] == "--block-kb")
        .map_or(default_kb, |pair| {
            pair[1]
                .parse()
                .unwrap_or_else(|err| panic!("--block-kb takes a number: {err}"))
        });
    assert!(kb > 0, "--block-kb must be > 0");
    kb
}

/// Build a sweep [`CodecConfig`] from values known to be in range.
#[cfg(feature = "ablation")]
pub(crate) fn sweep_config(symbols_max: u16, train_rounds: u8) -> CodecConfig {
    CodecConfig::default()
        .with_symbols_max(symbols_max)
        .and_then(|config| config.with_train_rounds(train_rounds))
        .unwrap_or_else(|err| panic!("bench config out of range: {err}"))
}

#[cfg(not(feature = "ablation"))]
pub(crate) fn sweep_config(symbols_max: u16, train_rounds: u8) -> CodecConfig {
    let level = if symbols_max <= 256 {
        frse::CompressionLevel::Fast
    } else if train_rounds >= 5 {
        frse::CompressionLevel::Best
    } else {
        frse::CompressionLevel::Balanced
    };
    CodecConfig::default().with_compression_level(level)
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

/// Portable `fearless_simd` two-byte SIMD substring matcher (first + last byte 16-lane prefilter)
/// so `Dec+Scan` baselines match SIMD `memchr::memmem` throughput instead of a naive scalar loop.
#[must_use]
pub(crate) fn simd_contains(haystack: &[u8], needle: &[u8]) -> bool {
    let n = needle.len();
    if n == 0 {
        return true;
    }
    if haystack.len() < n {
        return false;
    }
    dispatch!(Level::new(), simd => simd_contains_impl(simd, haystack, needle))
}

#[inline(always)]
fn simd_contains_impl<S: Simd>(simd: S, haystack: &[u8], needle: &[u8]) -> bool {
    let n = needle.len();
    let first = needle[0];
    let last_off = n - 1;
    let last = needle[last_off];
    let v_first = u8x16::splat(simd, first);
    let v_last = u8x16::splat(simd, last);
    let limit = haystack.len() - n;
    let mut pos = 0usize;

    if n == 1 {
        while pos + 16 <= haystack.len() {
            let chunk = u8x16::from_slice(simd, &haystack[pos..pos + 16]);
            if (chunk.simd_eq(v_first).to_bitmask() & 0xFFFF) != 0 {
                return true;
            }
            pos += 16;
        }
        return haystack[pos..].contains(&first);
    }

    while pos + 16 + last_off <= haystack.len() {
        let head = u8x16::from_slice(simd, &haystack[pos..pos + 16]);
        let tail = u8x16::from_slice(simd, &haystack[pos + last_off..pos + last_off + 16]);
        let mut mask = (head.simd_eq(v_first) & tail.simd_eq(v_last)).to_bitmask() & 0xFFFF;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            if &haystack[pos + lane..pos + lane + n] == needle {
                return true;
            }
            mask &= mask - 1;
        }
        pos += 16;
    }
    while pos <= limit {
        if haystack[pos] == first
            && haystack[pos + last_off] == last
            && &haystack[pos..pos + n] == needle
        {
            return true;
        }
        pos += 1;
    }
    false
}
