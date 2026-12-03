use crate::corpus::{Regime, generate_column};
use frse::{
    AnchorMode, CodecConfig, CodecError, FrseBlock, FrseCodec, ReadOptions, ResidualMode,
    SeedDictionary, SymWidth,
};

fn test_configs() -> [CodecConfig; 3] {
    [
        crate::test_config(256, 2),
        crate::test_config(1024, 3),
        crate::test_config(4096, 4),
    ]
}

pub(crate) fn verify_block_roundtrip_and_queries(
    blk: &FrseBlock,
    rows: &[&[u8]],
    seed: Option<&SeedDictionary>,
) {
    // 1. Exact wire roundtrip & honest byte accounting.
    let wire = blk.to_bytes();
    assert_eq!(
        blk.compressed_bytes(),
        wire.len(),
        "compressed_bytes must equal to_bytes().len()"
    );
    let Ok(decoded_blk) =
        FrseBlock::from_bytes(&wire, &ReadOptions::new().with_optional_seed(seed))
    else {
        panic!("wire deserialization must succeed");
    };
    assert_eq!(decoded_blk.num_rows(), rows.len());
    assert_eq!(decoded_blk.is_empty(), rows.is_empty());
    assert_eq!(decoded_blk.total_raw_bytes(), blk.total_raw_bytes());
    assert_eq!(decoded_blk.anchor_mode(), blk.anchor_mode());
    assert_eq!(decoded_blk.residual_mode(), blk.residual_mode());
    assert_eq!(
        decoded_blk.radix_exception_count(),
        blk.radix_exception_count()
    );

    // 2. Sequential decode_all exactness on both original & wire-deserialized blocks.
    let mut out = Vec::new();
    let mut offs = Vec::new();
    blk.decode_all(&mut out, &mut offs);
    assert_eq!(offs.len(), rows.len() + 1);
    for (i, &expected) in rows.iter().enumerate() {
        let actual = &out[offs[i] as usize..offs[i + 1] as usize];
        assert_eq!(actual, expected, "decode_all mismatch at row {i}");
    }

    let mut out2 = Vec::new();
    let mut offs2 = Vec::new();
    decoded_blk.decode_all(&mut out2, &mut offs2);
    assert_eq!(out, out2, "wire-deserialized decode_all mismatch");
    assert_eq!(offs, offs2, "wire-deserialized offsets mismatch");

    verify_reads_and_queries(blk, rows);
    verify_reads_and_queries(&decoded_blk, rows);
}

fn verify_reads_and_queries(blk: &FrseBlock, rows: &[&[u8]]) {
    // 3. O(1) decode_row & byte_len on sampled/all rows.
    let step = (rows.len() / 200).max(1);
    let mut row_buf = Vec::new();
    for i in (0..rows.len()).step_by(step) {
        assert_eq!(
            blk.byte_len(i).unwrap(),
            rows[i].len(),
            "byte_len mismatch at row {i}"
        );
        blk.decode_row(i, &mut row_buf).unwrap();
        assert_eq!(
            row_buf.as_slice(),
            rows[i],
            "decode_row mismatch at row {i}"
        );
    }

    if rows.is_empty() {
        return;
    }

    // 4. Compressed-domain query verification against ground truth.
    let mut needles: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"a".to_vec(),
        b"-".to_vec(),
        b"https://".to_vec(),
        b"\"status\"".to_vec(),
        b"zzzz_never_present_999".to_vec(),
        vec![0u8],
        vec![0xFFu8],
    ];
    for &idx in &[0, rows.len() / 3, rows.len() / 2, rows.len() - 1] {
        let r = rows[idx];
        needles.push(r.to_vec());
        if r.len() >= 3 {
            // 2-byte needles at even and odd offsets (odd ones straddle packed nibble pairs).
            needles.push(r[..2].to_vec());
            needles.push(r[1..3].to_vec());
        }
        if r.len() >= 4 {
            needles.push(r[..4].to_vec());
            needles.push(r[r.len() - 4..].to_vec());
        }
        if r.len() >= 12 {
            let mid = r.len() / 2;
            needles.push(r[mid - 3..mid + 4].to_vec());
        }
        if r.len() >= 24 {
            needles.push(r[..20].to_vec());
            needles.push(r[6..16].to_vec());
        }
    }

    let mut bm = Vec::new();
    for needle in &needles {
        blk.filter_eq(needle, None, &mut bm);
        for (i, &r) in rows.iter().enumerate() {
            let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
            let want = r == needle.as_slice();
            assert_eq!(
                got,
                want,
                "filter_eq mismatch at row {i} for needle len={}",
                needle.len()
            );
        }

        blk.filter_starts_with(needle, None, &mut bm);
        for (i, &r) in rows.iter().enumerate() {
            let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
            let want = r.starts_with(needle);
            assert_eq!(got, want, "filter_starts_with mismatch at row {i}");
        }

        blk.filter_lt(needle, None, &mut bm);
        for (i, &r) in rows.iter().enumerate() {
            let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
            let want = r < needle.as_slice();
            assert_eq!(got, want, "filter_lt mismatch at row {i}");
        }

        blk.filter_contains(needle, None, &mut bm);
        for (i, &r) in rows.iter().enumerate() {
            let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
            let want = if needle.is_empty() {
                true
            } else {
                r.windows(needle.len()).any(|w| w == needle.as_slice())
            };
            assert_eq!(
                got,
                want,
                "filter_contains mismatch at row {i} (row_len={}, needle={:?})",
                r.len(),
                String::from_utf8_lossy(needle)
            );
        }
    }

    // 5. Pairwise row_eq, hash_row, cmp_rows, gt, contains.
    for i in (0..rows.len()).step_by((rows.len() / 40).max(1)) {
        let j = (i * 7 + 3) % rows.len();
        assert_eq!(
            blk.row_eq(i, j).unwrap(),
            rows[i] == rows[j],
            "row_eq({i}, {j})"
        );
        assert_eq!(
            blk.cmp_rows(i, j).unwrap(),
            Some(rows[i].cmp(rows[j])),
            "cmp_rows({i}, {j})"
        );
        assert_eq!(
            blk.gt(i, rows[j]).unwrap(),
            rows[i] > rows[j],
            "gt({i}, rows[{j}])"
        );
        assert_eq!(
            blk.contains(i, rows[j]).unwrap(),
            rows[j].is_empty() || rows[i].windows(rows[j].len()).any(|w| w == rows[j]),
            "contains({i}, rows[{j}])"
        );
        if rows[i] == rows[j] {
            assert_eq!(
                blk.hash_row(i).unwrap(),
                blk.hash_row(j).unwrap(),
                "hash_row consistency"
            );
        }
    }
}

#[test]
fn edge_cases_and_adversarial_inputs() {
    let codec = FrseCodec::default();

    // 1. Empty block.
    let empty: Vec<&[u8]> = Vec::new();
    verify_block_roundtrip_and_queries(&codec.encode(&empty).unwrap(), &empty, None);

    // 2. Single empty row & many empty rows.
    let empties: Vec<&[u8]> = vec![b""; 100];
    verify_block_roundtrip_and_queries(&codec.encode(&empties).unwrap(), &empties, None);

    // 3. 1-byte rows covering all 256 byte values including 0x00 and 0xFF.
    let all_single_bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let refs: Vec<&[u8]> = all_single_bytes.iter().map(Vec::as_slice).collect();
    verify_block_roundtrip_and_queries(&codec.encode(&refs).unwrap(), &refs, None);

    // 4. 64 KB single blob + all-0x00 + all-0xFF + UTF-8 emoji/CJK boundaries.
    let blob64k = vec![0xA5u8; 65_536];
    let zeros = vec![0u8; 4096];
    let ones = vec![0xFFu8; 4096];
    let utf8_mix = "🚀🔥🦀日本語テストالعربية🎉".repeat(40).into_bytes();
    let mut mixed_storage: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0],
        vec![0xFF],
        b"a".to_vec(),
        blob64k,
        zeros,
        ones,
        utf8_mix,
    ];
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    for k in 0..100 {
        let len = (k * 17) % 301;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            v.push((state >> 56) as u8);
        }
        mixed_storage.push(v);
    }
    let mixed_refs: Vec<&[u8]> = mixed_storage.iter().map(Vec::as_slice).collect();
    for cfg in test_configs() {
        let c = FrseCodec::with_config(cfg);
        verify_block_roundtrip_and_queries(&c.encode(&mixed_refs).unwrap(), &mixed_refs, None);
    }
}

#[test]
fn all_8_regimes_all_configs_and_queries() {
    for regime in Regime::ALL {
        let col = generate_column(regime, 128 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(1500)];

        for cfg in test_configs() {
            let codec = FrseCodec::with_config(cfg);
            let blk = codec.encode(slice).unwrap();
            verify_block_roundtrip_and_queries(&blk, slice, None);
        }
    }
}

#[test]
fn seed_dictionary_train_wire_and_roundtrip() {
    for regime in Regime::ALL {
        let col = generate_column(regime, 256 * 1024);
        let rows = col.rows();
        let sample = &rows[..rows.len().min(1000)];
        let page = &rows[rows.len() / 2..(rows.len() / 2 + 500).min(rows.len())];

        for cfg in test_configs() {
            let seed = SeedDictionary::train(sample, &cfg);
            let seed_wire = seed.to_bytes();
            assert_eq!(seed.compressed_bytes(), seed_wire.len());
            let Ok(seed_rt) = SeedDictionary::from_bytes(&seed_wire) else {
                panic!("seed dictionary wire roundtrip must succeed");
            };
            assert_eq!(seed_rt.fingerprint(), seed.fingerprint());
            assert_eq!(seed_rt.sym_count(), seed.sym_count());
            assert_eq!(seed_rt.sym_width(), seed.sym_width());

            let codec = FrseCodec::with_config(cfg);
            let blk = codec.encode_with_seed(page, &seed).unwrap();
            verify_block_roundtrip_and_queries(&blk, page, Some(&seed_rt));
        }
    }
}

/// Unsorted long shared prefixes (e.g. cloud ARNs, multi-tenant URLs) trigger `PrefixDict`
/// with 1B/row framing, exact compressed-domain queries, and clean composition with `Radix64`
/// or `Nibble16` or `Sym` residuals.
#[test]
fn prefix_dict_and_radix64_workloads_roundtrip_and_queries() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state
    };
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    // 1. High-entropy Base64url token column -> Direct + Radix64 (~1.33x).
    let b64_storage: Vec<Vec<u8>> = (0..600)
        .map(|i| {
            let len = 24 + (i % 19);
            (0..len)
                .map(|_| B64[((next_u64() >> 58) & 63) as usize])
                .collect()
        })
        .collect();
    let b64_refs: Vec<&[u8]> = b64_storage.iter().map(Vec::as_slice).collect();
    let blk_r64 = FrseCodec::default().encode(&b64_refs).unwrap();
    assert_eq!(blk_r64.anchor_mode(), AnchorMode::Direct);
    assert_eq!(blk_r64.residual_mode(), ResidualMode::Radix64);
    verify_block_roundtrip_and_queries(&blk_r64, &b64_refs, None);

    // 2. Unsorted multi-tenant ARN/URL column -> PrefixDict + Radix64 / Sym.
    let prefixes = [
        "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
        "https://cdn.global-storage.example.com/v2/blobs/immutable/",
        "gs://ml-training-artifacts-europe-west4/checkpoints/run-",
        "s3://telemetry-lakehouse-ap-northeast-1/parquet/shard-",
    ];
    let pdict_r64_storage: Vec<Vec<u8>> = (0..600)
        .map(|i| {
            let p = if i % 13 == 0 {
                "outlier-short-"
            } else {
                prefixes[(i * 7 + 1) % prefixes.len()]
            };
            let mut row = p.as_bytes().to_vec();
            for _ in 0..24 {
                row.push(B64[((next_u64() >> 58) & 63) as usize]);
            }
            row
        })
        .collect();
    let pdict_r64_refs: Vec<&[u8]> = pdict_r64_storage.iter().map(Vec::as_slice).collect();
    let blk_pd = FrseCodec::default().encode(&pdict_r64_refs).unwrap();
    assert_eq!(blk_pd.anchor_mode(), AnchorMode::PrefixDict);
    verify_block_roundtrip_and_queries(&blk_pd, &pdict_r64_refs, None);

    // 3. Unsorted long prefixes + natural-text suffixes -> PrefixDict + Sym.
    let pdict_sym_storage: Vec<Vec<u8>> = (0..600)
        .map(|i| {
            let p = prefixes[(i * 5 + 3) % prefixes.len()];
            format!(
                "{p}region=us-west/service=billing/partition={}/file_{i:06}.parquet",
                i % 37
            )
            .into_bytes()
        })
        .collect();
    let pdict_sym_refs: Vec<&[u8]> = pdict_sym_storage.iter().map(Vec::as_slice).collect();
    let blk_pd_sym = FrseCodec::default().encode(&pdict_sym_refs).unwrap();
    assert_eq!(blk_pd_sym.anchor_mode(), AnchorMode::PrefixDict);
    assert_eq!(blk_pd_sym.residual_mode(), ResidualMode::Sym);
    verify_block_roundtrip_and_queries(&blk_pd_sym, &pdict_sym_refs, None);
}

/// PFOR-style sparse exception sidecar: dirty sentinel/malformed rows (`"N/A"`, `"ERR"`, `"null"`,
/// `""`, UTF-8, wrong delimiter) must NOT poison `SkeletonNibble16`, `Nibble16`, or `Radix64`
/// blocks, and all sequential, random-access, and compressed-domain queries must match ground truth
/// across both normal and exception rows (including equal-length distinct exceptions).
#[test]
fn dirty_radix_pfor_exceptions_roundtrip_and_queries() {
    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state
    };
    let mut next_hex = |n: usize| -> String {
        (0..n)
            .map(|_| char::from(b"0123456789abcdef"[(next_u64() >> 60) as usize]))
            .collect()
    };
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    let assert_exception_queries = |blk: &FrseBlock, rows: &[&[u8]], ex_indices: &[usize]| {
        verify_block_roundtrip_and_queries(blk, rows, None);

        // Explicitly verify exception-specific needles (including equal-length distinct exceptions
        // like "N/A" vs "ERR", empty string "", and sentinel prefixes/substrings).
        let extra_needles: &[&[u8]] = &[
            b"",
            b"N/A",
            b"ERR",
            b"null",
            b"N/",
            b"ER",
            b"/A",
            b"ul",
            b"!",
            b"bad_delimiter",
            "🚀".as_bytes(),
        ];
        let mut bm = Vec::new();
        for &needle in extra_needles {
            blk.filter_eq(needle, None, &mut bm);
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(((bm[i >> 6] >> (i & 63)) & 1) != 0, r == needle);
            }
            blk.filter_starts_with(needle, None, &mut bm);
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(((bm[i >> 6] >> (i & 63)) & 1) != 0, r.starts_with(needle));
            }
            blk.filter_lt(needle, None, &mut bm);
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(((bm[i >> 6] >> (i & 63)) & 1) != 0, r < needle);
            }
            blk.filter_contains(needle, None, &mut bm);
            for (i, &r) in rows.iter().enumerate() {
                let want = needle.is_empty() || r.windows(needle.len()).any(|w| w == needle);
                assert_eq!(((bm[i >> 6] >> (i & 63)) & 1) != 0, want);
            }
        }

        // Pairwise row_eq / cmp_rows / hash_row across all exception pairs and exception-vs-normal.
        let mut row_buf = Vec::new();
        for &i in ex_indices {
            blk.decode_row(i, &mut row_buf).unwrap();
            assert_eq!(row_buf.as_slice(), rows[i]);
            for &j in ex_indices {
                assert_eq!(
                    blk.row_eq(i, j).unwrap(),
                    rows[i] == rows[j],
                    "ex row_eq({i},{j})"
                );
                assert_eq!(blk.cmp_rows(i, j).unwrap(), Some(rows[i].cmp(rows[j])));
                if rows[i] == rows[j] {
                    assert_eq!(blk.hash_row(i).unwrap(), blk.hash_row(j).unwrap());
                }
            }
            let normal = if i == 0 { 1 } else { 0 };
            assert_eq!(blk.row_eq(i, normal).unwrap(), rows[i] == rows[normal]);
            assert_eq!(
                blk.cmp_rows(i, normal).unwrap(),
                Some(rows[i].cmp(rows[normal]))
            );
        }
    };

    // 1. Dirty UUIDs (SkeletonNibble16 + PFOR exceptions: "N/A", "ERR", "null", "", wrong delim).
    let mut uuid_ex = Vec::new();
    let uuid_storage: Vec<Vec<u8>> = (0..640)
        .map(|i| match i {
            7 | 311 => {
                uuid_ex.push(i);
                b"N/A".to_vec()
            }
            19 | 503 => {
                uuid_ex.push(i);
                b"ERR".to_vec()
            }
            88 => {
                uuid_ex.push(i);
                b"null".to_vec()
            }
            144 => {
                uuid_ex.push(i);
                Vec::new()
            }
            275 => {
                uuid_ex.push(i);
                b"00000000_0000_0000_0000_000000000000".to_vec()
            }
            _ => format!(
                "{}-{}-{}-{}-{}",
                next_hex(8),
                next_hex(4),
                next_hex(4),
                next_hex(4),
                next_hex(12)
            )
            .into_bytes(),
        })
        .collect();
    let uuid_refs: Vec<&[u8]> = uuid_storage.iter().map(Vec::as_slice).collect();
    let blk_skel = FrseCodec::default().encode(&uuid_refs).unwrap();
    assert_eq!(blk_skel.anchor_mode(), AnchorMode::Direct);
    assert_eq!(blk_skel.residual_mode(), ResidualMode::SkeletonNibble16);
    assert_eq!(blk_skel.radix_exception_count(), uuid_ex.len());
    assert_exception_queries(&blk_skel, &uuid_refs, &uuid_ex);

    // 2. Dirty variable-length hex (Nibble16 + PFOR exceptions including "N/A" & "ERR").
    let mut hex_ex = Vec::new();
    let hex_storage: Vec<Vec<u8>> = (0..640)
        .map(|i| match i {
            5 | 400 => {
                hex_ex.push(i);
                b"N/A".to_vec()
            }
            64 => {
                hex_ex.push(i);
                b"ERR".to_vec()
            }
            199 => {
                hex_ex.push(i);
                b"null".to_vec()
            }
            512 => {
                hex_ex.push(i);
                "🚀bad_delimiter!".as_bytes().to_vec()
            }
            _ => next_hex(24 + (i % 17)).into_bytes(),
        })
        .collect();
    let hex_refs: Vec<&[u8]> = hex_storage.iter().map(Vec::as_slice).collect();
    let blk_nib = FrseCodec::default().encode(&hex_refs).unwrap();
    assert_eq!(blk_nib.anchor_mode(), AnchorMode::Direct);
    assert_eq!(blk_nib.residual_mode(), ResidualMode::Nibble16);
    assert_eq!(blk_nib.radix_exception_count(), hex_ex.len());
    assert_exception_queries(&blk_nib, &hex_refs, &hex_ex);

    // 3. Dirty Base64url tokens (Radix64 + PFOR exceptions with out-of-alphabet punctuation/UTF-8).
    let mut r64_ex = Vec::new();
    let r64_storage: Vec<Vec<u8>> = (0..640)
        .map(|i| match i {
            11 | 333 => {
                r64_ex.push(i);
                b"N/A!".to_vec()
            }
            128 => {
                r64_ex.push(i);
                b"<redacted>".to_vec()
            }
            444 => {
                r64_ex.push(i);
                "🚀!".as_bytes().to_vec()
            }
            _ => (0..28 + (i % 13))
                .map(|_| B64[((next_u64() >> 58) & 63) as usize])
                .collect(),
        })
        .collect();
    let r64_refs: Vec<&[u8]> = r64_storage.iter().map(Vec::as_slice).collect();
    let blk_r64 = FrseCodec::default().encode(&r64_refs).unwrap();
    assert_eq!(blk_r64.anchor_mode(), AnchorMode::Direct);
    assert_eq!(blk_r64.residual_mode(), ResidualMode::Radix64);
    assert_eq!(blk_r64.radix_exception_count(), r64_ex.len());
    assert_exception_queries(&blk_r64, &r64_refs, &r64_ex);
}

/// Regression test: passing a `SeedDictionary` to a `Stride8Prefix` or `PrefixDict` block whose
/// residuals are purely Radix/Raw (zero `Sym` usage) must NOT set `uses_external_seed = true`
/// when the seed is not needed by either anchor compression or residuals.
#[test]
fn prefix_mode_with_unused_external_seed_roundtrip() {
    let train_data: Vec<Vec<u8>> = (0..200)
        .map(|i| format!("https://example.com/resource/item/{i:08x}/detail?v=1").into_bytes())
        .collect();
    let train_refs: Vec<&[u8]> = train_data.iter().map(Vec::as_slice).collect();
    let cfg = CodecConfig::default();
    let seed = SeedDictionary::train(&train_refs, &cfg);
    let codec = FrseCodec::with_config(cfg);

    // Constant-prefix hex residuals -> PrefixDict + Nibble16 (zero Sym residuals).
    let pdict_rows: Vec<Vec<u8>> = (0..256u32)
        .map(|i| {
            format!(
                "https://cdn.example.org/objects/sha256/{:016x}{:016x}",
                u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u64::from(i ^ 0x55AA).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            )
            .into_bytes()
        })
        .collect();
    let pdict_refs: Vec<&[u8]> = pdict_rows.iter().map(Vec::as_slice).collect();
    let blk_pd = codec.encode_with_seed(&pdict_refs, &seed).unwrap();
    assert_eq!(blk_pd.anchor_mode(), AnchorMode::PrefixDict);
    verify_block_roundtrip_and_queries(&blk_pd, &pdict_refs, Some(&seed));

    // Per-8-row varying sorted prefix (varies at byte 9 so PrefixDict cannot capture it)
    // + pure hex residuals -> Stride8Prefix + Nibble16.
    let stride8_rows: Vec<Vec<u8>> = (0..512u32)
        .map(|i| {
            format!(
                "https://b{:04}.cdn.example.org/objects/sha256/{:016x}{:016x}",
                i / 8,
                u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u64::from(i ^ 0x55AA).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            )
            .into_bytes()
        })
        .collect();
    let stride8_refs: Vec<&[u8]> = stride8_rows.iter().map(Vec::as_slice).collect();
    let blk_s8 = codec.encode_with_seed(&stride8_refs, &seed).unwrap();
    assert_eq!(blk_s8.anchor_mode(), AnchorMode::Stride8Prefix);
    verify_block_roundtrip_and_queries(&blk_s8, &stride8_refs, Some(&seed));
}

/// Regression: 2-byte `filter_contains` needles that start at an odd character offset straddle
/// two packed nibble bytes in `Nibble16` / `SkeletonNibble16` rows and must still match.
#[test]
fn filter_contains_two_byte_needles_on_nibble_packed_rows() {
    let mut state = 0x0123_4567_89AB_CDEFu64;
    let mut next_hex = |n: usize| -> String {
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                char::from(b"0123456789abcdef"[(state >> 60) as usize])
            })
            .collect()
    };
    let hex32: Vec<Vec<u8>> = (0..128).map(|_| next_hex(32).into_bytes()).collect();
    let uuids: Vec<Vec<u8>> = (0..128)
        .map(|_| {
            format!(
                "{}-{}-{}-{}-{}",
                next_hex(8),
                next_hex(4),
                next_hex(4),
                next_hex(4),
                next_hex(12)
            )
            .into_bytes()
        })
        .collect();

    for storage in [hex32, uuids] {
        let rows: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = FrseCodec::default().encode(&rows).unwrap();
        let mut bm = Vec::new();
        for a in b"0123456789abcdef" {
            for b in b"0123456789abcdef" {
                let needle = [*a, *b];
                blk.filter_contains(&needle, None, &mut bm);
                for (i, r) in rows.iter().enumerate() {
                    let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
                    let want = r.windows(2).any(|w| w == needle);
                    assert_eq!(
                        got,
                        want,
                        "filter_contains({:?}) mismatch on row {i} ({:?})",
                        String::from_utf8_lossy(&needle),
                        String::from_utf8_lossy(r)
                    );
                }
            }
        }
    }
}

/// Every sequential decode strategy is chosen by row-count thresholds (`>= 16`, `>= 32`,
/// quarter boundaries rounded to multiples of 8, `>= 8` mini-block groups); sweep across them so
/// each strategy and its fallback agree with `decode_row` and the source rows.
#[test]
fn decode_strategies_agree_across_row_count_thresholds() {
    let cases = [
        (Regime::LowCardEnums, AnchorMode::WholeDict),
        (Regime::SortedUrls, AnchorMode::Stride8Prefix),
        (Regime::UuidsHashes, AnchorMode::Direct),
        (Regime::NaturalText, AnchorMode::Direct),
    ];
    let counts = (0..=72).chain([127, 128, 129, 255, 256, 511, 512, 513, 520]);
    for (regime, expected_mode) in cases {
        let col = generate_column(regime, 256 * 1024);
        let rows = col.rows();
        let mut saw_expected_mode = false;
        for n in counts.clone() {
            let slice = &rows[..n.min(rows.len())];
            let blk = FrseCodec::default().encode(slice).unwrap();
            saw_expected_mode |= blk.anchor_mode() == expected_mode;
            let mut out = Vec::new();
            let mut offs = Vec::new();
            blk.decode_all(&mut out, &mut offs);
            let mut row_buf = Vec::new();
            for (i, &want) in slice.iter().enumerate() {
                let got = &out[offs[i] as usize..offs[i + 1] as usize];
                assert_eq!(got, want, "{regime:?} n={n} row {i}");
                blk.decode_row(i, &mut row_buf).unwrap();
                assert_eq!(row_buf.as_slice(), want, "{regime:?} n={n} decode_row {i}");
            }
        }
        assert!(
            saw_expected_mode,
            "{regime:?} never produced {expected_mode:?}"
        );
    }
}

/// Encoding must be completely deterministic across repeated invocations.
#[test]
fn encoding_is_deterministic() {
    for regime in Regime::ALL {
        let col = generate_column(regime, 64 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(1500)];
        for cfg in test_configs() {
            let codec = FrseCodec::with_config(cfg);
            let first = codec.encode(slice).unwrap().to_bytes();
            for attempt in 0..16 {
                assert!(
                    codec.encode(slice).unwrap().to_bytes() == first,
                    "{regime:?}/{cfg:?} encode #{attempt} differs from the first"
                );
            }
        }
    }
}

/// Continuous bit-packed `U12` token streams allow rows to start at either even or odd token
/// offsets. Verify `Direct/Sym/U12` and `Stride8Prefix/Sym/U12` across duplicate rows at different
/// token parities, varying token counts (0, 1, 2, 3, 4, 5, >16), and 64-row super-block boundaries
/// in `filter_contains`.
#[test]
fn continuous_u12_odd_and_even_token_parity_roundtrip_and_queries() {
    // 1. Direct/Sym/U12: generate rich natural text + explicit duplicate rows spaced by odd-length
    //    rows so identical strings land on both even and odd U12 token offsets.
    let col = generate_column(Regime::NaturalText, 512 * 1024);
    let base_rows = col.rows();
    let mut direct_storage: Vec<Vec<u8>> = Vec::with_capacity(1600);
    let probe_a = b"The quick brown fox jumps over the lazy dog near the river!".to_vec();
    let probe_b = b"short".to_vec();
    let probe_c = b"x".to_vec();
    let mut dup_a = Vec::new();
    let mut dup_b = Vec::new();
    for i in 0..1600 {
        if i % 64 == 0 || i % 64 == 1 || i % 64 == 63 {
            dup_a.push(direct_storage.len());
            direct_storage.push(probe_a.clone());
        } else if i % 29 == 3 || i % 29 == 4 {
            dup_b.push(direct_storage.len());
            direct_storage.push(probe_b.clone());
        } else if i % 47 == 0 {
            direct_storage.push(Vec::new());
        } else if i % 47 == 1 {
            direct_storage.push(probe_c.clone());
        } else {
            let mut row = format!("{:02}|", i % 97).into_bytes();
            row.extend_from_slice(base_rows[i % base_rows.len()]);
            direct_storage.push(row);
        }
    }
    let direct_refs: Vec<&[u8]> = direct_storage.iter().map(Vec::as_slice).collect();
    let blk_direct = FrseCodec::with_config(crate::test_config(4096, 5))
        .encode(&direct_refs)
        .unwrap();
    assert_eq!(blk_direct.anchor_mode(), AnchorMode::Direct);
    assert_eq!(blk_direct.residual_mode(), ResidualMode::Sym);
    assert_eq!(blk_direct.sym_width(), SymWidth::U12);
    verify_block_roundtrip_and_queries(&blk_direct, &direct_refs, None);

    // Every duplicate pair across odd/even token offsets must compare equal via `row_eq` and `eq`.
    for &i in &dup_a {
        assert!(blk_direct.eq(i, &probe_a).unwrap());
        assert!(blk_direct.starts_with(i, b"The quick brown fox").unwrap());
        assert!(blk_direct.contains(i, b"lazy dog").unwrap());
        for &j in &dup_a {
            assert!(
                blk_direct.row_eq(i, j).unwrap(),
                "Direct U12 row_eq({i}, {j})"
            );
            assert_eq!(
                blk_direct.hash_row(i).unwrap(),
                blk_direct.hash_row(j).unwrap()
            );
        }
    }
    for &i in &dup_b {
        assert!(blk_direct.eq(i, &probe_b).unwrap());
        for &j in &dup_b {
            assert!(
                blk_direct.row_eq(i, j).unwrap(),
                "Direct U12 short row_eq({i}, {j})"
            );
        }
    }

    // 2. Stride8Prefix/Sym/U12: per-8-row sorted prefixes + rich natural-text suffixes with
    //    duplicates landing on varying odd/even U12 residual token parities.
    let mut url_storage: Vec<Vec<u8>> = (0..2400usize)
        .map(|i| {
            let mut row =
                format!("https://g{:03}.archive.example.org/docs/v2/", i / 8).into_bytes();
            row.extend_from_slice(base_rows[i % base_rows.len()]);
            row
        })
        .collect();
    // Duplicate several adjacent and non-adjacent rows so identical suffixes land on different
    // residual token parities inside Stride8Prefix/Sym/U12.
    let sample0 = url_storage[10].clone();
    url_storage.insert(11, sample0.clone());
    url_storage.insert(12, sample0.clone());
    let sample1 = url_storage[75].clone();
    url_storage.insert(76, sample1.clone());
    url_storage.insert(77, sample1.clone());
    let url_refs: Vec<&[u8]> = url_storage.iter().map(Vec::as_slice).collect();
    let blk_s8 = FrseCodec::with_config(crate::test_config(4096, 5))
        .encode(&url_refs)
        .unwrap();
    assert_eq!(blk_s8.anchor_mode(), AnchorMode::Stride8Prefix);
    assert_eq!(blk_s8.residual_mode(), ResidualMode::Sym);
    assert_eq!(blk_s8.sym_width(), SymWidth::U12);
    verify_block_roundtrip_and_queries(&blk_s8, &url_refs, None);
    assert!(blk_s8.row_eq(10, 11).unwrap());
    assert!(blk_s8.row_eq(10, 12).unwrap());
    assert!(blk_s8.row_eq(75, 76).unwrap());
    assert!(blk_s8.row_eq(75, 77).unwrap());
}

/// Exercises the L1-batched 2-pass `PrefixFrame + Sym` 4-quarter SIMD decoder across:
/// - all three prefix length tiers (`<= 32`, `33..=64`, `> 64` bytes),
/// - both `Stride8Prefix` and `PrefixDict`,
/// - empty, short (`<= 32`), medium (`33..=64`), long (`> 64`), and oversized (`> 8 KB`, exceeding
///   `PREFIX_SCRATCH_CAP`) suffixes placed in multiple quarters to hit the single-row fallback.
#[test]
fn prefix_sym_batched_oversized_and_varied_prefix_tiers_roundtrip() {
    let huge_suffix_a =
        "alpha/beta/gamma/delta/segment=12345&flag=true&note=oversized_row_".repeat(160);
    let huge_suffix_b = "zebra_payload_chunk_0123456789_abcdefghijklmnopqrstuvwxyz_".repeat(180);

    // 1. Stride8Prefix across all three prefix-length tiers (<=32, 33..=64, >64).
    let tier_suffix_bases = [
        ".s.io/v1/u/",
        ".medium-prefix.example.com/api/v2/catalog/items/",
        ".very-long-prefix.cdn.global-storage.example.org/region/us-east-1/service/warehouse/table/events/shard/",
    ];
    for (tier_idx, base) in tier_suffix_bases.iter().enumerate() {
        let mut storage: Vec<Vec<u8>> = Vec::with_capacity(2048);
        for i in 0..2048usize {
            let pfx = format!("https://g{:03}{base}", i / 8);
            let mut row = Vec::with_capacity(pfx.len() + 64);
            row.extend_from_slice(pfx.as_bytes());
            match i {
                // Place oversized (> 8 KB) rows across all four quarters.
                100 | 600 | 1100 => row.extend_from_slice(huge_suffix_a.as_bytes()),
                1600 => row.extend_from_slice(huge_suffix_b.as_bytes()),
                // Empty suffix (rlen == 0).
                r if r % 19 == 0 => {}
                // Short suffix (<= 32B).
                r if r % 4 != 3 => row.extend_from_slice(format!("id={r:04}").as_bytes()),
                // Medium suffix (33..=64B).
                r if r % 8 == 3 => row.extend_from_slice(
                    format!("partition=2026-12-02/bucket={:03}/item={r:06}.json", r % 31)
                        .as_bytes(),
                ),
                // Long suffix (> 64B, < scratch cap).
                r => row.extend_from_slice(
                    format!(
                        "user=alice_{r:04}/session=sess_{:08x}/action=click/referrer=https://search.example.com/q?term=compression&page={}",
                        r.wrapping_mul(2_654_435_761),
                        r % 17
                    )
                    .as_bytes(),
                ),
            }
            storage.push(row);
        }
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = FrseCodec::default().encode(&refs).unwrap();
        assert_eq!(
            blk.anchor_mode(),
            AnchorMode::Stride8Prefix,
            "tier {tier_idx} expected Stride8Prefix"
        );
        assert_eq!(blk.residual_mode(), ResidualMode::Sym);
        verify_block_roundtrip_and_queries(&blk, &refs, None);
    }

    // 2. PrefixDict with unsorted prefixes spanning > 64B + oversized suffixes across quarters.
    let dict_prefixes = [
        "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/v2/ingest/",
        "https://cdn.global-storage.example.com/v2/blobs/immutable/objects/production/",
        "gs://ml-training-artifacts-europe-west4/checkpoints/run-2026-12-02/shard-",
        "s3://telemetry-lakehouse-ap-northeast-1/parquet/partition/hourly/batch-",
    ];
    let pd_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|i| {
            let mut row = dict_prefixes[(i * 7 + 3) % dict_prefixes.len()]
                .as_bytes()
                .to_vec();
            match i {
                20 | 150 | 290 | 440 => row.extend_from_slice(huge_suffix_a.as_bytes()),
                r if r % 23 == 0 => {}
                r => row.extend_from_slice(
                    format!("Service=Billing/Region=US-West/Item_{r:05}.parquet?q=QuickBrownFoxJumpsOverLazyDog&k={}#v2~!", r % 97).as_bytes(),
                ),
            }
            row
        })
        .collect();
    let pd_refs: Vec<&[u8]> = pd_storage.iter().map(Vec::as_slice).collect();
    let blk_pd = FrseCodec::default().encode(&pd_refs).unwrap();
    assert_eq!(blk_pd.anchor_mode(), AnchorMode::PrefixDict);
    assert_eq!(blk_pd.residual_mode(), ResidualMode::Sym);
    verify_block_roundtrip_and_queries(&blk_pd, &pd_refs, None);
}

/// Exercises the 4-quarter SIMD `PrefixFrame + Nibble16` path with PFOR sparse exceptions across
/// all four quarters (including empty suffix and dirty sentinel rows).
#[test]
fn prefix_nibble16_pfor_exceptions_4quarter_roundtrip() {
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next_hex = |n: usize| -> String {
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                char::from(b"0123456789abcdef"[(state >> 60) as usize])
            })
            .collect()
    };

    // 1. Constant prefix -> PrefixDict + Nibble16 + PFOR exceptions.
    let pfx = "https://cdn.example.org/objects/sha256/";
    let pd_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|i| match i {
            12 | 155 | 295 | 445 => format!("{pfx}N/A!err_{i}").into_bytes(),
            65 | 385 => format!("{pfx}CORRUPT?").into_bytes(),
            200 => pfx.as_bytes().to_vec(),
            _ => format!("{pfx}{}", next_hex(24 + (i % 17))).into_bytes(),
        })
        .collect();
    let pd_refs: Vec<&[u8]> = pd_storage.iter().map(Vec::as_slice).collect();
    for slice in [&pd_refs[..], &pd_refs[..24]] {
        let blk = FrseCodec::default().encode(slice).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::PrefixDict);
        assert_eq!(blk.residual_mode(), ResidualMode::Nibble16);
        assert!(blk.radix_exception_count() > 0);
        verify_block_roundtrip_and_queries(&blk, slice, None);
    }

    // 2. Per-8-row varying sorted prefix -> Stride8Prefix + Nibble16 + PFOR exceptions.
    let s8_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|i| {
            let gpfx = format!("https://cdn.example.org/objects/b{:03}/", i / 8);
            match i {
                12 | 155 | 295 | 445 => format!("{gpfx}N/A!err_{i}").into_bytes(),
                65 | 385 => format!("{gpfx}CORRUPT?").into_bytes(),
                200 => gpfx.into_bytes(),
                _ => format!("{gpfx}{}", next_hex(24 + (i % 17))).into_bytes(),
            }
        })
        .collect();
    let s8_refs: Vec<&[u8]> = s8_storage.iter().map(Vec::as_slice).collect();
    for slice in [&s8_refs[..], &s8_refs[..24]] {
        let blk = FrseCodec::default().encode(slice).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Stride8Prefix);
        assert_eq!(blk.residual_mode(), ResidualMode::Nibble16);
        assert!(blk.radix_exception_count() > 0);
        verify_block_roundtrip_and_queries(&blk, slice, None);
    }
}

/// Numerical `CodecConfig { max_symbols: 256, .. }` naturally stays in `SymWidth::U8` while
/// larger `max_symbols` permits `SymWidth::U12` when beneficial.
#[test]
fn codec_config_max_symbols_bounds_sym_width() {
    let col = generate_column(Regime::NaturalText, 256 * 1024);
    let rows = col.rows();

    let blk_u8 = FrseCodec::with_config(crate::test_config(256, 2))
        .encode(&rows)
        .unwrap();
    assert_eq!(blk_u8.residual_mode(), ResidualMode::Sym);
    assert_eq!(blk_u8.sym_width(), SymWidth::U8);
    assert!(blk_u8.sym_count() <= 256);
    verify_block_roundtrip_and_queries(&blk_u8, &rows, None);

    let blk_u12 = FrseCodec::default().encode(&rows).unwrap();
    assert_eq!(blk_u12.residual_mode(), ResidualMode::Sym);
    assert_eq!(blk_u12.sym_width(), SymWidth::U12);
    assert!(blk_u12.sym_count() > 256);
    verify_block_roundtrip_and_queries(&blk_u12, &rows, None);
}

/// Out-of-range `CodecConfig` values are rejected when set and never clamped; the boundary values
/// are accepted and read back exactly as written.
#[test]
fn codec_config_rejects_out_of_range_values_at_construction() {
    let base = CodecConfig::default();
    for bad in [0usize, 255, 4097, usize::MAX] {
        assert_eq!(
            base.with_max_symbols(bad),
            Err(CodecError::InvalidConfig {
                field: "max_symbols",
                min: 256,
                max: 4096,
                actual: bad,
            })
        );
    }
    for bad in [0u8, 6, u8::MAX] {
        assert_eq!(
            base.with_train_rounds(bad),
            Err(CodecError::InvalidConfig {
                field: "train_rounds",
                min: 1,
                max: 5,
                actual: usize::from(bad),
            })
        );
    }
    for ok in [256usize, 4096] {
        assert_eq!(base.with_max_symbols(ok).unwrap().max_symbols(), ok);
    }
    for ok in [1u8, 5] {
        assert_eq!(base.with_train_rounds(ok).unwrap().train_rounds(), ok);
    }
    assert_eq!(
        base.with_max_symbols(100).unwrap_err().to_string(),
        "invalid config: max_symbols must be in 256..=4096, got 100"
    );
}
