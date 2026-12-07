use crate::corpus::{Regime, generate_column};
use frse::{
    AnchorMode, CodecConfig, CodecError, EncodeOptions, FrseBlock, FrseCodec, ReadOptions,
    ResidualMode, SeedDictionary, SymbolWidth,
};

fn test_configs() -> [CodecConfig; 3] {
    [
        crate::test_config(256, 2),
        crate::test_config(1024, 3),
        crate::test_config(4096, 4),
    ]
}

pub(crate) fn verify_block_roundtrip_and_queries(
    block: &FrseBlock,
    rows: &[&[u8]],
    seed: Option<&SeedDictionary>,
) {
    // 1. Exact wire roundtrip & honest byte accounting.
    let wire = block.to_bytes();
    assert_eq!(
        block.compressed_bytes(),
        wire.len() as u64,
        "compressed_bytes must equal to_bytes().len()"
    );
    let Ok(decoded_block) =
        FrseBlock::from_bytes(&wire, &ReadOptions::new().with_optional_seed(seed))
    else {
        panic!("wire deserialization must succeed");
    };
    assert_eq!(decoded_block.row_count() as usize, rows.len());
    assert_eq!(decoded_block.is_empty(), rows.is_empty());
    assert_eq!(decoded_block.total_raw_bytes(), block.total_raw_bytes());
    assert_eq!(decoded_block.anchor_mode(), block.anchor_mode());
    assert_eq!(decoded_block.residual_mode(), block.residual_mode());
    assert_eq!(
        decoded_block.radix_exception_count(),
        block.radix_exception_count()
    );

    // 2. Sequential decode_all exactness on both original & wire-deserialized blocks.
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    block.decode().all(&mut decoded_data, &mut offsets);
    assert_eq!(offsets.len(), rows.len() + 1);
    for (row_idx, &expected) in rows.iter().enumerate() {
        let actual = &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize];
        assert_eq!(actual, expected, "decode_all mismatch at row {row_idx}");
    }

    let mut wire_decoded_data = Vec::new();
    let mut wire_offsets = Vec::new();
    decoded_block
        .decode()
        .all(&mut wire_decoded_data, &mut wire_offsets);
    assert_eq!(
        decoded_data, wire_decoded_data,
        "wire-deserialized decode_all mismatch"
    );
    assert_eq!(offsets, wire_offsets, "wire-deserialized offsets mismatch");

    // Exact-slice contract: bulk decode into a dirty caller buffer writes the exact bytes and
    // leaves trailing slack bytes untouched.
    let mut dirty = vec![0xAA_u8; block.total_raw_bytes() as usize + 64];
    let mut dirty_offsets = vec![u32::MAX; rows.len() + 1];
    let written = block
        .decode()
        .all_into(&mut dirty, &mut dirty_offsets)
        .unwrap() as usize;
    assert_eq!(&dirty[..written], decoded_data.as_slice());
    assert_eq!(dirty_offsets, offsets);
    assert!(
        dirty[written..].iter().all(|&byte| byte == 0xAA),
        "decode().all_into must preserve bytes past total_raw_bytes: {:?}",
        &dirty[written..]
    );

    verify_reads_and_queries(block, rows);
    verify_reads_and_queries(&decoded_block, rows);
}

fn verify_reads_and_queries(block: &FrseBlock, rows: &[&[u8]]) {
    // 3. O(1) decode_row & byte_len on sampled/all rows.
    let row_count = u32::try_from(rows.len()).unwrap();
    let step = (rows.len() / 200).max(1);
    let mut row_buf = Vec::new();
    for row_idx in (0..row_count).step_by(step) {
        assert_eq!(
            block.rows().byte_len(row_idx).unwrap() as usize,
            rows[row_idx as usize].len(),
            "byte_len mismatch at row {row_idx}"
        );
        block.decode().row(row_idx, &mut row_buf).unwrap();
        assert_eq!(
            row_buf.as_slice(),
            rows[row_idx as usize],
            "decode_row mismatch at row {row_idx}"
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
    for &sample_idx in &[0, rows.len() / 3, rows.len() / 2, rows.len() - 1] {
        let row = rows[sample_idx];
        needles.push(row.to_vec());
        if row.len() >= 3 {
            // 2-byte needles at even and odd offsets (odd ones straddle packed nibble pairs).
            needles.push(row[..2].to_vec());
            needles.push(row[1..3].to_vec());
        }
        if row.len() >= 4 {
            needles.push(row[..4].to_vec());
            needles.push(row[row.len() - 4..].to_vec());
        }
        if row.len() >= 12 {
            let mid = row.len() / 2;
            needles.push(row[mid - 3..mid + 4].to_vec());
        }
        if row.len() >= 24 {
            needles.push(row[..20].to_vec());
            needles.push(row[6..16].to_vec());
        }
    }

    let mut bitmap = Vec::new();
    for needle in &needles {
        block
            .filter()
            .eq(needle, &mut bitmap)
            .expect("selection mask covers every row");
        for (row_idx, &row) in rows.iter().enumerate() {
            let got = ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0;
            let want = row == needle.as_slice();
            assert_eq!(
                got,
                want,
                "filter_eq mismatch at row {row_idx} for needle len={}",
                needle.len()
            );
        }

        block
            .filter()
            .starts_with(needle, &mut bitmap)
            .expect("selection mask covers every row");
        for (row_idx, &row) in rows.iter().enumerate() {
            let got = ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0;
            let want = row.starts_with(needle);
            assert_eq!(got, want, "filter_starts_with mismatch at row {row_idx}");
        }

        block
            .filter()
            .lt(needle, &mut bitmap)
            .expect("selection mask covers every row");
        for (row_idx, &row) in rows.iter().enumerate() {
            let got = ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0;
            let want = row < needle.as_slice();
            assert_eq!(got, want, "filter_lt mismatch at row {row_idx}");
        }

        block
            .filter()
            .contains(needle, &mut bitmap)
            .expect("selection mask covers every row");
        for (row_idx, &row) in rows.iter().enumerate() {
            let got = ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0;
            let want = if needle.is_empty() {
                true
            } else {
                row.windows(needle.len())
                    .any(|window| window == needle.as_slice())
            };
            assert_eq!(
                got,
                want,
                "filter_contains mismatch at row {row_idx} (row_len={}, needle={:?})",
                row.len(),
                String::from_utf8_lossy(needle)
            );
        }
    }

    // 5. Pairwise row_eq, hash_row, compare_rows, gt, contains.
    for row_a in (0..rows.len()).step_by((rows.len() / 40).max(1)) {
        let row_b = (row_a * 7 + 3) % rows.len();
        let (id_a, id_b) = (u32::try_from(row_a).unwrap(), u32::try_from(row_b).unwrap());
        assert_eq!(
            block.rows().row_eq(id_a, id_b).unwrap(),
            rows[row_a] == rows[row_b],
            "row_eq({row_a}, {row_b})"
        );
        assert_eq!(
            block.rows().compare(id_a, id_b).unwrap(),
            Some(rows[row_a].cmp(rows[row_b])),
            "compare_rows({row_a}, {row_b})"
        );
        assert_eq!(
            block.rows().gt(id_a, rows[row_b]).unwrap(),
            rows[row_a] > rows[row_b],
            "gt({row_a}, rows[{row_b}])"
        );
        assert_eq!(
            block.rows().contains(id_a, rows[row_b]).unwrap(),
            rows[row_b].is_empty()
                || rows[row_a]
                    .windows(rows[row_b].len())
                    .any(|window| window == rows[row_b]),
            "contains({row_a}, rows[{row_b}])"
        );
        if rows[row_a] == rows[row_b] {
            assert_eq!(
                block.rows().hash(id_a).unwrap(),
                block.rows().hash(id_b).unwrap(),
                "hash_row consistency"
            );
        }
    }
}

/// Empty blocks, empty rows, all 256 single-byte values, 64 KiB blobs, and multibyte UTF-8
/// roundtrip and answer queries identically across all test configs.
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
    let all_single_bytes: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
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
    for row_idx in 0..100 {
        let len = (row_idx * 17) % 301;
        let mut value = Vec::with_capacity(len);
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            value.push((state >> 56) as u8);
        }
        mixed_storage.push(value);
    }
    let mixed_refs: Vec<&[u8]> = mixed_storage.iter().map(Vec::as_slice).collect();
    for config in test_configs() {
        let configured_codec = FrseCodec::with_config(config);
        verify_block_roundtrip_and_queries(
            &configured_codec.encode(&mixed_refs).unwrap(),
            &mixed_refs,
            None,
        );
    }
}

/// All 8 synthetic regimes roundtrip and pass full decode/query verification under every test
/// configuration.
#[test]
fn all_8_regimes_all_configs_and_queries() {
    for regime in Regime::ALL {
        let column = generate_column(regime, 128 * 1024);
        let rows = column.rows();
        let slice = &rows[..rows.len().min(1500)];

        for config in test_configs() {
            let codec = FrseCodec::with_config(config);
            let block = codec.encode(slice).unwrap();
            verify_block_roundtrip_and_queries(&block, slice, None);
        }
    }
}

/// `SeedDictionary` trains, serializes with honest `compressed_bytes`, roundtrips on the wire,
/// and encodes/decodes pages across all 8 regimes and test configs.
#[test]
fn seed_dictionary_train_wire_and_roundtrip() {
    for regime in Regime::ALL {
        let column = generate_column(regime, 256 * 1024);
        let rows = column.rows();
        let sample = &rows[..rows.len().min(1000)];
        let page = &rows[rows.len() / 2..(rows.len() / 2 + 500).min(rows.len())];

        for config in test_configs() {
            let seed = SeedDictionary::train(sample, &config);
            let seed_wire = seed.to_bytes();
            assert_eq!(
                usize::try_from(seed.compressed_bytes()).unwrap(),
                seed_wire.len()
            );
            let Ok(seed_roundtrip) = SeedDictionary::from_bytes(&seed_wire) else {
                panic!("seed dictionary wire roundtrip must succeed");
            };
            assert_eq!(seed_roundtrip.fingerprint(), seed.fingerprint());
            assert_eq!(seed_roundtrip.symbol_count(), seed.symbol_count());
            assert_eq!(seed_roundtrip.symbol_width(), seed.symbol_width());

            let codec = FrseCodec::with_config(config);
            let block = codec
                .encode_with(
                    frse::EncodeInput::slices(page),
                    EncodeOptions::new().with_seed(&seed),
                )
                .unwrap();
            verify_block_roundtrip_and_queries(&block, page, Some(&seed_roundtrip));
        }
    }
}

/// Unsorted long shared prefixes (e.g. cloud ARNs, multi-tenant URLs) trigger `PrefixDictionary`
/// with 1B/row framing, exact compressed-domain queries, and clean composition with `Radix64`
/// or `Nibble16` or `Symbol` residuals.
#[test]
fn prefix_dict_and_radix64_workloads_roundtrip_and_queries() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state
    };
    const BASE64_URL: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    // 1. High-entropy Base64url token column -> Direct + Radix64 (~1.33x).
    let base64_storage: Vec<Vec<u8>> = (0..600)
        .map(|row_idx| {
            let len = 24 + (row_idx % 19);
            (0..len)
                .map(|_| BASE64_URL[((next_u64() >> 58) & 63) as usize])
                .collect()
        })
        .collect();
    let base64_refs: Vec<&[u8]> = base64_storage.iter().map(Vec::as_slice).collect();
    let radix64_block = FrseCodec::default().encode(&base64_refs).unwrap();
    assert_eq!(radix64_block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(radix64_block.residual_mode(), ResidualMode::Radix64);
    verify_block_roundtrip_and_queries(&radix64_block, &base64_refs, None);

    // 2. Unsorted multi-tenant ARN/URL column -> PrefixDictionary + Radix64 / Sym.
    let prefixes = [
        "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
        "https://cdn.global-storage.example.com/v2/blobs/immutable/",
        "gs://ml-training-artifacts-europe-west4/checkpoints/run-",
        "s3://telemetry-lakehouse-ap-northeast-1/parquet/shard-",
    ];
    let pdict_radix64_storage: Vec<Vec<u8>> = (0..600)
        .map(|row_idx| {
            let prefix = if row_idx % 13 == 0 {
                "outlier-short-"
            } else {
                prefixes[(row_idx * 7 + 1) % prefixes.len()]
            };
            let mut row = prefix.as_bytes().to_vec();
            for _ in 0..24 {
                row.push(BASE64_URL[((next_u64() >> 58) & 63) as usize]);
            }
            row
        })
        .collect();
    let pdict_radix64_refs: Vec<&[u8]> = pdict_radix64_storage.iter().map(Vec::as_slice).collect();
    let pdict_block = FrseCodec::default().encode(&pdict_radix64_refs).unwrap();
    assert_eq!(pdict_block.anchor_mode(), AnchorMode::PrefixDictionary);
    verify_block_roundtrip_and_queries(&pdict_block, &pdict_radix64_refs, None);

    // 3. Unsorted long prefixes + natural-text suffixes -> PrefixDictionary + Symbol.
    let pdict_sym_storage: Vec<Vec<u8>> = (0..600)
        .map(|row_idx| {
            let prefix = prefixes[(row_idx * 5 + 3) % prefixes.len()];
            format!(
                "{prefix}region=us-west/service=billing/partition={}/file_{row_idx:06}.parquet",
                row_idx % 37
            )
            .into_bytes()
        })
        .collect();
    let pdict_sym_refs: Vec<&[u8]> = pdict_sym_storage.iter().map(Vec::as_slice).collect();
    let pdict_sym_block = FrseCodec::default().encode(&pdict_sym_refs).unwrap();
    assert_eq!(pdict_sym_block.anchor_mode(), AnchorMode::PrefixDictionary);
    assert_eq!(pdict_sym_block.residual_mode(), ResidualMode::Symbol);
    verify_block_roundtrip_and_queries(&pdict_sym_block, &pdict_sym_refs, None);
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
    let mut next_hex = |len: usize| -> String {
        (0..len)
            .map(|_| char::from(b"0123456789abcdef"[(next_u64() >> 60) as usize]))
            .collect()
    };
    const BASE64_URL: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    let assert_exception_queries =
        |block: &FrseBlock, rows: &[&[u8]], exception_indices: &[usize]| {
            verify_block_roundtrip_and_queries(block, rows, None);

            // Explicitly verify exception-specific needles (including equal-length distinct
            // exceptions like "N/A" vs "ERR", empty string "", and sentinel prefixes/substrings).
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
            let mut bitmap = Vec::new();
            for &needle in extra_needles {
                block
                    .filter()
                    .eq(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    assert_eq!(
                        ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0,
                        row == needle
                    );
                }
                block
                    .filter()
                    .starts_with(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    assert_eq!(
                        ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0,
                        row.starts_with(needle)
                    );
                }
                block
                    .filter()
                    .lt(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    assert_eq!(
                        ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0,
                        row < needle
                    );
                }
                block
                    .filter()
                    .contains(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    let want = needle.is_empty()
                        || row.windows(needle.len()).any(|window| window == needle);
                    assert_eq!(((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0, want);
                }
            }

            // Pairwise row_eq / compare_rows / hash_row across all exception pairs and
            // exception-vs-normal.
            let mut row_buf = Vec::new();
            for &row_a in exception_indices {
                let id_a = u32::try_from(row_a).unwrap();
                block.decode().row(id_a, &mut row_buf).unwrap();
                assert_eq!(row_buf.as_slice(), rows[row_a]);
                for &row_b in exception_indices {
                    let id_b = u32::try_from(row_b).unwrap();
                    assert_eq!(
                        block.rows().row_eq(id_a, id_b).unwrap(),
                        rows[row_a] == rows[row_b],
                        "ex row_eq({row_a},{row_b})"
                    );
                    assert_eq!(
                        block.rows().compare(id_a, id_b).unwrap(),
                        Some(rows[row_a].cmp(rows[row_b]))
                    );
                    if rows[row_a] == rows[row_b] {
                        assert_eq!(
                            block.rows().hash(id_a).unwrap(),
                            block.rows().hash(id_b).unwrap()
                        );
                    }
                }
                let normal_row = if row_a == 0 { 1 } else { 0 };
                assert_eq!(
                    block.rows().row_eq(id_a, normal_row).unwrap(),
                    rows[row_a] == rows[normal_row as usize]
                );
                assert_eq!(
                    block.rows().compare(id_a, normal_row).unwrap(),
                    Some(rows[row_a].cmp(rows[normal_row as usize]))
                );
            }
        };

    // 1. Dirty UUIDs (SkeletonNibble16 + PFOR exceptions: "N/A", "ERR", "null", "", wrong delim).
    let mut uuid_exceptions = Vec::new();
    let uuid_storage: Vec<Vec<u8>> = (0..640)
        .map(|row_idx| match row_idx {
            7 | 311 => {
                uuid_exceptions.push(row_idx);
                b"N/A".to_vec()
            }
            19 | 503 => {
                uuid_exceptions.push(row_idx);
                b"ERR".to_vec()
            }
            88 => {
                uuid_exceptions.push(row_idx);
                b"null".to_vec()
            }
            144 => {
                uuid_exceptions.push(row_idx);
                Vec::new()
            }
            275 => {
                uuid_exceptions.push(row_idx);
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
    let skeleton_block = FrseCodec::default().encode(&uuid_refs).unwrap();
    assert_eq!(skeleton_block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(
        skeleton_block.residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    assert_eq!(
        skeleton_block.radix_exception_count() as usize,
        uuid_exceptions.len()
    );
    assert_exception_queries(&skeleton_block, &uuid_refs, &uuid_exceptions);

    // 2. Dirty variable-length hex (Nibble16 + PFOR exceptions including "N/A" & "ERR").
    let mut hex_exceptions = Vec::new();
    let hex_storage: Vec<Vec<u8>> = (0..640)
        .map(|row_idx| match row_idx {
            5 | 400 => {
                hex_exceptions.push(row_idx);
                b"N/A".to_vec()
            }
            64 => {
                hex_exceptions.push(row_idx);
                b"ERR".to_vec()
            }
            199 => {
                hex_exceptions.push(row_idx);
                b"null".to_vec()
            }
            512 => {
                hex_exceptions.push(row_idx);
                "🚀bad_delimiter!".as_bytes().to_vec()
            }
            _ => next_hex(24 + (row_idx % 17)).into_bytes(),
        })
        .collect();
    let hex_refs: Vec<&[u8]> = hex_storage.iter().map(Vec::as_slice).collect();
    let nibble_block = FrseCodec::default().encode(&hex_refs).unwrap();
    assert_eq!(nibble_block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(nibble_block.residual_mode(), ResidualMode::Nibble16);
    assert_eq!(
        nibble_block.radix_exception_count() as usize,
        hex_exceptions.len()
    );
    assert_exception_queries(&nibble_block, &hex_refs, &hex_exceptions);

    // 3. Dirty Base64url tokens (Radix64 + PFOR exceptions with out-of-alphabet punctuation/UTF-8).
    let mut radix64_exceptions = Vec::new();
    let radix64_storage: Vec<Vec<u8>> = (0..640)
        .map(|row_idx| match row_idx {
            11 | 333 => {
                radix64_exceptions.push(row_idx);
                b"N/A!".to_vec()
            }
            128 => {
                radix64_exceptions.push(row_idx);
                b"<redacted>".to_vec()
            }
            444 => {
                radix64_exceptions.push(row_idx);
                "🚀!".as_bytes().to_vec()
            }
            _ => (0..28 + (row_idx % 13))
                .map(|_| BASE64_URL[((next_u64() >> 58) & 63) as usize])
                .collect(),
        })
        .collect();
    let radix64_refs: Vec<&[u8]> = radix64_storage.iter().map(Vec::as_slice).collect();
    let radix64_block = FrseCodec::default().encode(&radix64_refs).unwrap();
    assert_eq!(radix64_block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(radix64_block.residual_mode(), ResidualMode::Radix64);
    assert_eq!(
        radix64_block.radix_exception_count() as usize,
        radix64_exceptions.len()
    );
    assert_exception_queries(&radix64_block, &radix64_refs, &radix64_exceptions);
}

/// Regression test: passing a `SeedDictionary` to a `Stride8Prefix` or `PrefixDictionary` block
/// whose residuals are purely Radix/Raw (zero `Symbol` usage) must NOT set
/// `uses_external_seed = true` when the seed is not needed by either anchor compression or
/// residuals.
#[test]
fn prefix_mode_with_unused_external_seed_roundtrip() {
    let train_data: Vec<Vec<u8>> = (0..200)
        .map(|row_idx| {
            format!("https://example.com/resource/item/{row_idx:08x}/detail?v=1").into_bytes()
        })
        .collect();
    let train_refs: Vec<&[u8]> = train_data.iter().map(Vec::as_slice).collect();
    let config = CodecConfig::default();
    let seed = SeedDictionary::train(&train_refs, &config);
    let codec = FrseCodec::with_config(config);

    // Constant-prefix hex residuals -> PrefixDictionary + Nibble16 (zero Symbol residuals).
    let pdict_rows: Vec<Vec<u8>> = (0..256u32)
        .map(|row_idx| {
            format!(
                "https://cdn.example.org/objects/sha256/{:016x}{:016x}",
                u64::from(row_idx).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u64::from(row_idx ^ 0x55AA).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            )
            .into_bytes()
        })
        .collect();
    let pdict_refs: Vec<&[u8]> = pdict_rows.iter().map(Vec::as_slice).collect();
    let pdict_block = codec
        .encode_with(
            frse::EncodeInput::slices(&pdict_refs),
            EncodeOptions::new().with_seed(&seed),
        )
        .unwrap();
    assert_eq!(pdict_block.anchor_mode(), AnchorMode::PrefixDictionary);
    verify_block_roundtrip_and_queries(&pdict_block, &pdict_refs, Some(&seed));

    // Per-8-row varying sorted prefix (varies at byte 9 so PrefixDictionary cannot capture it)
    // + pure hex residuals -> Stride8Prefix + Nibble16.
    let stride8_rows: Vec<Vec<u8>> = (0..512u32)
        .map(|row_idx| {
            format!(
                "https://b{:04}.cdn.example.org/objects/sha256/{:016x}{:016x}",
                row_idx / 8,
                u64::from(row_idx).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u64::from(row_idx ^ 0x55AA).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            )
            .into_bytes()
        })
        .collect();
    let stride8_refs: Vec<&[u8]> = stride8_rows.iter().map(Vec::as_slice).collect();
    let stride8_block = codec
        .encode_with(
            frse::EncodeInput::slices(&stride8_refs),
            EncodeOptions::new().with_seed(&seed),
        )
        .unwrap();
    assert_eq!(stride8_block.anchor_mode(), AnchorMode::Stride8Prefix);
    verify_block_roundtrip_and_queries(&stride8_block, &stride8_refs, Some(&seed));
}

/// Regression: 2-byte `filter_contains` needles that start at an odd character offset straddle
/// two packed nibble bytes in `Nibble16` / `SkeletonNibble16` rows and must still match.
#[test]
fn filter_contains_two_byte_needles_on_nibble_packed_rows() {
    let mut state = 0x0123_4567_89AB_CDEFu64;
    let mut next_hex = |len: usize| -> String {
        (0..len)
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
        let block = FrseCodec::default().encode(&rows).unwrap();
        let mut bitmap = Vec::new();
        for first_byte in b"0123456789abcdef" {
            for second_byte in b"0123456789abcdef" {
                let needle = [*first_byte, *second_byte];
                block
                    .filter()
                    .contains(&needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, row) in rows.iter().enumerate() {
                    let got = ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0;
                    let want = row.windows(2).any(|window| window == needle);
                    assert_eq!(
                        got,
                        want,
                        "filter_contains({:?}) mismatch on row {row_idx} ({:?})",
                        String::from_utf8_lossy(&needle),
                        String::from_utf8_lossy(row)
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
        (Regime::LowCardEnums, AnchorMode::WholeDictionary),
        (Regime::SortedUrls, AnchorMode::Stride8Prefix),
        (Regime::UuidsHashes, AnchorMode::Direct),
        (Regime::NaturalText, AnchorMode::Direct),
    ];
    let counts = (0..=72).chain([127, 128, 129, 255, 256, 511, 512, 513, 520]);
    for (regime, expected_mode) in cases {
        let column = generate_column(regime, 256 * 1024);
        let rows = column.rows();
        let mut saw_expected_mode = false;
        for row_count in counts.clone() {
            let slice = &rows[..row_count.min(rows.len())];
            let block = FrseCodec::default().encode(slice).unwrap();
            saw_expected_mode |= block.anchor_mode() == expected_mode;
            let mut decoded_data = Vec::new();
            let mut offsets = Vec::new();
            block.decode().all(&mut decoded_data, &mut offsets);
            let mut row_buf = Vec::new();
            for (row_idx, &want) in (0u32..).zip(slice) {
                let row = row_idx as usize;
                let got = &decoded_data[offsets[row] as usize..offsets[row + 1] as usize];
                assert_eq!(got, want, "{regime:?} row_count={row_count} row {row_idx}");
                block.decode().row(row_idx, &mut row_buf).unwrap();
                assert_eq!(
                    row_buf.as_slice(),
                    want,
                    "{regime:?} row_count={row_count} decode_row {row_idx}"
                );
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
        let column = generate_column(regime, 64 * 1024);
        let rows = column.rows();
        let slice = &rows[..rows.len().min(1500)];
        for config in test_configs() {
            let codec = FrseCodec::with_config(config);
            let first = codec.encode(slice).unwrap().to_bytes();
            for attempt in 0..16 {
                assert!(
                    codec.encode(slice).unwrap().to_bytes() == first,
                    "{regime:?}/{config:?} encode #{attempt} differs from the first"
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
    let column = generate_column(Regime::NaturalText, 512 * 1024);
    let base_rows = column.rows();
    let mut direct_storage: Vec<Vec<u8>> = Vec::with_capacity(1600);
    let probe_a = b"The quick brown fox jumps over the lazy dog near the river!".to_vec();
    let probe_b = b"short".to_vec();
    let probe_c = b"x".to_vec();
    let mut dup_a = Vec::new();
    let mut dup_b = Vec::new();
    for row_idx in 0..1600 {
        if row_idx % 64 == 0 || row_idx % 64 == 1 || row_idx % 64 == 63 {
            dup_a.push(u32::try_from(direct_storage.len()).unwrap());
            direct_storage.push(probe_a.clone());
        } else if row_idx % 29 == 3 || row_idx % 29 == 4 {
            dup_b.push(u32::try_from(direct_storage.len()).unwrap());
            direct_storage.push(probe_b.clone());
        } else if row_idx % 47 == 0 {
            direct_storage.push(Vec::new());
        } else if row_idx % 47 == 1 {
            direct_storage.push(probe_c.clone());
        } else {
            let mut row = format!("{:02}|", row_idx % 97).into_bytes();
            row.extend_from_slice(base_rows[row_idx % base_rows.len()]);
            direct_storage.push(row);
        }
    }
    let direct_refs: Vec<&[u8]> = direct_storage.iter().map(Vec::as_slice).collect();
    let direct_block = FrseCodec::with_config(crate::test_config(4096, 5))
        .encode(&direct_refs)
        .unwrap();
    assert_eq!(direct_block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(direct_block.residual_mode(), ResidualMode::Symbol);
    assert_eq!(direct_block.symbol_width(), SymbolWidth::U12);
    verify_block_roundtrip_and_queries(&direct_block, &direct_refs, None);

    // Every duplicate pair across odd/even token offsets must compare equal via `row_eq` and `eq`.
    for &row_a in &dup_a {
        assert!(direct_block.rows().eq(row_a, &probe_a).unwrap());
        assert!(
            direct_block
                .rows()
                .starts_with(row_a, b"The quick brown fox")
                .unwrap()
        );
        assert!(direct_block.rows().contains(row_a, b"lazy dog").unwrap());
        for &row_b in &dup_a {
            assert!(
                direct_block.rows().row_eq(row_a, row_b).unwrap(),
                "Direct U12 row_eq({row_a}, {row_b})"
            );
            assert_eq!(
                direct_block.rows().hash(row_a).unwrap(),
                direct_block.rows().hash(row_b).unwrap()
            );
        }
    }
    for &row_a in &dup_b {
        assert!(direct_block.rows().eq(row_a, &probe_b).unwrap());
        for &row_b in &dup_b {
            assert!(
                direct_block.rows().row_eq(row_a, row_b).unwrap(),
                "Direct U12 short row_eq({row_a}, {row_b})"
            );
        }
    }

    // 2. Stride8Prefix/Sym/U12: per-8-row sorted prefixes + rich natural-text suffixes with
    //    duplicates landing on varying odd/even U12 residual token parities.
    let mut url_storage: Vec<Vec<u8>> = (0..2400usize)
        .map(|row_idx| {
            let g = row_idx / 8;
            let mut row = format!(
                "https://g{g:03}-{:04x}-{:04x}.archive.example.org/docs/v2/tenant-{:04x}/",
                g.wrapping_mul(2_654_435_761) & 0xFFFF,
                g.wrapping_mul(2_246_822_519) & 0xFFFF,
                g.wrapping_mul(3_266_489_917) & 0xFFFF,
            )
            .into_bytes();
            row.extend_from_slice(base_rows[row_idx % base_rows.len()]);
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
    let stride8_block = FrseCodec::with_config(crate::test_config(4096, 5))
        .encode(&url_refs)
        .unwrap();
    assert_eq!(stride8_block.anchor_mode(), AnchorMode::Stride8Prefix);
    assert_eq!(stride8_block.residual_mode(), ResidualMode::Symbol);
    assert_eq!(stride8_block.symbol_width(), SymbolWidth::U12);
    verify_block_roundtrip_and_queries(&stride8_block, &url_refs, None);
    assert!(stride8_block.rows().row_eq(10, 11).unwrap());
    assert!(stride8_block.rows().row_eq(10, 12).unwrap());
    assert!(stride8_block.rows().row_eq(75, 76).unwrap());
    assert!(stride8_block.rows().row_eq(75, 77).unwrap());
}

/// Exercises the L1-batched 2-pass `PrefixFrame + Symbol` 4-quarter SIMD decoder across:
/// - all three prefix length tiers (`<= 32`, `33..=64`, `> 64` bytes),
/// - both `Stride8Prefix` and `PrefixDictionary`,
/// - empty, short (`<= 32`), medium (`33..=64`), long (`> 64`), and oversized (`> 8 KB`, exceeding
///   `PREFIX_SCRATCH_CAPACITY`) suffixes placed in multiple quarters to hit the single-row
///   fallback.
#[test]
fn prefix_sym_batched_oversized_and_varied_prefix_tiers_roundtrip() {
    let huge_suffix_a =
        "alpha/beta/gamma/delta/segment=12345&flag=true&note=oversized_row_".repeat(160);
    let huge_suffix_b = "zebra_payload_chunk_0123456789_abcdefghijklmnopqrstuvwxyz_".repeat(180);

    // 1. Stride8Prefix across all three prefix-length tiers (<=32, 33..=64, >64).
    let tier_suffix_bases = [
        ".s.io/v1/u/",
        ".medium-prefix.example.com/api/v2/catalog/items/",
        concat!(
            ".very-long-prefix.cdn.global-storage.example.org/region/us-east-1/service/warehouse/",
            "table/events/shard/",
        ),
    ];
    for (tier_idx, base) in tier_suffix_bases.iter().enumerate() {
        let mut storage: Vec<Vec<u8>> = Vec::with_capacity(2048);
        for row_idx in 0..2048usize {
            let prefix = format!("https://g{:03}{base}", row_idx / 8);
            let mut row = Vec::with_capacity(prefix.len() + 64);
            row.extend_from_slice(prefix.as_bytes());
            match row_idx {
                // Place oversized (> 8 KB) rows across all four quarters.
                100 | 600 | 1100 => row.extend_from_slice(huge_suffix_a.as_bytes()),
                1600 => row.extend_from_slice(huge_suffix_b.as_bytes()),
                // Empty suffix (residual_len == 0).
                idx if idx % 19 == 0 => {}
                // Short suffix (<= 32B).
                idx if idx % 4 != 3 => row.extend_from_slice(format!("id={idx:04}").as_bytes()),
                // Medium suffix (33..=64B).
                idx if idx % 8 == 3 => row.extend_from_slice(
                    format!(
                        "partition=2026-12-02/bucket={:03}/item={idx:06}.json",
                        idx % 31
                    )
                    .as_bytes(),
                ),
                // Long suffix (> 64B, < scratch cap).
                idx => row.extend_from_slice(
                    format!(
                        "user=alice_{idx:04}/session=sess_{:08x}/action=click/\
                         referrer=https://search.example.com/q?term=compression&page={}",
                        idx.wrapping_mul(2_654_435_761),
                        idx % 17
                    )
                    .as_bytes(),
                ),
            }
            storage.push(row);
        }
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = FrseCodec::default().encode(&refs).unwrap();
        assert_eq!(
            block.anchor_mode(),
            AnchorMode::Stride8Prefix,
            "tier {tier_idx} expected Stride8Prefix"
        );
        assert_eq!(block.residual_mode(), ResidualMode::Symbol);
        verify_block_roundtrip_and_queries(&block, &refs, None);
    }

    // 2. PrefixDictionary with unsorted prefixes spanning > 64B + oversized suffixes across
    //    quarters.
    let dict_prefixes = [
        "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/v2/ingest/",
        "https://cdn.global-storage.example.com/v2/blobs/immutable/objects/production/",
        "gs://ml-training-artifacts-europe-west4/checkpoints/run-2026-12-02/shard-",
        "s3://telemetry-lakehouse-ap-northeast-1/parquet/partition/hourly/batch-",
    ];
    let pdict_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|row_idx| {
            let mut row = dict_prefixes[(row_idx * 7 + 3) % dict_prefixes.len()]
                .as_bytes()
                .to_vec();
            match row_idx {
                20 | 150 | 290 | 440 => row.extend_from_slice(huge_suffix_a.as_bytes()),
                idx if idx % 23 == 0 => {}
                idx => row.extend_from_slice(
                    format!(
                        "Service=Billing/Region=US-West/Item_{idx:05}.parquet\
                         ?q=QuickBrownFoxJumpsOverLazyDog&k={}#v2~!",
                        idx % 97
                    )
                    .as_bytes(),
                ),
            }
            row
        })
        .collect();
    let pdict_refs: Vec<&[u8]> = pdict_storage.iter().map(Vec::as_slice).collect();
    let pdict_block = FrseCodec::default().encode(&pdict_refs).unwrap();
    assert_eq!(pdict_block.anchor_mode(), AnchorMode::PrefixDictionary);
    assert_eq!(pdict_block.residual_mode(), ResidualMode::Symbol);
    verify_block_roundtrip_and_queries(&pdict_block, &pdict_refs, None);
}

/// Exercises the 4-quarter SIMD `PrefixFrame + Nibble16` path with PFOR sparse exceptions across
/// all four quarters (including empty suffix and dirty sentinel rows).
#[test]
fn prefix_nibble16_pfor_exceptions_4quarter_roundtrip() {
    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next_hex = |len: usize| -> String {
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                char::from(b"0123456789abcdef"[(state >> 60) as usize])
            })
            .collect()
    };

    // 1. Constant prefix -> PrefixDictionary + Nibble16 + PFOR exceptions.
    let prefix = "https://cdn.example.org/objects/sha256/";
    let pdict_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|row_idx| match row_idx {
            12 | 155 | 295 | 445 => format!("{prefix}N/A!err_{row_idx}").into_bytes(),
            65 | 385 => format!("{prefix}CORRUPT?").into_bytes(),
            200 => prefix.as_bytes().to_vec(),
            _ => format!("{prefix}{}", next_hex(24 + (row_idx % 17))).into_bytes(),
        })
        .collect();
    let pdict_refs: Vec<&[u8]> = pdict_storage.iter().map(Vec::as_slice).collect();
    for slice in [&pdict_refs[..], &pdict_refs[..24]] {
        let block = FrseCodec::default().encode(slice).unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::PrefixDictionary);
        assert_eq!(block.residual_mode(), ResidualMode::Nibble16);
        assert!(block.radix_exception_count() > 0);
        verify_block_roundtrip_and_queries(&block, slice, None);
    }

    // 2. Per-8-row varying sorted prefix -> Stride8Prefix + Nibble16 + PFOR exceptions.
    let stride8_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|row_idx| {
            let group_prefix = format!("https://cdn.example.org/objects/b{:03}/", row_idx / 8);
            match row_idx {
                12 | 155 | 295 | 445 => format!("{group_prefix}N/A!err_{row_idx}").into_bytes(),
                65 | 385 => format!("{group_prefix}CORRUPT?").into_bytes(),
                200 => group_prefix.into_bytes(),
                _ => format!("{group_prefix}{}", next_hex(24 + (row_idx % 17))).into_bytes(),
            }
        })
        .collect();
    let stride8_refs: Vec<&[u8]> = stride8_storage.iter().map(Vec::as_slice).collect();
    for slice in [&stride8_refs[..], &stride8_refs[..24]] {
        let block = FrseCodec::default().encode(slice).unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Stride8Prefix);
        assert_eq!(block.residual_mode(), ResidualMode::Nibble16);
        assert!(block.radix_exception_count() > 0);
        verify_block_roundtrip_and_queries(&block, slice, None);
    }
}

/// Numerical `CodecConfig { symbols_max: 256, .. }` naturally stays in `SymbolWidth::U8` while
/// larger `symbols_max` permits `SymbolWidth::U12` when beneficial.
#[test]
fn codec_config_max_symbols_bounds_sym_width() {
    // Build a deterministic ~256 KiB column drawn from 450 recurring multi-byte words so the
    // active vocabulary exceeds 256 symbols and `U12` genuinely beats `U8` out-of-sample while
    // `symbols_max: 256` clamps to `U8`.
    let vocab: Vec<String> = (0..450usize)
        .map(|i| {
            let a = char::from(b'a' + u8::try_from(i % 26).unwrap());
            let b = char::from(b'a' + u8::try_from((i / 26) % 26).unwrap());
            let c = char::from(b'A' + u8::try_from((i * 7) % 26).unwrap());
            format!("{a}{b}{c}_{i:03}_tok")
        })
        .collect();
    let mut state = 0x5EED_CAFE_1234_5678u64;
    let mut next_idx = |bound: usize| -> usize {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % bound
    };
    let storage: Vec<Vec<u8>> = (0..4096)
        .map(|_| {
            format!(
                "{} {} {} {} {}",
                vocab[next_idx(vocab.len())],
                vocab[next_idx(vocab.len())],
                vocab[next_idx(vocab.len())],
                vocab[next_idx(vocab.len())],
                vocab[next_idx(vocab.len())],
            )
            .into_bytes()
        })
        .collect();
    let rows: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();

    let block_u8 = FrseCodec::with_config(crate::test_config(256, 2))
        .encode(&rows)
        .unwrap();
    assert_eq!(block_u8.residual_mode(), ResidualMode::Symbol);
    assert_eq!(block_u8.symbol_width(), SymbolWidth::U8);
    assert!(block_u8.symbol_count() <= 256);
    verify_block_roundtrip_and_queries(&block_u8, &rows, None);

    let block_u12 = FrseCodec::default().encode(&rows).unwrap();
    assert_eq!(block_u12.residual_mode(), ResidualMode::Symbol);
    assert_eq!(block_u12.symbol_width(), SymbolWidth::U12);
    assert!(block_u12.symbol_count() > 256);
    verify_block_roundtrip_and_queries(&block_u12, &rows, None);
}

/// When `symbols_max > 256` rejects `U12` on a 64 KiB text page, the emitted `U8` dictionary must
/// be trained cleanly rather than sliced out of a fragmented 1,600+ entry `U12` candidate pool,
/// matching `symbols_max: 256` within a tight tolerance.
#[test]
fn u8_fallback_matches_u8_native_without_u12_pool_fragmentation() {
    let syllables = [
        "al", "ber", "con", "del", "ent", "for", "gra", "hin", "ing", "jon", "kel", "lum", "mar",
        "net", "opt", "pro", "que", "res", "str", "ter", "und", "val", "win", "xer", "yon", "zen",
        "th", "ch", "sh", "ph", "qu", "st", "tr", "br", "cr", "dr", "fr", "pl",
    ];
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_idx = |bound: usize| -> usize {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize) % bound
    };
    let words: Vec<String> = (0..900usize)
        .map(|_| {
            let parts = 2 + next_idx(3);
            let mut w = String::new();
            for _ in 0..parts {
                w.push_str(syllables[next_idx(syllables.len())]);
            }
            w
        })
        .collect();
    // ~64 KiB of variable-length prose-like strings so `U8` beats `U12` out-of-sample.
    let storage: Vec<Vec<u8>> = (0..1100usize)
        .map(|row_idx| {
            let count = 5 + (row_idx % 5);
            let mut line = String::new();
            for j in 0..count {
                if j > 0 {
                    line.push(if j % 3 == 0 { ',' } else { ' ' });
                }
                line.push_str(&words[next_idx(words.len())]);
            }
            line.into_bytes()
        })
        .collect();
    let rows: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();

    let u8_only = FrseCodec::with_config(crate::test_config(256, 4))
        .encode(&rows)
        .unwrap();
    let default_block = FrseCodec::default().encode(&rows).unwrap();
    assert_eq!(u8_only.residual_mode(), ResidualMode::Symbol);
    assert_eq!(u8_only.symbol_width(), SymbolWidth::U8);
    assert_eq!(default_block.residual_mode(), ResidualMode::Symbol);
    assert_eq!(default_block.symbol_width(), SymbolWidth::U8);
    // Allow at most 2% sampling difference (val split vs full train), never the ~6-10% penalty of
    // slicing a fragmented U12 pool.
    let u8_bytes = u8_only.to_bytes().len();
    let def_bytes = default_block.to_bytes().len();
    assert!(
        def_bytes <= u8_bytes + u8_bytes / 50,
        "default U8 fallback ({def_bytes} B) regressed >2% vs U8-only ({u8_bytes} B)"
    );
    verify_block_roundtrip_and_queries(&default_block, &rows, None);
}

/// Out-of-range `CodecConfig` values are rejected when set and never clamped; the boundary values
/// are accepted and read back exactly as written.
#[test]
fn codec_config_rejects_out_of_range_values_at_construction() {
    let base = CodecConfig::default();
    for invalid_max in [0u16, 255, 4097, u16::MAX] {
        assert_eq!(
            base.with_symbols_max(invalid_max),
            Err(CodecError::InvalidConfig {
                field: "symbols_max",
                min: 256,
                max: 4096,
                actual: u32::from(invalid_max),
            })
        );
    }
    for invalid_rounds in [0u8, 6, u8::MAX] {
        assert_eq!(
            base.with_train_rounds(invalid_rounds),
            Err(CodecError::InvalidConfig {
                field: "train_rounds",
                min: 1,
                max: 5,
                actual: u32::from(invalid_rounds),
            })
        );
    }
    for valid_max in [256u16, 4096] {
        assert_eq!(
            base.with_symbols_max(valid_max).unwrap().symbols_max(),
            valid_max
        );
    }
    for valid_rounds in [1u8, 5] {
        assert_eq!(
            base.with_train_rounds(valid_rounds).unwrap().train_rounds(),
            valid_rounds
        );
    }
    assert_eq!(
        base.with_symbols_max(100).unwrap_err().to_string(),
        "invalid config: symbols_max must be in 256..=4096, got 100"
    );
}
