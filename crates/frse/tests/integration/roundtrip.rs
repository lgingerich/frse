use crate::corpus::{Regime, generate_column};
use crate::test_configs;
#[cfg(feature = "ablation")]
use frse::CodecConfig;
use frse::{AnchorMode, DecodeOptions, FrseBuf, FrseCodec, FrsePage, ResidualMode, SymbolWidth};

fn has_radix_exceptions(buf: &FrseBuf<Vec<u8>>) -> bool {
    let flags = u16::from_le_bytes([buf.as_bytes()[6], buf.as_bytes()[7]]);
    (flags & (1 << 7)) != 0
}

fn symbol_info(buf: &FrseBuf<Vec<u8>>) -> (u16, SymbolWidth) {
    let wire = buf.as_bytes();
    let Some((off, len)) = crate::section_span(wire, 1) else {
        return (0, SymbolWidth::U8);
    };
    if len < 4 {
        return (0, SymbolWidth::U8);
    }
    let body_count = u16::from_le_bytes([wire[off], wire[off + 1]]);
    let width_tag = wire[off + 2];
    let has_long_prefixes = (width_tag & 0x80) != 0;
    let prefix_count = if has_long_prefixes && len >= 6 {
        u16::from_le_bytes([wire[off + 3], wire[off + 4]])
    } else {
        0
    };
    let width = match width_tag & 0x7F {
        1 => SymbolWidth::U12,
        2 => SymbolWidth::Huff12,
        _ => SymbolWidth::U8,
    };
    (body_count + prefix_count, width)
}

pub(crate) fn verify_block_roundtrip_and_queries(block: &FrseBuf<Vec<u8>>, rows: &[&[u8]]) {
    // 1. Exact wire roundtrip & honest byte accounting.
    let wire = block.as_bytes();
    assert_eq!(
        block.compressed_bytes(),
        wire.len(),
        "compressed_bytes must equal as_bytes().len()"
    );
    let page = block.as_page();
    let decoded_page = match FrsePage::open(wire, &DecodeOptions::new()) {
        Ok(p) => p,
        Err(err) => panic!("wire deserialization must succeed: {err:?}"),
    };
    assert_eq!(decoded_page.row_count() as usize, rows.len());
    assert_eq!(decoded_page.is_empty(), rows.is_empty());
    assert_eq!(decoded_page.total_raw_bytes(), page.total_raw_bytes());
    assert_eq!(decoded_page.anchor_mode(), page.anchor_mode());
    assert_eq!(decoded_page.residual_mode(), page.residual_mode());

    // 2. Sequential decode_all exactness on both original & wire-deserialized pages.
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    page.decode().all(&mut decoded_data, &mut offsets);
    assert_eq!(offsets.len(), rows.len() + 1);
    for (row_idx, &expected) in rows.iter().enumerate() {
        let actual = &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize];
        assert_eq!(actual, expected, "decode_all mismatch at row {row_idx}");
    }

    let mut wire_decoded_data = Vec::new();
    let mut wire_offsets = Vec::new();
    decoded_page
        .decode()
        .all(&mut wire_decoded_data, &mut wire_offsets);
    assert_eq!(
        decoded_data, wire_decoded_data,
        "wire-deserialized decode_all mismatch"
    );
    assert_eq!(offsets, wire_offsets, "wire-deserialized offsets mismatch");

    // Exact-slice contract: bulk decode into a dirty caller buffer writes the exact bytes and
    // leaves trailing slack bytes untouched.
    let mut dirty = vec![0xAA_u8; page.total_raw_bytes() as usize + 64];
    let mut dirty_offsets = vec![u32::MAX; rows.len() + 1];
    let written = page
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

    verify_reads_and_queries(page, rows);
    verify_reads_and_queries(decoded_page, rows);
}

fn verify_reads_and_queries(block: FrsePage<'_>, rows: &[&[u8]]) {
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

    // 5. Pairwise rows().eq / rows().ne.
    for row_a in (0..rows.len()).step_by((rows.len() / 40).max(1)) {
        let row_b = (row_a * 7 + 3) % rows.len();
        let id_a = u32::try_from(row_a).unwrap();
        assert_eq!(
            block.rows().eq(id_a, rows[row_b]).unwrap(),
            rows[row_a] == rows[row_b],
            "eq({row_a}, rows[{row_b}])"
        );
        assert_eq!(
            block.rows().ne(id_a, rows[row_b]).unwrap(),
            rows[row_a] != rows[row_b],
            "ne({row_a}, rows[{row_b}])"
        );
    }
}

/// Empty blocks, empty rows, all 256 single-byte values, 64 KiB blobs, and multibyte UTF-8
/// roundtrip and answer queries identically across all test configs.
#[test]
fn edge_cases_and_adversarial_inputs() {
    let codec = FrseCodec::default();

    // 1. Empty block.
    let empty: Vec<&[u8]> = Vec::new();
    verify_block_roundtrip_and_queries(&codec.encode(&empty).unwrap(), &empty);

    // 2. Single empty row & many empty rows.
    let empties: Vec<&[u8]> = vec![b""; 100];
    verify_block_roundtrip_and_queries(&codec.encode(&empties).unwrap(), &empties);

    // 3. 1-byte rows covering all 256 byte values including 0x00 and 0xFF.
    let all_single_bytes: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
    let refs: Vec<&[u8]> = all_single_bytes.iter().map(Vec::as_slice).collect();
    verify_block_roundtrip_and_queries(&codec.encode(&refs).unwrap(), &refs);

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
            verify_block_roundtrip_and_queries(&block, slice);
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
    assert_eq!(radix64_block.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(
        radix64_block.as_page().residual_mode(),
        ResidualMode::Radix64
    );
    verify_block_roundtrip_and_queries(&radix64_block, &base64_refs);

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
    assert!(matches!(
        pdict_block.as_page().anchor_mode(),
        AnchorMode::Direct | AnchorMode::Delta16
    ));
    verify_block_roundtrip_and_queries(&pdict_block, &pdict_radix64_refs);

    // 3. Unsorted long prefixes + natural-text suffixes -> Framed + Symbol.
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
    assert!(matches!(
        pdict_sym_block.as_page().anchor_mode(),
        AnchorMode::Direct | AnchorMode::Delta16
    ));
    assert_eq!(
        pdict_sym_block.as_page().residual_mode(),
        ResidualMode::Symbol
    );
    verify_block_roundtrip_and_queries(&pdict_sym_block, &pdict_sym_refs);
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
        |block: &FrseBuf<Vec<u8>>, rows: &[&[u8]], exception_indices: &[usize]| {
            verify_block_roundtrip_and_queries(block, rows);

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
            let page = block.as_page();
            let mut bitmap = Vec::new();
            for &needle in extra_needles {
                page.filter()
                    .eq(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    assert_eq!(
                        ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0,
                        row == needle
                    );
                }
                page.filter()
                    .starts_with(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    assert_eq!(
                        ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0,
                        row.starts_with(needle)
                    );
                }
                page.filter()
                    .lt(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    assert_eq!(
                        ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0,
                        row < needle
                    );
                }
                page.filter()
                    .contains(needle, &mut bitmap)
                    .expect("selection mask covers every row");
                for (row_idx, &row) in rows.iter().enumerate() {
                    let want = needle.is_empty()
                        || row.windows(needle.len()).any(|window| window == needle);
                    assert_eq!(((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0, want);
                }
            }

            // Decode and scalar equality across all exception rows.
            let mut row_buf = Vec::new();
            for &row_a in exception_indices {
                let id_a = u32::try_from(row_a).unwrap();
                page.decode().row(id_a, &mut row_buf).unwrap();
                assert_eq!(row_buf.as_slice(), rows[row_a]);
                for &row_b in exception_indices {
                    assert_eq!(
                        page.rows().eq(id_a, rows[row_b]).unwrap(),
                        rows[row_a] == rows[row_b],
                        "ex eq({row_a},{row_b})"
                    );
                }
                let normal_row = if row_a == 0 { 1 } else { 0 };
                assert_eq!(
                    page.rows().eq(id_a, rows[normal_row]).unwrap(),
                    rows[row_a] == rows[normal_row]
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
    assert_eq!(skeleton_block.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(
        skeleton_block.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    assert!(has_radix_exceptions(&skeleton_block));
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
    assert_eq!(nibble_block.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(
        nibble_block.as_page().residual_mode(),
        ResidualMode::Nibble16
    );
    assert!(has_radix_exceptions(&nibble_block));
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
    assert_eq!(radix64_block.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(
        radix64_block.as_page().residual_mode(),
        ResidualMode::Radix64
    );
    assert!(has_radix_exceptions(&radix64_block));
    assert_exception_queries(&radix64_block, &radix64_refs, &radix64_exceptions);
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
                    .as_page()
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
        (Regime::SortedUrls, AnchorMode::Delta16),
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
            saw_expected_mode |= block.as_page().anchor_mode() == expected_mode;
            let mut decoded_data = Vec::new();
            let mut offsets = Vec::new();
            block
                .as_page()
                .decode()
                .all(&mut decoded_data, &mut offsets);
            let mut row_buf = Vec::new();
            for (row_idx, &want) in (0u32..).zip(slice) {
                let row = row_idx as usize;
                let got = &decoded_data[offsets[row] as usize..offsets[row + 1] as usize];
                assert_eq!(got, want, "{regime:?} row_count={row_count} row {row_idx}");
                block.as_page().decode().row(row_idx, &mut row_buf).unwrap();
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
            let first = codec.encode(slice).unwrap().into_inner();
            for attempt in 0..16 {
                assert!(
                    codec.encode(slice).unwrap().as_bytes() == first.as_slice(),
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
    let vocab: Vec<String> = (0..500usize)
        .map(|i| {
            let a = char::from(b'a' + u8::try_from(i % 26).unwrap());
            let b = char::from(b'a' + u8::try_from((i / 26) % 26).unwrap());
            let c = char::from(b'A' + u8::try_from((i * 7 + 3) % 26).unwrap());
            format!("{a}{b}{c}{i:03} ")
        })
        .collect();
    let mut rng = crate::TestRng::new(0x0012_0012);
    let mut direct_storage: Vec<Vec<u8>> = Vec::with_capacity(4800);
    let probe_a = b"The quick brown fox jumps over the lazy dog near the river!".to_vec();
    let probe_b = b"short".to_vec();
    let probe_c = b"x".to_vec();
    let mut dup_a = Vec::new();
    let mut dup_b = Vec::new();
    for row_idx in 0..4800 {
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
            let mut row = Vec::with_capacity(72);
            for _ in 0..10 {
                let w = &vocab[usize::try_from(rng.next_u64() % (vocab.len() as u64)).unwrap()];
                row.extend_from_slice(w.as_bytes());
            }
            direct_storage.push(row);
        }
    }
    let direct_refs: Vec<&[u8]> = direct_storage.iter().map(Vec::as_slice).collect();
    let direct_block = FrseCodec::with_config(crate::test_config(4096, 5))
        .encode(&direct_refs)
        .unwrap();
    assert_eq!(direct_block.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(direct_block.as_page().residual_mode(), ResidualMode::Symbol);
    assert_eq!(symbol_info(&direct_block).1, SymbolWidth::U12);
    verify_block_roundtrip_and_queries(&direct_block, &direct_refs);

    let direct_page = direct_block.as_page();
    for &row_a in &dup_a {
        assert!(direct_page.rows().eq(row_a, &probe_a).unwrap());
    }
    for &row_a in &dup_b {
        assert!(direct_page.rows().eq(row_a, &probe_b).unwrap());
    }

    // 2. Stride8Prefix/Sym/U12: per-8-row sorted prefixes + rich natural-text suffixes with
    //    duplicates landing on varying odd/even U12 residual token parities.
    let column = generate_column(Regime::NaturalText, 1024 * 1024);
    let base_rows = column.rows();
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
    // Duplicate several adjacent rows within their 8-row groups (preserving Stride8 group
    // alignment) so identical suffixes land on varying odd/even U12 residual token parities.
    let sample0 = url_storage[10].clone();
    url_storage[11] = sample0.clone();
    url_storage[12] = sample0.clone();
    let sample1 = url_storage[75].clone();
    url_storage[76] = sample1.clone();
    url_storage[77] = sample1.clone();
    let url_refs: Vec<&[u8]> = url_storage.iter().map(Vec::as_slice).collect();
    let stride8_block = FrseCodec::with_config(crate::test_config(4096, 5))
        .encode(&url_refs)
        .unwrap();
    assert_eq!(stride8_block.as_page().anchor_mode(), AnchorMode::Delta16);
    assert_eq!(
        stride8_block.as_page().residual_mode(),
        ResidualMode::Symbol
    );
    assert!(
        matches!(
            symbol_info(&stride8_block).1,
            SymbolWidth::U12 | SymbolWidth::Huff12
        ),
        "expected U12 or Huff12"
    );
    verify_block_roundtrip_and_queries(&stride8_block, &url_refs);
    let stride8_page = stride8_block.as_page();
    assert!(stride8_page.rows().eq(11, &sample0).unwrap());
    assert!(stride8_page.rows().eq(12, &sample0).unwrap());
    assert!(stride8_page.rows().eq(76, &sample1).unwrap());
    assert!(stride8_page.rows().eq(77, &sample1).unwrap());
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

    // 1. Delta16 across all three prefix-length tiers (<=32, 33..=64, >64).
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
            let group_id = u32::try_from(row_idx / 16).unwrap();
            let h1 = group_id.wrapping_mul(0x9E37_79B9);
            let h2 = group_id.wrapping_mul(0x85EB_CA6B) ^ 0xA5A5_5A5A;
            let prefix = format!("p{h1:08x}{h2:08x}{base}");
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
            block.as_page().anchor_mode(),
            AnchorMode::Delta16,
            "tier {tier_idx} expected Delta16"
        );
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Symbol);
        verify_block_roundtrip_and_queries(&block, &refs);
    }

    // 2. Unsorted prefixes spanning > 64B + oversized suffixes across quarters.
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
    assert!(matches!(
        pdict_block.as_page().anchor_mode(),
        AnchorMode::Direct | AnchorMode::Delta16
    ));
    assert_eq!(pdict_block.as_page().residual_mode(), ResidualMode::Symbol);
    verify_block_roundtrip_and_queries(&pdict_block, &pdict_refs);
}

/// Exercises `Delta16 + Nibble16` with PFOR sparse exceptions across all four quarters (including
/// empty suffix and dirty sentinel rows).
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

    // 1. Constant 32-byte prefix -> `Direct + const_prefix + Nibble16 + PFOR exceptions`
    //    (0 B/row prefix overhead with O(1) random access).
    let prefix = "0123456789abcdef0123456789abcdef";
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
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Nibble16);
        assert!(crate::section_span(block.as_bytes(), 3).is_some());
        assert!(has_radix_exceptions(&block));
        verify_block_roundtrip_and_queries(&block, slice);
    }

    // 2. Per-16-row varying hex-alphabet prefix (no shared leading const_prefix across groups) ->
    //    `Delta16 + Nibble16 + PFOR exceptions` on both 512-row and 24-row blocks.
    let stride8_storage: Vec<Vec<u8>> = (0..512usize)
        .map(|row_idx| {
            let g = u32::try_from(row_idx / 16).unwrap();
            let tag = g.wrapping_mul(0x9E37_79B9) ^ 0x1357_9BDF;
            let group_prefix = format!("{tag:08x}abcdef012345678901234567");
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
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::Delta16);
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Nibble16);
        assert!(has_radix_exceptions(&block));
        verify_block_roundtrip_and_queries(&block, slice);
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
    assert_eq!(block_u8.as_page().residual_mode(), ResidualMode::Symbol);
    let (u8_count, u8_width) = symbol_info(&block_u8);
    assert!(matches!(u8_width, SymbolWidth::U8 | SymbolWidth::Huff12));
    assert!(u8_count <= 256);
    verify_block_roundtrip_and_queries(&block_u8, &rows);

    let block_u12 = FrseCodec::default().encode(&rows).unwrap();
    assert_eq!(block_u12.as_page().residual_mode(), ResidualMode::Symbol);
    let (u12_count, u12_width) = symbol_info(&block_u12);
    assert!(matches!(u12_width, SymbolWidth::U12 | SymbolWidth::Huff12));
    assert!(u12_count > 256);
    verify_block_roundtrip_and_queries(&block_u12, &rows);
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
    assert_eq!(u8_only.as_page().residual_mode(), ResidualMode::Symbol);
    let (u8_syms, u8_width) = symbol_info(&u8_only);
    assert!(u8_syms <= 256 && matches!(u8_width, SymbolWidth::U8 | SymbolWidth::Huff12));
    assert_eq!(
        default_block.as_page().residual_mode(),
        ResidualMode::Symbol
    );
    let (def_syms, def_width) = symbol_info(&default_block);
    assert!(def_syms <= 256 && matches!(def_width, SymbolWidth::U8 | SymbolWidth::Huff12));
    // Allow at most 2% sampling difference (val split vs full train), never the ~6-10% penalty of
    // slicing a fragmented U12 pool.
    let u8_bytes = u8_only.as_bytes().len();
    let def_bytes = default_block.as_bytes().len();
    assert!(
        def_bytes <= u8_bytes + u8_bytes / 50,
        "default U8 fallback ({def_bytes} B) regressed >2% vs U8-only ({u8_bytes} B)"
    );
    verify_block_roundtrip_and_queries(&default_block, &rows);
}

/// Out-of-range `CodecConfig` values are rejected when set and never clamped; the boundary values
/// are accepted and read back exactly as written.
#[cfg(feature = "ablation")]
#[test]
fn codec_config_rejects_out_of_range_values_at_construction() {
    use frse::FrseError;
    let base = CodecConfig::default();
    for invalid_max in [0u16, 255, 4097, u16::MAX] {
        assert_eq!(
            base.with_symbols_max(invalid_max),
            Err(FrseError::InvalidConfig {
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
            Err(FrseError::InvalidConfig {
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

/// `fill_repeated_entry` must not slice out of bounds when the destination output buffer is
/// shorter than one SIMD store width (`< 16` for `2 <= len <= 16`, or `< 32` for `17 <= len <= 32`)
/// across `range`, `append_range`, `range_views`, `all_views` final tiles, and canonical
/// untrusted `FrsePage::open` `all`/`all_into`.
#[test]
fn fill_repeated_entry_short_output_range_views_and_untrusted_open() {
    let codec = FrseCodec::default();
    let entries: &[&[u8]] = &[
        b"ab",
        b"hello",
        b"sixteen_bytes_16",
        b"seventeen_bytes17",
        b"twenty_bytes_exact!!",
        b"thirty_two_bytes_exact_length_32",
    ];

    for &entry in entries {
        // 1. `range(48..65)`, `append_range(48..65)`, and `range_views(48..65)` where rows
        //    48..64 are empty (`""`) and row 64 is `entry`, giving `out_len == entry.len()`
        //    (< 16 or < 32) on a 17-row range that enters `gather_from_flat_dict_range`.
        let mut rows: Vec<&[u8]> = vec![b""; 64];
        rows.extend(std::iter::repeat_n(entry, 128));
        rows.extend(std::iter::repeat_n(
            &b"extra_long_dictionary_entry_to_ensure_whole_dict"[..],
            64,
        ));
        let block = codec.encode(&rows).unwrap();
        let page = block.as_page();
        assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);

        let mut data = Vec::new();
        let mut offsets = Vec::new();
        page.decode()
            .range(48..65, &mut data, &mut offsets)
            .unwrap();
        assert_eq!(data.as_slice(), entry);
        assert_eq!(offsets.len(), 18);
        assert!(offsets[..17].iter().all(|&o| o == 0));
        assert_eq!(offsets[17] as usize, entry.len());

        let mut appended = b"prefix:".to_vec();
        page.decode()
            .append_range(48..65, &mut appended, &mut offsets)
            .unwrap();
        assert_eq!(&appended[..7], b"prefix:");
        assert_eq!(&appended[7..], entry);

        let mut view_data = Vec::new();
        let mut views = Vec::new();
        let has_outlined = page
            .decode()
            .range_views(48..65, 0, &mut view_data, &mut views)
            .unwrap();
        assert_eq!(views.len(), 17);
        assert_eq!(has_outlined, entry.len() > 12);
        assert!(views[..16].iter().all(|&v| v == 0));
        let last_len = (views[16] & 0xFFFF_FFFF) as usize;
        assert_eq!(last_len, entry.len());

        // 2. `all_views` on a 4161-row block: the final tile (`4096..4161`) has 64 empty rows
        //    followed by 1 `entry` row, so the tile output slice has length `entry.len()`.
        let mut tiled_rows: Vec<&[u8]> = vec![entry; 4096];
        tiled_rows.extend(std::iter::repeat_n(&b""[..], 64));
        tiled_rows.push(entry);
        let tiled_block = codec.encode(&tiled_rows).unwrap();
        let tiled_page = tiled_block.as_page();
        assert_eq!(tiled_page.anchor_mode(), AnchorMode::WholeDictionary);
        let mut all_view_data = Vec::new();
        let mut all_views = Vec::new();
        let tiled_outlined = tiled_page
            .decode()
            .all_views(0, &mut all_view_data, &mut all_views);
        assert_eq!(all_views.len(), 4161);
        assert_eq!(tiled_outlined, entry.len() > 12);
        assert!(all_views[4096..4160].iter().all(|&v| v == 0));
        assert_eq!((all_views[4160] & 0xFFFF_FFFF) as usize, entry.len());

        // 3. Canonical untrusted `FrsePage::open` with `all` / `all_into` when the entire page's
        //    `total_raw_bytes == entry.len()` (< 16 or < 32): 64 `""` rows + 1 `entry` row.
        let (dict_off, dict_len) = crate::section_span(block.as_bytes(), 1).unwrap();
        let dict_page_bytes = &block.as_bytes()[dict_off..dict_off + dict_len];
        // Dictionary entries are sorted-unique: ID 0 is `""`, ID 1 is `entry` or the extra entry.
        let wd = page.whole_dictionary().unwrap();
        let mut entry_id = None;
        wd.for_each_entry(|id, val| {
            if val == entry {
                entry_id = Some(id);
            }
        });
        let entry_id = u16::try_from(entry_id.unwrap()).unwrap();
        let card = wd.dictionary_count();
        let bw = u8::try_from(u32::BITS - (card - 1).leading_zeros()).unwrap();
        // Canonical ALL_CONST | CONST_U16 MiniBlockIds: 2 groups (64 x ID 0, 1 x entry_id).
        let mut ids_bytes = vec![bw, 0x03, 0, 0];
        ids_bytes.extend_from_slice(&0u16.to_le_bytes());
        ids_bytes.extend_from_slice(&entry_id.to_le_bytes());

        let mut canonical = Vec::new();
        canonical.extend_from_slice(b"FRSE");
        canonical.push(1); // version
        canonical.push((1 << 1) | (1 << 2)); // DICT_PAGE | DICT_IDS
        let mut flags = 1u16; // FLAG_IS_WHOLE_DICT
        if entry.is_ascii() {
            flags |= 1 << 8; // FLAG_ALL_ASCII
        }
        canonical.extend_from_slice(&flags.to_le_bytes());
        canonical.extend_from_slice(&65u32.to_le_bytes());
        canonical.extend_from_slice(&u32::try_from(entry.len()).unwrap().to_le_bytes());
        canonical.extend_from_slice(&u32::try_from(dict_page_bytes.len()).unwrap().to_le_bytes());
        canonical.extend_from_slice(&u32::try_from(ids_bytes.len()).unwrap().to_le_bytes());
        canonical.extend_from_slice(dict_page_bytes);
        canonical.extend_from_slice(&ids_bytes);

        let opened = FrsePage::open(&canonical, &DecodeOptions::new()).unwrap();
        let mut out_all = Vec::new();
        let mut offs_all = Vec::new();
        opened.decode().all(&mut out_all, &mut offs_all);
        assert_eq!(out_all.as_slice(), entry);
        assert_eq!(offs_all.len(), 66);
        assert!(offs_all[..65].iter().all(|&o| o == 0));
        assert_eq!(offs_all[65] as usize, entry.len());

        let mut out_into = vec![0xAAu8; entry.len()];
        let mut offs_into = vec![u32::MAX; 66];
        let written = opened
            .decode()
            .all_into(&mut out_into, &mut offs_into)
            .unwrap();
        assert_eq!(written as usize, entry.len());
        assert_eq!(out_into.as_slice(), entry);
        assert_eq!(offs_into, offs_all);
    }
}
