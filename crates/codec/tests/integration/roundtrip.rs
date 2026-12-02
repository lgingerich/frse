use baselines::corpus::{Regime, generate_column};
use codec::{
    AblationFlags, AnchorMode, CodecConfig, Preset, SeedDictionary, SlaObjective, VectraBlock,
    VectraCodec, WarehouseProfiler,
};

pub(crate) fn verify_block_roundtrip_and_queries(
    blk: &VectraBlock,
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
    let Ok(decoded_blk) = VectraBlock::from_bytes(&wire, seed) else {
        panic!("wire deserialization must succeed");
    };
    assert_eq!(decoded_blk.num_rows(), rows.len());
    assert_eq!(decoded_blk.is_empty(), rows.is_empty());
    assert_eq!(decoded_blk.total_raw_bytes(), blk.total_raw_bytes());
    assert_eq!(decoded_blk.anchor_mode(), blk.anchor_mode());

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

    // The in-memory block keeps its encode-time ablations; the deserialized one uses defaults.
    verify_reads_and_queries(blk, rows);
    verify_reads_and_queries(&decoded_blk, rows);
}

fn verify_reads_and_queries(blk: &VectraBlock, rows: &[&[u8]]) {
    // 3. O(1) decode_row & byte_len on sampled/all rows.
    let step = (rows.len() / 200).max(1);
    let mut row_buf = Vec::new();
    for i in (0..rows.len()).step_by(step) {
        assert_eq!(
            blk.byte_len(i),
            rows[i].len(),
            "byte_len mismatch at row {i}"
        );
        blk.decode_row(i, &mut row_buf);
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
        blk.filter_eq(needle, &mut bm);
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

        blk.filter_starts_with(needle, &mut bm);
        for (i, &r) in rows.iter().enumerate() {
            let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
            let want = r.starts_with(needle);
            assert_eq!(got, want, "filter_starts_with mismatch at row {i}");
        }

        blk.filter_lt(needle, &mut bm);
        for (i, &r) in rows.iter().enumerate() {
            let got = ((bm[i >> 6] >> (i & 63)) & 1) != 0;
            let want = r < needle.as_slice();
            assert_eq!(got, want, "filter_lt mismatch at row {i}");
        }

        blk.filter_contains(needle, &mut bm);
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
        assert_eq!(blk.row_eq(i, j), rows[i] == rows[j], "row_eq({i}, {j})");
        assert_eq!(
            blk.cmp_rows(i, j),
            rows[i].cmp(rows[j]),
            "cmp_rows({i}, {j})"
        );
        assert_eq!(blk.gt(i, rows[j]), rows[i] > rows[j], "gt({i}, rows[{j}])");
        assert_eq!(
            blk.contains(i, rows[j]),
            rows[j].is_empty() || rows[i].windows(rows[j].len()).any(|w| w == rows[j]),
            "contains({i}, rows[{j}])"
        );
        if rows[i] == rows[j] {
            assert_eq!(blk.hash_row(i), blk.hash_row(j), "hash_row consistency");
        }
    }
}

#[test]
fn edge_cases_and_adversarial_inputs() {
    let codec = VectraCodec::default();

    // 1. Empty block.
    let empty: Vec<&[u8]> = Vec::new();
    verify_block_roundtrip_and_queries(&codec.encode(&empty), &empty, None);

    // 2. Single empty row & many empty rows.
    let empties: Vec<&[u8]> = vec![b""; 100];
    verify_block_roundtrip_and_queries(&codec.encode(&empties), &empties, None);

    // 3. 1-byte rows covering all 256 byte values including 0x00 and 0xFF.
    let all_single_bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let refs: Vec<&[u8]> = all_single_bytes.iter().map(Vec::as_slice).collect();
    verify_block_roundtrip_and_queries(&codec.encode(&refs), &refs, None);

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
    for preset in [
        Preset::FastestDecode,
        Preset::BalancedDefault,
        Preset::HighRatio,
        Preset::FastestIngest,
    ] {
        let c = VectraCodec::with_config(CodecConfig::from(preset));
        verify_block_roundtrip_and_queries(&c.encode(&mixed_refs), &mixed_refs, None);
    }
}

#[test]
fn all_8_regimes_all_presets_and_queries() {
    for regime in Regime::ALL {
        let col = generate_column(regime, 128 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(1500)];

        for preset in [
            Preset::FastestDecode,
            Preset::BalancedDefault,
            Preset::HighRatio,
            Preset::FastestIngest,
        ] {
            let codec = VectraCodec::with_config(CodecConfig::from(preset));
            let blk = codec.encode(slice);
            verify_block_roundtrip_and_queries(&blk, slice, None);
        }
    }
}

#[test]
fn warehouse_profiler_and_seed_dictionary_roundtrip() {
    for regime in Regime::ALL {
        let col = generate_column(regime, 256 * 1024);
        let rows = col.rows();
        let sample = &rows[..rows.len().min(1000)];
        let page = &rows[rows.len() / 2..(rows.len() / 2 + 500).min(rows.len())];

        for obj in [
            SlaObjective::MaxDecodeSpeed,
            SlaObjective::Balanced,
            SlaObjective::MaxCompressionRatio,
            SlaObjective::MaxEncodeSpeed,
        ] {
            let report = WarehouseProfiler::analyze(sample, obj);
            let codec = VectraCodec::with_config(report.recommended_config);
            let blk = if let Some(seed) = &report.seed_dictionary {
                codec.encode_with_seed(page, seed)
            } else {
                codec.encode(page)
            };
            verify_block_roundtrip_and_queries(&blk, page, report.seed_dictionary.as_ref());
        }
    }
}

/// Regression test: passing a `SeedDictionary` to a `Stride8Prefix` or `MinedPrefix` block whose
/// residuals are purely Radix/Raw (zero `Sym` usage) must NOT set `uses_external_seed = true`
/// while dropping `sym_dict`, otherwise `from_bytes(..., Some(seed))` would read missing
/// `row_payload_offsets`.
#[test]
fn prefix_modes_with_unused_external_seed_roundtrip() {
    // Build a full-alphabet seed dictionary from text so it covers all bytes.
    let train_data: Vec<Vec<u8>> = (0..200)
        .map(|i| format!("https://example.com/resource/item/{i:08x}/detail?v=1").into_bytes())
        .collect();
    let train_refs: Vec<&[u8]> = train_data.iter().map(Vec::as_slice).collect();
    let report = WarehouseProfiler::analyze(&train_refs, SlaObjective::MaxCompressionRatio);
    let Some(seed) = report.seed_dictionary.as_ref() else {
        panic!("profiler should produce a seed dictionary");
    };
    let codec = VectraCodec::with_config(report.recommended_config);

    // 1. Stride8Prefix with pure hex residuals (beats Sym via Nibble16 -> zero Sym residuals).
    let stride8_rows: Vec<Vec<u8>> = (0..256u32)
        .map(|i| {
            format!(
                "https://cdn.example.org/objects/sha256/{:016x}{:016x}",
                u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u64::from(i ^ 0x55AA).wrapping_mul(0xBF58_476D_1CE4_E5B9),
            )
            .into_bytes()
        })
        .collect();
    let stride8_refs: Vec<&[u8]> = stride8_rows.iter().map(Vec::as_slice).collect();
    let blk_s8 = codec.encode_with_seed(&stride8_refs, seed);
    assert_eq!(blk_s8.anchor_mode(), AnchorMode::Stride8Prefix);
    verify_block_roundtrip_and_queries(&blk_s8, &stride8_refs, Some(seed));

    // 2. MinedPrefix (unsorted interleaved hot prefixes) with pure hex residuals.
    let prefixes = [
        "https://storage-alpha.example.net/v2/blobs/",
        "https://storage-bravo.example.net/v2/blobs/",
        "https://storage-charl.example.net/v2/blobs/",
    ];
    let mined_rows: Vec<Vec<u8>> = (0..300u32)
        .map(|i| {
            let p = prefixes[(i as usize) % prefixes.len()];
            format!(
                "{p}{:016x}{:016x}",
                u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                u64::from(i.wrapping_add(17)).wrapping_mul(0x94D0_49BB_1331_11EB),
            )
            .into_bytes()
        })
        .collect();
    let mined_refs: Vec<&[u8]> = mined_rows.iter().map(Vec::as_slice).collect();
    let blk_mp = codec.encode_with_seed(&mined_refs, seed);
    assert_eq!(blk_mp.anchor_mode(), AnchorMode::MinedPrefix);
    verify_block_roundtrip_and_queries(&blk_mp, &mined_refs, Some(seed));
}

#[test]
fn all_ablations_roundtrip_exact() {
    let col = generate_column(Regime::UnsortedUrls, 96 * 1024);
    let rows = col.rows();
    let slice = &rows[..rows.len().min(800)];

    let variants = [
        AblationFlags {
            enable_anchors: false,
            ..AblationFlags::default()
        },
        AblationFlags {
            enable_radix: false,
            ..AblationFlags::default()
        },
        AblationFlags {
            enable_ilp4: false,
            ..AblationFlags::default()
        },
        AblationFlags {
            enable_wide_phrases: false,
            ..AblationFlags::default()
        },
        AblationFlags {
            enable_compressed_queries: false,
            ..AblationFlags::default()
        },
    ];
    for abl in variants {
        let cfg = CodecConfig {
            ablations: abl,
            ..CodecConfig::default()
        };
        let codec = VectraCodec::with_config(cfg);
        verify_block_roundtrip_and_queries(&codec.encode(slice), slice, None);
    }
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
        let blk = VectraCodec::default().encode(&rows);
        let mut bm = Vec::new();
        for a in b"0123456789abcdef" {
            for b in b"0123456789abcdef" {
                let needle = [*a, *b];
                blk.filter_contains(&needle, &mut bm);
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
            for enable_ilp4 in [true, false] {
                let cfg = CodecConfig {
                    ablations: AblationFlags {
                        enable_ilp4,
                        ..AblationFlags::default()
                    },
                    ..CodecConfig::default()
                };
                let blk = VectraCodec::with_config(cfg).encode(slice);
                saw_expected_mode |= blk.anchor_mode() == expected_mode;
                let mut out = Vec::new();
                let mut offs = Vec::new();
                blk.decode_all(&mut out, &mut offs);
                let mut row_buf = Vec::new();
                for (i, &want) in slice.iter().enumerate() {
                    let got = &out[offs[i] as usize..offs[i + 1] as usize];
                    assert_eq!(got, want, "{regime:?} n={n} ilp4={enable_ilp4} row {i}");
                    blk.decode_row(i, &mut row_buf);
                    assert_eq!(row_buf.as_slice(), want, "{regime:?} n={n} decode_row {i}");
                }
            }
        }
        assert!(
            saw_expected_mode,
            "{regime:?} never produced {expected_mode:?}"
        );
    }
}

/// `HashMap` iteration order is randomized per map, so any selection that depends on it makes
/// the encoder emit different bytes for identical input. Encoding must be deterministic.
#[test]
fn encoding_is_deterministic() {
    for regime in Regime::ALL {
        let col = generate_column(regime, 64 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(1500)];
        for preset in [Preset::BalancedDefault, Preset::HighRatio] {
            let codec = VectraCodec::with_config(CodecConfig::from(preset));
            let first = codec.encode(slice).to_bytes();
            for attempt in 0..16 {
                assert!(
                    codec.encode(slice).to_bytes() == first,
                    "{regime:?}/{preset:?} encode #{attempt} differs from the first"
                );
            }
        }
    }
}
