use crate::corpus::{Regime, generate_column};
use crate::roundtrip::verify_block_roundtrip_and_queries;
use frse::{
    AnchorMode, CodecConfig, CodecScratch, FrseCodec, ResidualMode, SeedDictionary, SymWidth,
    release_thread_scratch,
};

/// 1.C: Wire accounting for `Sym` vs `Raw` must include compact token-offset arrays and the exact
/// inline/seed dictionary overhead, so short high-entropy strings never pay `Sym` inflation.
#[test]
fn short_high_entropy_rows_prefer_raw_over_inflated_sym() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    // 256 short 5-byte binary rows spanning all 256 byte values: a SymDict + token offsets would
    // cost hundreds of extra bytes on top of 1280 raw bytes, so Raw must win.
    let storage: Vec<Vec<u8>> = (0..256usize)
        .map(|i| {
            let mut row = Vec::with_capacity(5);
            row.push(i as u8);
            for _ in 0..4 {
                row.push((next_u64() >> 56) as u8);
            }
            row
        })
        .collect();
    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let raw_bytes: usize = refs.iter().map(|r| r.len()).sum();

    let blk = FrseCodec::default().encode(&refs).unwrap();
    assert_eq!(blk.residual_mode(), ResidualMode::Raw);
    // 11B header + (1 + 256)B row_lens + 4B payload len + raw_bytes.
    assert!(
        blk.compressed_bytes() <= raw_bytes + 300,
        "short incompressible rows bloated to {}B (raw={raw_bytes}B)",
        blk.compressed_bytes()
    );
    verify_block_roundtrip_and_queries(&blk, &refs, None);
}

/// 1.C & 1.G: When a `PrefixFrame` block uses non-`Sym` residuals (`Radix4`/`Radix64`/`Raw`),
/// tiny anchors must stay uncompressed rather than attaching an unprofitable `SymDict`.
#[test]
fn prefix_frame_non_sym_residuals_skip_unprofitable_anchor_sym_dict() {
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut next_hex = |n: usize| -> String {
        (0..n)
            .map(|_| {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                char::from(b"0123456789abcdef"[(rng >> 60) as usize])
            })
            .collect()
    };

    // PrefixDict with 2 short prefixes (~32 bytes total anchors) + pure hex residuals (Nibble16).
    let prefixes = ["acct_us_east_", "acct_eu_west_"];
    let storage: Vec<Vec<u8>> = (0..256usize)
        .map(|i| format!("{}{}", prefixes[i % 2], next_hex(24)).into_bytes())
        .collect();
    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();

    let blk = FrseCodec::default().encode(&refs).unwrap();
    assert_eq!(blk.anchor_mode(), AnchorMode::PrefixDict);
    assert!(matches!(
        blk.residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16
    ));
    // Must not have attached a SymDict just to compress 26 bytes of anchors.
    assert_eq!(blk.sym_count(), 0);
    verify_block_roundtrip_and_queries(&blk, &refs, None);
}

/// 1.D: A `U12` `SeedDictionary` trained on pure ASCII text includes all 256 single-byte fallback
/// symbols so subsequent pages containing unseen binary / non-ASCII UTF-8 bytes still encode with
/// the external seed and roundtrip cleanly (including after `SeedDictionary::from_bytes`).
#[test]
fn u12_seed_dictionary_covers_unseen_binary_bytes_on_future_pages() {
    // Rich ASCII vocabulary (> 80 distinct printable ASCII chars, 500 distinct tokens across
    // 4000 rows) so `Radix64` cannot apply and `SeedDictionary::train` selects `SymWidth::U12`
    // while seeing only printable ASCII bytes `0x20..=0x7E`.
    const ASCII: &[u8] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*()-_=+[]{}|;:',.<>?/~`";
    let vocab: Vec<String> = (0..500usize)
        .map(|i| {
            let c0 = char::from(ASCII[(i * 7) % ASCII.len()]);
            let c1 = char::from(ASCII[(i * 13 + 5) % ASCII.len()]);
            let c2 = char::from(ASCII[(i * 29 + 11) % ASCII.len()]);
            let c3 = char::from(ASCII[(i * 43 + 17) % ASCII.len()]);
            format!("W{i:03}{c0}{c1}{c2}{c3}")
        })
        .collect();
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_idx = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng >> 32) as usize) % vocab.len()
    };
    let train_storage: Vec<Vec<u8>> = (0..4000usize)
        .map(|_| {
            format!(
                "{} {} {} {} {} {}",
                vocab[next_idx()],
                vocab[next_idx()],
                vocab[next_idx()],
                vocab[next_idx()],
                vocab[next_idx()],
                vocab[next_idx()]
            )
            .into_bytes()
        })
        .collect();
    let train_refs: Vec<&[u8]> = train_storage.iter().map(Vec::as_slice).collect();

    let cfg = CodecConfig {
        max_symbols: 2048,
        train_rounds: 4,
        checksum: false,
    };
    let seed = SeedDictionary::train(&train_refs, &cfg);
    assert_eq!(seed.sym_width(), SymWidth::U12);
    assert!(seed.sym_count() > 256);

    // Roundtrip the seed through wire bytes (exercises lazy `OnceLock<SymEncoder>` init).
    let seed_wire = seed.to_bytes();
    let Ok(rt_seed) = SeedDictionary::from_bytes(&seed_wire) else {
        panic!("SeedDictionary::from_bytes must succeed");
    };
    assert_eq!(rt_seed.fingerprint(), seed.fingerprint());

    // Build a future page combining trained ASCII rows with unseen raw bytes (0x00, 0xFF, UTF-8).
    let mut page_storage: Vec<Vec<u8>> = train_storage[..300].to_vec();
    page_storage[0].extend_from_slice(&[0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF]);
    page_storage[1].extend_from_slice(" — café naïve 日本語 🚀".as_bytes());
    let page_refs: Vec<&[u8]> = page_storage.iter().map(Vec::as_slice).collect();

    let codec = FrseCodec::with_config(cfg);
    let blk1 = codec.encode_with_seed(&page_refs, &seed).unwrap();
    let blk2 = codec.encode_with_seed(&page_refs, &rt_seed).unwrap();
    assert!(blk1.uses_external_seed());
    assert!(blk2.uses_external_seed());
    assert_eq!(blk1.to_bytes(), blk2.to_bytes());
    verify_block_roundtrip_and_queries(&blk1, &page_refs, Some(&rt_seed));
}

/// 1.D: `WholeDict` can compress its anchor dictionary with an external `SeedDictionary` when
/// profitable, eliminating the inline `SymDict` wire overhead on every page.
#[test]
fn whole_dict_uses_external_seed_dictionary_when_profitable() {
    // 80 distinct long structured strings repeated across 2000 rows -> WholeDict + compressed
    // anchors (~6 KB unique anchor bytes), where an external seed saves the inline SymDict.
    let dict_vals: Vec<Vec<u8>> = (0..80usize)
        .map(|i| {
            format!(
                "{{\"service\":\"checkout-api-v2\",\"region\":\"us-east-1\",\"endpoint\":\"/api/v2/orders/status\",\"status\":\"ok\",\"shard\":\"shard-{i:03}\"}}"
            )
            .into_bytes()
        })
        .collect();
    let rows_storage: Vec<Vec<u8>> = (0..2000usize)
        .map(|i| dict_vals[(i * 13 + 7) % dict_vals.len()].clone())
        .collect();
    let refs: Vec<&[u8]> = rows_storage.iter().map(Vec::as_slice).collect();

    let cfg = CodecConfig::default();
    let seed = SeedDictionary::train(&refs, &cfg);
    let codec = FrseCodec::with_config(cfg);
    let blk = codec.encode_with_seed(&refs, &seed).unwrap();

    assert_eq!(blk.anchor_mode(), AnchorMode::WholeDict);
    assert!(blk.uses_external_seed());
    verify_block_roundtrip_and_queries(&blk, &refs, Some(&seed));

    // External seed must actually save wire bytes vs inline SymDict on the same WholeDict page.
    let unseeded = codec.encode(&refs).unwrap();
    assert_eq!(unseeded.anchor_mode(), AnchorMode::WholeDict);
    assert!(
        blk.compressed_bytes() < unseeded.compressed_bytes(),
        "seeded WholeDict ({}B) should beat unseeded ({}B)",
        blk.compressed_bytes(),
        unseeded.compressed_bytes()
    );
}

/// 1.F: Explicit `CodecScratch` (`encode_with_scratch`, `encode_with_seed_and_scratch`,
/// `decode_all_with_scratch`) and `release_thread_scratch()` produce bit-exact results across
/// every anchor mode.
#[test]
fn explicit_codec_scratch_and_tls_release_are_bit_exact() {
    let mut scratch = CodecScratch::new();
    let cfg = CodecConfig::default();
    let codec = FrseCodec::with_config(cfg);

    for regime in Regime::ALL {
        let col = generate_column(regime, 64 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(400)];

        let blk_tls = codec.encode(slice).unwrap();
        let blk_explicit = codec.encode_with_scratch(slice, &mut scratch).unwrap();
        assert_eq!(
            blk_tls.to_bytes(),
            blk_explicit.to_bytes(),
            "{regime:?}: encode_with_scratch must be bit-exact with encode"
        );

        let mut out_tls = Vec::new();
        let mut offs_tls = Vec::new();
        blk_tls.decode_all(&mut out_tls, &mut offs_tls);

        let mut out_sc = Vec::new();
        let mut offs_sc = Vec::new();
        blk_explicit.decode_all_with_scratch(&mut out_sc, &mut offs_sc, &mut scratch);
        assert_eq!(out_tls, out_sc);
        assert_eq!(offs_tls, offs_sc);

        let seed = SeedDictionary::train(slice, &cfg);
        let blk_seed_tls = codec.encode_with_seed(slice, &seed).unwrap();
        let blk_seed_sc = codec
            .encode_with_seed_and_scratch(slice, &seed, &mut scratch)
            .unwrap();
        assert_eq!(
            blk_seed_tls.to_bytes(),
            blk_seed_sc.to_bytes(),
            "{regime:?}: encode_with_seed_and_scratch must be bit-exact"
        );
    }

    // Releasing thread-local scratch must be safe and allow subsequent TLS encodes/decodes.
    release_thread_scratch();
    let col = generate_column(Regime::SortedUrls, 32 * 1024);
    let rows = col.rows();
    let blk = codec.encode(&rows).unwrap();
    verify_block_roundtrip_and_queries(&blk, &rows, None);
    release_thread_scratch();
}

/// 1.F (review fix): `CodecScratch` allocates its internal buffers lazily only when a `Sym`
/// encode or 2-pass `PrefixFrame + Sym` decode actually runs.
#[test]
fn codec_scratch_allocates_lazily_only_on_first_use() {
    let mut scratch = CodecScratch::new();
    assert!(format!("{scratch:?}").contains("sym_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    let codec = FrseCodec::default();
    let empty = codec.encode_with_scratch(&[], &mut scratch).unwrap();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    empty.decode_all_with_scratch(&mut out, &mut offs, &mut scratch);
    assert!(format!("{scratch:?}").contains("sym_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    // Fast-path WholeDict (constant run) touches neither SymScratch nor PrefixDecodeScratch.
    let constant = vec![b"steady_state_value".as_slice(); 512];
    let wd = codec.encode_with_scratch(&constant, &mut scratch).unwrap();
    assert_eq!(wd.anchor_mode(), AnchorMode::WholeDict);
    wd.decode_all_with_scratch(&mut out, &mut offs, &mut scratch);
    assert!(format!("{scratch:?}").contains("sym_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    // SortedUrls uses Stride8Prefix + Sym -> lazily allocates both buffers on demand.
    let urls = generate_column(Regime::SortedUrls, 64 * 1024);
    let url_rows = urls.rows();
    let blk = codec.encode_with_scratch(&url_rows, &mut scratch).unwrap();
    assert!(format!("{scratch:?}").contains("sym_allocated: true"));
    blk.decode_all_with_scratch(&mut out, &mut offs, &mut scratch);
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: true"));
}

/// 1.H (review fix): `contains` and `filter_contains` must find periodic needles of length >= 5
/// even after a partial left-half mismatch (Crochemore-Perrin Two-Way periodic branch).
#[test]
fn periodic_needles_after_partial_mismatch_match_in_contains_queries() {
    let rows: Vec<&[u8]> = vec![
        b"cbababa",
        b"bbababa",
        b"ababa",
        b"cbabab",
        b"x/api/v1/api/v1/api/v1/end",
        b"z/api/v1/api/v2/end",
    ];
    let blk = FrseCodec::default().encode(&rows).unwrap();
    for (needle, expected_hits) in [
        (b"ababa".as_slice(), vec![0usize, 1, 2]),
        (b"/api/v1/api/v1".as_slice(), vec![4usize]),
    ] {
        let mut bm = Vec::new();
        blk.filter_contains(needle, None, &mut bm);
        for r in 0..rows.len() {
            let want = expected_hits.contains(&r);
            assert_eq!(blk.contains(r, needle), want, "contains({r}, {needle:?})");
            let got = ((bm[r / 64] >> (r % 64)) & 1) != 0;
            assert_eq!(got, want, "filter_contains({r}, {needle:?})");
        }
    }
}

/// Helper: assert a filter bitmap matches a brute-force predicate on every row (and has no dirty
/// trailing bits past `rows.len()`).
fn assert_bitmap_matches(rows: &[&[u8]], bm: &[u64], pred: impl Fn(&[u8]) -> bool, ctx: &str) {
    assert_eq!(bm.len(), rows.len().div_ceil(64), "{ctx}: word count");
    for (r, &row) in rows.iter().enumerate() {
        let want = pred(row);
        let got = ((bm[r / 64] >> (r % 64)) & 1) != 0;
        assert_eq!(
            got,
            want,
            "{ctx}: row {r} ({:?})",
            String::from_utf8_lossy(row)
        );
    }
    let rem = rows.len() % 64;
    if rem != 0
        && let Some(&last) = bm.last()
    {
        assert_eq!(last >> rem, 0, "{ctx}: dirty tail bits");
    }
}

/// 2.D: `SkeletonNibble16` unified `decode_row_simd` across all length boundaries
/// (`var_len <= 30`, `var_len == 32 && total_len <= 48`, and `> 32 / > 48`), both clean and with
/// PFOR exceptions, across 4-quarter ILP (`num_rows = 80`) and linear (`num_rows = 16`) paths.
#[test]
fn skeleton_nibble16_simd_boundaries_with_and_without_pfor_exceptions() {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_hex = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        b"0123456789abcdef"[(rng >> 60) as usize]
    };

    // Each shape: (name, total_len, const_positions) producing var_len in {19, 32, 32, 44, 56}.
    let cases: &[(&str, usize, &[usize])] = &[
        ("iso_var19_tot24", 24, &[4, 7, 10, 13, 16]),
        ("uuid_var32_tot36", 36, &[8, 13, 18, 23]),
        (
            "fast_edge_var32_tot48",
            48,
            &[0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45],
        ),
        ("general_var44_tot52", 52, &[4, 11, 18, 25, 32, 39, 46, 51]),
        ("max_var56_tot64", 64, &[7, 15, 23, 31, 39, 47, 55, 63]),
    ];

    let codec = FrseCodec::default();
    for &(name, total_len, const_pos) in cases {
        for &dirty in &[false, true] {
            for &num_rows in &[16usize, 80] {
                let mut storage: Vec<Vec<u8>> = (0..num_rows)
                    .map(|_| {
                        let mut row = Vec::with_capacity(total_len);
                        for i in 0..total_len {
                            if const_pos.contains(&i) {
                                row.push(b'-');
                            } else {
                                row.push(next_hex());
                            }
                        }
                        row
                    })
                    .collect();

                if dirty {
                    // Inject <= 2% PFOR exceptions covering empty, short, and long non-template rows.
                    storage[0] = Vec::new();
                    if num_rows > 40 {
                        storage[41] = b"EXCEPTION_ROW_OUTSIDE_ALPHA".to_vec();
                    }
                }

                let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
                let blk = codec.encode(&refs).unwrap();
                assert_eq!(
                    blk.residual_mode(),
                    ResidualMode::SkeletonNibble16,
                    "{name} dirty={dirty} n={num_rows} should pick SkeletonNibble16"
                );
                verify_block_roundtrip_and_queries(&blk, &refs, None);

                // Targeted filter checks on normal rows, delimiter-bearing needles, and exceptions.
                let sample_row = refs[1];
                let mut bm = Vec::new();
                for probe in [
                    sample_row,
                    b"".as_slice(),
                    b"EXCEPTION_ROW_OUTSIDE_ALPHA".as_slice(),
                    b"zzzz-nonexistent".as_slice(),
                ] {
                    blk.filter_eq(probe, None, &mut bm);
                    assert_bitmap_matches(&refs, &bm, |r| r == probe, &format!("{name}/eq"));
                }
                for pref in [
                    &sample_row[..1],
                    &sample_row[..8],
                    &sample_row[..total_len.min(20)],
                    b"EXC".as_slice(),
                ] {
                    blk.filter_starts_with(pref, None, &mut bm);
                    assert_bitmap_matches(
                        &refs,
                        &bm,
                        |r| r.starts_with(pref),
                        &format!("{name}/sw"),
                    );
                }
                for bound in [
                    b"".as_slice(),
                    &sample_row[..1],
                    sample_row,
                    b"~".as_slice(),
                ] {
                    blk.filter_lt(bound, None, &mut bm);
                    assert_bitmap_matches(&refs, &bm, |r| r < bound, &format!("{name}/lt"));
                }
                for needle in [
                    &sample_row[1..4],
                    &sample_row[const_pos[0]..const_pos[0] + 3.min(total_len - const_pos[0])],
                    b"EXCEPTION".as_slice(),
                    b"000000".as_slice(),
                ] {
                    blk.filter_contains(needle, None, &mut bm);
                    assert_bitmap_matches(
                        &refs,
                        &bm,
                        |r| r.windows(needle.len()).any(|w| w == needle),
                        &format!("{name}/contains"),
                    );
                }
            }
        }
    }
}

/// 2.D: `Nibble16` generalized chunked 16B SIMD `filter_contains` across odd and even decoded
/// lengths `>= 32` (`comp.len() >= 16`) including chunk-boundary crossings and odd-tail padding.
#[test]
fn nibble16_compressed_contains_across_odd_and_even_long_lengths() {
    let mut rng = 0xA5A5_5A5A_F00D_CAFEu64;
    let mut next_hex = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        b"0123456789abcdef"[(rng >> 60) as usize]
    };

    let lens = [16usize, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 129];
    let mut storage: Vec<Vec<u8>> = (0..112usize)
        .map(|i| {
            let len = lens[i % lens.len()];
            (0..len).map(|_| next_hex()).collect()
        })
        .collect();
    // Plant deterministic boundary needles in an odd-length row (len=65 -> comp=33) and an
    // even-length row (len=96 -> comp=48), plus one PFOR exception.
    let odd_idx = 10; // lens[10] == 65
    assert_eq!(storage[odd_idx].len(), 65);
    storage[odd_idx][30..35].copy_from_slice(b"abcde"); // crosses 16B compressed chunk boundary
    storage[odd_idx][62..65].copy_from_slice(b"fed"); // very tail of odd-length row (high pad nibble = 0 -> 0)
    let even_idx = 12; // lens[12] == 96
    assert_eq!(storage[even_idx].len(), 96);
    storage[even_idx][62..67].copy_from_slice(b"98765");
    storage[even_idx][79..96].copy_from_slice(b"0123456789abcdef0");
    storage[0] = b"OUTLIER_EXCEPTION_WITH_fed0".to_vec();

    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let blk = FrseCodec::default().encode(&refs).unwrap();
    assert_eq!(blk.anchor_mode(), AnchorMode::Direct);
    assert_eq!(blk.residual_mode(), ResidualMode::Nibble16);
    verify_block_roundtrip_and_queries(&blk, &refs, None);

    let mut bm = Vec::new();
    for needle in [
        b"a".as_slice(),
        b"bc",
        b"abcde",
        b"fed",
        b"fed0", // trap: odd-length row ends with "fed" + high zero nibble (0); only exception matches!
        b"ed0",
        b"98765",
        b"0123456789abcdef0",
        b"OUTLIER",
        b"ffffffeeee",
    ] {
        blk.filter_contains(needle, None, &mut bm);
        assert_bitmap_matches(
            &refs,
            &bm,
            |r| r.windows(needle.len()).any(|w| w == needle),
            &format!("nibble16_contains/{}", String::from_utf8_lossy(needle)),
        );
    }
}

/// 2.D: Real encoded `WholeDict` blocks exercise `filter_eq_whole_dict` across `bit_width`
/// `0, 1, 2, 4, 5, 7, 8, 9, 10` (both SIMD `bw == 8` and direct `id == tid` for `bw != 8`).
#[test]
fn whole_dict_filter_eq_encoded_blocks_across_bit_widths() {
    let codec = FrseCodec::default();
    for &distinct in &[1usize, 2, 4, 16, 20, 100, 200, 300, 600] {
        let vocab: Vec<Vec<u8>> = (0..distinct)
            .map(|i| {
                if i == 0 && distinct > 1 {
                    Vec::new()
                } else {
                    format!("whole_dict_category_payload_entry_{i:04}").into_bytes()
                }
            })
            .collect();
        // Enough rows so WholeDict wins clearly, with a constant first 64-row group, packed
        // middle groups, and a partial trailing group (< 64 rows).
        let n_rows = (distinct * 6).max(165) | 1; // odd -> partial trailing group
        let mut storage = Vec::with_capacity(n_rows);
        for _ in 0..64 {
            storage.push(vocab[0].clone());
        }
        for i in 64..n_rows {
            storage.push(vocab[(i * 7 + 3) % distinct].clone());
        }
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&refs).unwrap();
        assert_eq!(
            blk.anchor_mode(),
            AnchorMode::WholeDict,
            "distinct={distinct} should select WholeDict"
        );

        let mut bm = Vec::new();
        for probe in [
            vocab[0].as_slice(),
            vocab[distinct / 2].as_slice(),
            vocab[distinct - 1].as_slice(),
            b"__missing_whole_dict_probe__".as_slice(),
        ] {
            blk.filter_eq(probe, None, &mut bm);
            assert_bitmap_matches(
                &refs,
                &bm,
                |r| r == probe,
                &format!("whole_dict_eq/distinct={distinct}"),
            );
        }
    }
}

/// 2.D: New `filter_eq` fast anchor/first-token verdict paths on `PrefixDict` and `Direct + Sym`
/// (`U8` and `U12`), including empty rows, exact anchor/single-token matches with longer prefix
/// siblings, multi-token ties, and all-Reject early exits.
#[test]
fn filter_eq_prefix_dict_and_direct_sym_early_verdicts() {
    // 1. PrefixDict with empty row, exact-anchor rows (res == ""), and anchor+residual rows.
    let mut rng = 0xDEAD_BEEF_1357_2468u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    let prefixes = [
        "https://alpha.example.com/v1/",
        "https://beta.example.com/v2/",
        "https://gamma.example.com/v3/",
    ];
    let mut pd_storage: Vec<Vec<u8>> = Vec::with_capacity(200);
    pd_storage.push(Vec::new()); // empty row (anchor 0 == "")
    pd_storage.push(prefixes[0].as_bytes().to_vec()); // exact anchor, empty residual
    pd_storage.push(format!("{}exact_match", prefixes[0]).into_bytes());
    pd_storage.push(format!("{}exact_match", prefixes[1]).into_bytes());
    for i in 4..200usize {
        let p = prefixes[i % prefixes.len()];
        let v = next_u64();
        pd_storage.push(format!("{p}item_{v:016x}_{i}").into_bytes());
    }
    let pd_refs: Vec<&[u8]> = pd_storage.iter().map(Vec::as_slice).collect();
    let pd_blk = FrseCodec::default().encode(&pd_refs).unwrap();
    assert_eq!(pd_blk.anchor_mode(), AnchorMode::PrefixDict);

    let mut bm = Vec::new();
    for probe in [
        b"".as_slice(),
        prefixes[0].as_bytes(),
        prefixes[1].as_bytes(),
        format!("{}exact_match", prefixes[0]).as_bytes(),
        format!("{}exact_mismt", prefixes[0]).as_bytes(), // same len, Undecided mismatch
        b"https://unknown.example.com/v9/",
    ] {
        pd_blk.filter_eq(probe, None, &mut bm);
        assert_bitmap_matches(
            &pd_refs,
            &bm,
            |r| r == probe,
            &format!("prefix_dict_eq/{}", String::from_utf8_lossy(probe)),
        );
    }

    // 2. Direct + Sym (`U8` and `U12`): rich 500-word vocabulary over 3500 rows so U12 beats U8.
    const ASCII: &[u8] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*()-_=+[]{}|;:',.<>?/~`";
    let sym_vocab: Vec<String> = (0..500usize)
        .map(|i| {
            let c0 = char::from(ASCII[(i * 7) % ASCII.len()]);
            let c1 = char::from(ASCII[(i * 13 + 5) % ASCII.len()]);
            let c2 = char::from(ASCII[(i * 29 + 11) % ASCII.len()]);
            let c3 = char::from(ASCII[(i * 43 + 17) % ASCII.len()]);
            format!("W{i:03}{c0}{c1}{c2}{c3}")
        })
        .collect();
    let mut sym_storage: Vec<Vec<u8>> = Vec::with_capacity(3500);
    sym_storage.push(Vec::new()); // empty row
    sym_storage.push(sym_vocab[0].as_bytes().to_vec()); // single-token Verdict::Accept candidate
    sym_storage.push(format!("{} {}", sym_vocab[0], sym_vocab[1]).into_bytes()); // shares 1st token, longer!
    sym_storage.push(format!("{} {}", sym_vocab[0], sym_vocab[2]).into_bytes()); // same-length sibling / Undecided
    for _ in 4..3500usize {
        let w0 = &sym_vocab[(next_u64() as usize) % sym_vocab.len()];
        let w1 = &sym_vocab[(next_u64() as usize) % sym_vocab.len()];
        let w2 = &sym_vocab[(next_u64() as usize) % sym_vocab.len()];
        let w3 = &sym_vocab[(next_u64() as usize) % sym_vocab.len()];
        let w4 = &sym_vocab[(next_u64() as usize) % sym_vocab.len()];
        sym_storage.push(format!("{w0} {w1} {w2} {w3} {w4}").into_bytes());
    }
    let sym_refs: Vec<&[u8]> = sym_storage.iter().map(Vec::as_slice).collect();

    for (max_symbols, want_width) in [(256usize, SymWidth::U8), (2048usize, SymWidth::U12)] {
        let cfg = CodecConfig {
            max_symbols,
            train_rounds: 4,
            checksum: false,
        };
        let blk = FrseCodec::with_config(cfg).encode(&sym_refs).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Direct);
        assert_eq!(blk.residual_mode(), ResidualMode::Sym);
        assert_eq!(blk.sym_width(), want_width);

        for probe in [
            b"".as_slice(),
            sym_refs[1],
            sym_refs[2],
            sym_refs[3],
            format!("{} {}", sym_vocab[0], sym_vocab[3]).as_bytes(),
            sym_refs[10],
            b"\xff\xfe_never_in_dict", // all-Reject early return
        ] {
            blk.filter_eq(probe, None, &mut bm);
            assert_bitmap_matches(
                &sym_refs,
                &bm,
                |r| r == probe,
                &format!("direct_sym_{want_width:?}_eq"),
            );
        }
    }
}

/// 2.D: New `filter_lt` anchor-LCP fast path on `Stride8Prefix`, covering empty rows, exact
/// anchor boundaries, `plen < anc_lcp` / `plen == anc_lcp` / `plen > anc_lcp`, `row_len == plen`
/// prefix ties, and partial trailing 8-row groups.
#[test]
fn filter_lt_stride8_prefix_early_verdicts_and_edge_cases() {
    // Sorted deep hierarchical paths across 45 distinct groups (365 rows -> partial final group)
    // so Stride8Prefix decisively beats PrefixDict.
    let mut storage: Vec<Vec<u8>> = Vec::with_capacity(365);
    storage.push(Vec::new()); // empty row
    storage.push(b"/".to_vec());
    for g in 0..45usize {
        let dir = format!(
            "/org/region_{:02}/cluster_{g:03}/service/endpoint/partition_{:04}",
            g / 5,
            g * 17 + 3
        );
        // Exact anchor, shorter prefix, and extended suffixes in the same 8-row neighborhood.
        storage.push(format!("/org/region_{:02}/cluster_{g:03}/service", g / 5).into_bytes());
        storage.push(dir.as_bytes().to_vec());
        for s in 0..6usize {
            storage.push(format!("{dir}/v{s}/record_{g:03}_{s:02}_payload").into_bytes());
        }
    }
    // 3 extra rows to form a partial trailing group (total 2 + 360 + 3 = 365 rows).
    storage.push(b"/zzz/tail_a".to_vec());
    storage.push(b"/zzz/tail_b".to_vec());
    storage.push(b"/zzz/tail_b/child".to_vec());
    storage.sort();

    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let blk = FrseCodec::default().encode(&refs).unwrap();
    assert_eq!(blk.anchor_mode(), AnchorMode::Stride8Prefix);
    verify_block_roundtrip_and_queries(&blk, &refs, None);

    let mut bm = Vec::new();
    let bounds: &[&[u8]] = &[
        b"",
        b"\x00",
        b"/",
        b"/org",
        b"/org/region_00",
        b"/org/region_00/cluster_000/service",
        b"/org/region_00/cluster_000/service/endpoint/partition_0003",
        b"/org/region_00/cluster_000/service/endpoint/partition_0003/v0",
        b"/org/region_04/cluster_020/service/endpoint/partition_0343",
        b"/org/region_04/cluster_020/service/endpoint/partition_0343/v3/record_020_03_payload",
        b"/org/region_04/cluster_020/service/endpoint/partition_0343/v3/record_020_03_payloae",
        b"/org/region_04/cluster_020/service/endpoint/partition_0343/v3/record_020_03_payloac",
        b"/org/region_05",
        b"/zzz/tail_b",
        b"/zzz/tail_b/",
        b"\xff",
    ];
    for &bound in bounds {
        blk.filter_lt(bound, None, &mut bm);
        assert_bitmap_matches(
            &refs,
            &bm,
            |r| r < bound,
            &format!("stride8_lt/{}", String::from_utf8_lossy(bound)),
        );
    }
}

/// 2.A: Collapsed `PrefixCursor` (`*Cursor32` for `max_len <= 32`, `*CursorGeneral` covering
/// both `33..=64` SIMD and `> 64` slice-copy) roundtrips identically across 4-quarter ILP
/// `Stride8Prefix` and `PrefixDict` decoders.
#[test]
fn prefix_cursor_tiers_32_64_and_long_roundtrip() {
    let codec = FrseCodec::default();
    for &(tier_name, pref_len) in &[("le32", 20usize), ("33_to_64", 48usize), ("gt64", 84usize)] {
        // 1. Stride8Prefix (sorted rows sharing a prefix of `pref_len` bytes).
        let mut s8_storage: Vec<Vec<u8>> = (0..128usize)
            .map(|i| {
                let mut row = vec![b'a' + ((i / 16) as u8); pref_len];
                row.extend_from_slice(format!("/item/{i:04}/suffix_{}", i * 31).as_bytes());
                row
            })
            .collect();
        s8_storage.sort();
        let s8_refs: Vec<&[u8]> = s8_storage.iter().map(Vec::as_slice).collect();
        let s8_blk = codec.encode(&s8_refs).unwrap();
        assert_eq!(
            s8_blk.anchor_mode(),
            AnchorMode::Stride8Prefix,
            "{tier_name}: expected Stride8Prefix"
        );
        verify_block_roundtrip_and_queries(&s8_blk, &s8_refs, None);

        // 2. PrefixDict (unsorted rows sharing 4 distinct ASCII prefixes of `pref_len` bytes
        //    followed by random hex residuals so PrefixDict + Nibble16 wins cleanly).
        let bases = [
            "https://us-east.api.example.org/v1/tenant/alpha/resource/stream/segment/bucket/node/00/",
            "https://eu-west.api.example.org/v2/tenant/bravo/resource/stream/segment/bucket/node/01/",
            "https://ap-south.api.example.org/v3/tenant/charlie/resource/stream/segment/bucket/node/",
            "https://sa-east.api.example.org/v4/tenant/delta/resource/stream/segment/bucket/node/03/",
        ];
        let pd_prefixes: Vec<&str> = bases.iter().map(|b| &b[..pref_len]).collect();
        let mut rng = 0xBADC_0FFE_E0DD_F00Du64 ^ (pref_len as u64);
        let pd_storage: Vec<Vec<u8>> = (0..160usize)
            .map(|i| {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let a = rng;
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                format!("{}{a:016x}{rng:08x}", pd_prefixes[i % 4]).into_bytes()
            })
            .collect();
        let pd_refs: Vec<&[u8]> = pd_storage.iter().map(Vec::as_slice).collect();
        let pd_blk = codec.encode(&pd_refs).unwrap();
        assert_eq!(
            pd_blk.anchor_mode(),
            AnchorMode::PrefixDict,
            "{tier_name}: expected PrefixDict"
        );
        verify_block_roundtrip_and_queries(&pd_blk, &pd_refs, None);
    }
}
