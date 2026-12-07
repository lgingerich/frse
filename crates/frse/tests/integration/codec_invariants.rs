use crate::corpus::{Regime, generate_column};
use crate::roundtrip::verify_block_roundtrip_and_queries;
use frse::{
    AnchorMode, CodecConfig, CodecScratch, EncodeOptions, FrseBlock, FrseCodec, ResidualMode,
    SeedDictionary, SymbolWidth, release_thread_scratch,
};

/// 1.C: Wire accounting for `Symbol` vs `Raw` must include compact token-offset arrays and the
/// exact inline/seed dictionary overhead, so short high-entropy strings never pay `Symbol`
/// inflation.
#[test]
fn short_high_entropy_rows_prefer_raw_over_inflated_sym() {
    let mut rng_state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };
    // 256 short 5-byte binary rows spanning all 256 byte values: a SymbolTable + token offsets
    // would cost hundreds of extra bytes on top of 1280 raw bytes, so Raw must win.
    let storage: Vec<Vec<u8>> = (0..256usize)
        .map(|row_idx| {
            let mut row = Vec::with_capacity(5);
            row.push(u8::try_from(row_idx).unwrap());
            for _ in 0..4 {
                row.push((next_u64() >> 56) as u8);
            }
            row
        })
        .collect();
    let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let raw_bytes: usize = row_refs.iter().map(|row| row.len()).sum();

    let block = FrseCodec::default().encode(&row_refs).unwrap();
    assert_eq!(block.residual_mode(), ResidualMode::Raw);
    // 11B header + (1 + 256)B row_lens + 4B payload len + raw_bytes.
    assert!(
        block.compressed_bytes() <= raw_bytes as u64 + 300,
        "short incompressible rows bloated to {}B (raw={raw_bytes}B)",
        block.compressed_bytes()
    );
    verify_block_roundtrip_and_queries(&block, &row_refs, None);
}

/// 1.C & 1.G: When a `PrefixFrame` block uses non-`Symbol` residuals (`Radix4`/`Radix64`/`Raw`),
/// tiny anchors must stay uncompressed rather than attaching an unprofitable `SymbolTable`.
#[test]
fn prefix_frame_non_sym_residuals_skip_unprofitable_anchor_sym_dict() {
    let mut rng_state = 0x517C_C1B7_2722_0A95u64;
    let mut next_hex = |len: usize| -> String {
        (0..len)
            .map(|_| {
                rng_state = rng_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                char::from(b"0123456789abcdef"[(rng_state >> 60) as usize])
            })
            .collect()
    };

    // PrefixDictionary with 2 short prefixes (~32 bytes total anchors) + pure hex residuals
    // (Nibble16).
    let prefixes = ["acct_us_east_", "acct_eu_west_"];
    let storage: Vec<Vec<u8>> = (0..256usize)
        .map(|row_idx| format!("{}{}", prefixes[row_idx % 2], next_hex(24)).into_bytes())
        .collect();
    let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();

    let block = FrseCodec::default().encode(&row_refs).unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::PrefixDictionary);
    assert!(matches!(
        block.residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16
    ));
    // Must not have attached a SymbolTable just to compress 26 bytes of anchors.
    assert_eq!(block.symbol_count(), 0);
    verify_block_roundtrip_and_queries(&block, &row_refs, None);
}

/// 1.D: A `U12` `SeedDictionary` trained on pure ASCII text includes all 256 single-byte fallback
/// symbols so subsequent pages containing unseen binary / non-ASCII UTF-8 bytes still encode with
/// the external seed and roundtrip cleanly (including after `SeedDictionary::from_bytes`).
#[test]
fn u12_seed_dictionary_covers_unseen_binary_bytes_on_future_pages() {
    // Rich ASCII vocabulary (> 80 distinct printable ASCII chars, 500 distinct tokens across
    // 4000 rows) so `Radix64` cannot apply and `SeedDictionary::train` selects `SymbolWidth::U12`
    // while seeing only printable ASCII bytes `0x20..=0x7E`.
    const ASCII: &[u8] = concat!(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
        "!@#$%^&*()-_=+[]{}|;:',.<>?/~`"
    )
    .as_bytes();
    let vocab: Vec<String> = (0..500usize)
        .map(|word_idx| {
            let char0 = char::from(ASCII[(word_idx * 7) % ASCII.len()]);
            let char1 = char::from(ASCII[(word_idx * 13 + 5) % ASCII.len()]);
            let char2 = char::from(ASCII[(word_idx * 29 + 11) % ASCII.len()]);
            let char3 = char::from(ASCII[(word_idx * 43 + 17) % ASCII.len()]);
            format!("W{word_idx:03}{char0}{char1}{char2}{char3}")
        })
        .collect();
    let mut rng_state = 0xCAFE_BABE_1234_5678u64;
    let mut next_idx = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng_state >> 32) as usize) % vocab.len()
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

    let config = crate::test_config(2048, 4);
    let seed = SeedDictionary::train(&train_refs, &config);
    assert_eq!(seed.symbol_width(), SymbolWidth::U12);
    assert!(seed.symbol_count() > 256);

    // Roundtrip the seed through wire bytes (exercises lazy `OnceLock<SymbolEncoder>` init).
    let seed_wire = seed.to_bytes();
    let Ok(roundtrip_seed) = SeedDictionary::from_bytes(&seed_wire) else {
        panic!("SeedDictionary::from_bytes must succeed");
    };
    assert_eq!(roundtrip_seed.fingerprint(), seed.fingerprint());

    // Build a future page combining trained ASCII rows with unseen raw bytes (0x00, 0xFF, UTF-8).
    let mut page_storage: Vec<Vec<u8>> = train_storage[..300].to_vec();
    page_storage[0].extend_from_slice(&[0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF]);
    page_storage[1].extend_from_slice(" — café naïve 日本語 🚀".as_bytes());
    let page_refs: Vec<&[u8]> = page_storage.iter().map(Vec::as_slice).collect();

    let codec = FrseCodec::with_config(config);
    let block1 = codec
        .encode_with_options(&page_refs, EncodeOptions::new().with_seed(&seed))
        .unwrap();
    let block2 = codec
        .encode_with_options(&page_refs, EncodeOptions::new().with_seed(&roundtrip_seed))
        .unwrap();
    assert!(block1.uses_external_seed());
    assert!(block2.uses_external_seed());
    assert_eq!(block1.to_bytes(), block2.to_bytes());
    verify_block_roundtrip_and_queries(&block1, &page_refs, Some(&roundtrip_seed));
}

/// 1.D: `WholeDictionary` can compress its anchor dictionary with an external `SeedDictionary` when
/// profitable, eliminating the inline `SymbolTable` wire overhead on every page.
#[test]
fn whole_dict_uses_external_seed_dictionary_when_profitable() {
    // 80 distinct long structured strings repeated across 2000 rows -> WholeDictionary + compressed
    // anchors (~6 KB unique anchor bytes), where an external seed saves the inline SymbolTable.
    let dict_values: Vec<Vec<u8>> = (0..80usize)
        .map(|entry_idx| {
            format!(
                "{{\"service\":\"checkout-api-v2\",\"region\":\"us-east-1\",\
                 \"endpoint\":\"/api/v2/orders/status\",\"status\":\"ok\",\
                 \"shard\":\"shard-{entry_idx:03}\"}}"
            )
            .into_bytes()
        })
        .collect();
    let rows_storage: Vec<Vec<u8>> = (0..2000usize)
        .map(|row_idx| dict_values[(row_idx * 13 + 7) % dict_values.len()].clone())
        .collect();
    let row_refs: Vec<&[u8]> = rows_storage.iter().map(Vec::as_slice).collect();

    let config = CodecConfig::default();
    let seed = SeedDictionary::train(&row_refs, &config);
    let codec = FrseCodec::with_config(config);
    let block = codec
        .encode_with_options(&row_refs, EncodeOptions::new().with_seed(&seed))
        .unwrap();

    assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
    assert!(block.uses_external_seed());
    verify_block_roundtrip_and_queries(&block, &row_refs, Some(&seed));

    // External seed must actually save wire bytes vs inline SymbolTable on the same WholeDictionary
    // page.
    let unseeded = codec.encode(&row_refs).unwrap();
    assert_eq!(unseeded.anchor_mode(), AnchorMode::WholeDictionary);
    assert!(
        block.compressed_bytes() < unseeded.compressed_bytes(),
        "seeded WholeDictionary ({}B) should beat unseeded ({}B)",
        block.compressed_bytes(),
        unseeded.compressed_bytes()
    );
}

/// 1.F: Explicit `CodecScratch` (`EncodeOptions::with_scratch`, with and without a seed,
/// `decode_all_with_scratch`) and `release_thread_scratch()` produce bit-exact results across
/// every anchor mode.
#[test]
fn explicit_codec_scratch_and_tls_release_are_bit_exact() {
    let mut scratch = CodecScratch::new();
    let config = CodecConfig::default();
    let codec = FrseCodec::with_config(config);

    for regime in Regime::ALL {
        let column = generate_column(regime, 64 * 1024);
        let rows = column.rows();
        let sample = &rows[..rows.len().min(400)];

        let block_tls = codec.encode(sample).unwrap();
        let block_explicit = codec
            .encode_with_options(sample, EncodeOptions::new().with_scratch(&mut scratch))
            .unwrap();
        assert_eq!(
            block_tls.to_bytes(),
            block_explicit.to_bytes(),
            "{regime:?}: encode_with_options(scratch) must be bit-exact with encode"
        );

        let mut decoded_tls = Vec::new();
        let mut offsets_tls = Vec::new();
        block_tls.decode_all(&mut decoded_tls, &mut offsets_tls);

        let mut decoded_scratch = Vec::new();
        let mut offsets_scratch = Vec::new();
        block_explicit.decode_all_with_scratch(
            &mut decoded_scratch,
            &mut offsets_scratch,
            &mut scratch,
        );
        assert_eq!(decoded_tls, decoded_scratch);
        assert_eq!(offsets_tls, offsets_scratch);

        let seed = SeedDictionary::train(sample, &config);
        let block_seed_tls = codec
            .encode_with_options(sample, EncodeOptions::new().with_seed(&seed))
            .unwrap();
        let block_seed_scratch = codec
            .encode_with_options(
                sample,
                EncodeOptions::new()
                    .with_seed(&seed)
                    .with_scratch(&mut scratch),
            )
            .unwrap();
        assert_eq!(
            block_seed_tls.to_bytes(),
            block_seed_scratch.to_bytes(),
            "{regime:?}: encode_with_options(seed, scratch) must be bit-exact"
        );
    }

    // Releasing thread-local scratch must be safe and allow subsequent TLS encodes/decodes.
    release_thread_scratch();
    let column = generate_column(Regime::SortedUrls, 32 * 1024);
    let rows = column.rows();
    let block = codec.encode(&rows).unwrap();
    verify_block_roundtrip_and_queries(&block, &rows, None);
    release_thread_scratch();
}

/// 1.F (review fix): `CodecScratch` allocates its internal buffers lazily only when a `Symbol`
/// encode or 2-pass `PrefixFrame + Symbol` decode actually runs.
#[test]
fn codec_scratch_allocates_lazily_only_on_first_use() {
    let mut scratch = CodecScratch::new();
    assert!(format!("{scratch:?}").contains("symbol_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    let codec = FrseCodec::default();
    let empty_block = codec
        .encode_with_options(&[], EncodeOptions::new().with_scratch(&mut scratch))
        .unwrap();
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    empty_block.decode_all_with_scratch(&mut decoded_data, &mut offsets, &mut scratch);
    assert!(format!("{scratch:?}").contains("symbol_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    // Fast-path WholeDictionary (constant run) touches neither SymbolTrainScratch nor
    // PrefixDecodeScratch.
    let constant_rows = vec![b"steady_state_value".as_slice(); 512];
    let whole_dict_block = codec
        .encode_with_options(
            &constant_rows,
            EncodeOptions::new().with_scratch(&mut scratch),
        )
        .unwrap();
    assert_eq!(whole_dict_block.anchor_mode(), AnchorMode::WholeDictionary);
    whole_dict_block.decode_all_with_scratch(&mut decoded_data, &mut offsets, &mut scratch);
    assert!(format!("{scratch:?}").contains("symbol_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    // SortedUrls uses Stride8Prefix + Symbol -> lazily allocates both buffers on demand.
    let urls = generate_column(Regime::SortedUrls, 64 * 1024);
    let url_rows = urls.rows();
    let url_block = codec
        .encode_with_options(&url_rows, EncodeOptions::new().with_scratch(&mut scratch))
        .unwrap();
    assert!(format!("{scratch:?}").contains("symbol_allocated: true"));
    url_block.decode_all_with_scratch(&mut decoded_data, &mut offsets, &mut scratch);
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
    let block = FrseCodec::default().encode(&rows).unwrap();
    for (needle, expected_hits) in [
        (b"ababa".as_slice(), vec![0usize, 1, 2]),
        (b"/api/v1/api/v1".as_slice(), vec![4usize]),
    ] {
        let mut bitmap = Vec::new();
        block
            .filter_contains(needle, None, &mut bitmap)
            .expect("selection mask covers every row");
        for row_idx in 0..rows.len() {
            let expected = expected_hits.contains(&row_idx);
            assert_eq!(
                block
                    .contains(u32::try_from(row_idx).unwrap(), needle)
                    .unwrap(),
                expected,
                "contains({row_idx}, {needle:?})"
            );
            let actual = ((bitmap[row_idx / 64] >> (row_idx % 64)) & 1) != 0;
            assert_eq!(actual, expected, "filter_contains({row_idx}, {needle:?})");
        }
    }
}

/// Helper: assert a filter bitmap matches a brute-force predicate on every row (and has no dirty
/// trailing bits past `rows.len()`).
fn assert_bitmap_matches(
    rows: &[&[u8]],
    bitmap: &[u64],
    predicate: impl Fn(&[u8]) -> bool,
    context: &str,
) {
    assert_eq!(
        bitmap.len(),
        rows.len().div_ceil(64),
        "{context}: word count"
    );
    for (row_idx, &row) in rows.iter().enumerate() {
        let expected = predicate(row);
        let actual = ((bitmap[row_idx / 64] >> (row_idx % 64)) & 1) != 0;
        assert_eq!(
            actual,
            expected,
            "{context}: row {row_idx} ({:?})",
            String::from_utf8_lossy(row)
        );
    }
    let trailing_bits = rows.len() % 64;
    if trailing_bits != 0
        && let Some(&last_word) = bitmap.last()
    {
        assert_eq!(last_word >> trailing_bits, 0, "{context}: dirty tail bits");
    }
}

/// 2.D: `SkeletonNibble16` unified `decode_row_simd` across all length boundaries
/// (`var_len <= 30`, `var_len == 32 && total_len <= 48`, and `> 32 / > 48`), both clean and with
/// PFOR exceptions, across 4-quarter ILP (`num_rows = 80`) and linear (`num_rows = 16`) paths.
#[test]
fn skeleton_nibble16_simd_boundaries_with_and_without_pfor_exceptions() {
    let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_hex = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        b"0123456789abcdef"[(rng_state >> 60) as usize]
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
    for &(name, total_len, const_positions) in cases {
        for &dirty in &[false, true] {
            for &num_rows in &[16usize, 80] {
                let mut storage: Vec<Vec<u8>> = (0..num_rows)
                    .map(|_| {
                        let mut row = Vec::with_capacity(total_len);
                        for byte_pos in 0..total_len {
                            if const_positions.contains(&byte_pos) {
                                row.push(b'-');
                            } else {
                                row.push(next_hex());
                            }
                        }
                        row
                    })
                    .collect();

                if dirty {
                    // Inject <= 2% PFOR exceptions covering empty, short, and long non-template
                    // rows.
                    storage[0] = Vec::new();
                    if num_rows > 40 {
                        storage[41] = b"EXCEPTION_ROW_OUTSIDE_ALPHA".to_vec();
                    }
                }

                let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
                let block = codec.encode(&row_refs).unwrap();
                assert_eq!(
                    block.residual_mode(),
                    ResidualMode::SkeletonNibble16,
                    "{name} dirty={dirty} num_rows={num_rows} should pick SkeletonNibble16"
                );
                verify_block_roundtrip_and_queries(&block, &row_refs, None);

                // Targeted filter checks on normal rows, delimiter-bearing needles, and exceptions.
                let sample_row = row_refs[1];
                let mut bitmap = Vec::new();
                for probe in [
                    sample_row,
                    b"".as_slice(),
                    b"EXCEPTION_ROW_OUTSIDE_ALPHA".as_slice(),
                    b"zzzz-nonexistent".as_slice(),
                ] {
                    block
                        .filter_eq(probe, None, &mut bitmap)
                        .expect("selection mask covers every row");
                    assert_bitmap_matches(
                        &row_refs,
                        &bitmap,
                        |row| row == probe,
                        &format!("{name}/eq"),
                    );
                }
                for prefix in [
                    &sample_row[..1],
                    &sample_row[..8],
                    &sample_row[..total_len.min(20)],
                    b"EXC".as_slice(),
                ] {
                    block
                        .filter_starts_with(prefix, None, &mut bitmap)
                        .expect("selection mask covers every row");
                    assert_bitmap_matches(
                        &row_refs,
                        &bitmap,
                        |row| row.starts_with(prefix),
                        &format!("{name}/starts_with"),
                    );
                }
                for bound in [
                    b"".as_slice(),
                    &sample_row[..1],
                    sample_row,
                    b"~".as_slice(),
                ] {
                    block
                        .filter_lt(bound, None, &mut bitmap)
                        .expect("selection mask covers every row");
                    assert_bitmap_matches(
                        &row_refs,
                        &bitmap,
                        |row| row < bound,
                        &format!("{name}/lt"),
                    );
                }
                for needle in [
                    &sample_row[1..4],
                    &sample_row[const_positions[0]
                        ..const_positions[0] + 3.min(total_len - const_positions[0])],
                    b"EXCEPTION".as_slice(),
                    b"000000".as_slice(),
                ] {
                    block
                        .filter_contains(needle, None, &mut bitmap)
                        .expect("selection mask covers every row");
                    assert_bitmap_matches(
                        &row_refs,
                        &bitmap,
                        |row| row.windows(needle.len()).any(|window| window == needle),
                        &format!("{name}/contains"),
                    );
                }
            }
        }
    }
}

/// 2.D: `Nibble16` generalized chunked 16B SIMD `filter_contains` across odd and even decoded
/// lengths `>= 32` (`compressed.len() >= 16`) including chunk-boundary crossings and odd-tail
/// padding.
#[test]
fn nibble16_compressed_contains_across_odd_and_even_long_lengths() {
    let mut rng_state = 0xA5A5_5A5A_F00D_CAFEu64;
    let mut next_hex = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        b"0123456789abcdef"[(rng_state >> 60) as usize]
    };

    let row_lengths = [16usize, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 129];
    let mut storage: Vec<Vec<u8>> = (0..112usize)
        .map(|row_idx| {
            let len = row_lengths[row_idx % row_lengths.len()];
            (0..len).map(|_| next_hex()).collect()
        })
        .collect();
    // Plant deterministic boundary needles in an odd-length row (len=65 -> comp=33) and an
    // even-length row (len=96 -> comp=48), plus one PFOR exception.
    let odd_idx = 10; // row_lengths[10] == 65
    assert_eq!(storage[odd_idx].len(), 65);
    storage[odd_idx][30..35].copy_from_slice(b"abcde"); // crosses 16B compressed chunk boundary
    // The very tail of the odd-length row (its high pad nibble is 0).
    storage[odd_idx][62..65].copy_from_slice(b"fed");
    let even_idx = 12; // row_lengths[12] == 96
    assert_eq!(storage[even_idx].len(), 96);
    storage[even_idx][62..67].copy_from_slice(b"98765");
    storage[even_idx][79..96].copy_from_slice(b"0123456789abcdef0");
    storage[0] = b"OUTLIER_EXCEPTION_WITH_fed0".to_vec();

    let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let block = FrseCodec::default().encode(&row_refs).unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(block.residual_mode(), ResidualMode::Nibble16);
    verify_block_roundtrip_and_queries(&block, &row_refs, None);

    let mut bitmap = Vec::new();
    for needle in [
        b"a".as_slice(),
        b"bc",
        b"abcde",
        b"fed",
        // Trap: the odd-length row ends with "fed" plus a zero pad nibble, so only the exception
        // row matches.
        b"fed0",
        b"ed0",
        b"98765",
        b"0123456789abcdef0",
        b"OUTLIER",
        b"ffffffeeee",
    ] {
        block
            .filter_contains(needle, None, &mut bitmap)
            .expect("selection mask covers every row");
        assert_bitmap_matches(
            &row_refs,
            &bitmap,
            |row| row.windows(needle.len()).any(|window| window == needle),
            &format!("nibble16_contains/{}", String::from_utf8_lossy(needle)),
        );
    }
}

/// 2.D: Real encoded `WholeDictionary` blocks exercise `filter_eq_whole_dictionary` across
/// `bit_width` `0, 1, 2, 4, 5, 7, 8, 9, 10` (both SIMD `bit_width == 8` and direct
/// `anchor_id == target_id` for `bit_width != 8`).
#[test]
fn whole_dict_filter_eq_encoded_blocks_across_bit_widths() {
    let codec = FrseCodec::default();
    for &distinct in &[1usize, 2, 4, 16, 20, 100, 200, 300, 600] {
        let vocab: Vec<Vec<u8>> = (0..distinct)
            .map(|entry_idx| {
                if entry_idx == 0 && distinct > 1 {
                    Vec::new()
                } else {
                    format!("whole_dict_category_payload_entry_{entry_idx:04}").into_bytes()
                }
            })
            .collect();
        // Enough rows so WholeDictionary wins clearly, with a constant first 64-row group, packed
        // middle groups, and a partial trailing group (< 64 rows).
        let num_rows = (distinct * 6).max(165) | 1; // odd -> partial trailing group
        let mut storage = Vec::with_capacity(num_rows);
        for _ in 0..64 {
            storage.push(vocab[0].clone());
        }
        for row_idx in 64..num_rows {
            storage.push(vocab[(row_idx * 7 + 3) % distinct].clone());
        }
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&row_refs).unwrap();
        assert_eq!(
            block.anchor_mode(),
            AnchorMode::WholeDictionary,
            "distinct={distinct} should select WholeDictionary"
        );

        let mut bitmap = Vec::new();
        for probe in [
            vocab[0].as_slice(),
            vocab[distinct / 2].as_slice(),
            vocab[distinct - 1].as_slice(),
            b"__missing_whole_dict_probe__".as_slice(),
        ] {
            block
                .filter_eq(probe, None, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_matches(
                &row_refs,
                &bitmap,
                |row| row == probe,
                &format!("whole_dict_eq/distinct={distinct}"),
            );
        }
    }
}

/// 2.D: New `filter_eq` fast anchor/first-token verdict paths on `PrefixDictionary` and
/// `Direct + Symbol` (`U8` and `U12`), including empty rows, exact anchor/single-token matches with
/// longer prefix siblings, multi-token ties, and all-Reject early exits.
#[test]
fn filter_eq_prefix_dict_and_direct_sym_early_verdicts() {
    // 1. PrefixDictionary with empty row, exact-anchor rows (res == ""), and anchor+residual rows.
    let mut rng_state = 0xDEAD_BEEF_1357_2468u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };
    let prefixes = [
        "https://alpha.example.com/v1/",
        "https://beta.example.com/v2/",
        "https://gamma.example.com/v3/",
    ];
    let mut prefix_dict_storage: Vec<Vec<u8>> = Vec::with_capacity(200);
    prefix_dict_storage.push(Vec::new()); // empty row (anchor 0 == "")
    prefix_dict_storage.push(prefixes[0].as_bytes().to_vec()); // exact anchor, empty residual
    prefix_dict_storage.push(format!("{}exact_match", prefixes[0]).into_bytes());
    prefix_dict_storage.push(format!("{}exact_match", prefixes[1]).into_bytes());
    for row_idx in 4..200usize {
        let prefix = prefixes[row_idx % prefixes.len()];
        let rand_val = next_u64();
        prefix_dict_storage.push(format!("{prefix}item_{rand_val:016x}_{row_idx}").into_bytes());
    }
    let prefix_dict_refs: Vec<&[u8]> = prefix_dict_storage.iter().map(Vec::as_slice).collect();
    let prefix_dict_block = FrseCodec::default().encode(&prefix_dict_refs).unwrap();
    assert_eq!(
        prefix_dict_block.anchor_mode(),
        AnchorMode::PrefixDictionary
    );

    let mut bitmap = Vec::new();
    for probe in [
        b"".as_slice(),
        prefixes[0].as_bytes(),
        prefixes[1].as_bytes(),
        format!("{}exact_match", prefixes[0]).as_bytes(),
        format!("{}exact_mismt", prefixes[0]).as_bytes(), // same len, Undecided mismatch
        b"https://unknown.example.com/v9/",
    ] {
        prefix_dict_block
            .filter_eq(probe, None, &mut bitmap)
            .expect("selection mask covers every row");
        assert_bitmap_matches(
            &prefix_dict_refs,
            &bitmap,
            |row| row == probe,
            &format!("prefix_dict_eq/{}", String::from_utf8_lossy(probe)),
        );
    }

    // 2. Direct + Symbol (`U8` and `U12`): rich 500-word vocabulary over 3500 rows so U12 beats U8.
    const ASCII: &[u8] = concat!(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
        "!@#$%^&*()-_=+[]{}|;:',.<>?/~`"
    )
    .as_bytes();
    let sym_vocab: Vec<String> = (0..500usize)
        .map(|word_idx| {
            let char0 = char::from(ASCII[(word_idx * 7) % ASCII.len()]);
            let char1 = char::from(ASCII[(word_idx * 13 + 5) % ASCII.len()]);
            let char2 = char::from(ASCII[(word_idx * 29 + 11) % ASCII.len()]);
            let char3 = char::from(ASCII[(word_idx * 43 + 17) % ASCII.len()]);
            format!("W{word_idx:03}{char0}{char1}{char2}{char3}")
        })
        .collect();
    let mut sym_storage: Vec<Vec<u8>> = Vec::with_capacity(3500);
    sym_storage.push(Vec::new()); // empty row
    sym_storage.push(sym_vocab[0].as_bytes().to_vec()); // single-token Verdict::Accept candidate
    // Shares the first token but is longer.
    sym_storage.push(format!("{} {}", sym_vocab[0], sym_vocab[1]).into_bytes());
    // Same-length sibling (`Verdict::Undecided`).
    sym_storage.push(format!("{} {}", sym_vocab[0], sym_vocab[2]).into_bytes());
    for _ in 4..3500usize {
        let word0 = &sym_vocab[usize::try_from(next_u64() % sym_vocab.len() as u64).unwrap()];
        let word1 = &sym_vocab[usize::try_from(next_u64() % sym_vocab.len() as u64).unwrap()];
        let word2 = &sym_vocab[usize::try_from(next_u64() % sym_vocab.len() as u64).unwrap()];
        let word3 = &sym_vocab[usize::try_from(next_u64() % sym_vocab.len() as u64).unwrap()];
        let word4 = &sym_vocab[usize::try_from(next_u64() % sym_vocab.len() as u64).unwrap()];
        sym_storage.push(format!("{word0} {word1} {word2} {word3} {word4}").into_bytes());
    }
    let sym_refs: Vec<&[u8]> = sym_storage.iter().map(Vec::as_slice).collect();

    for (symbols_max, expected_width) in [(256u16, SymbolWidth::U8), (2048u16, SymbolWidth::U12)] {
        let config = crate::test_config(symbols_max, 4);
        let block = FrseCodec::with_config(config).encode(&sym_refs).unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.residual_mode(), ResidualMode::Symbol);
        assert_eq!(block.symbol_width(), expected_width);

        for probe in [
            b"".as_slice(),
            sym_refs[1],
            sym_refs[2],
            sym_refs[3],
            format!("{} {}", sym_vocab[0], sym_vocab[3]).as_bytes(),
            sym_refs[10],
            b"\xff\xfe_never_in_dict", // all-Reject early return
        ] {
            block
                .filter_eq(probe, None, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_matches(
                &sym_refs,
                &bitmap,
                |row| row == probe,
                &format!("direct_sym_{expected_width:?}_eq"),
            );
        }
    }
}

/// 2.D: New `filter_lt` anchor-LCP fast path on `Stride8Prefix`, covering empty rows, exact
/// anchor boundaries, `prefix_len < anchor_lcp` / `prefix_len == anchor_lcp` /
/// `prefix_len > anchor_lcp`, `row_len == prefix_len` prefix ties, and partial trailing 8-row
/// groups.
#[test]
fn filter_lt_stride8_prefix_early_verdicts_and_edge_cases() {
    // Sorted deep hierarchical paths across 45 distinct groups (365 rows -> partial final group)
    // so Stride8Prefix decisively beats PrefixDictionary.
    let mut storage: Vec<Vec<u8>> = Vec::with_capacity(365);
    storage.push(Vec::new()); // empty row
    storage.push(b"/".to_vec());
    for group_idx in 0..45usize {
        let dir = format!(
            "/org/region_{:02}/cluster_{group_idx:03}/service/endpoint/partition_{:04}",
            group_idx / 5,
            group_idx * 17 + 3
        );
        // Exact anchor, shorter prefix, and extended suffixes in the same 8-row neighborhood.
        storage.push(
            format!(
                "/org/region_{:02}/cluster_{group_idx:03}/service",
                group_idx / 5
            )
            .into_bytes(),
        );
        storage.push(dir.as_bytes().to_vec());
        for suffix_idx in 0..6usize {
            storage.push(
                format!("{dir}/v{suffix_idx}/record_{group_idx:03}_{suffix_idx:02}_payload")
                    .into_bytes(),
            );
        }
    }
    // 3 extra rows to form a partial trailing group (total 2 + 360 + 3 = 365 rows).
    storage.push(b"/zzz/tail_a".to_vec());
    storage.push(b"/zzz/tail_b".to_vec());
    storage.push(b"/zzz/tail_b/child".to_vec());
    storage.sort();

    let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let block = FrseCodec::default().encode(&row_refs).unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::Stride8Prefix);
    verify_block_roundtrip_and_queries(&block, &row_refs, None);

    let mut bitmap = Vec::new();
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
        block
            .filter_lt(bound, None, &mut bitmap)
            .expect("selection mask covers every row");
        assert_bitmap_matches(
            &row_refs,
            &bitmap,
            |row| row < bound,
            &format!("stride8_lt/{}", String::from_utf8_lossy(bound)),
        );
    }
}

/// 2.A: Collapsed `PrefixCursor` (`*Cursor32` for `max_len <= 32`, `*CursorGeneral` covering
/// both `33..=64` SIMD and `> 64` slice-copy) roundtrips identically across 4-quarter ILP
/// `Stride8Prefix` and `PrefixDictionary` decoders.
#[test]
fn prefix_cursor_tiers_32_64_and_long_roundtrip() {
    let codec = FrseCodec::default();
    for &(tier_name, prefix_len) in &[("le32", 20usize), ("33_to_64", 48usize), ("gt64", 84usize)] {
        // 1. Stride8Prefix (sorted rows sharing a prefix of `prefix_len` bytes).
        let mut stride8_storage: Vec<Vec<u8>> = (0..128usize)
            .map(|row_idx| {
                let mut row = vec![b'a' + u8::try_from(row_idx / 16).unwrap(); prefix_len];
                row.extend_from_slice(
                    format!("/item/{row_idx:04}/suffix_{}", row_idx * 31).as_bytes(),
                );
                row
            })
            .collect();
        stride8_storage.sort();
        let stride8_refs: Vec<&[u8]> = stride8_storage.iter().map(Vec::as_slice).collect();
        let stride8_block = codec.encode(&stride8_refs).unwrap();
        assert_eq!(
            stride8_block.anchor_mode(),
            AnchorMode::Stride8Prefix,
            "{tier_name}: expected Stride8Prefix"
        );
        verify_block_roundtrip_and_queries(&stride8_block, &stride8_refs, None);

        // 2. PrefixDictionary (unsorted rows sharing 4 distinct ASCII prefixes of `prefix_len`
        //    bytes followed by random hex residuals so PrefixDictionary + Nibble16 wins cleanly).
        let bases = [
            concat!(
                "https://us-east.api.example.org/v1/tenant/alpha/",
                "resource/stream/segment/bucket/node/00/"
            ),
            concat!(
                "https://eu-west.api.example.org/v2/tenant/bravo/",
                "resource/stream/segment/bucket/node/01/"
            ),
            concat!(
                "https://ap-south.api.example.org/v3/tenant/charlie/",
                "resource/stream/segment/bucket/node/"
            ),
            concat!(
                "https://sa-east.api.example.org/v4/tenant/delta/",
                "resource/stream/segment/bucket/node/03/"
            ),
        ];
        let prefix_dict_prefixes: Vec<&str> =
            bases.iter().map(|base| &base[..prefix_len]).collect();
        let mut rng_state = 0xBADC_0FFE_E0DD_F00Du64 ^ (prefix_len as u64);
        let prefix_dict_storage: Vec<Vec<u8>> = (0..160usize)
            .map(|row_idx| {
                rng_state = rng_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let high_hex = rng_state;
                rng_state = rng_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                format!(
                    "{}{high_hex:016x}{rng_state:08x}",
                    prefix_dict_prefixes[row_idx % 4]
                )
                .into_bytes()
            })
            .collect();
        let prefix_dict_refs: Vec<&[u8]> = prefix_dict_storage.iter().map(Vec::as_slice).collect();
        let prefix_dict_block = codec.encode(&prefix_dict_refs).unwrap();
        assert_eq!(
            prefix_dict_block.anchor_mode(),
            AnchorMode::PrefixDictionary,
            "{tier_name}: expected PrefixDictionary"
        );
        verify_block_roundtrip_and_queries(&prefix_dict_block, &prefix_dict_refs, None);
    }
}

/// Decoding a `Stride8Prefix + Symbol` block reuses thread-local residual scratch, and its 32-byte
/// stores copy scratch past a row's end. Bulk decode must not leave bytes from an earlier block in
/// the caller's padding (P1.09).
#[test]
fn bulk_decode_padding_holds_no_bytes_from_a_previous_block() {
    let block_rows = |num_rows: usize, marker: char| -> Vec<Vec<u8>> {
        (0..num_rows)
            .map(|row| {
                let suffix = match row {
                    idx if idx % 19 == 0 => String::new(),
                    idx if idx % 4 != 3 => format!("id={idx:04}"),
                    idx if idx % 8 == 3 => {
                        format!(
                            "partition=2026-12-02/bucket={:03}/item={idx:06}.json",
                            idx % 31
                        )
                    }
                    idx => {
                        let session = idx.wrapping_mul(2_654_435_761);
                        let page = idx % 17;
                        let marked = format!("user={marker}{marker}{marker}_{idx:04}");
                        format!(
                            "{marked}/session=sess_{session:08x}/action=click/referrer=\
                             https://search.example.com/q?term=compression&page={page}"
                        )
                    }
                };
                format!("https://g{:03}.s.io/v1/u/{suffix}", row / 8).into_bytes()
            })
            .collect()
    };
    let encode = |owned: &[Vec<u8>]| {
        let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let block = FrseCodec::default().encode(&rows).expect("encodable rows");
        assert_eq!(block.anchor_mode(), AnchorMode::Stride8Prefix);
        assert_eq!(block.residual_mode(), ResidualMode::Symbol);
        block
    };
    let decode = |block: &FrseBlock| {
        let mut output = vec![0u8; usize::try_from(block.decoded_buffer_len()).unwrap()];
        let mut row_offsets = vec![0u32; block.row_count() as usize + 1];
        let written = block
            .decode_all_into(&mut output, &mut row_offsets)
            .expect("decodes");
        (output, written as usize)
    };
    let first = encode(&block_rows(2048, 'Q'));
    for num_rows in [2047, 2041, 1999, 1500, 1024, 777, 515, 300] {
        let second = encode(&block_rows(num_rows, 'a'));
        let _ = decode(&first);
        let (output, written) = decode(&second);
        assert!(!output[..written].contains(&b'Q'));
        assert!(
            !output[written..].contains(&b'Q'),
            "{num_rows} rows: padding holds bytes from the previously decoded block: {:?}",
            String::from_utf8_lossy(&output[written..])
        );
    }
}
