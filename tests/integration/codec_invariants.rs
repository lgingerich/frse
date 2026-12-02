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

    let blk = FrseCodec::default().encode(&refs);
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

    let blk = FrseCodec::default().encode(&refs);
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
    let blk1 = codec.encode_with_seed(&page_refs, &seed);
    let blk2 = codec.encode_with_seed(&page_refs, &rt_seed);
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
    let blk = codec.encode_with_seed(&refs, &seed);

    assert_eq!(blk.anchor_mode(), AnchorMode::WholeDict);
    assert!(blk.uses_external_seed());
    verify_block_roundtrip_and_queries(&blk, &refs, Some(&seed));

    // External seed must actually save wire bytes vs inline SymDict on the same WholeDict page.
    let unseeded = codec.encode(&refs);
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

        let blk_tls = codec.encode(slice);
        let blk_explicit = codec.encode_with_scratch(slice, &mut scratch);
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
        let blk_seed_tls = codec.encode_with_seed(slice, &seed);
        let blk_seed_sc = codec.encode_with_seed_and_scratch(slice, &seed, &mut scratch);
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
    let blk = codec.encode(&rows);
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
    let empty = codec.encode_with_scratch(&[], &mut scratch);
    let mut out = Vec::new();
    let mut offs = Vec::new();
    empty.decode_all_with_scratch(&mut out, &mut offs, &mut scratch);
    assert!(format!("{scratch:?}").contains("sym_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    // Fast-path WholeDict (constant run) touches neither SymScratch nor PrefixDecodeScratch.
    let constant = vec![b"steady_state_value".as_slice(); 512];
    let wd = codec.encode_with_scratch(&constant, &mut scratch);
    assert_eq!(wd.anchor_mode(), AnchorMode::WholeDict);
    wd.decode_all_with_scratch(&mut out, &mut offs, &mut scratch);
    assert!(format!("{scratch:?}").contains("sym_allocated: false"));
    assert!(format!("{scratch:?}").contains("prefix_decode_allocated: false"));

    // SortedUrls uses Stride8Prefix + Sym -> lazily allocates both buffers on demand.
    let urls = generate_column(Regime::SortedUrls, 64 * 1024);
    let url_rows = urls.rows();
    let blk = codec.encode_with_scratch(&url_rows, &mut scratch);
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
    let blk = FrseCodec::default().encode(&rows);
    for (needle, expected_hits) in [
        (b"ababa".as_slice(), vec![0usize, 1, 2]),
        (b"/api/v1/api/v1".as_slice(), vec![4usize]),
    ] {
        let mut bm = Vec::new();
        blk.filter_contains(needle, &mut bm);
        for r in 0..rows.len() {
            let want = expected_hits.contains(&r);
            assert_eq!(blk.contains(r, needle), want, "contains({r}, {needle:?})");
            let got = ((bm[r / 64] >> (r % 64)) & 1) != 0;
            assert_eq!(got, want, "filter_contains({r}, {needle:?})");
        }
    }
}
