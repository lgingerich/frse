//! End-to-end algorithmic complexity regression tests across public encode, decode, query, and
//! untrusted wire paths. Each test exercises a formerly superlinear, quadratic, or OOM-bomb input
//! through the public API so complexity regressions fail fast.

use frse::{CodecConfig, DecodeOptions, FrseCodec, FrseError, FrsePage};

/// Adversarial substring + `LIKE` / `ILIKE` workloads across `WholeDictionary`, `Direct + Raw`,
/// `Direct + Nibble16`, `Direct + Symbol`, `PrefixDictionary`, and `Stride8Prefix`.
#[test]
fn adversarial_substring_and_like_queries_match_reference_across_all_layouts() {
    // 1. Pair-prefilter collision (`"ab"^k` haystack vs `"ab"^(m-1) + "cb"` needle) on
    //    WholeDictionary, Direct + Raw, Direct + Symbol, PrefixDictionary, and Stride8Prefix.
    let base_ab: Vec<u8> = b"ab".repeat(1_500);
    let mut needle = b"ab".repeat(300);
    needle.extend_from_slice(b"cb");
    let mut needle_upper = needle.clone();
    for b in &mut needle_upper {
        *b = b.to_ascii_uppercase();
    }

    let mut hit_row = base_ab.clone();
    hit_row.extend_from_slice(&needle);
    hit_row.push(b'z');

    let mut like_pattern = Vec::new();
    like_pattern.extend_from_slice(b"ab%");
    like_pattern.extend_from_slice(&needle);
    like_pattern.extend_from_slice(b"%z");

    // Multi-segment `%`-separated pattern (exercises prefilter cap + `LiteralSegments` dedup).
    let mut many_seg_pattern = Vec::new();
    for _ in 0..32 {
        many_seg_pattern.extend_from_slice(b"%ab");
    }
    many_seg_pattern.extend_from_slice(b"%cb%");

    #[cfg(not(feature = "ablation"))]
    let configs = [
        CodecConfig::default(),
        CodecConfig::default().with_whole_dictionary(false),
    ];
    #[cfg(feature = "ablation")]
    let configs = [
        CodecConfig::default(),
        CodecConfig::default().with_whole_dictionary(false),
        CodecConfig::default()
            .with_whole_dictionary(false)
            .with_prefix_framing_enabled(false),
    ];

    for config in configs {
        let codec = FrseCodec::with_config(config);
        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(64);
        for i in 0..64usize {
            let mut row = Vec::new();
            if i % 8 == 0 {
                row.extend_from_slice(&hit_row);
            } else {
                row.extend_from_slice(&base_ab);
            }
            // Slight suffix variation so non-WholeDictionary configs also exercise Framed layouts.
            if !config.whole_dictionary() {
                row.extend_from_slice(format!("-{i:02}").as_bytes());
            }
            rows.push(row);
        }
        let row_refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let buf = codec.encode(&row_refs).expect("encode");
        let page = buf.as_page();

        let mut bitmap = Vec::new();
        page.filter()
            .contains(&needle, &mut bitmap)
            .expect("contains");
        for (i, row) in row_refs.iter().enumerate() {
            let expected = row.windows(needle.len()).any(|w| w == needle.as_slice());
            let got = ((bitmap[i / 64] >> (i % 64)) & 1) != 0;
            assert_eq!(got, expected, "contains mismatch at row {i}");
        }

        page.filter()
            .ignore_ascii_case()
            .contains(&needle_upper, &mut bitmap)
            .expect("contains_ci");
        for (i, row) in row_refs.iter().enumerate() {
            let expected = row
                .windows(needle.len())
                .any(|w| w.eq_ignore_ascii_case(&needle_upper));
            let got = ((bitmap[i / 64] >> (i % 64)) & 1) != 0;
            assert_eq!(got, expected, "contains_ci mismatch at row {i}");
        }

        page.filter()
            .like(&many_seg_pattern, &mut bitmap)
            .expect("like many segments");
        for i in 0..row_refs.len() {
            let expected = i % 8 == 0;
            let got = ((bitmap[i / 64] >> (i % 64)) & 1) != 0;
            assert_eq!(got, expected, "many-segment LIKE mismatch at row {i}");
        }

        // Exact anchored + middle adversarial LIKE (when no suffix variation).
        if config.whole_dictionary() {
            page.filter()
                .like(&like_pattern, &mut bitmap)
                .expect("like");
            for i in 0..row_refs.len() {
                let expected = i % 8 == 0;
                let got = ((bitmap[i / 64] >> (i % 64)) & 1) != 0;
                assert_eq!(got, expected, "adversarial LIKE mismatch at row {i}");
            }
        }
    }

    // 2. Compressed `Nibble16` adversarial long needle (`> 64B` and `<= 64B`) on hex rows.
    let nibble_config = CodecConfig::default().with_whole_dictionary(false);
    #[cfg(feature = "ablation")]
    let nibble_config = nibble_config.with_prefix_framing_enabled(false);
    let codec = FrseCodec::with_config(nibble_config);
    let mut nibble_rows: Vec<Vec<u8>> = Vec::with_capacity(64);
    for i in 0..64usize {
        let mut row = vec![b'0'; 1_000];
        if i % 7 == 0 {
            let offset = if i % 2 == 0 { 400 } else { 401 };
            row[offset..offset + 2].copy_from_slice(b"ab");
        }
        row.extend_from_slice(b"01");
        nibble_rows.push(row);
    }
    let nibble_refs: Vec<&[u8]> = nibble_rows.iter().map(Vec::as_slice).collect();
    let nibble_block = codec.encode(&nibble_refs).expect("encode nibble16");
    for needle_len in [32usize, 128] {
        let mut nib_needle = vec![b'0'; needle_len - 2];
        nib_needle.extend_from_slice(b"ab");
        let mut bitmap = Vec::new();
        nibble_block
            .as_page()
            .filter()
            .contains(&nib_needle, &mut bitmap)
            .expect("nibble contains");
        for i in 0..nibble_refs.len() {
            let expected = i % 7 == 0;
            let got = ((bitmap[i / 64] >> (i % 64)) & 1) != 0;
            assert_eq!(
                got, expected,
                "nibble16 contains mismatch at row {i} needle_len={needle_len}"
            );
        }
    }
}

/// Long shared prefixes (> 64 KiB) and shared 3-byte symbol prefixes must encode and roundtrip
/// cleanly without `O(S log S * L)` prefix-mining blowup or `O(N * S)` `PhraseIndex` overflow scans.
#[test]
fn adversarial_long_shared_prefixes_and_3byte_symbol_collisions_roundtrip() {
    // 1. Long shared prefix (`80 KiB`) across 32 rows exercises `mine_frequent_prefixes` truncation
    //    at `MINED_PREFIX_LEN_MAX` and `Stride8Prefix` `u16::MAX` LCP clamping.
    let shared_prefix = vec![b'p'; 80_000];
    let long_rows: Vec<Vec<u8>> = (0..32usize)
        .map(|i| {
            let mut row = shared_prefix.clone();
            row.extend_from_slice(format!("-tail-{i:04}").as_bytes());
            row
        })
        .collect();
    let long_refs: Vec<&[u8]> = long_rows.iter().map(Vec::as_slice).collect();
    let block = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&long_refs)
        .expect("encode long shared prefixes");
    let (mut decoded, mut offsets) = (Vec::new(), Vec::new());
    block.as_page().decode().all(&mut decoded, &mut offsets);
    for (i, expected) in long_refs.iter().enumerate() {
        let got = &decoded[offsets[i] as usize..offsets[i + 1] as usize];
        assert_eq!(got, *expected, "long-prefix row {i} mismatch");
    }

    // 2. Shared 3-byte prefix corpus (`"aaa"` + varied suffixes) exercises `PhraseIndex` overflow
    //    binary search during training and encoding.
    let sym_rows: Vec<Vec<u8>> = (0..512usize)
        .map(|i| {
            let mut row = Vec::with_capacity(128);
            for k in 0..8usize {
                row.extend_from_slice(b"aaa");
                row.push(b'0' + u8::try_from((i + k) % 10).expect("digit fits in u8"));
                row.push(b'a' + u8::try_from((i * 3 + k) % 26).expect("letter fits in u8"));
                row.extend_from_slice(b"aaa!");
            }
            row
        })
        .collect();
    let sym_refs: Vec<&[u8]> = sym_rows.iter().map(Vec::as_slice).collect();
    let sym_config = CodecConfig::default().with_whole_dictionary(false);
    #[cfg(feature = "ablation")]
    let sym_config = sym_config.with_prefix_framing_enabled(false);
    let sym_block = FrseCodec::with_config(sym_config)
        .encode(&sym_refs)
        .expect("encode shared 3-byte prefix rows");
    sym_block.as_page().decode().all(&mut decoded, &mut offsets);
    for (i, expected) in sym_refs.iter().enumerate() {
        let got = &decoded[offsets[i] as usize..offsets[i + 1] as usize];
        assert_eq!(got, *expected, "3-byte-collision row {i} mismatch");
    }
}

/// `FrsePage::open_untrusted` must reject forged `WholeDictionary` `anchor_count = u32::MAX`
/// payloads in `O(1)` without allocating, even under `DecodeOptions::default()`.
#[test]
fn whole_dictionary_forged_anchor_count_bomb_rejected_by_page() {
    // Minimal 80-byte FRSE v1 directory-indexed header: WholeDictionary + Empty, row_count = 1,
    // total_raw_bytes = 0, SLOT_ANCHOR_TABLE pointing at a 12-byte section claiming count = u32::MAX.
    let mut wire = vec![0u8; 80];
    wire[0..4].copy_from_slice(b"FRSE");
    wire[4] = 1; // version
    wire[5] = 0; // reserved
    wire[6..8].copy_from_slice(&0u16.to_le_bytes()); // flags: WholeDictionary + Empty
    wire[8..12].copy_from_slice(&1u32.to_le_bytes()); // num_rows = 1
    wire[12..16].copy_from_slice(&0u32.to_le_bytes()); // total_raw_bytes = 0

    // SLOT_ANCHOR_TABLE (slot 3 -> bytes 16 + 3*8 = 40..48): offset = 80, len = 12.
    wire[40..44].copy_from_slice(&80u32.to_le_bytes());
    wire[44..48].copy_from_slice(&12u32.to_le_bytes());
    // SLOT_AUX_IDS (slot 5 -> bytes 16 + 5*8 = 56..64): offset = 92, len = 12 (minimal 1-group header).
    wire[56..60].copy_from_slice(&92u32.to_le_bytes());
    wire[60..64].copy_from_slice(&12u32.to_le_bytes());

    // Anchor section: count = u32::MAX, off_len = 4, 4 dummy bytes.
    wire.extend_from_slice(&u32::MAX.to_le_bytes());
    wire.extend_from_slice(&4u32.to_le_bytes());
    wire.extend_from_slice(&0u32.to_le_bytes());
    // Minimal MiniBlockIds wire section: 4B header + 4B kind + 4B offset.
    wire.extend_from_slice(&[0u8; 12]);

    let tight = DecodeOptions::new()
        .with_rows_max(1)
        .with_decoded_bytes_max(1_024);
    assert!(matches!(
        FrsePage::open(&wire, &tight),
        Err(FrseError::CorruptBlock { .. } | FrseError::Truncated { .. })
    ));

    let default_opts = DecodeOptions::default();
    assert!(matches!(
        FrsePage::open(&wire, &default_opts),
        Err(FrseError::CorruptBlock { .. } | FrseError::Truncated { .. })
    ));
}
