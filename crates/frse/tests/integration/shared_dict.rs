use std::sync::Arc;

use frse::{
    AnchorMode, CodecConfig, CompressionLevel, DecodeOptions, EncodeInput, FrseBuf, FrseCodec,
    FrseEncoder, FrseError, FrsePage, FrseSharedDict, ResidualMode,
};

fn decode_all_rows(page: FrsePage<'_>) -> Vec<Option<Vec<u8>>> {
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    page.decode().all(&mut data, &mut offsets);
    let n = page.row_count() as usize;
    assert_eq!(offsets.len(), n + 1);
    (0..n)
        .map(|i| {
            if !page.rows().is_valid(u32::try_from(i).unwrap()).unwrap() {
                None
            } else {
                Some(data[offsets[i] as usize..offsets[i + 1] as usize].to_vec())
            }
        })
        .collect()
}

fn make_url_rows(offset: usize, count: usize) -> Vec<Vec<u8>> {
    let hosts = [
        "https://api.service-alpha.example.com/v2/catalog/items/",
        "https://cdn.service-beta.example.com/assets/images/2026/",
        "https://auth.service-gamma.example.com/oauth2/sessions/",
        "https://events.service-delta.example.com/ingest/metrics/",
    ];
    (offset..offset + count)
        .map(|i| {
            let host = hosts[i % hosts.len()];
            format!(
                "{host}tenant-{:04}/region-{}/record-{i:08}?sort=desc&limit=50",
                i % 37,
                i % 11
            )
            .into_bytes()
        })
        .collect()
}

#[test]
fn shared_dict_wire_roundtrip_and_corruption_rejection() {
    let owned = make_url_rows(0, 600);
    let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let dict = FrseCodec::default()
        .train_shared_dict(EncodeInput::slices(&refs))
        .expect("train shared dict");
    assert!(
        dict.covers_all_bytes(),
        "default U12 shared dict must cover all 256 bytes"
    );
    assert!(dict.symbol_count() > 256);

    let wire = dict.as_bytes();
    let reloaded = FrseSharedDict::from_bytes(wire).expect("reload valid FRSD");
    assert_eq!(reloaded.id(), dict.id());
    assert_eq!(reloaded.symbol_count(), dict.symbol_count());
    assert_eq!(reloaded.symbol_width(), dict.symbol_width());
    assert_eq!(reloaded.covers_all_bytes(), dict.covers_all_bytes());

    // Truncated header.
    assert!(matches!(
        FrseSharedDict::from_bytes(&wire[..11]),
        Err(FrseError::Truncated { .. })
    ));
    // Bad magic.
    let mut bad_magic = wire.to_vec();
    bad_magic[0] ^= 0x01;
    assert!(matches!(
        FrseSharedDict::from_bytes(&bad_magic),
        Err(FrseError::InvalidHeader)
    ));
    // Bad version.
    let mut bad_ver = wire.to_vec();
    bad_ver[4] = 2;
    assert!(matches!(
        FrseSharedDict::from_bytes(&bad_ver),
        Err(FrseError::InvalidHeader)
    ));
    // Non-zero reserved byte.
    let mut bad_res = wire.to_vec();
    bad_res[6] = 1;
    assert!(matches!(
        FrseSharedDict::from_bytes(&bad_res),
        Err(FrseError::InvalidHeader)
    ));
    // Corrupted payload byte fails CRC32C dict_id check.
    let mut bad_crc = wire.to_vec();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0x80;
    assert!(matches!(
        FrseSharedDict::from_bytes(&bad_crc),
        Err(FrseError::ChecksumMismatch { .. })
    ));

    // Empty / all-null training rejected with typed InvalidInput.
    let empty: [&[u8]; 0] = [];
    assert!(matches!(
        FrseSharedDict::train(EncodeInput::slices(&empty), &CodecConfig::default()),
        Err(FrseError::InvalidInput { .. })
    ));
    let nulls = [b"".as_slice(); 8];
    let zero_mask = [0u8; 1];
    assert!(matches!(
        FrseSharedDict::train(
            EncodeInput::slices(&nulls).with_validity(&zero_mask),
            &CodecConfig::default()
        ),
        Err(FrseError::InvalidInput { .. })
    ));
}

#[test]
fn shared_dict_multi_page_direct_delta16_nullable_and_queries() {
    let page0_owned = make_url_rows(0, 1200);
    let page0: Vec<&[u8]> = page0_owned.iter().map(Vec::as_slice).collect();
    let dict =
        FrseSharedDict::train(EncodeInput::slices(&page0), &CodecConfig::default()).expect("train");
    let dict = FrseSharedDict::from_bytes(dict.as_bytes()).expect("reload");

    let mut enc = FrseEncoder::with_config(CodecConfig::default().with_checksum(true));

    // Page 1: Direct + Symbol + LongPrefix + NULLs + ASCII preservation.
    let page1_owned = make_url_rows(1200, 1000);
    let page1_refs: Vec<&[u8]> = page1_owned.iter().map(Vec::as_slice).collect();
    let mut validity = vec![0xFFu8; page1_refs.len().div_ceil(8)];
    for i in (0..page1_refs.len()).step_by(17) {
        validity[i >> 3] &= !(1u8 << (i & 7));
    }
    let trailing = page1_refs.len() & 7;
    if trailing != 0 {
        let last = validity.len() - 1;
        validity[last] &= (1u8 << trailing) - 1;
    }

    let wire1 = enc
        .encode_with_dict(
            EncodeInput::slices(&page1_refs).with_validity(&validity),
            &dict,
        )
        .expect("encode page1");

    // Opening without the shared dict must return MissingSharedDict across all constructors.
    assert!(matches!(
        FrsePage::open(&wire1, &DecodeOptions::default()),
        Err(FrseError::MissingSharedDict)
    ));
    assert!(matches!(
        FrsePage::open_trusted(&wire1),
        Err(FrseError::MissingSharedDict)
    ));
    assert!(matches!(
        FrseBuf::open(wire1.clone(), &DecodeOptions::default()),
        Err(FrseError::MissingSharedDict)
    ));
    assert!(matches!(
        FrseBuf::open_trusted(wire1.clone()),
        Err(FrseError::MissingSharedDict)
    ));

    let page1 = FrsePage::open_with_dict(
        &wire1,
        &dict,
        &DecodeOptions::default().with_require_checksum(true),
    )
    .expect("open_with_dict page1");
    assert!(page1.uses_external_symbol_table());
    assert_eq!(page1.residual_mode(), ResidualMode::Symbol);
    assert!(
        page1.is_ascii(),
        "ASCII page with U12 shared dict must keep FLAG_ALL_ASCII"
    );
    assert!(page1.has_nulls());

    let expected1: Vec<Option<Vec<u8>>> = page1_owned
        .iter()
        .enumerate()
        .map(|(i, row)| (i % 17 != 0).then(|| row.clone()))
        .collect();
    assert_eq!(decode_all_rows(page1), expected1);

    // Random access + queries on external-dict page.
    let mut row_buf = Vec::new();
    assert!(!page1.decode().row(0, &mut row_buf).unwrap());
    assert!(page1.decode().row(1, &mut row_buf).unwrap());
    assert_eq!(row_buf, page1_owned[1]);
    assert!(page1.rows().eq(1, &page1_owned[1]).unwrap());

    let mut hits = Vec::new();
    page1
        .filter()
        .starts_with(b"https://cdn.service-beta.example.com/", &mut hits)
        .unwrap();
    let mut expected_hits = 0usize;
    for (i, row) in expected1.iter().enumerate() {
        let want = row
            .as_ref()
            .is_some_and(|r| r.starts_with(b"https://cdn.service-beta.example.com/"));
        let got = ((hits[i >> 6] >> (i & 63)) & 1) != 0;
        assert_eq!(got, want, "starts_with mismatch at row {i}");
        expected_hits += usize::from(want);
    }
    assert!(expected_hits > 100);

    hits.clear();
    page1.filter().contains(b"tenant-0007", &mut hits).unwrap();
    for (i, row) in expected1.iter().enumerate() {
        let want = row
            .as_ref()
            .is_some_and(|r| r.windows(11).any(|w| w == b"tenant-0007"));
        let got = ((hits[i >> 6] >> (i & 63)) & 1) != 0;
        assert_eq!(got, want, "contains mismatch at row {i}");
    }

    hits.clear();
    page1
        .filter()
        .ignore_ascii_case()
        .contains(b"REGION-3/RECORD-", &mut hits)
        .unwrap();
    for (i, row) in expected1.iter().enumerate() {
        let want = row.as_ref().is_some_and(|r| {
            r.windows(16)
                .any(|w| w.eq_ignore_ascii_case(b"REGION-3/RECORD-"))
        });
        let got = ((hits[i >> 6] >> (i & 63)) & 1) != 0;
        assert_eq!(got, want, "contains_ignore_ascii_case mismatch at row {i}");
    }
    assert!(page1.prune().might_contain(b"tenant-0007"));
    // ASCII flag pruning still fires even though the universal U12 shared dict includes 0x80..=0xFF.
    assert!(!page1.prune().might_contain(b"non-ascii-\xFF"));

    // Page 2: Sorted URLs -> Delta16 + SharedDict (even when dict has LongPrefixes!).
    let mut sorted_owned = make_url_rows(5000, 1200);
    sorted_owned.sort();
    let sorted_refs: Vec<&[u8]> = sorted_owned.iter().map(Vec::as_slice).collect();
    let mut wire2 = Vec::new();
    let page2_inline = enc
        .encode_into_with_dict(EncodeInput::slices(&sorted_refs), &dict, &mut wire2)
        .expect("encode_into_with_dict sorted");
    assert_eq!(page2_inline.anchor_mode(), AnchorMode::Delta16);
    assert!(page2_inline.uses_external_symbol_table());
    assert!(page2_inline.is_ascii());

    let page2 = FrsePage::open_with_dict(&wire2, &dict, &DecodeOptions::default())
        .expect("strict validate Delta16 with shared dict");
    let expected2: Vec<Option<Vec<u8>>> = sorted_owned.into_iter().map(Some).collect();
    assert_eq!(decode_all_rows(page2), expected2);

    // Wrong shared dictionary must be rejected by strict open_with_dict.
    let other_rows: Vec<Vec<u8>> = (0..400)
        .map(|i| format!("completely_unrelated_json_document_payload_{i:06}_xyz").into_bytes())
        .collect();
    let other_refs: Vec<&[u8]> = other_rows.iter().map(Vec::as_slice).collect();
    let wrong_dict =
        FrseSharedDict::train(EncodeInput::slices(&other_refs), &CodecConfig::default())
            .expect("train wrong dict");
    assert!(FrsePage::open_with_dict(&wire1, &wrong_dict, &DecodeOptions::default()).is_err());
}

#[test]
fn shared_dict_handles_self_contained_fallbacks_u8_coverage_and_distribution_shift() {
    // 1. Distribution shift: train on URLs, encode Japanese/UTF-8 prose + French prose.
    let train_owned = make_url_rows(0, 800);
    let train_refs: Vec<&[u8]> = train_owned.iter().map(Vec::as_slice).collect();
    let dict = FrseSharedDict::train(EncodeInput::slices(&train_refs), &CodecConfig::default())
        .expect("train");

    let mut enc = FrseEncoder::new();
    let shifted_owned: Vec<Vec<u8>> = (0..1200)
        .map(|i| {
            format!("bonjour_le_monde_enregistrement_numero_{i:05}_categorie_principale_alpha_beta")
                .into_bytes()
        })
        .collect();
    let shifted_refs: Vec<&[u8]> = shifted_owned.iter().map(Vec::as_slice).collect();
    let shifted_wire = enc
        .encode_with_dict(EncodeInput::slices(&shifted_refs), &dict)
        .expect("encode shifted");
    let shifted_page = FrsePage::open_with_dict(&shifted_wire, &dict, &DecodeOptions::default())
        .expect("open shifted via open_with_dict");
    assert!(
        !shifted_page.uses_external_symbol_table(),
        "distribution-shifted page should self-heal to a local SymbolTable"
    );
    assert_eq!(
        decode_all_rows(shifted_page),
        shifted_owned.into_iter().map(Some).collect::<Vec<_>>()
    );

    // 2. Self-contained WholeDictionary page opens seamlessly via open_with_dict & open_trusted_with_dict.
    let enum_rows: Vec<&[u8]> = (0..1000)
        .map(|i| [b"ACTIVE".as_slice(), b"PENDING", b"CLOSED"][i % 3])
        .collect();
    let enum_wire = enc
        .encode_with_dict(EncodeInput::slices(&enum_rows), &dict)
        .expect("encode enum");
    let enum_page = FrsePage::open_with_dict(&enum_wire, &dict, &DecodeOptions::default())
        .expect("open WholeDict via open_with_dict");
    assert_eq!(enum_page.anchor_mode(), AnchorMode::WholeDictionary);
    assert!(!enum_page.uses_external_symbol_table());
    let enum_trusted = FrsePage::open_trusted_with_dict(&enum_wire, &dict).expect("trusted");
    assert_eq!(
        decode_all_rows(enum_trusted),
        enum_rows
            .iter()
            .map(|r| Some(r.to_vec()))
            .collect::<Vec<_>>()
    );

    // 3. U8 shared dict (`CompressionLevel::Fast` -> `symbols_max = 256`) falls back cleanly when
    //    a later page introduces unseen bytes.
    let u8_cfg = CodecConfig::default().with_compression_level(CompressionLevel::Fast);
    let u8_dict =
        FrseSharedDict::train(EncodeInput::slices(&train_refs), &u8_cfg).expect("u8 dict");
    assert!(!u8_dict.covers_all_bytes());
    let non_ascii_owned: Vec<Vec<u8>> = (0..300)
        .map(|i| format!("https://api.service-alpha.example.com/café/item-{i:04}").into_bytes())
        .collect();
    let non_ascii_refs: Vec<&[u8]> = non_ascii_owned.iter().map(Vec::as_slice).collect();
    let mut u8_enc = FrseEncoder::with_config(u8_cfg);
    let u8_wire = u8_enc
        .encode_with_dict(EncodeInput::slices(&non_ascii_refs), &u8_dict)
        .expect("encode unseen byte with u8 dict");
    let u8_page = FrsePage::open_with_dict(&u8_wire, &u8_dict, &DecodeOptions::default())
        .expect("open u8 fallback");
    assert!(!u8_page.uses_external_symbol_table());
    assert!(!u8_page.is_ascii());
    assert_eq!(
        decode_all_rows(u8_page),
        non_ascii_owned.into_iter().map(Some).collect::<Vec<_>>()
    );

    // 4. Shared dict with LongPrefix starting with a page's const_prefix + low-entropy decimal tails
    //    must not forward a stripped-tail deferred Radix candidate to unstripped rows.
    let dec_owned: Vec<Vec<u8>> = (0..512)
        .map(|i| {
            format!(
                "https://api.service-alpha.example.com/v2/catalog/items/{:016}{:016}",
                i % 97,
                (i * 13) % 101
            )
            .into_bytes()
        })
        .collect();
    let dec_refs: Vec<&[u8]> = dec_owned.iter().map(Vec::as_slice).collect();
    let dec_wire = enc
        .encode_with_dict(EncodeInput::slices(&dec_refs), &dict)
        .expect("encode decimal tails with shared LongPrefix dict");
    let dec_page = FrsePage::open_with_dict(&dec_wire, &dict, &DecodeOptions::default())
        .expect("open decimal tails page");
    assert_eq!(
        decode_all_rows(dec_page),
        dec_owned.into_iter().map(Some).collect::<Vec<_>>()
    );
}

#[test]
fn frse_buf_open_with_dict_and_one_pass_train_encode() {
    let mut enc = FrseEncoder::new();

    // 1. Symbol-compressible page trains a shared dict in one pass and emits external-dict wire.
    let page0_owned: Vec<Vec<u8>> = (0..1024)
        .map(|i| {
            format!(
                "https://cdn.service-alpha.example.com/v2/assets/region-{}/item-{i:06}?ref=home&lang=en",
                i % 19
            )
            .into_bytes()
        })
        .collect();
    let page0_refs: Vec<&[u8]> = page0_owned.iter().map(Vec::as_slice).collect();
    let (wire0, trained) = enc
        .encode_training_shared_dict(EncodeInput::slices(&page0_refs))
        .expect("one-pass train+encode");
    let dict = Arc::new(trained.expect("symbol page must train and return shared dict"));

    // Reload from FRSD bytes to verify round-trip serialization.
    let reloaded = Arc::new(FrseSharedDict::from_bytes(dict.as_bytes()).expect("reload FRSD"));
    assert_eq!(reloaded.id(), dict.id());

    // Opening without a dict must reject with MissingSharedDict.
    assert!(matches!(
        FrseBuf::open(wire0.clone(), &DecodeOptions::default()),
        Err(FrseError::MissingSharedDict)
    ));
    assert!(matches!(
        FrseBuf::open_trusted(wire0.clone()),
        Err(FrseError::MissingSharedDict)
    ));

    // FrseBuf::open_with_dict and open_trusted_with_dict round-trip page 0.
    let buf0 = FrseBuf::open_with_dict(
        wire0.clone(),
        Arc::clone(&reloaded),
        &DecodeOptions::default(),
    )
    .expect("FrseBuf::open_with_dict");
    assert!(buf0.as_page().uses_external_symbol_table());
    assert_eq!(
        decode_all_rows(buf0.as_page()),
        page0_owned.into_iter().map(Some).collect::<Vec<_>>()
    );
    let buf0_trusted = FrseBuf::open_trusted_with_dict(wire0, Arc::clone(&reloaded))
        .expect("open_trusted_with_dict");
    assert!(buf0_trusted.as_page().uses_external_symbol_table());

    // Page 1 reuses the trained dict via encode_with_dict and opens with FrseBuf.
    let page1_owned: Vec<Vec<u8>> = (1024..2048)
        .map(|i| {
            format!(
                "https://cdn.service-alpha.example.com/v2/assets/region-{}/item-{i:06}?ref=home&lang=en",
                i % 19
            )
            .into_bytes()
        })
        .collect();
    let page1_refs: Vec<&[u8]> = page1_owned.iter().map(Vec::as_slice).collect();
    let wire1 = enc
        .encode_with_dict(EncodeInput::slices(&page1_refs), &reloaded)
        .expect("encode page 1 with trained dict");
    let buf1 = FrseBuf::open_trusted_with_dict(wire1, Arc::clone(&reloaded))
        .expect("open page 1 with dict");
    assert!(buf1.as_page().uses_external_symbol_table());
    assert_eq!(
        decode_all_rows(buf1.as_page()),
        page1_owned.into_iter().map(Some).collect::<Vec<_>>()
    );

    // 2. WholeDictionary page returns None (zero wasted training) and still opens via FrseBuf::open_with_dict.
    let enum_rows: Vec<&[u8]> = (0..1024)
        .map(|i| [b"ACTIVE".as_slice(), b"PENDING", b"CLOSED"][i % 3])
        .collect();
    let (enum_wire, enum_dict) = enc
        .encode_training_shared_dict(EncodeInput::slices(&enum_rows))
        .expect("encode WholeDictionary");
    assert!(enum_dict.is_none());
    let enum_buf =
        FrseBuf::open_with_dict(enum_wire, Arc::clone(&reloaded), &DecodeOptions::default())
            .expect("self-contained page opens with FrseBuf::open_with_dict");
    assert!(!enum_buf.as_page().uses_external_symbol_table());
    assert_eq!(
        enum_buf.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );

    // 3. Radix (UUID) page returns None and stays self-contained.
    let uuid_owned: Vec<Vec<u8>> = (0u64..1024)
        .map(|i| {
            let a = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let b = a.rotate_left(29).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            format!(
                "{:08x}-{:04x}-4{:03x}-a{:03x}-{:012x}",
                (a >> 32) & 0xffff_ffff,
                (a >> 16) & 0xffff,
                a & 0x0fff,
                (b >> 48) & 0x0fff,
                b & 0xffff_ffff_ffff
            )
            .into_bytes()
        })
        .collect();
    let uuid_refs: Vec<&[u8]> = uuid_owned.iter().map(Vec::as_slice).collect();
    let (uuid_wire, uuid_dict) = enc
        .encode_training_shared_dict(EncodeInput::slices(&uuid_refs))
        .expect("encode UUIDs");
    assert!(uuid_dict.is_none());
    let uuid_buf = FrseBuf::open_trusted(uuid_wire).expect("UUID page must be self-contained");
    assert_eq!(
        decode_all_rows(uuid_buf.as_page()),
        uuid_owned.into_iter().map(Some).collect::<Vec<_>>()
    );

    // 4. Empty page returns None and stays self-contained.
    let empty: [&[u8]; 0] = [];
    let (empty_wire, empty_dict) = enc
        .encode_training_shared_dict(EncodeInput::slices(&empty))
        .expect("encode empty");
    assert!(empty_dict.is_none());
    assert_eq!(
        FrseBuf::open_trusted(empty_wire)
            .expect("empty self-contained")
            .as_page()
            .row_count(),
        0
    );
}
