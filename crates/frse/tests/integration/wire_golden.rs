use frse::{
    AnchorMode, CodecConfig, CodecError, EncodeOptions, FrseBlock, FrseBlockRef, FrseCodec,
    ReadOptions, ResidualMode, SeedDictionary, verify_block_checksum,
};

fn hex_decode(hex: &str) -> Vec<u8> {
    let clean: Vec<u8> = hex
        .bytes()
        .filter(|byte| !byte.is_ascii_whitespace() && *byte != b'_')
        .collect();
    assert_eq!(clean.len() % 2, 0, "odd hex length");
    let nibble = |byte: u8| {
        let digit = char::from(byte).to_digit(16).expect("valid hex");
        u8::try_from(digit).expect("a hex digit is below 16")
    };
    clean
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| (nibble(pair[0]) << 4) | nibble(pair[1]))
        .collect()
}

/// The hex block of `### Vector {number}` in `docs/WIRE_FORMAT.md`: the spec is the golden source.
fn spec_vector(number: u8) -> Vec<u8> {
    let spec_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/WIRE_FORMAT.md");
    let spec = std::fs::read_to_string(spec_path).unwrap();
    let heading = format!("### Vector {number} ");
    let section = &spec[spec.find(&heading).expect("vector heading")..];
    let block = &section[section.find("```text").expect("hex block") + "```text".len()..];
    hex_decode(&block[..block.find("```").expect("closing fence")])
}

/// Optional CRC32C checksum detects a single bit-flip at EVERY byte offset in the block wire,
/// and `from_bytes_checksummed` rejects blocks built without a checksum.
#[test]
fn crc32c_checksum_detects_corruption_at_every_byte_offset() {
    let rows: Vec<&[u8]> = vec![
        b"01234567-89ab-cdef-0123-456789abcdef",
        b"fedcba98-7654-3210-fedc-ba9876543210",
        b"deadbeef-cafe-babe-0011-223344556677",
        b"00112233-4455-6677-8899-aabbccddeeff",
    ];
    let codec_no_crc = FrseCodec::default();
    let plain_wire = codec_no_crc.encode(&rows).unwrap().to_bytes();
    assert_eq!(verify_block_checksum(&plain_wire), Ok(false));
    assert_eq!(
        FrseBlockRef::from_bytes_checksummed(&plain_wire, &ReadOptions::default()).err(),
        Some(CodecError::MissingChecksum)
    );

    let codec_crc = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
    let block = codec_crc.encode(&rows).unwrap();
    assert!(block.has_checksum());
    let wire = block.to_bytes();
    assert_eq!(block.compressed_bytes(), wire.len() as u64);
    assert_eq!(verify_block_checksum(&wire), Ok(true));

    // Flip 1 bit at EVERY offset in the wire. Bytes 0..7 are header (may trigger InvalidHeader
    // or ChecksumMismatch); bytes 7..wire.len() MUST trigger ChecksumMismatch!
    for pos in 0..wire.len() {
        let mut corrupted = wire.clone();
        corrupted[pos] ^= 0x01;
        let owned_result = FrseBlock::from_bytes(&corrupted, &ReadOptions::default());
        let ref_result = FrseBlockRef::from_bytes_checksummed(&corrupted, &ReadOptions::default());
        if pos >= 7 {
            assert!(
                matches!(owned_result, Err(CodecError::ChecksumMismatch { .. })),
                "owned from_bytes must detect bit flip at offset {pos}: {owned_result:?}"
            );
            assert!(
                matches!(ref_result, Err(CodecError::ChecksumMismatch { .. })),
                "FrseBlockRef::from_bytes_checksummed must detect bit flip at offset {pos}: \
                 {ref_result:?}"
            );
            assert!(
                matches!(
                    verify_block_checksum(&corrupted),
                    Err(CodecError::ChecksumMismatch { .. })
                ),
                "verify_block_checksum must detect bit flip at offset {pos}"
            );
        } else {
            assert!(
                owned_result.is_err(),
                "header flip at offset {pos} must fail"
            );
            assert!(
                ref_result.is_err(),
                "ref header flip at offset {pos} must fail"
            );
        }
    }
}

/// `FrseBlockRef<'a>` zero-copy lazy loading: stays unmaterialized (`is_materialized() == false`)
/// for O(1) metadata, clean `Direct` alphabet/skeleton pruning, Direct `byte_len`, and clean
/// Direct+SkeletonNibble16 / Direct+Empty `decode_row_exact`, and matches owned `FrseBlock`
/// identically across all modes.
#[test]
fn frse_block_ref_zero_copy_fast_paths_and_full_parity() {
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // 1. Clean Direct + SkeletonNibble16 (UUIDs): O(1) zero-copy RA without materializing!
    let mut rng_state = 0xCAFE_BABE_1234_5678u64;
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
    let uuid_storage: Vec<Vec<u8>> = (0..128usize)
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
    let uuid_refs: Vec<&[u8]> = uuid_storage.iter().map(Vec::as_slice).collect();
    let uuid_block = codec.encode(&uuid_refs).unwrap();
    assert_eq!(uuid_block.anchor_mode(), AnchorMode::Direct);
    assert_eq!(uuid_block.residual_mode(), ResidualMode::SkeletonNibble16);
    assert_eq!(uuid_block.radix_exception_count(), 0);
    let uuid_wire = uuid_block.to_bytes();

    for block_ref in [
        FrseBlockRef::from_bytes_checksummed(&uuid_wire, &ReadOptions::default()).unwrap(),
        FrseBlockRef::from_bytes_trusted(&uuid_wire, &ReadOptions::default()).unwrap(),
    ] {
        assert!(!block_ref.is_materialized());
        assert_eq!(block_ref.row_count(), 128);
        assert_eq!(block_ref.null_count(), 0);
        // O(1) skeleton/alphabet rejection stays unmaterialized!
        assert!(!block_ref.might_contain(b"zzzz-not-a-uuid"));
        assert!(!block_ref.might_contain_prefix(b"ZZZZ"));
        assert!(!block_ref.might_contain_substring(b"xyz"));
        assert!(block_ref.might_contain(uuid_refs[5]));
        assert!(block_ref.might_contain_prefix(&uuid_refs[5][..8]));
        assert!(
            !block_ref.is_materialized(),
            "metadata and clean Direct+SkeletonNibble16 pruning must NOT materialize!"
        );

        // Zone-map stats, RA, & filters live on the block materialized once via `as_block`.
        let materialized = block_ref.as_block().unwrap();
        assert_eq!(materialized.rows().byte_len(2).unwrap(), 36);
        assert_eq!(materialized.rows().byte_len(5).unwrap(), 36);
        let mut dst = [0u8; 36];
        assert_eq!(
            materialized.decode().row_into(2, &mut dst).unwrap(),
            Some(36)
        );
        assert_eq!(&dst, uuid_refs[2]);
        assert_eq!(
            materialized.decode().row_into(5, &mut dst).unwrap(),
            Some(36)
        );
        assert_eq!(&dst, uuid_refs[5]);
        assert_eq!(
            materialized.prune().value_min(),
            uuid_block.prune().value_min()
        );
        assert_eq!(
            materialized.prune().value_max(),
            uuid_block.prune().value_max()
        );
        let mut ref_bitmap = Vec::new();
        let mut owned_bitmap = Vec::new();
        materialized
            .filter()
            .eq(uuid_refs[5], &mut ref_bitmap)
            .expect("selection mask covers every row");
        uuid_block
            .filter()
            .eq(uuid_refs[5], &mut owned_bitmap)
            .expect("selection mask covers every row");
        assert_eq!(ref_bitmap, owned_bitmap);
        assert!(block_ref.is_materialized());
    }

    // 1b. Nullable Direct + SkeletonNibble16: O(1) alphabet pruning, byte_len, & NULL decode stay
    // unmaterialized.
    let mut validity = vec![0xFFu8; 16];
    validity[0] &= !0b100; // row 2 is NULL
    let null_uuid_block = codec
        .encode_with(
            frse::EncodeInput::slices(&uuid_refs).with_validity(&validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    let null_uuid_wire = null_uuid_block.to_bytes();
    let null_ref =
        FrseBlockRef::from_bytes_checksummed(&null_uuid_wire, &ReadOptions::default()).unwrap();
    assert!(!null_ref.is_materialized());
    assert_eq!(null_ref.null_count(), 1);
    assert!(null_ref.is_null(2).unwrap());
    assert!(null_ref.is_valid(5).unwrap());
    assert!(!null_ref.is_materialized());
    let mat_null = null_ref.as_block().unwrap();
    assert_eq!(mat_null.rows().byte_len(2).unwrap(), 0);
    assert_eq!(mat_null.rows().byte_len(5).unwrap(), 36);
    let mut dst = [0u8; 36];
    assert_eq!(mat_null.decode().row_into(2, &mut dst).unwrap(), None);
    assert_eq!(mat_null.decode().row_into(5, &mut dst).unwrap(), Some(36));
    assert_eq!(&dst, uuid_refs[5]);

    // 2. External SeedDictionary with 128-bit fingerprint + FrseBlockRef parity.
    let text_storage: Vec<Vec<u8>> = (0..256usize)
        .map(|row_idx| {
            format!(
                "{{\"service\":\"payments\",\"region\":\"us-east-1\",\"status\":\"ok\",\
                 \"req\":\"r_{row_idx:05}\"}}"
            )
            .into_bytes()
        })
        .collect();
    let text_refs: Vec<&[u8]> = text_storage.iter().map(Vec::as_slice).collect();
    let config = CodecConfig::default().with_checksum(true);
    let seed = SeedDictionary::train(&text_refs, &config);
    let fingerprint: u128 = seed.fingerprint();
    assert_ne!(fingerprint, 0);
    assert_ne!(fingerprint >> 64, 0); // genuine 128-bit fingerprint

    let seeded_block = FrseCodec::with_config(config)
        .encode_with(
            frse::EncodeInput::slices(&text_refs),
            EncodeOptions::new().with_seed(&seed),
        )
        .unwrap();
    assert!(seeded_block.uses_external_seed());
    let seeded_wire = seeded_block.to_bytes();

    // Missing seed or mismatched 128-bit seed fingerprint must fail on both FrseBlock &
    // FrseBlockRef.
    assert_eq!(
        FrseBlockRef::from_bytes_checksummed(&seeded_wire, &ReadOptions::default()).err(),
        Some(CodecError::MissingExternalSeed)
    );
    let wrong_seed = SeedDictionary::train(
        &[b"completely_different_corpus_strings".as_slice(); 64],
        &config,
    );
    assert_ne!(wrong_seed.fingerprint(), fingerprint);
    assert_eq!(
        FrseBlockRef::from_bytes_checksummed(
            &seeded_wire,
            &ReadOptions::new().with_seed(&wrong_seed)
        )
        .err(),
        Some(CodecError::SeedMismatch {
            expected: fingerprint,
            actual: wrong_seed.fingerprint(),
        })
    );

    let seeded_ref =
        FrseBlockRef::from_bytes_checksummed(&seeded_wire, &ReadOptions::new().with_seed(&seed))
            .unwrap();
    assert!(!seeded_ref.is_materialized());
    assert_eq!(
        seeded_ref.as_block().unwrap().prune().value_min(),
        seeded_block.prune().value_min()
    );
    let max_row_len = text_refs.iter().map(|row| row.len()).max().unwrap_or(0);
    let mut seeded_dst = vec![0u8; max_row_len];
    for row_idx in [0u32, 17, 255] {
        let decoded_len = seeded_ref
            .as_block()
            .unwrap()
            .decode()
            .row_into(row_idx, &mut seeded_dst)
            .unwrap()
            .unwrap();
        assert_eq!(
            &seeded_dst[..decoded_len as usize],
            text_refs[row_idx as usize]
        );
    }
}

/// Cross-language golden binary test vectors, read from `docs/WIRE_FORMAT.md` section 4.
///
/// Any unintentional wire format, CRC32C, or 128-bit SipHash fingerprint drift immediately fails
/// this test.
#[test]
fn golden_binary_wire_vectors_match_spec() {
    // Vector 1: Empty FRSE v1 block (11 bytes).
    let v1_golden = spec_vector(1);
    let v1_block = FrseCodec::default().encode(&[]).unwrap();
    assert_eq!(
        v1_block.to_bytes(),
        v1_golden,
        "Vector 1 (empty block) drift"
    );
    let v1_roundtrip = FrseBlock::from_bytes(&v1_golden, &ReadOptions::default()).unwrap();
    assert_eq!(v1_roundtrip.row_count(), 0);

    // Vector 2: Direct + Raw, 3 rows ["hi", NULL, "bye"], HAS_NULLS | HAS_CHECKSUM (27 bytes).
    let v2_golden = spec_vector(2);
    let config_crc = CodecConfig::default().with_checksum(true);
    let v2_block = FrseCodec::with_config(config_crc)
        .encode_with(
            frse::EncodeInput::slices(&[b"hi", b"ignored", b"bye"]).with_validity(&[0b101]),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    assert_eq!(
        v2_block.to_bytes(),
        v2_golden,
        "Vector 2 (Direct+Raw+Nulls+CRC32C) drift"
    );
    let v2_roundtrip = FrseBlock::from_bytes(&v2_golden, &ReadOptions::default()).unwrap();
    assert_eq!(v2_roundtrip.null_count(), 1);
    assert_eq!(v2_roundtrip.prune().value_min(), Some(b"bye".as_slice()));
    assert_eq!(v2_roundtrip.prune().value_max(), Some(b"hi".as_slice()));
    let mut row = Vec::new();
    assert!(v2_roundtrip.decode().row(0, &mut row).unwrap());
    assert_eq!(row, b"hi");
    assert!(!v2_roundtrip.decode().row(1, &mut row).unwrap());
    assert!(v2_roundtrip.decode().row(2, &mut row).unwrap());
    assert_eq!(row, b"bye");

    // Vector 3: WholeDictionary, 16 alternating ["alpha", "beta", ...] rows (43 bytes).
    let v3_golden = spec_vector(3);
    let whole_dict_rows: Vec<&[u8]> = [b"alpha".as_slice(), b"beta", b"alpha", b"beta"].repeat(4);
    let v3_block = FrseCodec::default().encode(&whole_dict_rows).unwrap();
    assert_eq!(v3_block.anchor_mode(), AnchorMode::WholeDictionary);
    assert_eq!(
        v3_block.to_bytes(),
        v3_golden,
        "Vector 3 (WholeDictionary) drift"
    );
    let v3_roundtrip = FrseBlock::from_bytes(&v3_golden, &ReadOptions::default()).unwrap();
    assert_eq!(v3_roundtrip.row_count(), 16);
    assert!(v3_roundtrip.rows().eq(0, b"alpha").unwrap());
    assert!(v3_roundtrip.rows().eq(1, b"beta").unwrap());
    assert!(v3_roundtrip.rows().eq(15, b"beta").unwrap());

    // Vector 4: Direct + SkeletonNibble16, 10 structured hex rows with '-' skeleton (125 bytes).
    let v4_golden = spec_vector(4);
    let skeleton_rows: Vec<&[u8]> = vec![
        b"0123-abcd-0123-abcd",
        b"4567-ef01-4567-ef01",
        b"89ab-2345-89ab-2345",
        b"cdef-6789-cdef-6789",
        b"1032-badc-1032-badc",
        b"5476-fe10-5476-fe10",
        b"98ba-3254-98ba-3254",
        b"dcfe-7698-dcfe-7698",
        b"0011-2233-4455-6677",
        b"8899-aabb-ccdd-eeff",
    ];
    let v4_block = FrseCodec::default().encode(&skeleton_rows).unwrap();
    assert_eq!(v4_block.residual_mode(), ResidualMode::SkeletonNibble16);
    assert_eq!(
        v4_block.to_bytes(),
        v4_golden,
        "Vector 4 (Direct+SkeletonNibble16) drift"
    );
    let v4_roundtrip = FrseBlock::from_bytes(&v4_golden, &ReadOptions::default()).unwrap();
    for (row_idx, &want) in skeleton_rows.iter().enumerate() {
        let row_id = u32::try_from(row_idx).unwrap();
        assert!(v4_roundtrip.decode().row(row_id, &mut row).unwrap());
        assert_eq!(row.as_slice(), want);
    }

    // Vector 5: FSD1 SeedDictionary + deterministic 128-bit SipHash-2-4-128 fingerprint (30 bytes).
    let v5_golden = spec_vector(5);
    let v5_fingerprint_golden: u128 = 0xb34b_3851_dc2e_86bf_cafb_049f_3f24_ef7c;
    let v5_config = crate::test_config(256, 2);
    let v5_seed = SeedDictionary::train(
        &[
            b"alpha_beta_gamma",
            b"alpha_beta_delta",
            b"alpha_beta_gamma",
        ],
        &v5_config,
    );
    assert_eq!(
        v5_seed.to_bytes(),
        v5_golden,
        "Vector 5 (FSD1 SeedDictionary) drift"
    );
    assert_eq!(
        v5_seed.fingerprint(),
        v5_fingerprint_golden,
        "Vector 5 128-bit fingerprint drift"
    );
    let v5_roundtrip = SeedDictionary::from_bytes(&v5_golden).unwrap();
    assert_eq!(v5_roundtrip.fingerprint(), v5_fingerprint_golden);

    // Vector 6: WholeDictionary multi-group (64-row Constant group + 6-row partial Packed group, 43
    // bytes).
    let v6_golden = spec_vector(6);
    let mut v6_rows: Vec<&[u8]> = vec![b"alpha"; 64];
    v6_rows.extend_from_slice(&[b"alpha", b"beta", b"alpha", b"beta", b"alpha", b"beta"]);
    let v6_block = FrseCodec::default().encode(&v6_rows).unwrap();
    assert_eq!(v6_block.anchor_mode(), AnchorMode::WholeDictionary);
    assert_eq!(
        v6_block.to_bytes(),
        v6_golden,
        "Vector 6 (WholeDictionary Constant + partial Packed) drift"
    );
    let v6_roundtrip = FrseBlock::from_bytes(&v6_golden, &ReadOptions::default()).unwrap();
    let export = v6_roundtrip
        .as_whole_dictionary()
        .expect("WholeDictionary export");
    let mut ids = vec![99u32; 70];
    export.unpack_ids(&mut ids).unwrap();
    assert!(ids[..64].iter().all(|&id| id == 0));
    assert_eq!(&ids[64..], &[0, 1, 0, 1, 0, 1]);
}
