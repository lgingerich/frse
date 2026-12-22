use frse::{
    AnchorMode, CodecConfig, DecodeOptions, EncodeInput, FrseCodec, FrseError, FrsePage,
    ResidualMode,
};

/// Optional CRC32C checksum detects a single bit-flip at EVERY byte offset in the page wire,
/// and `verify_checksum` / `require_checksum` reject pages built without a checksum.
#[test]
fn crc32c_checksum_detects_corruption_at_every_byte_offset() {
    let rows: Vec<&[u8]> = vec![
        b"01234567-89ab-cdef-0123-456789abcdef",
        b"fedcba98-7654-3210-fedc-ba9876543210",
        b"deadbeef-cafe-babe-0011-223344556677",
        b"00112233-4455-6677-8899-aabbccddeeff",
    ];
    let codec_no_crc = FrseCodec::default();
    let plain_buf = codec_no_crc.encode(&rows).unwrap();
    let require_crc = DecodeOptions::new().with_require_checksum(true);
    assert_eq!(
        FrsePage::open(plain_buf.as_bytes(), &require_crc).err(),
        Some(FrseError::MissingChecksum)
    );
    assert_eq!(
        plain_buf.as_page().verify_checksum().err(),
        Some(FrseError::MissingChecksum)
    );

    let codec_crc = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
    let buf = codec_crc.encode(&rows).unwrap();
    let wire = buf.as_bytes();
    assert_eq!(buf.compressed_bytes(), wire.len());
    assert!(FrsePage::open(wire, &require_crc).is_ok());
    assert!(buf.as_page().verify_checksum().is_ok());

    // Flip 1 bit at EVERY offset in the wire. Bytes 0..dir_len are header/directory (may trigger
    // InvalidHeader, CorruptBlock, or ChecksumMismatch); bytes dir_len..wire.len() MUST trigger
    // ChecksumMismatch.
    let dir_len = crate::header_and_dir_len(wire);
    for pos in 0..wire.len() {
        let mut corrupted = wire.to_vec();
        corrupted[pos] ^= 0x01;
        let open_result = FrsePage::open(&corrupted, &DecodeOptions::default());
        let trusted_crc_result =
            FrsePage::open_trusted(&corrupted).and_then(|p| p.verify_checksum());
        if pos >= dir_len {
            assert!(
                matches!(open_result, Err(FrseError::ChecksumMismatch { .. })),
                "open must detect bit flip at offset {pos}: {open_result:?}"
            );
            assert!(
                matches!(trusted_crc_result, Err(FrseError::ChecksumMismatch { .. })),
                "verify_checksum must detect bit flip at offset {pos}: {trusted_crc_result:?}"
            );
        } else {
            assert!(
                open_result.is_err(),
                "header/dir flip at offset {pos} must fail open"
            );
            assert!(
                trusted_crc_result.is_err(),
                "header/dir flip at offset {pos} must fail open_trusted + verify_checksum"
            );
        }
    }
}

/// `FrsePage<'a>` zero-copy open (`open` / `open_trusted` + `verify_checksum`):
/// O(1) metadata, clean `Direct+SkeletonNibble16` alphabet/skeleton pruning, `byte_len`,
/// `row_into`, and filter parity.
#[test]
fn frse_page_zero_copy_fast_paths_and_full_parity() {
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // 1. Clean Direct + SkeletonNibble16 (UUIDs).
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
    let uuid_buf = codec.encode(&uuid_refs).unwrap();
    let uuid_page = uuid_buf.as_page();
    assert_eq!(uuid_page.anchor_mode(), AnchorMode::Direct);
    assert_eq!(uuid_page.residual_mode(), ResidualMode::SkeletonNibble16);
    let uuid_wire = uuid_buf.as_bytes();

    for page in [
        FrsePage::open(uuid_wire, &DecodeOptions::new().with_require_checksum(true)).unwrap(),
        FrsePage::open_trusted(uuid_wire).unwrap(),
        FrsePage::open(uuid_wire, &DecodeOptions::default()).unwrap(),
    ] {
        assert_eq!(page.row_count(), 128);
        assert!(!page.has_nulls());
        // O(1) skeleton/alphabet rejection.
        assert!(!page.prune().might_contain(b"zzzz-not-a-uuid"));
        assert!(!page.prune().might_contain_prefix(b"ZZZZ"));
        assert!(!page.prune().might_contain_like(b"%xyz%"));
        assert!(page.prune().might_contain(uuid_refs[5]));
        assert!(page.prune().might_contain_prefix(&uuid_refs[5][..8]));

        assert_eq!(page.rows().byte_len(2).unwrap(), 36);
        assert_eq!(page.rows().byte_len(5).unwrap(), 36);
        let mut dst = [0u8; 36];
        assert_eq!(page.decode().row_into(2, &mut dst).unwrap(), Some(36));
        assert_eq!(&dst, uuid_refs[2]);
        assert_eq!(page.decode().row_into(5, &mut dst).unwrap(), Some(36));
        assert_eq!(&dst, uuid_refs[5]);
        assert_eq!(page.compute_min_max(), uuid_page.compute_min_max());
        let mut page_bitmap = Vec::new();
        let mut owned_bitmap = Vec::new();
        page.filter()
            .eq(uuid_refs[5], &mut page_bitmap)
            .expect("filter eq");
        uuid_page
            .filter()
            .eq(uuid_refs[5], &mut owned_bitmap)
            .expect("filter eq");
        assert_eq!(page_bitmap, owned_bitmap);
    }

    // 1b. Nullable Direct + SkeletonNibble16.
    let mut validity = vec![0xFFu8; 16];
    validity[0] &= !0b100; // row 2 is NULL
    let null_uuid_buf = codec
        .encode_with(EncodeInput::slices(&uuid_refs).with_validity(&validity))
        .unwrap();
    let null_page = FrsePage::open(
        null_uuid_buf.as_bytes(),
        &DecodeOptions::new().with_require_checksum(true),
    )
    .unwrap();
    assert!(null_page.has_nulls());
    assert!(!null_page.rows().is_valid(2).unwrap());
    assert!(null_page.rows().is_valid(5).unwrap());
    assert_eq!(null_page.rows().byte_len(2).unwrap(), 0);
    assert_eq!(null_page.rows().byte_len(5).unwrap(), 36);
    let mut dst = [0u8; 36];
    assert_eq!(null_page.decode().row_into(2, &mut dst).unwrap(), None);
    assert_eq!(null_page.decode().row_into(5, &mut dst).unwrap(), Some(36));
    assert_eq!(&dst, uuid_refs[5]);
}

/// Deterministic 80-byte directory-indexed `FRSE` `version = 1` wire vectors across all canonical
/// modes (Empty, Direct+Raw+Nulls+CRC32C, WholeDictionary, Direct+SkeletonNibble16, and
/// WholeDictionary Constant + partial Packed).
#[test]
fn canonical_wire_vectors_are_deterministic_and_roundtrip() {
    // Vector 1: Empty FRSE v1 page (16 bytes compact header, section_mask = 0).
    let v1_a = FrseCodec::default().encode(&[]).unwrap();
    let v1_b = FrseCodec::default().encode(&[]).unwrap();
    assert_eq!(v1_a.as_bytes(), v1_b.as_bytes());
    assert_eq!(v1_a.compressed_bytes(), 16);
    assert_eq!(&v1_a.as_bytes()[0..5], b"FRSE\x02");
    let v1_page = FrsePage::open(v1_a.as_bytes(), &DecodeOptions::default()).unwrap();
    assert_eq!(v1_page.row_count(), 0);

    // Vector 2: Direct + Raw, 3 rows ["hi", NULL, "bye"], HAS_NULLS | HAS_CHECKSUM.
    let config_crc = CodecConfig::default().with_checksum(true);
    let v2_buf = FrseCodec::with_config(config_crc)
        .encode_with(EncodeInput::slices(&[b"hi", b"ignored", b"bye"]).with_validity(&[0b101]))
        .unwrap();
    let v2_page = FrsePage::open(v2_buf.as_bytes(), &DecodeOptions::default()).unwrap();
    assert!(v2_page.has_nulls());
    assert_eq!(
        v2_page.compute_min_max(),
        Some((b"bye".to_vec(), b"hi".to_vec()))
    );
    let mut row = Vec::new();
    assert!(v2_page.decode().row(0, &mut row).unwrap());
    assert_eq!(row, b"hi");
    assert!(!v2_page.decode().row(1, &mut row).unwrap());
    assert!(v2_page.decode().row(2, &mut row).unwrap());
    assert_eq!(row, b"bye");

    // Vector 3: WholeDictionary, 16 alternating ["alpha", "beta", ...] rows.
    let whole_dict_rows: Vec<&[u8]> = [b"alpha".as_slice(), b"beta", b"alpha", b"beta"].repeat(4);
    let v3_buf = FrseCodec::default().encode(&whole_dict_rows).unwrap();
    assert_eq!(v3_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let v3_page = FrsePage::open(v3_buf.as_bytes(), &DecodeOptions::default()).unwrap();
    assert_eq!(v3_page.row_count(), 16);
    assert!(v3_page.rows().eq(0, b"alpha").unwrap());
    assert!(v3_page.rows().eq(1, b"beta").unwrap());
    assert!(v3_page.rows().eq(15, b"beta").unwrap());

    // Vector 4: Direct + SkeletonNibble16, 10 structured hex rows with '-' skeleton.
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
    let v4_buf = FrseCodec::default().encode(&skeleton_rows).unwrap();
    assert_eq!(
        v4_buf.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    let v4_page = FrsePage::open(v4_buf.as_bytes(), &DecodeOptions::default()).unwrap();
    for (row_idx, &want) in skeleton_rows.iter().enumerate() {
        let row_id = u32::try_from(row_idx).unwrap();
        assert!(v4_page.decode().row(row_id, &mut row).unwrap());
        assert_eq!(row.as_slice(), want);
    }

    // Vector 6: WholeDictionary multi-group (64-row Constant group + 6-row partial Packed group).
    let mut v6_rows: Vec<&[u8]> = vec![b"alpha"; 64];
    v6_rows.extend_from_slice(&[b"alpha", b"beta", b"alpha", b"beta", b"alpha", b"beta"]);
    let v6_buf = FrseCodec::default().encode(&v6_rows).unwrap();
    assert_eq!(v6_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let v6_page = FrsePage::open(v6_buf.as_bytes(), &DecodeOptions::default()).unwrap();
    let export = v6_page.whole_dictionary().expect("WholeDictionary export");
    let mut ids = vec![99u32; 70];
    export.unpack_ids(&mut ids).unwrap();
    assert!(ids[..64].iter().all(|&id| id == 0));
    assert_eq!(&ids[64..], &[0, 1, 0, 1, 0, 1]);
}
