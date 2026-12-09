use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::ops::Bound;

use frse::{
    AnchorMode, CodecConfig, CodecError, ColumnEncoder, EncodeInput, EncodeOptions, FrseBlock,
    FrseBlockRef, FrseCodec, InSet, ReadOptions, RowError, SharedWholeDictionary,
};

fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; mask.len().div_ceil(8)];
    for (i, &valid) in mask.iter().enumerate() {
        if valid {
            out[i / 8] |= 1u8 << (i % 8);
        }
    }
    out
}

fn make_url_dict_rows(distinct: usize, rows: usize) -> Vec<Vec<u8>> {
    let vocab: Vec<Vec<u8>> = (0..distinct)
        .map(|i| {
            format!(
                "https://cdn.example.org/assets/v2/tenant-{:02}/shard-{:03}/bundle-{:05}.js",
                i % 16,
                i % 64,
                i
            )
            .into_bytes()
        })
        .collect();
    (0..rows)
        .map(|r| {
            if r < distinct {
                vocab[r].clone()
            } else {
                vocab[(r * 37 + 11) % distinct].clone()
            }
        })
        .collect()
}

#[test]
fn shared_whole_dictionary_roundtrip_and_wire_safety() {
    let codec = FrseCodec::default();

    // 1. Front-coded + symbol-compressed WholeDictionary (URLs with shared prefixes).
    let url_rows = make_url_dict_rows(256, 2048);
    let url_refs: Vec<&[u8]> = url_rows.iter().map(Vec::as_slice).collect();
    let url_block = codec.encode(&url_refs).unwrap();
    assert_eq!(url_block.anchor_mode(), AnchorMode::WholeDictionary);

    // 2. Small raw WholeDictionary.
    let small_rows: Vec<&[u8]> = (0..256)
        .map(|i| match i % 4 {
            0 => b"alpha".as_slice(),
            1 => b"beta".as_slice(),
            2 => b"gamma".as_slice(),
            _ => b"delta".as_slice(),
        })
        .collect();
    let small_block = codec.encode(&small_rows).unwrap();
    assert_eq!(small_block.anchor_mode(), AnchorMode::WholeDictionary);

    // 3. Lazy trusted WholeDictionary block.
    let url_wire = url_block.to_bytes();
    let lazy_url_block = FrseBlock::from_bytes_trusted(&url_wire, &ReadOptions::new()).unwrap();

    for block in [&url_block, &small_block, &lazy_url_block] {
        let dict = SharedWholeDictionary::from_block(block).expect("WholeDictionary block");
        assert!(!dict.is_empty());
        let wire = dict.to_bytes();
        assert_eq!(wire.len() as u64, dict.compressed_bytes());

        let loaded = SharedWholeDictionary::from_bytes(&wire).unwrap();
        let trusted = SharedWholeDictionary::from_bytes_trusted(&wire).unwrap();

        for other in [&loaded, &trusted] {
            assert_eq!(other.anchor_count(), dict.anchor_count());
            assert_eq!(other.is_empty(), dict.is_empty());
            assert_eq!(other.first_anchor_is_empty(), dict.first_anchor_is_empty());
            assert_eq!(other.fingerprint(), dict.fingerprint());
            assert_eq!(other.compressed_bytes(), dict.compressed_bytes());
            let count_u32 = u32::try_from(dict.anchor_count()).unwrap();
            for id in 0..count_u32 {
                assert_eq!(other.value(id).unwrap(), dict.value(id).unwrap());
            }
            assert_eq!(
                other.value(count_u32),
                Err(RowError::IdOutOfBounds { id: count_u32 })
            );
        }

        // Corrupted wire rejections.
        let mut bad_magic = wire.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            SharedWholeDictionary::from_bytes(&bad_magic).err(),
            Some(CodecError::InvalidHeader)
        );
        assert_eq!(
            SharedWholeDictionary::from_bytes_trusted(&bad_magic).err(),
            Some(CodecError::InvalidHeader)
        );

        let mut bad_checksum = wire.clone();
        let mid = bad_checksum.len() / 2;
        bad_checksum[mid] ^= 0x01;
        assert!(matches!(
            SharedWholeDictionary::from_bytes(&bad_checksum),
            Err(CodecError::ChecksumMismatch { .. })
        ));

        let mut trailing = wire.clone();
        trailing.push(0x42);
        assert!(matches!(
            SharedWholeDictionary::from_bytes(&trailing),
            Err(CodecError::ChecksumMismatch { .. })
        ));
        assert!(matches!(
            SharedWholeDictionary::from_bytes_trusted(&trailing),
            Err(CodecError::TrailingBytes { .. })
        ));

        assert!(matches!(
            SharedWholeDictionary::from_bytes(&wire[..wire.len() - 1]),
            Err(CodecError::ChecksumMismatch { .. } | CodecError::Truncated { .. })
        ));
        assert_eq!(
            SharedWholeDictionary::from_bytes(&wire[..3]).err(),
            Some(CodecError::InvalidHeader)
        );
        assert!(matches!(
            SharedWholeDictionary::from_bytes(&wire[..6]),
            Err(CodecError::Truncated { .. })
        ));
    }

    // Non-WholeDictionary block returns None.
    let direct_block = codec.encode(&[b"unique-a", b"unique-b"]).unwrap();
    assert_ne!(direct_block.anchor_mode(), AnchorMode::WholeDictionary);
    assert!(SharedWholeDictionary::from_block(&direct_block).is_none());
}

#[test]
fn multi_block_shared_dictionary_errors_fallbacks_and_nullability() {
    let codec = FrseCodec::default();

    // Dictionary WITHOUT empty string `""`.
    let base_rows = make_url_dict_rows(128, 1024);
    let base_refs: Vec<&[u8]> = base_rows.iter().map(Vec::as_slice).collect();
    let block0 = codec.encode(&base_refs).unwrap();
    let dict_no_empty = SharedWholeDictionary::from_block(&block0).unwrap();
    assert!(!dict_no_empty.first_anchor_is_empty());

    // Block with unseen value: try returns Ok(None), fallback returns self-contained block.
    let mut unseen_refs: Vec<&[u8]> = base_refs[..256].to_vec();
    unseen_refs[100] = b"https://never-seen-before.example.net/x";
    assert!(
        codec
            .try_encode_with_shared_dictionary(EncodeInput::slices(&unseen_refs), &dict_no_empty)
            .unwrap()
            .is_none()
    );
    let fallback = codec
        .encode_with_shared_dictionary(
            EncodeInput::slices(&unseen_refs),
            &dict_no_empty,
            EncodeOptions::new(),
        )
        .unwrap();
    assert!(!fallback.uses_external_whole_dictionary());
    assert_eq!(fallback.row_count(), 256);

    // ColumnEncoder fallback and hit.
    let mut col_enc = ColumnEncoder::new();
    let hit = col_enc
        .encode_with_shared_dictionary(EncodeInput::slices(&base_refs[..512]), &dict_no_empty, None)
        .unwrap();
    assert!(hit.uses_external_whole_dictionary());
    assert_eq!(
        hit.external_whole_dictionary_fingerprint(),
        Some(dict_no_empty.fingerprint())
    );
    let miss = col_enc
        .encode_with_shared_dictionary(EncodeInput::slices(&unseen_refs), &dict_no_empty, None)
        .unwrap();
    assert!(!miss.uses_external_whole_dictionary());

    // Nullable input against a dictionary WITHOUT `""` must return Ok(None) (not corrupt).
    let valid_mask: Vec<bool> = (0..64).map(|i| i % 5 != 0).collect();
    let validity = build_validity(&valid_mask);
    assert!(
        codec
            .try_encode_with_shared_dictionary(
                EncodeInput::slices(&base_refs[..64]).with_validity(&validity),
                &dict_no_empty,
            )
            .unwrap()
            .is_none()
    );

    // All-NULL and empty inputs succeed cleanly as self-contained `Direct + Empty`.
    let all_null_validity = vec![0u8; 8];
    let all_null_rows: Vec<&[u8]> = vec![b""; 64];
    let all_null_block = codec
        .try_encode_with_shared_dictionary(
            EncodeInput::slices(&all_null_rows).with_validity(&all_null_validity),
            &dict_no_empty,
        )
        .unwrap()
        .expect("all-NULL block encodes as Direct+Empty");
    assert!(!all_null_block.uses_external_whole_dictionary());
    assert_eq!(all_null_block.null_count(), 64);

    let empty_block = codec
        .try_encode_with_shared_dictionary(EncodeInput::slices(&[]), &dict_no_empty)
        .unwrap()
        .expect("empty block encodes as Direct+Empty");
    assert_eq!(empty_block.row_count(), 0);

    // Dictionary WITH empty string `""` supports nullable blocks seamlessly!
    let mut with_empty_refs = base_refs.clone();
    with_empty_refs[0] = b"";
    let block0_with_empty = codec.encode(&with_empty_refs).unwrap();
    let dict_with_empty = SharedWholeDictionary::from_block(&block0_with_empty).unwrap();
    assert!(dict_with_empty.first_anchor_is_empty());

    let nullable_ext = codec
        .try_encode_with_shared_dictionary(
            EncodeInput::slices(&base_refs[..64]).with_validity(&validity),
            &dict_with_empty,
        )
        .unwrap()
        .expect("nullable block encodes with dict containing empty anchor");
    assert!(nullable_ext.uses_external_whole_dictionary());
    assert_eq!(nullable_ext.null_count(), 13);
    let nullable_wire = nullable_ext.to_bytes();
    let decoded_nullable =
        FrseBlock::from_bytes_with_shared_dictionary(&nullable_wire, &dict_with_empty).unwrap();
    assert_eq!(decoded_nullable.null_count(), 13);
    let mut row_buf = Vec::new();
    for i in 0..64u32 {
        let is_valid = decoded_nullable.decode().row(i, &mut row_buf).unwrap();
        assert_eq!(is_valid, valid_mask[i as usize]);
        if is_valid {
            assert_eq!(row_buf.as_slice(), base_refs[i as usize]);
        }
    }

    // Wire error checks: missing dict & mismatched dict.
    let ext_wire = hit.to_bytes();
    assert_eq!(
        FrseBlock::from_bytes(&ext_wire, &ReadOptions::new()).err(),
        Some(CodecError::MissingExternalWholeDictionary)
    );
    assert_eq!(
        FrseBlock::from_bytes_trusted(&ext_wire, &ReadOptions::new()).err(),
        Some(CodecError::MissingExternalWholeDictionary)
    );
    assert_eq!(
        FrseBlock::from_bytes_with_shared_dictionary(&ext_wire, &dict_with_empty).err(),
        Some(CodecError::WholeDictionaryMismatch {
            expected: dict_no_empty.fingerprint(),
            actual: dict_with_empty.fingerprint(),
        })
    );
    assert_eq!(
        FrseBlock::from_bytes_trusted_with_shared_dictionary(&ext_wire, &dict_with_empty).err(),
        Some(CodecError::WholeDictionaryMismatch {
            expected: dict_no_empty.fingerprint(),
            actual: dict_with_empty.fingerprint(),
        })
    );

    // Wire size check: external-dict block must be significantly smaller than self-contained block.
    let self_contained = codec.encode(&base_refs[..512]).unwrap();
    assert!(
        ext_wire.len() < self_contained.to_bytes().len(),
        "external-dict wire ({}) should be smaller than self-contained ({})",
        ext_wire.len(),
        self_contained.to_bytes().len()
    );
}

#[test]
fn shared_whole_dictionary_full_api_parity_and_subset_pruning() {
    let config = CodecConfig::default().with_checksum(true);
    let codec = FrseCodec::with_config(config);

    // Build a 128-entry dictionary including `""`.
    let vocab: Vec<Vec<u8>> = std::iter::once(Vec::new())
        .chain((0..127).map(|i| {
            format!(
                "https://api.example.com/v1/region-{:02}/item-{:04}",
                i / 16,
                i
            )
            .into_bytes()
        }))
        .collect();
    let block0_rows: Vec<&[u8]> = (0..1024)
        .map(|r| vocab[r % vocab.len()].as_slice())
        .collect();
    let block0 = codec.encode(&block0_rows).unwrap();
    let dict = SharedWholeDictionary::from_block(&block0).unwrap();
    let dict_wire = dict.to_bytes();
    let loaded_dict = SharedWholeDictionary::from_bytes(&dict_wire).unwrap();

    // Block 1 uses ONLY a strict subset of vocab (`20..60`, plus `""` and NULLs) to verify
    // subset zone maps, filters, decoding, hashing, and FrseBlockRef.
    let row_count = 300usize;
    let mut valid_mask = vec![true; row_count];
    let mut flat_data = Vec::new();
    let mut flat_offsets = vec![0u32];
    let mut expected_rows: Vec<Option<&[u8]>> = Vec::with_capacity(row_count);
    for r in 0..row_count {
        if r % 17 == 0 {
            valid_mask[r] = false;
            expected_rows.push(None);
            flat_offsets.push(u32::try_from(flat_data.len()).unwrap());
        } else {
            let val = if r % 29 == 0 {
                vocab[0].as_slice()
            } else {
                vocab[20 + (r * 7) % 40].as_slice()
            };
            expected_rows.push(Some(val));
            flat_data.extend_from_slice(val);
            flat_offsets.push(u32::try_from(flat_data.len()).unwrap());
        }
    }
    let validity = build_validity(&valid_mask);
    let input = EncodeInput::offsets(&flat_data, &flat_offsets).with_validity(&validity);

    let baseline = codec.encode_with(input, EncodeOptions::new()).unwrap();
    let external = codec
        .try_encode_with_shared_dictionary(input, &loaded_dict)
        .unwrap()
        .expect("subset block covered by shared dictionary");
    assert!(external.uses_external_whole_dictionary());
    let ext_wire = external.to_bytes();

    // Verify FrseBlockRef checksummed & trusted views.
    let opts = ReadOptions::new().with_shared_dictionary(&loaded_dict);
    let block_ref = FrseBlockRef::from_bytes_checksummed(&ext_wire, &opts).unwrap();
    assert!(block_ref.uses_external_whole_dictionary());
    assert_eq!(
        block_ref.external_whole_dictionary_fingerprint(),
        Some(loaded_dict.fingerprint())
    );
    assert_eq!(
        block_ref.total_raw_bytes().unwrap(),
        baseline.total_raw_bytes()
    );
    assert!(block_ref.might_contain(vocab[25].as_slice()));
    assert!(!block_ref.might_contain(b"https://not-in-dict.example.com/"));
    assert!(block_ref.might_contain_prefix(b"https://api.example.com/v1/region-01/"));
    assert!(!block_ref.might_contain_prefix(b"zzz://missing"));
    assert_eq!(
        block_ref.as_block().unwrap().row_count(),
        u32::try_from(row_count).unwrap()
    );

    let loaded_checked =
        FrseBlock::from_bytes_with_shared_dictionary(&ext_wire, &loaded_dict).unwrap();
    let loaded_trusted =
        FrseBlock::from_bytes_trusted_with_shared_dictionary(&ext_wire, &loaded_dict).unwrap();

    for candidate in [&external, &loaded_checked, &loaded_trusted] {
        assert_eq!(candidate.row_count(), baseline.row_count());
        assert_eq!(candidate.null_count(), baseline.null_count());
        assert_eq!(candidate.total_raw_bytes(), baseline.total_raw_bytes());
        assert_eq!(candidate.to_bytes(), ext_wire);

        // decode().all
        let (mut d_base, mut o_base) = (Vec::new(), Vec::new());
        let (mut d_cand, mut o_cand) = (Vec::new(), Vec::new());
        baseline.decode().all(&mut d_base, &mut o_base);
        candidate.decode().all(&mut d_cand, &mut o_cand);
        assert_eq!(d_cand, d_base);
        assert_eq!(o_cand, o_base);

        // decode().range
        baseline
            .decode()
            .range(17..143, &mut d_base, &mut o_base)
            .unwrap();
        candidate
            .decode()
            .range(17..143, &mut d_cand, &mut o_cand)
            .unwrap();
        assert_eq!(d_cand, d_base);
        assert_eq!(o_cand, o_base);

        // decode().indices
        let idxs = [0u32, 1, 17, 29, 64, 199, 299];
        baseline
            .decode()
            .indices(&idxs, &mut d_base, &mut o_base)
            .unwrap();
        candidate
            .decode()
            .indices(&idxs, &mut d_cand, &mut o_cand)
            .unwrap();
        assert_eq!(d_cand, d_base);
        assert_eq!(o_cand, o_base);

        // decode().mask
        let mask_words = vec![0xAAAA_AAAA_AAAA_AAAAu64; row_count.div_ceil(64)];
        baseline
            .decode()
            .mask(&mask_words, &mut d_base, &mut o_base)
            .unwrap();
        candidate
            .decode()
            .mask(&mask_words, &mut d_cand, &mut o_cand)
            .unwrap();
        assert_eq!(d_cand, d_base);
        assert_eq!(o_cand, o_base);

        // rows().byte_lengths
        let mut len_base = vec![0u32; row_count];
        let mut len_cand = vec![0u32; row_count];
        baseline.rows().byte_lengths(&mut len_base).unwrap();
        candidate.rows().byte_lengths(&mut len_cand).unwrap();
        assert_eq!(len_cand, len_base);

        // filter() suite
        let (mut h_base, mut h_cand) = (Vec::new(), Vec::new());
        let target = vocab[27].as_slice();
        let low = vocab[25].as_slice();
        let high = vocab[45].as_slice();

        baseline.filter().eq(target, &mut h_base).unwrap();
        candidate.filter().eq(target, &mut h_cand).unwrap();
        assert_eq!(h_cand, h_base);

        baseline.filter().ne(target, &mut h_base).unwrap();
        candidate.filter().ne(target, &mut h_cand).unwrap();
        assert_eq!(h_cand, h_base);

        baseline.filter().lt(high, &mut h_base).unwrap();
        candidate.filter().lt(high, &mut h_cand).unwrap();
        assert_eq!(h_cand, h_base);

        baseline
            .filter()
            .between(Bound::Included(low), Bound::Included(high), &mut h_base)
            .unwrap();
        candidate
            .filter()
            .between(Bound::Included(low), Bound::Included(high), &mut h_cand)
            .unwrap();
        assert_eq!(h_cand, h_base);

        baseline
            .filter()
            .starts_with(b"https://api.example.com/v1/region-02/", &mut h_base)
            .unwrap();
        candidate
            .filter()
            .starts_with(b"https://api.example.com/v1/region-02/", &mut h_cand)
            .unwrap();
        assert_eq!(h_cand, h_base);

        baseline
            .filter()
            .ends_with(b"item-0035", &mut h_base)
            .unwrap();
        candidate
            .filter()
            .ends_with(b"item-0035", &mut h_cand)
            .unwrap();
        assert_eq!(h_cand, h_base);

        baseline
            .filter()
            .contains(b"region-02/item-00", &mut h_base)
            .unwrap();
        candidate
            .filter()
            .contains(b"region-02/item-00", &mut h_cand)
            .unwrap();
        assert_eq!(h_cand, h_base);

        let needles = [vocab[20].as_slice(), vocab[35].as_slice(), b"missing"];
        let set = InSet::new(&needles);
        baseline.filter().in_set(&set, &mut h_base).unwrap();
        candidate.filter().in_set(&set, &mut h_cand).unwrap();
        assert_eq!(h_cand, h_base);

        // rows().hash_all_with
        let mut hash_base = Vec::new();
        let mut hash_cand = Vec::new();
        let hash_fn = |bytes: &[u8]| {
            let mut h = DefaultHasher::new();
            h.write(bytes);
            h.finish()
        };
        baseline.rows().hash_all_with(&mut hash_base, hash_fn);
        candidate.rows().hash_all_with(&mut hash_cand, hash_fn);
        assert_eq!(hash_cand, hash_base);

        // prune(): exact subset min/max!
        assert_eq!(candidate.prune().value_min(), baseline.prune().value_min());
        assert_eq!(candidate.prune().value_max(), baseline.prune().value_max());
        assert!(candidate.prune().might_contain(vocab[30].as_slice()));
        assert!(!candidate.prune().might_contain(vocab[100].as_slice()));
        assert!(
            !candidate
                .prune()
                .might_contain_range(Bound::Included(vocab[80].as_slice()), Bound::Unbounded)
        );

        // as_whole_dictionary()
        let wd = candidate
            .as_whole_dictionary()
            .expect("WholeDictionary export");
        assert_eq!(wd.dictionary_count() as usize, loaded_dict.anchor_count());
        let mut unpacked_ids = vec![0u32; row_count];
        wd.unpack_ids(&mut unpacked_ids).unwrap();
        for (r, &id) in unpacked_ids.iter().enumerate() {
            if let Some(exp) = expected_rows[r] {
                assert_eq!(wd.value(id).unwrap(), exp);
            } else {
                assert_eq!(wd.value(id).unwrap(), b"");
            }
        }
    }
}
