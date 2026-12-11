type TestBlock = (&'static str, FrseBuf<Vec<u8>>, Vec<Option<Vec<u8>>>);

use frse::{AnchorMode, CodecConfig, FrseBuf, FrseCodec, FrseError, FrsePage, ResidualMode};

fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0u8; mask.len().div_ceil(8)];
    for (row_idx, &valid) in mask.iter().enumerate() {
        if valid {
            bytes[row_idx >> 3] |= 1u8 << (row_idx & 7);
        }
    }
    bytes
}

fn flatten_with_prefix<O>(
    rows: &[&[u8]],
    leading_garbage: &[u8],
    convert: impl Fn(usize) -> O,
) -> (Vec<u8>, Vec<O>) {
    let mut data = leading_garbage.to_vec();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    offsets.push(convert(data.len()));
    for &row in rows {
        data.extend_from_slice(row);
        offsets.push(convert(data.len()));
    }
    (data, offsets)
}

/// Flat-buffer offset-array encoding (`i32`, `u32`, `i64`, sliced non-zero start, nullable &
/// non-nullable) produces bit-exact blocks identical to slice-of-slices encoding, and cleanly
/// rejects invalid offset arrays.
#[test]
fn flat_buffer_offsets_encode_i32_u32_i64_and_error_paths() {
    let storage: Vec<Vec<u8>> = (0..180usize)
        .map(|row_idx| {
            format!(
                "https://cdn.example.org/assets/bucket_{:02}/obj_{row_idx:06}.bin",
                row_idx % 7
            )
            .into_bytes()
        })
        .collect();
    let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let mask: Vec<bool> = (0..180).map(|row_idx| row_idx % 9 != 0).collect();
    let validity = build_validity(&mask);

    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
    let expected_plain = codec.encode(&row_refs).unwrap().into_inner();
    let expected_null = codec
        .encode_with(frse::EncodeInput::slices(&row_refs).with_validity(&validity))
        .unwrap()
        .into_inner();

    // Non-zero leading prefix simulates a sliced Arrow buffer!
    let (data_i32, offsets_i32) = flatten_with_prefix(&row_refs, b"IGNORED_SLICE_PREFIX", |len| {
        i32::try_from(len).unwrap()
    });
    let (data_u32, offsets_u32) =
        flatten_with_prefix(&row_refs, b"PREFIX2", |len| u32::try_from(len).unwrap());
    let (data_i64, offsets_i64) = flatten_with_prefix(&row_refs, b"PREFIX3_LONG", |len| {
        i64::try_from(len).unwrap()
    });

    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::offsets(&data_i32, &offsets_i32),)
            .unwrap()
            .as_bytes(),
        expected_plain
    );
    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::offsets(&data_u32, &offsets_u32),)
            .unwrap()
            .as_bytes(),
        expected_plain
    );
    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::offsets(&data_i64, &offsets_i64),)
            .unwrap()
            .as_bytes(),
        expected_plain
    );

    assert_eq!(
        codec
            .encode_with(
                frse::EncodeInput::offsets(&data_i32, &offsets_i32).with_validity(&validity),
            )
            .unwrap()
            .as_bytes(),
        expected_null
    );
    assert_eq!(
        codec
            .encode_with(
                frse::EncodeInput::offsets(&data_u32, &offsets_u32).with_validity(&validity),
            )
            .unwrap()
            .as_bytes(),
        expected_null
    );
    assert_eq!(
        codec
            .encode_with(
                frse::EncodeInput::offsets(&data_i64, &offsets_i64).with_validity(&validity),
            )
            .unwrap()
            .as_bytes(),
        expected_null
    );

    // Empty offsets array encodes 0 rows cleanly (same as &[0]).
    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::offsets::<i32>(b"", &[]),)
            .unwrap()
            .as_page()
            .row_count(),
        0
    );
    // Negative offset -> InvalidInput.
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::offsets::<i32>(b"abc", &[-1, 2]),),
        Err(FrseError::InvalidInput { .. })
    ));
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::offsets::<i64>(b"abc", &[0, -5]),),
        Err(FrseError::InvalidInput { .. })
    ));
    // Decreasing (non-monotonic) offsets -> InvalidInput.
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::offsets::<u32>(b"abcdef", &[0, 4, 2]),),
        Err(FrseError::InvalidInput { .. })
    ));
    // End offset beyond data.len() -> InvalidInput.
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::offsets::<i32>(b"abc", &[0, 4]),),
        Err(FrseError::InvalidInput { .. })
    ));
    // Single-element offsets [0] encodes 0 rows cleanly.
    let empty_block = codec
        .encode_with(frse::EncodeInput::offsets::<i32>(b"unused", &[0]))
        .unwrap();
    assert_eq!(empty_block.as_page().row_count(), 0);
}

fn make_inline_view(bytes: &[u8]) -> [u8; 16] {
    assert!(bytes.len() <= 12);
    let mut raw = [0u8; 16];
    let len = u32::try_from(bytes.len()).unwrap();
    raw[0..4].copy_from_slice(&len.to_le_bytes());
    raw[4..4 + bytes.len()].copy_from_slice(bytes);
    raw
}

fn make_outline_view(prefix: [u8; 4], buf_idx: u32, offset: u32, len: u32) -> [u8; 16] {
    assert!(len > 12);
    let mut raw = [0u8; 16];
    raw[0..4].copy_from_slice(&len.to_le_bytes());
    raw[4..8].copy_from_slice(&prefix);
    raw[8..12].copy_from_slice(&buf_idx.to_le_bytes());
    raw[12..16].copy_from_slice(&offset.to_le_bytes());
    raw
}

/// 16-byte German-string views (`EncodeInput::views`) produce bit-exact blocks identical to
/// slice-of-slices encoding across inline-only, multi-buffer out-of-line, mixed, nullable (with
/// garbage view bytes at NULL positions), and empty inputs, and reject corrupt views cleanly.
#[test]
fn german_string_views_encode_and_error_paths() {
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // 1. Empty views.
    let empty_block = codec
        .encode_with(frse::EncodeInput::views(&[], &[]))
        .unwrap();
    assert_eq!(empty_block.as_page().row_count(), 0);

    // 2. Inline-only views (0B ..= 12B, no backing buffers needed).
    let inline_rows: Vec<&[u8]> = vec![
        b"",
        b"a",
        b"short",
        b"123456789012", // exact 12B inline boundary
        b"short",
        b"",
        b"abcdefghijkl",
    ];
    let inline_views: Vec<[u8; 16]> = inline_rows.iter().map(|r| make_inline_view(r)).collect();
    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::views(&inline_views, &[]))
            .unwrap()
            .as_bytes(),
        codec.encode(&inline_rows).unwrap().as_bytes()
    );

    // 3. Multi-buffer out-of-line views + mixed inline/out-of-line.
    let mut buf0 = b"IGNORED_HEAD".to_vec();
    let mut buf1 = b"HEAD_BUF_1".to_vec();
    let mut expected_rows: Vec<Vec<u8>> = Vec::new();
    let mut mixed_views: Vec<[u8; 16]> = Vec::new();
    for i in 0..120usize {
        let s = match i % 4 {
            0 => String::new(),
            1 => format!("in_{i:04}"), // <= 12B inline
            2 => format!("https://alpha.example.org/item/{i:05}/payload"),
            _ => format!("https://beta.example.org/bucket/{}/row_{i:05}", i % 5),
        };
        let bytes = s.as_bytes();
        let view = if bytes.len() <= 12 {
            make_inline_view(bytes)
        } else if i % 2 == 0 {
            let offset = u32::try_from(buf0.len()).unwrap();
            buf0.extend_from_slice(bytes);
            make_outline_view(
                bytes[0..4].try_into().unwrap(),
                0,
                offset,
                u32::try_from(bytes.len()).unwrap(),
            )
        } else {
            let offset = u32::try_from(buf1.len()).unwrap();
            buf1.extend_from_slice(bytes);
            make_outline_view(
                bytes[0..4].try_into().unwrap(),
                1,
                offset,
                u32::try_from(bytes.len()).unwrap(),
            )
        };
        expected_rows.push(s.into_bytes());
        mixed_views.push(view);
    }
    let expected_refs: Vec<&[u8]> = expected_rows.iter().map(Vec::as_slice).collect();
    let buffers: [&[u8]; 2] = [&buf0, &buf1];

    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::views(&mixed_views, &buffers))
            .unwrap()
            .as_bytes(),
        codec.encode(&expected_refs).unwrap().as_bytes()
    );

    // 4. Out-of-line-only across multiple buffers.
    let ool_rows: Vec<&[u8]> = expected_refs
        .iter()
        .copied()
        .filter(|r| r.len() > 12)
        .collect();
    let ool_views: Vec<[u8; 16]> = mixed_views
        .iter()
        .copied()
        .filter(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]) > 12)
        .collect();
    assert_eq!(
        codec
            .encode_with(frse::EncodeInput::views(&ool_views, &buffers))
            .unwrap()
            .as_bytes(),
        codec.encode(&ool_rows).unwrap().as_bytes()
    );

    // 5. Nullable views with garbage/invalid view bytes at NULL positions (and unaligned offset).
    let mask: Vec<bool> = (0..mixed_views.len()).map(|i| i % 5 != 0).collect();
    let validity = build_validity(&mask);
    let mut nullable_views = mixed_views.clone();
    let garbage_view = make_outline_view(*b"XXXX", 9999, u32::MAX, 5000);
    for (i, &valid) in mask.iter().enumerate() {
        if !valid {
            nullable_views[i] = garbage_view;
        }
    }
    let expected_nullable = codec
        .encode_with(frse::EncodeInput::slices(&expected_refs).with_validity(&validity))
        .unwrap()
        .into_inner();
    assert_eq!(
        codec
            .encode_with(
                frse::EncodeInput::views(&nullable_views, &buffers).with_validity(&validity)
            )
            .unwrap()
            .as_bytes(),
        expected_nullable
    );
    // Also test non-byte-aligned `with_validity_at`.
    let mut shifted_mask = vec![false, true, false];
    shifted_mask.extend_from_slice(&mask);
    let shifted_validity = build_validity(&shifted_mask);
    assert_eq!(
        codec
            .encode_with(
                frse::EncodeInput::views(&nullable_views, &buffers)
                    .with_validity_at(&shifted_validity, 3),
            )
            .unwrap()
            .as_bytes(),
        expected_nullable
    );

    // 6. Error cases: out-of-bounds buffer_index, out-of-bounds offset + len, and overflow.
    let bad_buf_idx = [make_outline_view(*b"abcd", 2, 0, 16)];
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::views(&bad_buf_idx, &buffers)),
        Err(FrseError::InvalidInput { .. })
    ));

    let small_buf: [&[u8]; 1] = [b"0123456789abcdef"];
    let bad_range = [make_outline_view(*b"0123", 0, 4, 16)];
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::views(&bad_range, &small_buf)),
        Err(FrseError::InvalidInput { .. })
    ));

    let overflow_range = [make_outline_view(*b"0123", 0, u32::MAX, 16)];
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::views(&overflow_range, &small_buf)),
        Err(FrseError::InvalidInput { .. })
    ));
}

/// Build representative blocks spanning all 4 AnchorModes and all 6 ResidualModes (with NULLs).
fn build_diverse_blocks() -> Vec<TestBlock> {
    let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };
    let mut next_hex = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| b"0123456789abcdef"[(next_u64() >> 60) as usize])
            .collect()
    };
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let codec = FrseCodec::default();
    let mut blocks = Vec::new();

    // 1. WholeDictionary (includes <=12B inline strings, >12B outline strings, "", and NULLs).
    {
        let vocab: &[&[u8]] = &[
            b"",
            b"short",
            b"twelve_bytes",
            b"thirteen_byte",
            b"long_whole_dict_category_string_for_zero_copy_views",
        ];
        let mut raw_rows = Vec::new();
        let mut mask = Vec::new();
        let mut expected = Vec::new();
        for row_idx in 0..220usize {
            if row_idx % 11 == 0 {
                raw_rows.push(b"".as_slice());
                mask.push(false);
                expected.push(None);
            } else {
                let entry = vocab[row_idx % vocab.len()];
                raw_rows.push(entry);
                mask.push(true);
                expected.push(Some(entry.to_vec()));
            }
        }
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&raw_rows).with_validity(&validity))
            .unwrap();
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        blocks.push(("WholeDictionary", block, expected));
    }

    // 2. Direct + SkeletonNibble16 (UUIDs with NULLs and 1 PFOR exception).
    {
        let mut storage: Vec<Vec<u8>> = (0..160usize)
            .map(|row_idx| {
                if row_idx == 7 {
                    b"N/A".to_vec()
                } else {
                    let mut uuid = Vec::with_capacity(36);
                    uuid.extend_from_slice(&next_hex(8));
                    uuid.push(b'-');
                    uuid.extend_from_slice(&next_hex(4));
                    uuid.push(b'-');
                    uuid.extend_from_slice(&next_hex(4));
                    uuid.push(b'-');
                    uuid.extend_from_slice(&next_hex(4));
                    uuid.push(b'-');
                    uuid.extend_from_slice(&next_hex(12));
                    uuid
                }
            })
            .collect();
        let mask: Vec<bool> = (0..160).map(|row_idx| row_idx % 13 != 0).collect();
        storage[0] = b"ignored".to_vec();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&row_refs).with_validity(&validity))
            .unwrap();
        assert_eq!(
            block.as_page().residual_mode(),
            ResidualMode::SkeletonNibble16
        );
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Direct/SkeletonNibble16", block, expected));
    }

    // 3. Direct + Nibble16 (variable-length hex).
    {
        let storage: Vec<Vec<u8>> = (0..140usize)
            .map(|row_idx| next_hex(10 + (row_idx % 35)))
            .collect();
        let mask: Vec<bool> = (0..140).map(|row_idx| row_idx % 10 != 2).collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&row_refs).with_validity(&validity))
            .unwrap();
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Nibble16);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Direct/Nibble16", block, expected));
    }

    // 4. Direct + Radix64 (base64url).
    {
        let storage: Vec<Vec<u8>> = (0..140usize)
            .map(|row_idx| {
                (0..12 + (row_idx % 25))
                    .map(|_| B64[((next_u64() >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&row_refs).unwrap();
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Radix64);
        let expected = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Radix64", block, expected));
    }

    // 5. PrefixDictionary + Symbol (nullable).
    {
        let prefixes = [
            "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
            "https://cdn.global-storage.example.com/v2/blobs/immutable/",
        ];
        let storage: Vec<Vec<u8>> = (0..220usize)
            .map(|row_idx| {
                format!(
                    "{}shard={:02}/row_{row_idx:05}",
                    prefixes[row_idx % 2],
                    row_idx % 17
                )
                .into_bytes()
            })
            .collect();
        let mask: Vec<bool> = (0..220).map(|row_idx| row_idx % 15 != 4).collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&row_refs).with_validity(&validity))
            .unwrap();
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::PrefixDictionary);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("PrefixDictionary/Sym", block, expected));
    }

    // 6. Stride8Prefix + Symbol (nullable, > 1200 rows for 1024-row batch range testing).
    {
        let storage: Vec<Vec<u8>> = (0..1300usize)
            .map(|row_idx| {
                format!(
                    "https://group{:04}.tenant{:03}.archive.example.org/docs/v2/\
                     partition={:02}/file_{row_idx:06}.json",
                    row_idx / 8,
                    (row_idx / 8 * 73) % 997,
                    row_idx % 13
                )
                .into_bytes()
            })
            .collect();
        let mask: Vec<bool> = (0..1300).map(|row_idx| row_idx % 17 != 0).collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&row_refs).with_validity(&validity))
            .unwrap();
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::Stride8Prefix);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Stride8Prefix/Sym", block, expected));
    }

    // 7. Direct + Raw.
    {
        let storage: Vec<Vec<u8>> = (0..100usize)
            .map(|row_idx| {
                vec![
                    u8::try_from(row_idx).unwrap(),
                    (next_u64() >> 56) as u8,
                    (next_u64() >> 56) as u8,
                    (next_u64() >> 56) as u8,
                ]
            })
            .collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&row_refs).unwrap();
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Raw);
        let expected = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Raw", block, expected));
    }

    blocks
}

/// Tests `decode_all`, `as_whole_dictionary()` direct export, `decode_range`, `decode_indices`, and
/// `decode_row_exact` across all modes.
#[test]
fn columnar_decode_targets_range_indices_and_exact_ra() {
    for (name, block, expected) in build_diverse_blocks() {
        let num_rows = u32::try_from(expected.len()).unwrap();

        // 1. decode_all (`u32` offsets) and exact/slack `all_into` (0, 1, 64B tail sentinel).
        let mut decoded_data = Vec::new();
        let mut offsets = Vec::new();
        block
            .as_page()
            .decode()
            .all(&mut decoded_data, &mut offsets);
        assert_eq!(offsets.len(), num_rows as usize + 1);
        for extra in [0usize, 1, 64] {
            let total = decoded_data.len();
            let mut buf = vec![0x5Au8; total + extra];
            let mut off = vec![u32::MAX; num_rows as usize + 1];
            let w = block
                .as_page()
                .decode()
                .all_into(&mut buf, &mut off)
                .unwrap();
            assert_eq!(
                (w as usize, &buf[..total], &off[..]),
                (total, &decoded_data[..], &offsets[..]),
                "{name}: all_into extra={extra}"
            );
            assert!(buf[total..].iter().all(|&b| b == 0x5A));
        }
        for (row_idx, expected_opt) in expected.iter().enumerate() {
            let slice = &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize];
            match expected_opt {
                Some(expected_bytes) => {
                    assert_eq!(
                        slice,
                        expected_bytes.as_slice(),
                        "{name}: decode_all row {row_idx}"
                    )
                }
                None => assert!(slice.is_empty(), "{name}: decode_all NULL row {row_idx}"),
            }
        }

        // 2. `as_whole_dictionary()` direct dictionary export.
        if block.as_page().anchor_mode() == AnchorMode::WholeDictionary {
            let export = block
                .as_page()
                .whole_dictionary()
                .expect("WholeDictionary must export dictionary");
            let (mut dict_data, mut dict_offsets) = (Vec::new(), Vec::new());
            export.materialize_dict(&mut dict_data, &mut dict_offsets);
            let mut ids = vec![0u32; num_rows as usize];
            export.unpack_ids(&mut ids).unwrap();
            for (row_idx, expected_opt) in expected.iter().enumerate() {
                if let Some(expected_bytes) = expected_opt {
                    let dictionary_id = ids[row_idx] as usize;
                    let slice = &dict_data[dict_offsets[dictionary_id] as usize
                        ..dict_offsets[dictionary_id + 1] as usize];
                    assert_eq!(
                        slice,
                        expected_bytes.as_slice(),
                        "{name}: whole_dict export row {row_idx}"
                    );
                }
            }
        } else {
            assert!(block.as_page().whole_dictionary().is_none());
        }

        // 3. decode_range + copy_validity_range (including non-byte-aligned start bits & 1024-row
        //    batches).
        let ranges = [
            0..0,
            0..1,
            3..71.min(num_rows),
            (num_rows / 2)..(num_rows / 2 + 37).min(num_rows),
            (num_rows.saturating_sub(19))..num_rows,
            0..num_rows.min(1024),
        ];
        for range in ranges {
            let mut range_data = Vec::new();
            let mut range_offsets = Vec::new();
            block
                .as_page()
                .decode()
                .range(range.clone(), &mut range_data, &mut range_offsets)
                .unwrap();
            assert_eq!(range_offsets.len(), range.len() + 1);
            let mut range_validity = Vec::new();
            let has_null_in_range = block
                .as_page()
                .decode()
                .validity_range(range.clone(), &mut range_validity)
                .unwrap();
            let mut saw_null = false;
            for (local_idx, row_id) in range.clone().enumerate() {
                let actual = &range_data
                    [range_offsets[local_idx] as usize..range_offsets[local_idx + 1] as usize];
                match &expected[row_id as usize] {
                    Some(expected_bytes) => {
                        assert_eq!(
                            actual,
                            expected_bytes.as_slice(),
                            "{name}: decode_range({range:?}) local_idx={local_idx}"
                        );
                        if has_null_in_range {
                            assert_ne!((range_validity[local_idx >> 3] >> (local_idx & 7)) & 1, 0);
                        }
                    }
                    None => {
                        saw_null = true;
                        assert!(actual.is_empty());
                        assert!(has_null_in_range);
                        assert_eq!((range_validity[local_idx >> 3] >> (local_idx & 7)) & 1, 0);
                    }
                }
            }
            assert_eq!(has_null_in_range, saw_null);
        }
        // Out-of-bounds range must error cleanly.
        assert_eq!(
            block
                .as_page()
                .decode()
                .range(0..(num_rows + 1), &mut Vec::new(), &mut Vec::new()),
            Err(FrseError::RangeOutOfBounds {
                start: 0,
                end: num_rows + 1
            })
        );

        // 4. decode_indices (empty, sorted, unsorted, heavily duplicated, OOB).
        let index_sets: Vec<Vec<u32>> = vec![
            vec![],
            vec![0, 1, 2, num_rows - 1],
            vec![
                num_rows - 1,
                0,
                num_rows / 2,
                0,
                7.min(num_rows - 1),
                num_rows - 1,
            ],
            (0..num_rows.min(97)).rev().collect(),
        ];
        for indices in &index_sets {
            let mut indexed_data = Vec::new();
            let mut indexed_offsets = Vec::new();
            block
                .as_page()
                .decode()
                .indices(indices, &mut indexed_data, &mut indexed_offsets)
                .unwrap();
            assert_eq!(indexed_offsets.len(), indices.len() + 1);
            let mut indexed_validity = Vec::new();
            let has_null = block
                .as_page()
                .decode()
                .validity_indices(indices, &mut indexed_validity)
                .unwrap();
            let mut saw_null = false;
            for (local_idx, &row_id) in indices.iter().enumerate() {
                let actual = &indexed_data
                    [indexed_offsets[local_idx] as usize..indexed_offsets[local_idx + 1] as usize];
                match &expected[row_id as usize] {
                    Some(expected_bytes) => {
                        assert_eq!(
                            actual,
                            expected_bytes.as_slice(),
                            "{name}: decode_indices local_idx={local_idx} row={row_id}"
                        );
                        if has_null {
                            assert_ne!(
                                (indexed_validity[local_idx >> 3] >> (local_idx & 7)) & 1,
                                0
                            );
                        }
                    }
                    None => {
                        saw_null = true;
                        assert!(actual.is_empty());
                        assert!(has_null);
                        assert_eq!((indexed_validity[local_idx >> 3] >> (local_idx & 7)) & 1, 0);
                    }
                }
            }
            assert_eq!(has_null, saw_null);
        }
        assert_eq!(
            block
                .as_page()
                .decode()
                .indices(&[num_rows], &mut Vec::new(), &mut Vec::new()),
            Err(FrseError::IdOutOfBounds { id: num_rows })
        );

        // 5. decode_row_exact without +64B caller padding + error paths.
        for row_idx in [0u32, 1, num_rows / 2, num_rows - 1] {
            match &expected[row_idx as usize] {
                Some(expected_bytes) => {
                    let mut exact_buf = vec![0xAAu8; expected_bytes.len()];
                    assert_eq!(
                        block
                            .as_page()
                            .decode()
                            .row_into(row_idx, &mut exact_buf)
                            .unwrap()
                            .map(|len| len as usize),
                        Some(expected_bytes.len())
                    );
                    assert_eq!(exact_buf.as_slice(), expected_bytes.as_slice());
                    if !expected_bytes.is_empty() {
                        let mut too_small = vec![0u8; expected_bytes.len() - 1];
                        assert_eq!(
                            block.as_page().decode().row_into(row_idx, &mut too_small),
                            Err(FrseError::BufferTooSmall {
                                required: expected_bytes.len() as u64
                            })
                        );
                    }
                }
                None => {
                    assert_eq!(
                        block.as_page().decode().row_into(row_idx, &mut []).unwrap(),
                        None
                    );
                }
            }
        }
        assert_eq!(
            block.as_page().decode().row_into(num_rows, &mut []),
            Err(FrseError::IdOutOfBounds { id: num_rows })
        );
    }
}

/// Regression test: `WholeDictionaryExport::unpack_ids` and `unpack_ids_range` (and Arrow
/// `export_whole_dict_array`) must decode `GroupKind::Constant` 64-row groups accurately across
/// `bit_width = 0`, `1`, `8` (including all-constant `packed_data.is_empty()`), and `9+`.
#[test]
fn whole_dict_export_handles_constant_groups_across_bit_widths() {
    let codec = FrseCodec::default();

    // Case A: bit_width = 0 (single distinct value, multiple constant groups).
    let width0_rows: Vec<&[u8]> = vec![b"only_value"; 135];
    // Case B: bit_width = 1 (Constant group 0, Packed group 1, Constant group 2).
    let mut width1_rows: Vec<&[u8]> = vec![b"alpha_const"; 64];
    for row_idx in 0..64 {
        width1_rows.push(if row_idx % 2 == 0 {
            b"alpha_const"
        } else {
            b"beta_packed"
        });
    }
    width1_rows.extend(std::iter::repeat_n(b"beta_packed".as_slice(), 20));
    // Case C: bit_width = 8 (130 distinct values, EVERY 64-row group is Constant -> empty
    // packed_data!).
    let width8_storage: Vec<Vec<u8>> = (0..130usize)
        .map(|entry_idx| format!("constant_group_val_{entry_idx:03}").into_bytes())
        .collect();
    let mut width8_rows: Vec<&[u8]> = Vec::with_capacity(130 * 64);
    for entry in &width8_storage {
        width8_rows.extend(std::iter::repeat_n(entry.as_slice(), 64));
    }
    // Case D: bit_width = 9 (260 distinct values: mix of constant 64-row groups and packed groups).
    let width9_storage: Vec<Vec<u8>> = (0..260usize)
        .map(|entry_idx| format!("wide_dict_entry_{entry_idx:04}").into_bytes())
        .collect();
    let mut width9_rows: Vec<&[u8]> = Vec::with_capacity(260 * 64 + 128);
    for entry in &width9_storage {
        width9_rows.extend(std::iter::repeat_n(entry.as_slice(), 64));
    }
    for row_idx in 0..128usize {
        width9_rows.push(width9_storage[row_idx % 260].as_slice());
    }

    for (label, rows) in [
        ("bw0_all_const", width0_rows),
        ("bw1_const_packed_const", width1_rows),
        ("bw8_all_const", width8_rows),
        ("bw9_const_and_packed", width9_rows),
    ] {
        let block = codec.encode(&rows).unwrap();
        assert_eq!(
            block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary,
            "{label}"
        );
        let export = block
            .as_page()
            .whole_dictionary()
            .expect("WholeDictionary export");
        let num_rows = u32::try_from(rows.len()).unwrap();
        assert_eq!(export.row_count(), num_rows);

        // Full unpack_ids.
        let mut dict_data = Vec::new();
        let mut dict_offsets = Vec::new();
        export.materialize_dict(&mut dict_data, &mut dict_offsets);
        let mut all_ids = vec![u32::MAX; rows.len()];
        export.unpack_ids(&mut all_ids).unwrap();
        for (row_idx, &expected) in (0u32..).zip(&rows) {
            let dictionary_id = all_ids[row_idx as usize] as usize;
            assert_eq!(
                export.id_at(row_idx).unwrap() as usize,
                dictionary_id,
                "{label}: id_at({row_idx})"
            );
            let actual = &dict_data
                [dict_offsets[dictionary_id] as usize..dict_offsets[dictionary_id + 1] as usize];
            assert_eq!(actual, expected, "{label}: full unpack_ids row {row_idx}");
        }

        // Cross-boundary unpack_ids_range (aligned & unaligned).
        for range in [
            0..1,
            0..64.min(num_rows),
            3..71.min(num_rows),
            63..num_rows.min(131),
            num_rows.saturating_sub(70)..num_rows,
        ] {
            let mut sub_ids = vec![u32::MAX; range.len()];
            export
                .unpack_ids_range(range.clone(), &mut sub_ids)
                .unwrap();
            assert_eq!(
                &sub_ids[..],
                &all_ids[range.start as usize..range.end as usize],
                "{label}: range {range:?}"
            );
        }
    }
}

/// Tests `WholeDictionaryExport::unpack_ids_u8_range`, `unpack_ids_u16_range`, and
/// `try_for_each_id_chunk` across `Constant`, `Sparse`, and `Packed` groups for bit widths
/// `0`, `1`, `2..=8`, `9`, and `16`, including partial edge groups, empty ranges, early-exit
/// `ControlFlow::Break`, and all typed error boundaries (`RangeOutOfBounds`, `BufferTooSmall`,
/// `LimitExceeded`).
#[test]
fn whole_dict_export_narrow_unpack_and_chunk_iteration() {
    use std::ops::ControlFlow;

    let codec = FrseCodec::default();

    // Build blocks exercising bit widths 0, 1, 2..=8, 9, and 16 with Constant, Sparse, and
    // Packed 64-row groups plus a partial trailing group and > 1024 rows for chunking.
    let mut cases: Vec<(&str, Vec<Vec<u8>>)> = Vec::new();

    // Bit width 0: 1 distinct value, 1100 rows (> 1024, partial tail).
    cases.push(("bw0", vec![b"only_value".to_vec(); 1100]));

    // Bit widths 1..=8: distinct counts 2, 3, 5, 9, 17, 33, 65, 130.
    // Mix Constant groups, Sparse groups (62 base + 2 exceptions), Packed groups, and partial tail.
    for (label, dict_size) in [
        ("bw1", 2usize),
        ("bw2", 3),
        ("bw3", 5),
        ("bw4", 9),
        ("bw5", 17),
        ("bw6", 33),
        ("bw7", 65),
        ("bw8", 130),
        ("bw9", 260),
    ] {
        let dict: Vec<Vec<u8>> = (0..dict_size)
            .map(|i| format!("{i:04}_dict_entry_{label}_{i:04}").into_bytes())
            .collect();
        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(1200);
        // 2 Constant groups (128 rows).
        rows.extend(std::iter::repeat_n(dict[0].clone(), 64));
        rows.extend(std::iter::repeat_n(dict[dict_size - 1].clone(), 64));
        // 8 Sparse groups (512 rows: 62 base + 2 exceptions each).
        for g in 0..8usize {
            let base = &dict[g % dict_size];
            let exc_a = &dict[(g + 1) % dict_size];
            let exc_b = &dict[(g + 2) % dict_size];
            for lane in 0..64usize {
                if lane == 5 {
                    rows.push(exc_a.clone());
                } else if lane == 59 {
                    rows.push(exc_b.clone());
                } else {
                    rows.push(base.clone());
                }
            }
        }
        // Packed groups covering every dictionary entry + partial trailing group (533 rows).
        // Use a coprime stride (73) so packed rows are unsorted (true dictionary workload rather
        // than sorted prefix runs where Stride8Prefix legitimately beats WholeDictionary).
        for idx in 0..533usize {
            rows.push(dict[(idx * 73) % dict_size].clone());
        }
        cases.push((label, rows));
    }

    for (label, storage) in &cases {
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        assert_eq!(
            block.as_page().anchor_mode(),
            AnchorMode::WholeDictionary,
            "{label}"
        );
        let export = block
            .as_page()
            .whole_dictionary()
            .expect("WholeDictionary export");
        let num_rows = export.row_count();
        let mut all_u32 = vec![u32::MAX; num_rows as usize];
        export.unpack_ids(&mut all_u32).unwrap();

        let ranges = [
            0..0,
            17..17,
            num_rows..num_rows,
            0..1,
            0..64,
            3..67,
            5..1150.min(num_rows),
            63..num_rows,
            num_rows.saturating_sub(70)..num_rows,
            0..num_rows,
        ];

        for range in ranges {
            let expected = &all_u32[range.start as usize..range.end as usize];

            // u8 narrow unpack.
            let mut u8_out = vec![u8::MAX; range.len()];
            if export.dictionary_count() <= 256 {
                export
                    .unpack_ids_u8_range(range.clone(), &mut u8_out)
                    .unwrap();
                let widened: Vec<u32> = u8_out.iter().copied().map(u32::from).collect();
                assert_eq!(widened, expected, "{label}: u8 range {range:?}");
            } else {
                assert!(
                    matches!(
                        export.unpack_ids_u8_range(range.clone(), &mut u8_out),
                        Err(FrseError::LimitExceeded { .. })
                    ),
                    "{label}: expected LimitExceeded for u8"
                );
            }

            // u16 narrow unpack.
            let mut u16_out = vec![u16::MAX; range.len()];
            export
                .unpack_ids_u16_range(range.clone(), &mut u16_out)
                .unwrap();
            let widened: Vec<u32> = u16_out.iter().copied().map(u32::from).collect();
            assert_eq!(widened, expected, "{label}: u16 range {range:?}");

            // try_for_each_id_chunk full traversal + alignment check.
            let mut collected = Vec::with_capacity(range.len());
            let mut chunk_starts = Vec::new();
            let mut cursor = range.start;
            let flow = export
                .try_for_each_id_chunk(range.clone(), |chunk| {
                    assert!(!chunk.is_empty() && chunk.len() <= 1024);
                    chunk_starts.push(cursor);
                    cursor += u32::try_from(chunk.len()).unwrap();
                    collected.extend_from_slice(chunk);
                    ControlFlow::<()>::Continue(())
                })
                .unwrap();
            assert_eq!(flow, ControlFlow::Continue(()));
            assert_eq!(collected, expected, "{label}: chunk range {range:?}");
            // Every chunk after the first must start on a 64-row mini-block boundary.
            for &start in chunk_starts.iter().skip(1) {
                assert_eq!(start % 64, 0, "{label}: chunk start {start} not 64-aligned");
            }
        }

        // Early exit via ControlFlow::Break.
        let mut chunks_seen = 0usize;
        let flow = export
            .try_for_each_id_chunk(3..num_rows, |chunk| {
                chunks_seen += 1;
                ControlFlow::Break(chunk[0])
            })
            .unwrap();
        assert_eq!(flow, ControlFlow::Break(all_u32[3]));
        assert_eq!(
            chunks_seen, 1,
            "{label}: early break must stop after first chunk"
        );

        // Error boundaries: RangeOutOfBounds & BufferTooSmall.
        #[expect(
            clippy::reversed_empty_ranges,
            reason = "a reversed range is the input under test"
        )]
        let reversed = 10..5;
        let past_end = 0..num_rows + 1;
        let mut small_u8 = [0u8; 4];
        let mut small_u16 = [0u16; 4];
        if export.dictionary_count() <= 256 {
            assert!(matches!(
                export.unpack_ids_u8_range(reversed.clone(), &mut small_u8),
                Err(FrseError::RangeOutOfBounds { .. })
            ));
            assert!(matches!(
                export.unpack_ids_u8_range(past_end.clone(), &mut small_u8),
                Err(FrseError::RangeOutOfBounds { .. })
            ));
            assert_eq!(
                export.unpack_ids_u8_range(0..5, &mut small_u8),
                Err(FrseError::BufferTooSmall { required: 5 })
            );
        }
        assert!(matches!(
            export.unpack_ids_u16_range(reversed.clone(), &mut small_u16),
            Err(FrseError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            export.unpack_ids_u16_range(past_end.clone(), &mut small_u16),
            Err(FrseError::RangeOutOfBounds { .. })
        ));
        assert_eq!(
            export.unpack_ids_u16_range(0..5, &mut small_u16),
            Err(FrseError::BufferTooSmall { required: 5 })
        );
        assert!(matches!(
            export.try_for_each_id_chunk(reversed, |_| ControlFlow::<()>::Continue(())),
            Err(FrseError::RangeOutOfBounds { .. })
        ));
        assert!(matches!(
            export.try_for_each_id_chunk(past_end, |_| ControlFlow::<()>::Continue(())),
            Err(FrseError::RangeOutOfBounds { .. })
        ));
    }

    // u16 LimitExceeded when dictionary_count > 65536 (bit_width = 17).
    let wide_dict: Vec<[u8; 8]> = (0..65_537u32)
        .map(|i| {
            let mixed = i.wrapping_mul(0x9E37_79B9);
            *format!("{mixed:08x}")
                .as_bytes()
                .first_chunk::<8>()
                .unwrap()
        })
        .collect();
    let mut wide_rows: Vec<&[u8]> = Vec::with_capacity(65_537 * 6);
    for entry in &wide_dict {
        wide_rows.extend(std::iter::repeat_n(entry.as_slice(), 6));
    }
    let wide_block = codec.encode(&wide_rows).unwrap();
    let wide_export = wide_block
        .as_page()
        .whole_dictionary()
        .expect("65537 distinct repeated strings encode as WholeDictionary");
    assert!(wide_export.dictionary_count() > 65_536);
    let mut out_u8 = [0u8; 4];
    let mut out_u16 = [0u16; 4];
    assert!(matches!(
        wide_export.unpack_ids_u8_range(0..4, &mut out_u8),
        Err(FrseError::LimitExceeded { .. })
    ));
    assert!(matches!(
        wide_export.unpack_ids_u16_range(0..4, &mut out_u16),
        Err(FrseError::LimitExceeded { .. })
    ));
}

/// Regression test: `decode_row_exact` (on both `FrseBlock` and `FrseBlockRef`) must NEVER modify
/// any byte past `dst[..len]` even when the caller passes a buffer with >= +64B slack.
#[test]
fn decode_row_exact_never_clobbers_trailing_canary_bytes() {
    const CANARY: u8 = 0xA5;
    for (name, block, expected) in build_diverse_blocks() {
        let wire = block.as_bytes();
        let mat_block = FrsePage::open_trusted(wire).unwrap();
        let num_rows = u32::try_from(expected.len()).unwrap();
        for row_id in [0u32, 1, num_rows / 2, num_rows - 1] {
            let Some(expected_bytes) = &expected[row_id as usize] else {
                let mut buf = vec![CANARY; 80];
                assert_eq!(
                    block.as_page().decode().row_into(row_id, &mut buf).unwrap(),
                    None
                );
                assert!(
                    buf.iter().all(|&byte| byte == CANARY),
                    "{name}: NULL clobbered dst"
                );
                assert_eq!(mat_block.decode().row_into(row_id, &mut buf).unwrap(), None);
                assert!(
                    buf.iter().all(|&byte| byte == CANARY),
                    "{name}: ref NULL clobbered dst"
                );
                continue;
            };
            for slack in [0usize, 1, 15, 64, 128] {
                let mut buf = vec![CANARY; expected_bytes.len() + slack];
                assert_eq!(
                    block
                        .as_page()
                        .decode()
                        .row_into(row_id, &mut buf)
                        .unwrap()
                        .map(|len| len as usize),
                    Some(expected_bytes.len()),
                    "{name}: row {row_id} slack {slack}"
                );
                assert_eq!(&buf[..expected_bytes.len()], expected_bytes.as_slice());
                assert!(
                    buf[expected_bytes.len()..]
                        .iter()
                        .all(|&byte| byte == CANARY),
                    "{name}: FrseBlock::decode().row_into clobbered trailing bytes at row {row_id} \
                     slack {slack}"
                );

                buf.fill(CANARY);
                assert_eq!(
                    mat_block
                        .decode()
                        .row_into(row_id, &mut buf)
                        .unwrap()
                        .map(|len| len as usize),
                    Some(expected_bytes.len()),
                    "{name}: ref row {row_id} slack {slack}"
                );
                assert_eq!(&buf[..expected_bytes.len()], expected_bytes.as_slice());
                assert!(
                    buf[expected_bytes.len()..]
                        .iter()
                        .all(|&byte| byte == CANARY),
                    "{name}: materialized row_into clobbered trailing bytes at row \
                     {row_id} slack {slack}"
                );
            }
        }
    }
}

/// Blocks whose total valid uncompressed byte length exceeds `BLOCK_UNCOMPRESSED_BYTES_MAX`
/// (4 GiB) are cleanly rejected with [`FrseError::LimitExceeded`] without allocating 4 GiB, while
/// `NULL` rows do not count toward the valid-byte cap.
#[test]
fn rejects_inputs_exceeding_4gib_with_limit_exceeded() {
    assert_eq!(frse::BLOCK_ROWS_MAX, u32::MAX);
    assert_eq!(frse::BLOCK_UNCOMPRESSED_BYTES_MAX, u32::MAX);

    let chunk_len = 1024 * 1024; // 1 MiB reused across row slices (~1 MiB RAM)
    let over_limit_rows = (frse::BLOCK_UNCOMPRESSED_BYTES_MAX as usize / chunk_len) + 2;
    let chunk = vec![b'x'; chunk_len];
    let rows: Vec<&[u8]> = vec![chunk.as_slice(); over_limit_rows];
    let codec = FrseCodec::default();

    assert!(matches!(
        codec.encode(&rows),
        Err(FrseError::LimitExceeded { .. })
    ));
    assert!(matches!(
        codec.encode_with(frse::EncodeInput::slices(&rows)),
        Err(FrseError::LimitExceeded { .. })
    ));

    // When only row 0 is valid and the remaining 4096 rows are NULL, total valid bytes is 1 MiB
    // (< u32::MAX), so encoding succeeds cleanly.
    let mut validity = vec![0u8; rows.len().div_ceil(8)];
    validity[0] = 1;
    let block = codec
        .encode_with(frse::EncodeInput::slices(&rows).with_validity(&validity))
        .expect("nullable block with 1 MiB valid bytes must succeed");
    assert_eq!(block.as_page().row_count() as usize, over_limit_rows);
    assert!(block.as_page().has_nulls());
    assert_eq!(block.as_page().total_raw_bytes(), 1024 * 1024);
    assert!(block.as_page().rows().is_valid(0).unwrap());
    assert!(!block.as_page().rows().is_valid(1).unwrap());
    assert_eq!(block.as_page().rows().byte_len(0).unwrap(), 1024 * 1024);
    assert_eq!(block.as_page().rows().byte_len(1).unwrap(), 0);
}

/// `decode_indices` used to rewrite `row_offsets` while validating, so an out-of-bounds index
/// late in the selection returned an error after clobbering the caller's buffers. Verify both
/// `Framed` and `WholeDictionary` blocks preserve empty and pre-populated buffers on error.
#[test]
fn decode_indices_leaves_buffers_untouched_when_an_index_is_out_of_bounds() {
    let framed_rows: Vec<&[u8]> = vec![b"alpha", b"beta", b"gamma", b"delta"];
    let framed_block = FrseCodec::default()
        .encode(&framed_rows)
        .expect("encodable framed rows");
    assert_ne!(
        framed_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );

    let dict_rows: Vec<&[u8]> = vec![b"repeated_dict_value"; 64];
    let dict_block = FrseCodec::default()
        .encode(&dict_rows)
        .expect("encodable dictionary rows");
    assert_eq!(
        dict_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );

    for block in [&framed_block, &dict_block] {
        let oob = block.as_page().row_count();
        // Pre-populated caller buffers stay untouched.
        let mut output = b"caller bytes".to_vec();
        let mut row_offsets = vec![7u32, 8, 9];
        assert_eq!(
            block
                .as_page()
                .decode()
                .indices(&[0, 2, oob, 1], &mut output, &mut row_offsets),
            Err(FrseError::IdOutOfBounds { id: oob })
        );
        assert_eq!(output, b"caller bytes");
        assert_eq!(row_offsets, [7, 8, 9]);

        // Empty `row_offsets` also stays empty (direct-write transactional rollback).
        let mut empty_output = Vec::new();
        let mut empty_offsets = Vec::new();
        assert_eq!(
            block
                .as_page()
                .decode()
                .indices(&[0, 1, oob], &mut empty_output, &mut empty_offsets),
            Err(FrseError::IdOutOfBounds { id: oob })
        );
        assert!(empty_output.is_empty());
        assert!(empty_offsets.is_empty());
    }
}

/// Bitmap-native `decode().mask` / `validity_mask`, 4-quarter ILP `decode().indices` (including
/// identity `0..row_count`), and dense/sparse `filter().predicate` agree with the ground-truth
/// rows across every block layout, selectivity tier, and nullability regime.
#[test]
fn decode_mask_four_quarter_indices_and_dense_predicate_across_layouts() {
    let blocks = build_diverse_blocks();
    for (name, block, expected) in &blocks {
        let row_count = block.as_page().row_count() as usize;
        assert_eq!(row_count, expected.len());
        let word_count = row_count.div_ceil(64);

        // Build masks spanning 0%, sparse (<32 rows), dense (>=32 rows, 4-quarter ILP), and 100%
        // (with trailing bits past `row_count` and an extra trailing word that must be ignored).
        let empty_mask = vec![0u64; word_count];
        let mut sparse_mask = vec![0u64; word_count];
        for row_idx in (0..row_count).step_by(29) {
            sparse_mask[row_idx >> 6] |= 1u64 << (row_idx & 63);
        }
        let mut dense_mask = vec![0u64; word_count];
        for row_idx in 0..row_count {
            if row_idx % 5 != 0 {
                dense_mask[row_idx >> 6] |= 1u64 << (row_idx & 63);
            }
        }
        let mut full_mask = vec![u64::MAX; word_count + 1];
        if !full_mask.is_empty() {
            // Extra trailing word filled with 1s must be ignored.
            full_mask[word_count] = u64::MAX;
        }

        let mut mask_data = Vec::new();
        let mut mask_offsets = Vec::new();
        let mut mask_validity = Vec::new();
        let mut idx_data = Vec::new();
        let mut idx_offsets = Vec::new();
        let mut idx_validity = Vec::new();

        for (label, mask) in [
            ("empty", &empty_mask),
            ("sparse", &sparse_mask),
            ("dense", &dense_mask),
            ("full", &full_mask),
        ] {
            let selected_ids: Vec<u32> = (0..row_count)
                .filter(|&row_idx| ((mask[row_idx >> 6] >> (row_idx & 63)) & 1) != 0)
                .map(|row_idx| u32::try_from(row_idx).unwrap())
                .collect();

            block
                .as_page()
                .decode()
                .mask(mask, &mut mask_data, &mut mask_offsets)
                .unwrap_or_else(|err| panic!("{name}/{label}: decode.mask failed: {err}"));
            block
                .as_page()
                .decode()
                .indices(&selected_ids, &mut idx_data, &mut idx_offsets)
                .unwrap_or_else(|err| panic!("{name}/{label}: decode.indices failed: {err}"));

            assert_eq!(mask_data, idx_data, "{name}/{label}: data mismatch");
            assert_eq!(
                mask_offsets, idx_offsets,
                "{name}/{label}: offsets mismatch"
            );

            let mask_has_nulls = block
                .as_page()
                .decode()
                .validity_mask(mask, &mut mask_validity)
                .unwrap();
            let idx_has_nulls = block
                .as_page()
                .decode()
                .validity_indices(&selected_ids, &mut idx_validity)
                .unwrap();
            assert_eq!(
                mask_has_nulls, idx_has_nulls,
                "{name}/{label}: validity flag mismatch"
            );
            assert_eq!(
                mask_validity, idx_validity,
                "{name}/{label}: validity bytes mismatch"
            );

            // Also verify against ground truth directly.
            assert_eq!(mask_offsets.len(), selected_ids.len() + 1);
            for (out_idx, &row_u32) in selected_ids.iter().enumerate() {
                let start = mask_offsets[out_idx] as usize;
                let end = mask_offsets[out_idx + 1] as usize;
                let got_valid =
                    !mask_has_nulls || ((mask_validity[out_idx >> 3] >> (out_idx & 7)) & 1) != 0;
                match &expected[row_u32 as usize] {
                    None => {
                        assert!(!got_valid, "{name}/{label}: expected NULL at {out_idx}");
                        assert_eq!(start, end, "{name}/{label}: NULL row must emit 0 bytes");
                    }
                    Some(bytes) => {
                        assert!(got_valid, "{name}/{label}: expected valid at {out_idx}");
                        assert_eq!(
                            &mask_data[start..end],
                            bytes.as_slice(),
                            "{name}/{label}: row {row_u32} mismatch"
                        );
                    }
                }
            }
        }

        // Unsorted + duplicate gather of >= 32 rows exercises 4-quarter ILP with non-monotonic
        // input order and boundary tail save/restore.
        if row_count > 0 {
            let mixed_ids: Vec<u32> = (0..row_count.max(64))
                .map(|step| u32::try_from((step * 37 + 11) % row_count).unwrap())
                .collect();
            block
                .as_page()
                .decode()
                .indices(&mixed_ids, &mut idx_data, &mut idx_offsets)
                .unwrap();
            assert_eq!(idx_offsets.len(), mixed_ids.len() + 1);
            for (out_idx, &row_u32) in mixed_ids.iter().enumerate() {
                let start = idx_offsets[out_idx] as usize;
                let end = idx_offsets[out_idx + 1] as usize;
                let want = expected[row_u32 as usize].as_deref().unwrap_or(b"");
                assert_eq!(
                    &idx_data[start..end],
                    want,
                    "{name}/mixed_4q: mismatch at out_idx {out_idx} (row {row_u32})"
                );
            }
        }

        // Short selection mask returns BufferTooSmall without touching caller buffers.
        if word_count > 0 {
            let short_mask = vec![0u64; word_count - 1];
            let mut untouched_data = b"keep".to_vec();
            let mut untouched_offsets = vec![42u32];
            assert_eq!(
                block.as_page().decode().mask(
                    &short_mask,
                    &mut untouched_data,
                    &mut untouched_offsets
                ),
                Err(FrseError::BufferTooSmall {
                    required: word_count as u64
                })
            );
            assert_eq!(untouched_data, b"keep");
            assert_eq!(untouched_offsets, [42]);

            let mut untouched_validity = vec![0xAAu8];
            assert_eq!(
                block
                    .as_page()
                    .decode()
                    .validity_mask(&short_mask, &mut untouched_validity),
                Err(FrseError::BufferTooSmall {
                    required: word_count as u64
                })
            );
            assert_eq!(untouched_validity, [0xAA]);
        }

        // Dense (unmasked, >=25% masked) and sparse (<25% masked) selection-mask filter paths.
        let mut got_bitmap = Vec::new();
        for (label, mask_opt) in [
            ("unmasked", None),
            ("dense", Some(dense_mask.as_slice())),
            ("sparse", Some(sparse_mask.as_slice())),
            ("empty", Some(empty_mask.as_slice())),
        ] {
            let mut filter = block.as_page().filter();
            if let Some(mask) = mask_opt {
                filter = filter.with_selection_mask(mask);
            }
            filter.contains(b"a", &mut got_bitmap).unwrap();
            let mut expected_bitmap = vec![0u64; word_count];
            for (row_idx, row_opt) in expected.iter().enumerate() {
                let selected =
                    mask_opt.is_none_or(|m| ((m[row_idx >> 6] >> (row_idx & 63)) & 1) != 0);
                if selected && row_opt.as_deref().is_some_and(|r| r.contains(&b'a')) {
                    expected_bitmap[row_idx >> 6] |= 1u64 << (row_idx & 63);
                }
            }
            assert_eq!(
                got_bitmap, expected_bitmap,
                "{name}/contains/{label}: bitmap mismatch"
            );
        }
    }
}

/// Tests `decode_range` edge cases beyond `build_diverse_blocks()`: `WholeDictionary` `>= 8`
/// interior full groups across all 4 anchor width classes (`<=16/<=32/<=64/>64`), `Direct + Empty`,
/// `Direct + Symbol U12`, and unaligned `Stride8Prefix` / `PrefixDictionary` with PFOR exceptions.
#[test]
fn decode_range_whole_dictionary_widths_u12_and_pfor_prefix_frames() {
    let codec = FrseCodec::default();
    let check_ranges = |label: &str, block: &FrseBuf<Vec<u8>>, ranges: &[std::ops::Range<u32>]| {
        let (mut all_data, mut all_off) = (Vec::new(), Vec::new());
        block.as_page().decode().all(&mut all_data, &mut all_off);
        let (mut rd, mut ro) = (vec![0xDEu8; 257], vec![999u32; 17]);
        for r in ranges {
            block
                .as_page()
                .decode()
                .range(r.clone(), &mut rd, &mut ro)
                .unwrap();
            let (s, e) = (r.start as usize, r.end as usize);
            let base = all_off[s];
            let want_off: Vec<u32> = all_off[s..=e].iter().map(|&o| o - base).collect();
            assert_eq!(ro, want_off, "{label}:{r:?}");
            assert_eq!(
                rd.as_slice(),
                &all_data[base as usize..all_off[e] as usize],
                "{label}:{r:?}"
            );
        }
    };
    let enc = |rows: &[Vec<u8>], val: Option<&[u8]>| {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let inp = match val {
            Some(v) => frse::EncodeInput::slices(&refs).with_validity(v),
            None => frse::EncodeInput::slices(&refs),
        };
        codec.encode_with(inp).unwrap()
    };

    // 1. WholeDictionary: 720 rows (7 vs 8 interior full groups), <=16/<=32/<=64/>64 widths,
    //    Constant/Sparse/Packed/empty groups.
    let wd_ranges = [0..0, 5..19, 7..520, 7..585, 63..640, 1..720, 643..699];
    for (name, pad) in [("le16", 6usize), ("le32", 20), ("le64", 44), ("gt64", 84)] {
        let anchors: Vec<Vec<u8>> = (0..12usize)
            .map(|id| {
                [
                    format!("wd_{name}_{id:02}_").into_bytes(),
                    vec![b'a' + u8::try_from(id).unwrap(); pad],
                ]
                .concat()
            })
            .collect();
        let mut mask = vec![true; 720];
        let rows: Vec<&[u8]> = (0..720)
            .map(|i| match (i / 64, i % 64) {
                (0 | 5, _) => anchors[(i / 64) % 12].as_slice(),
                (1 | 6, 17) => anchors[9].as_slice(),
                (1 | 6, _) => anchors[2].as_slice(),
                (2 | 7, 5 | 51) => anchors[4].as_slice(),
                (2 | 7, l) => {
                    mask[i] = l % 2 != 0;
                    b""
                }
                (10, l) => {
                    mask[i] = l % 3 == 0;
                    b""
                }
                (g, _) => anchors[(i * 7 + g * 3) % 12].as_slice(),
            })
            .collect();
        let v = build_validity(&mask);
        let b = codec
            .encode_with(frse::EncodeInput::slices(&rows).with_validity(&v))
            .unwrap();
        assert_eq!(
            b.as_page().anchor_mode(),
            AnchorMode::WholeDictionary,
            "{name}"
        );
        check_ranges(name, &b, &wd_ranges);
    }

    // 2. Direct + Empty & Direct + Symbol U12.
    let eb = enc(&vec![Vec::new(); 200], None);
    assert_eq!(eb.as_page().residual_mode(), ResidualMode::Empty);
    check_ranges("direct_empty", &eb, &[0..1, 5..19, 1..135, 199..200]);

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    let words: Vec<String> = (0..450usize)
        .map(|i| {
            format!(
                "{}{}{}_{i:03}_tok",
                char::from(b'a' + u8::try_from(i % 26).unwrap()),
                char::from(b'a' + u8::try_from((i / 26) % 26).unwrap()),
                char::from(b'A' + u8::try_from((i * 7) % 26).unwrap())
            )
        })
        .collect();
    let u12_rows: Vec<Vec<u8>> = (0..4096)
        .map(|_| {
            (0..5)
                .map(|_| words[((next_u64() >> 33) as usize) % words.len()].as_str())
                .collect::<Vec<_>>()
                .join(" ")
                .into_bytes()
        })
        .collect();
    let u12_b = enc(&u12_rows, None);
    assert_eq!(u12_b.as_page().residual_mode(), ResidualMode::Symbol);
    check_ranges(
        "direct_sym_u12",
        &u12_b,
        &[0..1, 1..135, 13..2061, 4095..4096],
    );

    // 3. Stride8Prefix (unaligned start%8!=0) & PrefixDictionary with PFOR radix exceptions + NULLs.
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let n = 680usize;
    let val = build_validity(&(0..n).map(|i| i % 13 != 0).collect::<Vec<_>>());
    let mut g_pfx: Vec<Vec<u8>> = (0..n.div_ceil(8))
        .map(|g| {
            let mut p = format!("{g:04x}:").into_bytes();
            p.extend((0..21).map(|_| b'!' + u8::try_from((next_u64() >> 56) % 90).unwrap()));
            p.push(b'/');
            p
        })
        .collect();
    g_pfx.sort();
    let pfx_list = [
        "arn:aws:s3:::prod-us-east-1-analytics-lake/",
        "arn:aws:s3:::prod-eu-west-1-analytics-lake/",
        "arn:aws:dynamodb:us-west-2:123456789012:table/",
        "arn:aws:kinesis:ap-northeast-1:123456789012:stream/",
    ];
    for expect_anchor in [AnchorMode::Stride8Prefix, AnchorMode::PrefixDictionary] {
        let pfx = |i: usize| -> &[u8] {
            if expect_anchor == AnchorMode::Stride8Prefix {
                &g_pfx[i / 8]
            } else {
                pfx_list[(i * 3 + 1) % 4].as_bytes()
            }
        };
        let mut rad: Vec<Vec<u8>> = (0..n)
            .map(|i| {
                let mut r = pfx(i).to_vec();
                r.extend((0..24).map(|_| HEX[(next_u64() >> 60) as usize]));
                r
            })
            .collect();
        for &p in &[1usize, 7, 63, 200, 519, n - 1] {
            rad[p] = [pfx(p), b"OUTLIER!"].concat();
        }
        let b = enc(&rad, Some(&val));
        assert_eq!(b.as_page().anchor_mode(), expect_anchor);
        assert_ne!(
            u16::from_le_bytes([b.as_bytes()[6], b.as_bytes()[7]]) & (1 << 7),
            0
        );
        check_ranges(
            "pfx_rad",
            &b,
            &[0..1, 1..33, 3..35, 7..39, 1..135, 63..640, 679..680],
        );
    }
}
