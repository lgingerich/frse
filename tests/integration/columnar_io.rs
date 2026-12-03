type TestBlock = (&'static str, FrseBlock, Vec<Option<Vec<u8>>>);

use frse::{AnchorMode, CodecConfig, CodecError, FrseBlock, FrseCodec, ResidualMode, RowError};

fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0u8; mask.len().div_ceil(8)];
    for (i, &valid) in mask.iter().enumerate() {
        if valid {
            bytes[i >> 3] |= 1u8 << (i & 7);
        }
    }
    bytes
}

fn flatten_with_prefix<O>(
    rows: &[&[u8]],
    leading_garbage: &[u8],
    conv: impl Fn(usize) -> O,
) -> (Vec<u8>, Vec<O>) {
    let mut data = leading_garbage.to_vec();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    offsets.push(conv(data.len()));
    for &r in rows {
        data.extend_from_slice(r);
        offsets.push(conv(data.len()));
    }
    (data, offsets)
}

/// Flat-buffer offset-array encoding (`i32`, `u32`, `i64`, sliced non-zero start, nullable &
/// non-nullable) produces bit-exact blocks identical to slice-of-slices encoding, and cleanly
/// rejects invalid offset arrays.
#[test]
fn flat_buffer_offsets_encode_i32_u32_i64_and_error_paths() {
    let storage: Vec<Vec<u8>> = (0..180usize)
        .map(|i| {
            format!(
                "https://cdn.example.org/assets/bucket_{:02}/obj_{i:06}.bin",
                i % 7
            )
            .into_bytes()
        })
        .collect();
    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let mask: Vec<bool> = (0..180).map(|i| i % 9 != 0).collect();
    let val = build_validity(&mask);

    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
    let expected_plain = codec.encode(&refs).unwrap().to_bytes();
    let expected_null = codec.encode_nullable(&refs, Some(&val)).unwrap().to_bytes();

    // Non-zero leading prefix simulates a sliced Arrow buffer!
    let (data_i32, offs_i32) = flatten_with_prefix(&refs, b"IGNORED_SLICE_PREFIX", |x| x as i32);
    let (data_u32, offs_u32) = flatten_with_prefix(&refs, b"PREFIX2", |x| x as u32);
    let (data_i64, offs_i64) = flatten_with_prefix(&refs, b"PREFIX3_LONG", |x| x as i64);

    assert_eq!(
        codec
            .encode_offsets(&data_i32, &offs_i32, None)
            .unwrap()
            .to_bytes(),
        expected_plain
    );
    assert_eq!(
        codec
            .encode_offsets(&data_u32, &offs_u32, None)
            .unwrap()
            .to_bytes(),
        expected_plain
    );
    assert_eq!(
        codec
            .encode_offsets(&data_i64, &offs_i64, None)
            .unwrap()
            .to_bytes(),
        expected_plain
    );

    assert_eq!(
        codec
            .encode_offsets(&data_i32, &offs_i32, Some(&val))
            .unwrap()
            .to_bytes(),
        expected_null
    );
    assert_eq!(
        codec
            .encode_offsets(&data_u32, &offs_u32, Some(&val))
            .unwrap()
            .to_bytes(),
        expected_null
    );
    assert_eq!(
        codec
            .encode_offsets(&data_i64, &offs_i64, Some(&val))
            .unwrap()
            .to_bytes(),
        expected_null
    );

    // Empty offsets array encodes 0 rows cleanly (same as &[0]).
    assert_eq!(
        codec
            .encode_offsets::<i32>(b"", &[], None)
            .unwrap()
            .num_rows(),
        0
    );
    // Negative offset -> InvalidInput.
    assert!(matches!(
        codec.encode_offsets::<i32>(b"abc", &[-1, 2], None),
        Err(CodecError::InvalidInput { .. })
    ));
    assert!(matches!(
        codec.encode_offsets::<i64>(b"abc", &[0, -5], None),
        Err(CodecError::InvalidInput { .. })
    ));
    // Decreasing (non-monotonic) offsets -> InvalidInput.
    assert!(matches!(
        codec.encode_offsets::<u32>(b"abcdef", &[0, 4, 2], None),
        Err(CodecError::InvalidInput { .. })
    ));
    // End offset beyond data.len() -> InvalidInput.
    assert!(matches!(
        codec.encode_offsets::<i32>(b"abc", &[0, 4], None),
        Err(CodecError::InvalidInput { .. })
    ));
    // Single-element offsets [0] encodes 0 rows cleanly.
    let empty_blk = codec.encode_offsets::<i32>(b"unused", &[0], None).unwrap();
    assert_eq!(empty_blk.num_rows(), 0);
}

/// Build representative blocks spanning all 4 AnchorModes and all 6 ResidualModes (with NULLs).
fn build_diverse_blocks() -> Vec<TestBlock> {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    let mut next_hex = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| b"0123456789abcdef"[(next_u64() >> 60) as usize])
            .collect()
    };
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let codec = FrseCodec::default();
    let mut out = Vec::new();

    // 1. WholeDict (includes <=12B inline strings, >12B outline strings, "", and NULLs).
    {
        let vocab: &[&[u8]] = &[
            b"",
            b"short",
            b"twelve_bytes",
            b"thirteen_byte",
            b"long_whole_dict_category_string_for_zero_copy_views",
        ];
        let mut raw = Vec::new();
        let mut mask = Vec::new();
        let mut exp = Vec::new();
        for i in 0..220usize {
            if i % 11 == 0 {
                raw.push(b"".as_slice());
                mask.push(false);
                exp.push(None);
            } else {
                let s = vocab[i % vocab.len()];
                raw.push(s);
                mask.push(true);
                exp.push(Some(s.to_vec()));
            }
        }
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&raw, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::WholeDict);
        out.push(("WholeDict", blk, exp));
    }

    // 2. Direct + SkeletonNibble16 (UUIDs with NULLs and 1 PFOR exception).
    {
        let mut storage: Vec<Vec<u8>> = (0..160usize)
            .map(|i| {
                if i == 7 {
                    b"N/A".to_vec()
                } else {
                    let mut u = Vec::with_capacity(36);
                    u.extend_from_slice(&next_hex(8));
                    u.push(b'-');
                    u.extend_from_slice(&next_hex(4));
                    u.push(b'-');
                    u.extend_from_slice(&next_hex(4));
                    u.push(b'-');
                    u.extend_from_slice(&next_hex(4));
                    u.push(b'-');
                    u.extend_from_slice(&next_hex(12));
                    u
                }
            })
            .collect();
        let mask: Vec<bool> = (0..160).map(|i| i % 13 != 0).collect();
        storage[0] = b"ignored".to_vec();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::SkeletonNibble16);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        out.push(("Direct/SkeletonNibble16", blk, exp));
    }

    // 3. Direct + Nibble16 (variable-length hex).
    {
        let storage: Vec<Vec<u8>> = (0..140usize).map(|i| next_hex(10 + (i % 35))).collect();
        let mask: Vec<bool> = (0..140).map(|i| i % 10 != 2).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Nibble16);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        out.push(("Direct/Nibble16", blk, exp));
    }

    // 4. Direct + Radix64 (base64url).
    {
        let storage: Vec<Vec<u8>> = (0..140usize)
            .map(|i| {
                (0..12 + (i % 25))
                    .map(|_| B64[((next_u64() >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&refs).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Radix64);
        let exp = storage.into_iter().map(Some).collect();
        out.push(("Direct/Radix64", blk, exp));
    }

    // 5. PrefixDict + Sym (nullable).
    {
        let prefixes = [
            "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
            "https://cdn.global-storage.example.com/v2/blobs/immutable/",
        ];
        let storage: Vec<Vec<u8>> = (0..220usize)
            .map(|i| format!("{}shard={:02}/row_{i:05}", prefixes[i % 2], i % 17).into_bytes())
            .collect();
        let mask: Vec<bool> = (0..220).map(|i| i % 15 != 4).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::PrefixDict);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        out.push(("PrefixDict/Sym", blk, exp));
    }

    // 6. Stride8Prefix + Sym (nullable, > 1200 rows for 1024-row batch range testing).
    {
        let storage: Vec<Vec<u8>> = (0..1300usize)
            .map(|i| {
                format!(
                    "https://group{:04}.tenant{:03}.archive.example.org/docs/v2/partition={:02}/file_{i:06}.json",
                    i / 8,
                    (i / 8 * 73) % 997,
                    i % 13
                )
                .into_bytes()
            })
            .collect();
        let mask: Vec<bool> = (0..1300).map(|i| i % 17 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Stride8Prefix);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        out.push(("Stride8Prefix/Sym", blk, exp));
    }

    // 7. Direct + Raw.
    {
        let storage: Vec<Vec<u8>> = (0..100usize)
            .map(|i| {
                vec![
                    i as u8,
                    (next_u64() >> 56) as u8,
                    (next_u64() >> 56) as u8,
                    (next_u64() >> 56) as u8,
                ]
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&refs).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Raw);
        let exp = storage.into_iter().map(Some).collect();
        out.push(("Direct/Raw", blk, exp));
    }

    out
}

/// Tests `decode_all`, `as_whole_dict()` direct export, `decode_range`, `decode_indices`, and
/// `decode_row_exact` across all modes.
#[test]
fn columnar_decode_targets_range_indices_and_exact_ra() {
    for (name, blk, expected) in build_diverse_blocks() {
        let n = expected.len();

        // 1. decode_all (`u32` offsets).
        let mut d = Vec::new();
        let mut o = Vec::new();
        blk.decode_all(&mut d, &mut o);
        assert_eq!(o.len(), n + 1);
        for (i, want) in expected.iter().enumerate() {
            let s = &d[o[i] as usize..o[i + 1] as usize];
            match want {
                Some(w) => assert_eq!(s, w.as_slice(), "{name}: decode_all row {i}"),
                None => assert!(s.is_empty(), "{name}: decode_all NULL row {i}"),
            }
        }

        // 2. `as_whole_dict()` direct dictionary export.
        if blk.anchor_mode() == AnchorMode::WholeDict {
            let export = blk
                .as_whole_dict()
                .expect("WholeDict must export dictionary");
            let mut ids = vec![0u32; n];
            export.unpack_ids(&mut ids).unwrap();
            for (i, want) in expected.iter().enumerate() {
                if let Some(w) = want {
                    let id = ids[i] as usize;
                    let s = &export.dict_data()[export.dict_offsets()[id] as usize
                        ..export.dict_offsets()[id + 1] as usize];
                    assert_eq!(s, w.as_slice(), "{name}: whole_dict export row {i}");
                }
            }
        } else {
            assert!(blk.as_whole_dict().is_none());
        }

        // 3. decode_range + copy_validity_range (including non-byte-aligned start bits & 1024-row batches).
        let ranges = [
            0..0,
            0..1,
            3..71.min(n),
            (n / 2)..(n / 2 + 37).min(n),
            (n.saturating_sub(19))..n,
            0..n.min(1024),
        ];
        for range in ranges {
            let mut rout = Vec::new();
            let mut roffs = Vec::new();
            blk.decode_range(range.clone(), &mut rout, &mut roffs)
                .unwrap();
            assert_eq!(roffs.len(), range.len() + 1);
            let mut rval = Vec::new();
            let has_null_in_range = blk.copy_validity_range(range.clone(), &mut rval).unwrap();
            let mut saw_null = false;
            for (k, row_id) in range.clone().enumerate() {
                let got = &rout[roffs[k] as usize..roffs[k + 1] as usize];
                match &expected[row_id] {
                    Some(w) => {
                        assert_eq!(got, w.as_slice(), "{name}: decode_range({range:?}) k={k}");
                        if has_null_in_range {
                            assert_ne!((rval[k >> 3] >> (k & 7)) & 1, 0);
                        }
                    }
                    None => {
                        saw_null = true;
                        assert!(got.is_empty());
                        assert!(has_null_in_range);
                        assert_eq!((rval[k >> 3] >> (k & 7)) & 1, 0);
                    }
                }
            }
            assert_eq!(has_null_in_range, saw_null);
        }
        // Out-of-bounds range must error cleanly.
        assert_eq!(
            blk.decode_range(0..(n + 1), &mut Vec::new(), &mut Vec::new()),
            Err(CodecError::Row(RowError::OutOfBounds {
                index: u32::try_from(n + 1).unwrap()
            }))
        );

        // 4. decode_indices (empty, sorted, unsorted, heavily duplicated, OOB).
        let idx_sets: Vec<Vec<u32>> = vec![
            vec![],
            vec![0, 1, 2, (n - 1) as u32],
            vec![
                (n - 1) as u32,
                0,
                (n / 2) as u32,
                0,
                7.min(n - 1) as u32,
                (n - 1) as u32,
            ],
            (0..n.min(97)).rev().map(|i| i as u32).collect(),
        ];
        for indices in &idx_sets {
            let mut iout = Vec::new();
            let mut ioffs = Vec::new();
            blk.decode_indices(indices, &mut iout, &mut ioffs).unwrap();
            assert_eq!(ioffs.len(), indices.len() + 1);
            let mut ival = Vec::new();
            let has_null = blk.copy_validity_indices(indices, &mut ival).unwrap();
            let mut saw_null = false;
            for (k, &row_id) in indices.iter().enumerate() {
                let got = &iout[ioffs[k] as usize..ioffs[k + 1] as usize];
                match &expected[row_id as usize] {
                    Some(w) => {
                        assert_eq!(
                            got,
                            w.as_slice(),
                            "{name}: decode_indices k={k} row={row_id}"
                        );
                        if has_null {
                            assert_ne!((ival[k >> 3] >> (k & 7)) & 1, 0);
                        }
                    }
                    None => {
                        saw_null = true;
                        assert!(got.is_empty());
                        assert!(has_null);
                        assert_eq!((ival[k >> 3] >> (k & 7)) & 1, 0);
                    }
                }
            }
            assert_eq!(has_null, saw_null);
        }
        assert_eq!(
            blk.decode_indices(&[n as u32], &mut Vec::new(), &mut Vec::new()),
            Err(CodecError::Row(RowError::OutOfBounds { index: n as u32 }))
        );

        // 5. decode_row_exact without +64B caller padding + error paths.
        for i in [0usize, 1, n / 2, n - 1] {
            match &expected[i] {
                Some(w) => {
                    let mut exact = vec![0xAAu8; w.len()];
                    assert_eq!(blk.decode_row_exact(i, &mut exact).unwrap(), Some(w.len()));
                    assert_eq!(exact.as_slice(), w.as_slice());
                    if !w.is_empty() {
                        let mut too_small = vec![0u8; w.len() - 1];
                        assert_eq!(
                            blk.decode_row_exact(i, &mut too_small),
                            Err(RowError::BufferTooSmall {
                                required: u32::try_from(w.len()).unwrap()
                            })
                        );
                    }
                }
                None => {
                    assert_eq!(blk.decode_row_exact(i, &mut []).unwrap(), None);
                }
            }
        }
        assert_eq!(
            blk.decode_row_exact(n, &mut []),
            Err(RowError::OutOfBounds { index: n as u32 })
        );
    }
}

/// Regression test: `WholeDictExport::unpack_ids` and `unpack_ids_range` (and Arrow
/// `export_whole_dict_array`) must decode `GroupKind::Constant` 64-row groups accurately across
/// `bit_width = 0`, `1`, `8` (including all-constant `packed_data.is_empty()`), and `9+`.
#[test]
fn whole_dict_export_handles_constant_groups_across_bit_widths() {
    let codec = FrseCodec::default();

    // Case A: bw = 0 (single distinct value, multiple constant groups).
    let bw0_rows: Vec<&[u8]> = vec![b"only_value"; 135];
    // Case B: bw = 1 (Constant group 0, Packed group 1, Constant group 2).
    let mut bw1_rows: Vec<&[u8]> = vec![b"alpha_const"; 64];
    for i in 0..64 {
        bw1_rows.push(if i % 2 == 0 {
            b"alpha_const"
        } else {
            b"beta_packed"
        });
    }
    bw1_rows.extend(std::iter::repeat_n(b"beta_packed".as_slice(), 20));
    // Case C: bw = 8 (130 distinct values, EVERY 64-row group is Constant -> empty packed_data!).
    let bw8_storage: Vec<Vec<u8>> = (0..130usize)
        .map(|i| format!("constant_group_val_{i:03}").into_bytes())
        .collect();
    let mut bw8_rows: Vec<&[u8]> = Vec::with_capacity(130 * 64);
    for s in &bw8_storage {
        bw8_rows.extend(std::iter::repeat_n(s.as_slice(), 64));
    }
    // Case D: bw = 9 (260 distinct values: mix of constant 64-row groups and packed groups).
    let bw9_storage: Vec<Vec<u8>> = (0..260usize)
        .map(|i| format!("wide_dict_entry_{i:04}").into_bytes())
        .collect();
    let mut bw9_rows: Vec<&[u8]> = Vec::with_capacity(260 * 64 + 128);
    for s in &bw9_storage {
        bw9_rows.extend(std::iter::repeat_n(s.as_slice(), 64));
    }
    for i in 0..128usize {
        bw9_rows.push(bw9_storage[i % 260].as_slice());
    }

    for (label, rows) in [
        ("bw0_all_const", bw0_rows),
        ("bw1_const_packed_const", bw1_rows),
        ("bw8_all_const", bw8_rows),
        ("bw9_const_and_packed", bw9_rows),
    ] {
        let blk = codec.encode(&rows).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::WholeDict, "{label}");
        let export = blk.as_whole_dict().expect("WholeDict export");
        assert_eq!(export.num_rows(), rows.len());

        // Full unpack_ids.
        let mut all_ids = vec![u32::MAX; rows.len()];
        export.unpack_ids(&mut all_ids).unwrap();
        for (i, &want) in rows.iter().enumerate() {
            let id = all_ids[i] as usize;
            assert_eq!(export.id_at(i).unwrap() as usize, id, "{label}: id_at({i})");
            let s = &export.dict_data()
                [export.dict_offsets()[id] as usize..export.dict_offsets()[id + 1] as usize];
            assert_eq!(s, want, "{label}: full unpack_ids row {i}");
        }

        // Cross-boundary unpack_ids_range (aligned & unaligned).
        for range in [
            0..1,
            0..64.min(rows.len()),
            3..71.min(rows.len()),
            63..rows.len().min(131),
            rows.len().saturating_sub(70)..rows.len(),
        ] {
            let mut sub = vec![u32::MAX; range.len()];
            export.unpack_ids_range(range.clone(), &mut sub).unwrap();
            assert_eq!(
                &sub[..],
                &all_ids[range.clone()],
                "{label}: range {range:?}"
            );
        }
    }
}

/// Regression test: `decode_row_exact` (on both `FrseBlock` and `FrseBlockRef`) must NEVER modify
/// any byte past `dst[..len]` even when the caller passes a buffer with >= +64B slack.
#[test]
fn decode_row_exact_never_clobbers_trailing_canary_bytes() {
    const CANARY: u8 = 0xA5;
    for (name, blk, expected) in build_diverse_blocks() {
        let wire = blk.to_bytes();
        let bref =
            frse::FrseBlockRef::from_bytes_trusted(&wire, &frse::ReadOptions::default()).unwrap();
        let n = expected.len();
        for row_id in [0usize, 1, n / 2, n - 1] {
            let Some(want) = &expected[row_id] else {
                let mut buf = vec![CANARY; 80];
                assert_eq!(blk.decode_row_exact(row_id, &mut buf).unwrap(), None);
                assert!(
                    buf.iter().all(|&b| b == CANARY),
                    "{name}: NULL clobbered dst"
                );
                assert_eq!(bref.decode_row_exact(row_id, &mut buf).unwrap(), None);
                assert!(
                    buf.iter().all(|&b| b == CANARY),
                    "{name}: ref NULL clobbered dst"
                );
                continue;
            };
            for slack in [0usize, 1, 15, 64, 128] {
                let mut buf = vec![CANARY; want.len() + slack];
                assert_eq!(
                    blk.decode_row_exact(row_id, &mut buf).unwrap(),
                    Some(want.len()),
                    "{name}: row {row_id} slack {slack}"
                );
                assert_eq!(&buf[..want.len()], want.as_slice());
                assert!(
                    buf[want.len()..].iter().all(|&b| b == CANARY),
                    "{name}: FrseBlock::decode_row_exact clobbered trailing bytes at row {row_id} slack {slack}"
                );

                buf.fill(CANARY);
                assert_eq!(
                    bref.decode_row_exact(row_id, &mut buf).unwrap(),
                    Some(want.len()),
                    "{name}: ref row {row_id} slack {slack}"
                );
                assert_eq!(&buf[..want.len()], want.as_slice());
                assert!(
                    buf[want.len()..].iter().all(|&b| b == CANARY),
                    "{name}: FrseBlockRef::decode_row_exact clobbered trailing bytes at row {row_id} slack {slack}"
                );
            }
        }
    }
}

/// Blocks whose total valid uncompressed byte length exceeds `MAX_BLOCK_UNCOMPRESSED_BYTES`
/// (4 GiB) are cleanly rejected with [`CodecError::LimitExceeded`] without allocating 4 GiB, while
/// `NULL` rows do not count toward the valid-byte cap.
#[test]
fn rejects_inputs_exceeding_4gib_with_limit_exceeded() {
    assert_eq!(frse::MAX_BLOCK_ROWS, u32::MAX as usize);
    assert_eq!(frse::MAX_BLOCK_UNCOMPRESSED_BYTES, u32::MAX as usize);

    let chunk_len = 1024 * 1024; // 1 MiB reused across row slices (~1 MiB RAM)
    let over_limit_rows = (frse::MAX_BLOCK_UNCOMPRESSED_BYTES / chunk_len) + 2;
    let chunk = vec![b'x'; chunk_len];
    let rows: Vec<&[u8]> = vec![chunk.as_slice(); over_limit_rows];
    let codec = FrseCodec::default();

    assert!(matches!(
        codec.encode(&rows),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        codec.encode_nullable(&rows, None),
        Err(CodecError::LimitExceeded { .. })
    ));

    // When only row 0 is valid and the remaining 4096 rows are NULL, total valid bytes is 1 MiB
    // (< u32::MAX), so encoding succeeds cleanly.
    let mut val = vec![0u8; rows.len().div_ceil(8)];
    val[0] = 1;
    let blk = codec
        .encode_nullable(&rows, Some(&val))
        .expect("nullable block with 1 MiB valid bytes must succeed");
    assert_eq!(blk.num_rows(), over_limit_rows);
    assert_eq!(blk.null_count(), over_limit_rows - 1);
    assert_eq!(blk.total_raw_bytes(), 1024 * 1024);
    assert!(blk.is_valid(0).unwrap());
    assert!(blk.is_null(1).unwrap());
    assert_eq!(blk.byte_len(0).unwrap(), 1024 * 1024);
    assert_eq!(blk.byte_len(1).unwrap(), 0);
}
