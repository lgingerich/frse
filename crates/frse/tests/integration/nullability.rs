use crate::roundtrip::verify_block_roundtrip_and_queries;
use frse::{AnchorMode, CodecConfig, CodecError, FrseBlock, FrseCodec, ReadOptions, ResidualMode};
use std::cmp::Ordering;

fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0u8; mask.len().div_ceil(8)];
    for (row_idx, &valid) in mask.iter().enumerate() {
        if valid {
            bytes[row_idx >> 3] |= 1u8 << (row_idx & 7);
        }
    }
    bytes
}

fn bit_is_set(bitmap: &[u64], row_idx: usize) -> bool {
    ((bitmap[row_idx >> 6] >> (row_idx & 63)) & 1) != 0
}

fn assert_bitmap(
    rows: &[Option<&[u8]>],
    bitmap: &[u64],
    predicate: impl Fn(Option<&[u8]>) -> bool,
    context: &str,
) {
    assert_eq!(
        bitmap.len(),
        rows.len().div_ceil(64),
        "{context}: word count"
    );
    for (row_idx, &opt_row) in rows.iter().enumerate() {
        assert_eq!(
            bit_is_set(bitmap, row_idx),
            predicate(opt_row),
            "{context}: row {row_idx}"
        );
    }
    let trailing_bits = rows.len() % 64;
    if trailing_bits != 0
        && let Some(&last_word) = bitmap.last()
    {
        assert_eq!(last_word >> trailing_bits, 0, "{context}: dirty tail bits");
    }
}

fn verify_nullable_block_full(block: &FrseBlock, expected: &[Option<&[u8]>], label: &str) {
    let num_rows = u32::try_from(expected.len()).unwrap();
    let expected_nulls =
        u32::try_from(expected.iter().filter(|opt| opt.is_none()).count()).unwrap();
    assert_eq!(block.row_count(), num_rows, "{label}: num_rows");
    assert_eq!(block.null_count(), expected_nulls, "{label}: null_count");
    assert_eq!(block.has_nulls(), expected_nulls > 0, "{label}: has_nulls");

    // Wire roundtrip & exact accounting.
    let wire = block.to_bytes();
    assert_eq!(
        block.compressed_bytes(),
        wire.len() as u64,
        "{label}: wire len"
    );
    let roundtrip = FrseBlock::from_bytes(&wire, &ReadOptions::default())
        .expect("nullable wire roundtrip must succeed");
    assert_eq!(
        roundtrip.null_count(),
        expected_nulls,
        "{label}: roundtrip null_count"
    );
    assert_eq!(
        roundtrip.to_bytes(),
        wire,
        "{label}: roundtrip canonical wire"
    );

    for (tag, current_block) in [("orig", block), ("roundtrip", &roundtrip)] {
        // Sequential decode_all + validity bitmap.
        let mut decoded_data = Vec::new();
        let mut offsets = Vec::new();
        current_block.decode().all(&mut decoded_data, &mut offsets);
        assert_eq!(offsets.len(), num_rows as usize + 1);
        for (row_idx, &expected_opt) in (0u32..).zip(expected) {
            assert_eq!(
                current_block.is_valid(row_idx).unwrap(),
                expected_opt.is_some(),
                "{label}/{tag}: is_valid({row_idx})"
            );
            assert_eq!(
                current_block.is_null(row_idx).unwrap(),
                expected_opt.is_none(),
                "{label}/{tag}: is_null({row_idx})"
            );
            let row = row_idx as usize;
            let slice = &decoded_data[offsets[row] as usize..offsets[row + 1] as usize];
            match expected_opt {
                Some(expected_bytes) => {
                    assert_eq!(
                        slice, expected_bytes,
                        "{label}/{tag}: decode_all row {row_idx}"
                    );
                    assert_eq!(
                        current_block.rows().byte_len(row_idx).unwrap() as usize,
                        expected_bytes.len(),
                        "{label}/{tag}: byte_len({row_idx})"
                    );
                }
                None => {
                    assert!(
                        slice.is_empty(),
                        "{label}/{tag}: NULL decode_all slice must be empty"
                    );
                    assert_eq!(
                        current_block.rows().byte_len(row_idx).unwrap(),
                        0,
                        "{label}/{tag}: NULL byte_len({row_idx})"
                    );
                }
            }
        }

        // O(1) decode_row / decode_row_into_slice / decode_row_exact.
        let mut row_buf = Vec::new();
        let max_row_len = expected
            .iter()
            .filter_map(|row| row.map(<[u8]>::len))
            .max()
            .unwrap_or(0);
        let mut padded_buf = vec![0u8; max_row_len + 64];
        for (row_idx, &expected_opt) in (0u32..).zip(expected) {
            let valid = current_block.decode().row(row_idx, &mut row_buf).unwrap();
            let slice_result = current_block
                .decode()
                .row_into(row_idx, &mut padded_buf)
                .unwrap();
            let mut exact_buf = vec![0u8; expected_opt.map_or(0, |slice| slice.len())];
            let exact_result = current_block
                .decode()
                .row_into(row_idx, &mut exact_buf)
                .unwrap();
            match expected_opt {
                Some(expected_bytes) => {
                    assert!(
                        valid,
                        "{label}/{tag}: decode_row({row_idx}) should be valid"
                    );
                    assert_eq!(row_buf.as_slice(), expected_bytes);
                    assert_eq!(
                        slice_result.map(|len| len as usize),
                        Some(expected_bytes.len())
                    );
                    assert_eq!(&padded_buf[..expected_bytes.len()], expected_bytes);
                    assert_eq!(
                        exact_result.map(|len| len as usize),
                        Some(expected_bytes.len())
                    );
                    assert_eq!(exact_buf.as_slice(), expected_bytes);
                }
                None => {
                    assert!(
                        !valid,
                        "{label}/{tag}: decode_row({row_idx}) should be NULL"
                    );
                    assert!(row_buf.is_empty());
                    assert_eq!(slice_result, None);
                    assert_eq!(exact_result, None);
                }
            }
        }

        // SQL 3-valued scalar predicates.
        let first_valid = expected
            .iter()
            .position(Option::is_some)
            .map(|idx| u32::try_from(idx).unwrap());
        let first_null = expected
            .iter()
            .position(Option::is_none)
            .map(|idx| u32::try_from(idx).unwrap());
        if let Some(null_idx) = first_null {
            assert!(
                !current_block.rows().eq(null_idx, b"").unwrap(),
                "{label}: NULL == \"\" must be false"
            );
            assert!(
                !current_block.rows().ne(null_idx, b"").unwrap(),
                "{label}: NULL != \"\" must be false"
            );
            assert!(
                !current_block.rows().lt(null_idx, b"z").unwrap(),
                "{label}: NULL < z must be false"
            );
            assert!(
                !current_block.rows().le(null_idx, b"z").unwrap(),
                "{label}: NULL <= z must be false"
            );
            assert!(
                !current_block.rows().gt(null_idx, b"").unwrap(),
                "{label}: NULL > \"\" must be false"
            );
            assert!(
                !current_block.rows().ge(null_idx, b"").unwrap(),
                "{label}: NULL >= \"\" must be false"
            );
            assert!(
                !current_block.rows().starts_with(null_idx, b"").unwrap(),
                "{label}: NULL starts_with \"\" must be false"
            );
            assert!(
                !current_block.rows().ends_with(null_idx, b"").unwrap(),
                "{label}: NULL ends_with \"\" must be false"
            );
            assert!(
                !current_block.rows().contains(null_idx, b"").unwrap(),
                "{label}: NULL contains \"\" must be false"
            );
            assert_eq!(
                current_block.rows().compare_bound(null_idx, b"").unwrap(),
                None
            );
            assert!(
                !current_block.rows().row_eq(null_idx, null_idx).unwrap(),
                "{label}: NULL == NULL must be false in SQL"
            );
            assert_eq!(
                current_block.rows().compare(null_idx, null_idx).unwrap(),
                None
            );
            if let Some(valid_idx) = first_valid {
                assert!(!current_block.rows().row_eq(null_idx, valid_idx).unwrap());
                assert!(!current_block.rows().row_eq(valid_idx, null_idx).unwrap());
                assert_eq!(
                    current_block.rows().compare(null_idx, valid_idx).unwrap(),
                    None
                );
                assert_eq!(
                    current_block.rows().compare(valid_idx, null_idx).unwrap(),
                    None
                );
            }
        }
        if let Some(valid_idx) = first_valid {
            let value = expected[valid_idx as usize].unwrap();
            assert!(current_block.rows().eq(valid_idx, value).unwrap());
            assert!(!current_block.rows().ne(valid_idx, value).unwrap());
            assert_eq!(
                current_block
                    .rows()
                    .compare_bound(valid_idx, value)
                    .unwrap(),
                Some(Ordering::Equal)
            );
            assert!(current_block.rows().row_eq(valid_idx, valid_idx).unwrap());
            assert_eq!(
                current_block.rows().compare(valid_idx, valid_idx).unwrap(),
                Some(Ordering::Equal)
            );
        }

        // SQL 3-valued filter predicates (NULL always produces 0 except filter_is_null).
        let mut bitmap = Vec::new();
        current_block
            .filter()
            .is_null(&mut bitmap)
            .expect("selection mask covers every row");
        assert_bitmap(
            expected,
            &bitmap,
            |opt| opt.is_none(),
            &format!("{label}/{tag}/is_null"),
        );

        current_block
            .filter()
            .is_not_null(&mut bitmap)
            .expect("selection mask covers every row");
        assert_bitmap(
            expected,
            &bitmap,
            |opt| opt.is_some(),
            &format!("{label}/{tag}/is_not_null"),
        );

        let mut probes: Vec<&[u8]> = vec![b"", b"a", b"zzzz_absent"];
        if let Some(valid_idx) = first_valid
            && let Some(value) = expected[valid_idx as usize]
        {
            probes.push(value);
            if value.len() >= 3 {
                probes.push(&value[..2]);
                probes.push(&value[value.len() - 2..]);
            }
        }
        for probe in probes {
            current_block
                .filter()
                .eq(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt == Some(probe),
                &format!("{label}/{tag}/eq"),
            );

            current_block
                .filter()
                .ne(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row != probe),
                &format!("{label}/{tag}/ne"),
            );

            current_block
                .filter()
                .lt(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row < probe),
                &format!("{label}/{tag}/lt"),
            );

            current_block
                .filter()
                .le(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row <= probe),
                &format!("{label}/{tag}/le"),
            );

            current_block
                .filter()
                .gt(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row > probe),
                &format!("{label}/{tag}/gt"),
            );

            current_block
                .filter()
                .ge(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row >= probe),
                &format!("{label}/{tag}/ge"),
            );

            current_block
                .filter()
                .starts_with(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row.starts_with(probe)),
                &format!("{label}/{tag}/starts_with"),
            );

            current_block
                .filter()
                .ends_with(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| opt.is_some_and(|row| row.ends_with(probe)),
                &format!("{label}/{tag}/ends_with"),
            );

            current_block
                .filter()
                .contains(probe, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap(
                expected,
                &bitmap,
                |opt| {
                    opt.is_some_and(|row| {
                        probe.is_empty() || row.windows(probe.len()).any(|window| window == probe)
                    })
                },
                &format!("{label}/{tag}/contains"),
            );
        }
    }
}

/// All-null, sparse-null, dense-null, and non-null blocks across every AnchorMode & ResidualMode,
/// explicitly testing `NULL` vs `""` distinction.
#[test]
fn nullable_all_anchor_and_residual_modes_and_null_vs_empty() {
    let mut rng_state = 0x517C_C1B7_2722_0A95u64;
    fn step_rng(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }
    fn next_hex(state: &mut u64, len: usize) -> Vec<u8> {
        (0..len)
            .map(|_| b"0123456789abcdef"[(step_rng(state) >> 60) as usize])
            .collect()
    }
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // 1. All-NULL block (0 valid rows, 130 NULL rows) -> Direct + Empty.
    {
        let raw_rows = vec![b"ignored_for_null".as_slice(); 130];
        let validity = build_validity(&[false; 130]);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&raw_rows).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.residual_mode(), ResidualMode::Empty);
        assert_eq!(block.null_count(), 130);
        assert_eq!(block.prune().value_min(), None);
        assert_eq!(block.prune().value_max(), None);
        let expected = vec![None; 130];
        verify_nullable_block_full(&block, &expected, "all_null");
    }

    // 2. Mix of NULL and "" (empty string) only -> must distinguish NULL from ""!
    {
        let raw_rows = vec![b"".as_slice(); 128];
        let mask: Vec<bool> = (0..128).map(|row_idx| row_idx % 2 == 0).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&raw_rows).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        let expected: Vec<Option<&[u8]>> = mask
            .iter()
            .map(|&is_valid| is_valid.then_some(b"".as_slice()))
            .collect();
        verify_nullable_block_full(&block, &expected, "null_vs_empty_only");
        assert_eq!(block.prune().value_min(), Some(b"".as_slice()));
        assert_eq!(block.prune().value_max(), Some(b"".as_slice()));
    }

    // 3. WholeDictionary with NULLs AND valid "" (plus a variant where "" is NOT a valid row).
    for include_empty_row in [false, true] {
        let vocab: &[&[u8]] = &[b"alpha_cat", b"beta_cat", b"gamma_cat", b"delta_cat"];
        let mut storage: Vec<Vec<u8>> = Vec::with_capacity(200);
        let mut mask = Vec::with_capacity(200);
        for row_idx in 0..200usize {
            if row_idx % 5 == 0 {
                storage.push(b"should_be_ignored".to_vec());
                mask.push(false);
            } else if include_empty_row && row_idx % 17 == 1 {
                storage.push(Vec::new());
                mask.push(true);
            } else {
                storage.push(vocab[row_idx % vocab.len()].to_vec());
                mask.push(true);
            }
        }
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(
            &block,
            &expected,
            &format!("whole_dict/empty={include_empty_row}"),
        );
        if include_empty_row {
            assert_eq!(block.prune().value_min(), Some(b"".as_slice()));
        } else {
            // Even if WholeDictionary uses "" internally for NULL slots, value_min must be
            // "alpha_cat"!
            assert_eq!(block.prune().value_min(), Some(b"alpha_cat".as_slice()));
        }
        assert_eq!(block.prune().value_max(), Some(b"gamma_cat".as_slice()));
    }

    // 4. Direct + Raw (short high-entropy binary rows) with dense NULLs + "".
    {
        let mut storage: Vec<Vec<u8>> = (0..180usize)
            .map(|row_idx| {
                if row_idx == 11 {
                    Vec::new()
                } else {
                    vec![
                        u8::try_from(row_idx).unwrap(),
                        (step_rng(&mut rng_state) >> 56) as u8,
                        (step_rng(&mut rng_state) >> 56) as u8,
                        (step_rng(&mut rng_state) >> 56) as u8,
                        (step_rng(&mut rng_state) >> 56) as u8,
                    ]
                }
            })
            .collect();
        let mask: Vec<bool> = (0..180).map(|row_idx| row_idx % 3 != 0).collect();
        // Put garbage in a NULL slot to verify encoder ignores NULL payload bytes.
        storage[0] = b"MUST_NOT_APPEAR".to_vec();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.residual_mode(), ResidualMode::Raw);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "direct_raw_nullable");
    }

    // 5. Direct + Symbol (U8 and U12) with sparse & dense NULLs.
    {
        let words = [
            "distributed",
            "storage",
            "compression",
            "analytics",
            "vectorized",
            "parquet",
            "columnar",
            "execution",
        ];
        let storage: Vec<Vec<u8>> = (0..300usize)
            .map(|row_idx| {
                if row_idx == 7 {
                    Vec::new()
                } else {
                    format!(
                        "r{row_idx:03}:{}-{}-{}-msg_{:04}",
                        words[row_idx % words.len()],
                        words[(row_idx * 3 + 1) % words.len()],
                        words[(row_idx * 5 + 2) % words.len()],
                        (row_idx * 97) % 1000
                    )
                    .into_bytes()
                }
            })
            .collect();
        let mask: Vec<bool> = (0..300).map(|row_idx| row_idx % 4 != 0).collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.residual_mode(), ResidualMode::Symbol);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "direct_sym_nullable");
    }

    // 6. PrefixDictionary + Symbol with NULLs + "".
    {
        let prefixes = [
            "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
            "https://cdn.global-storage.example.com/v2/blobs/immutable/",
            "gs://ml-training-artifacts-europe-west4/checkpoints/run-",
        ];
        let storage: Vec<Vec<u8>> = (0..260usize)
            .map(|row_idx| {
                if row_idx == 13 {
                    Vec::new()
                } else {
                    format!(
                        "{}tenant={}/item_{row_idx:06}",
                        prefixes[row_idx % prefixes.len()],
                        row_idx % 19
                    )
                    .into_bytes()
                }
            })
            .collect();
        let mask: Vec<bool> = (0..260).map(|row_idx| row_idx % 6 != 0).collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::PrefixDictionary);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "prefix_dict_nullable");
    }

    // 7. Stride8Prefix + Symbol with NULLs (including NULL at group anchor row row_idx % 8 == 0!).
    {
        let storage: Vec<Vec<u8>> = (0..640usize)
            .map(|row_idx| {
                format!(
                    "https://group{:04}.tenant{:03}.archive.example.org/docs/v2/\
                     partition={:02}/item_{row_idx:06}",
                    row_idx / 8,
                    (row_idx / 8 * 73) % 997,
                    row_idx % 13
                )
                .into_bytes()
            })
            .collect();
        // Make row 0, 8, 16 (anchor rows!) NULL as well as interior rows.
        let mask: Vec<bool> = (0..640)
            .map(|row_idx| row_idx % 8 != 0 && row_idx % 11 != 3)
            .collect();
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Stride8Prefix);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "stride8_prefix_nullable");
    }

    // 8. PFOR exception budget exclusion: 35% NULLs (> 6.25%!) in SkeletonNibble16, Nibble16,
    //    and Radix64 MUST NOT consume any PFOR exception budget!
    // 8a. SkeletonNibble16 (UUIDs) with 35% NULLs -> 0 PFOR exceptions!
    {
        let storage: Vec<Vec<u8>> = (0..400usize)
            .map(|_| {
                let mut uuid = Vec::with_capacity(36);
                uuid.extend_from_slice(&next_hex(&mut rng_state, 8));
                uuid.push(b'-');
                uuid.extend_from_slice(&next_hex(&mut rng_state, 4));
                uuid.push(b'-');
                uuid.extend_from_slice(&next_hex(&mut rng_state, 4));
                uuid.push(b'-');
                uuid.extend_from_slice(&next_hex(&mut rng_state, 4));
                uuid.push(b'-');
                uuid.extend_from_slice(&next_hex(&mut rng_state, 12));
                uuid
            })
            .collect();
        let mask: Vec<bool> = (0..400).map(|row_idx| row_idx % 3 != 0).collect(); // ~33.5% NULL!
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.residual_mode(), ResidualMode::SkeletonNibble16);
        assert_eq!(
            block.radix_exception_count(),
            0,
            "NULL rows must NEVER consume SkeletonNibble16 PFOR exception budget"
        );
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "skeleton_nibble16_33pct_nulls");

        // Also with 33% NULLs + 2 actual dirty exception rows -> exactly 2 PFOR exceptions!
        let mut dirty_storage = storage;
        dirty_storage[1] = b"N/A".to_vec();
        dirty_storage[4] = Vec::new(); // valid "" exception, distinct from NULL!
        let dirty_refs: Vec<&[u8]> = dirty_storage.iter().map(Vec::as_slice).collect();
        let dirty_block = codec
            .encode_with(
                frse::EncodeInput::slices(&dirty_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(dirty_block.residual_mode(), ResidualMode::SkeletonNibble16);
        assert_eq!(dirty_block.radix_exception_count(), 2);
        let dirty_expected: Vec<Option<&[u8]>> = dirty_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(
            &dirty_block,
            &dirty_expected,
            "skeleton_nibble16_nulls_plus_pfor",
        );
    }

    // 8b. Nibble16 (variable-length hex) with 40% NULLs -> 0 PFOR exceptions!
    {
        let storage: Vec<Vec<u8>> = (0..400usize)
            .map(|row_idx| next_hex(&mut rng_state, 24 + (row_idx % 17)))
            .collect();
        let mask: Vec<bool> = (0..400).map(|row_idx| row_idx % 5 >= 2).collect(); // 40% NULL
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.residual_mode(), ResidualMode::Nibble16);
        assert_eq!(block.radix_exception_count(), 0);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "nibble16_40pct_nulls");
    }

    // 8c. Radix64 (base64url) with 40% NULLs -> 0 PFOR exceptions!
    {
        let storage: Vec<Vec<u8>> = (0..400usize)
            .map(|row_idx| {
                (0..28 + (row_idx % 15))
                    .map(|_| B64[((step_rng(&mut rng_state) >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let mask: Vec<bool> = (0..400).map(|row_idx| row_idx % 5 >= 2).collect(); // 40% NULL
        let row_refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&row_refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.residual_mode(), ResidualMode::Radix64);
        assert_eq!(block.radix_exception_count(), 0);
        let expected: Vec<Option<&[u8]>> = row_refs
            .iter()
            .zip(&mask)
            .map(|(&row, &is_valid)| is_valid.then_some(row))
            .collect();
        verify_nullable_block_full(&block, &expected, "radix64_40pct_nulls");
    }
}

/// Zero-overhead invariant: an all-valid validity bitmap produces the exact same wire bytes as
/// non-nullable `encode`, with `has_nulls() == false` and `validity_bitmap() == None`.
#[test]
fn all_valid_bitmap_has_zero_overhead() {
    let rows: Vec<&[u8]> = [b"alpha".as_slice(), b"beta", b"gamma", b"", b"delta"].repeat(30);
    let all_valid = build_validity(&vec![true; rows.len()]);
    let codec = FrseCodec::default();
    let plain_block = codec.encode(&rows).unwrap();
    let masked_block = codec
        .encode_with(
            frse::EncodeInput::slices(&rows).with_validity(&all_valid),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    assert!(!masked_block.has_nulls());
    assert_eq!(masked_block.null_count(), 0);
    assert_eq!(masked_block.validity_bitmap(), None);
    assert_eq!(plain_block.to_bytes(), masked_block.to_bytes());
}

/// Canonical wire rejection tests for malformed validity bitmaps.
#[test]
fn rejects_malformed_validity_bitmaps_on_encode_and_wire() {
    let codec = FrseCodec::default();
    let rows: Vec<&[u8]> = vec![b"a", b"b", b"c", b"d", b"e", b"f", b"g", b"h", b"i"];
    // 9 rows require ceil(9/8) = 2 validity bytes; passing 1 byte must fail cleanly.
    assert!(matches!(
        codec.encode_with(
            frse::EncodeInput::slices(&rows).with_validity(&[0xFF]),
            frse::EncodeOptions::new()
        ),
        Err(CodecError::InvalidInput { .. })
    ));

    // Take a valid nullable wire (9 rows, 1 NULL at row 0 -> validity = [0xFE, 0x01]) and mutate
    // it.
    let validity = build_validity(&[false, true, true, true, true, true, true, true, true]);
    let block = codec
        .encode_with(
            frse::EncodeInput::slices(&rows).with_validity(&validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    let wire = block.to_bytes();
    assert_eq!(wire[6] & 0x01, 0x01); // EXT_HAS_NULLS set
    assert_eq!(wire[11], 0x01); // VALIDITY_TAG_RAW (2 raw bytes)

    // 1. Set dirty trailing bit (bit 1 of byte 1, row index 9 >= num_rows=9).
    let mut dirty_tail = wire.clone();
    dirty_tail[13] |= 0x02;
    assert!(matches!(
        FrseBlock::from_bytes(&dirty_tail, &ReadOptions::default()),
        Err(CodecError::CorruptBlock { .. })
    ));

    // 2. Flip bit 0 to 1 so all 9 rows are valid while EXT_HAS_NULLS is still set (non-canonical).
    let mut all_ones = wire;
    all_ones[12] |= 0x01;
    assert!(matches!(
        FrseBlock::from_bytes(&all_ones, &ReadOptions::default()),
        Err(CodecError::CorruptBlock { .. })
    ));

    // 3. EXT_HAS_NULLS set on a 0-row block must be rejected.
    let mut empty_with_nulls = codec.encode(&[]).unwrap().to_bytes();
    empty_with_nulls[6] |= 0x01;
    assert!(matches!(
        FrseBlock::from_bytes(&empty_with_nulls, &ReadOptions::default()),
        Err(CodecError::CorruptBlock { .. })
    ));
}

/// High-NULL and high-empty analytical columns exercise both `MiniBlockIds::Sparse` (on
/// `WholeDictionary` blocks) and `PackedU32::Sparse` (on `Direct` blocks), achieving strong
/// compression while maintaining exact roundtrip, `FrseBlockRef`, zone maps, and SQL filters.
#[test]
fn sparse_null_and_sparse_empty_columns_roundtrip_and_queries() {
    let codec = FrseCodec::default();
    let num_rows = 2048usize;

    // 1. 93% NULL column with 200 distinct recurring URLs -> `WholeDictionary` +
    //    `MiniBlockIds::Sparse`.
    let mut url_storage: Vec<Vec<u8>> = Vec::with_capacity(num_rows);
    let mut valid_flags: Vec<bool> = Vec::with_capacity(num_rows);
    for row_idx in 0..num_rows {
        if row_idx % 15 == 2 {
            valid_flags.push(true);
            url_storage.push(
                format!("https://example.org/user/{:03}/profile", row_idx % 200).into_bytes(),
            );
        } else {
            valid_flags.push(false);
            url_storage.push(Vec::new());
        }
    }
    let url_refs: Vec<&[u8]> = url_storage.iter().map(Vec::as_slice).collect();
    let validity = build_validity(&valid_flags);
    let block = codec
        .encode_with(
            frse::EncodeInput::slices(&url_refs).with_validity(&validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
    let raw_bytes: usize = url_storage.iter().map(Vec::len).sum();
    assert!(
        block.compressed_bytes() < raw_bytes as u64,
        "sparse WholeDictionary should compress cleanly: {} >= {}",
        block.compressed_bytes(),
        raw_bytes
    );
    let expected_opt: Vec<Option<&[u8]>> = url_refs
        .iter()
        .zip(&valid_flags)
        .map(|(&row, &valid)| valid.then_some(row))
        .collect();
    verify_nullable_block_full(&block, &expected_opt, "sparse_whole_dict_urls");

    // 2. 95% empty non-null column with unique long tokens -> `Direct` + `PackedU32::Sparse`.
    let mut sparse_empty: Vec<Vec<u8>> = Vec::with_capacity(num_rows);
    for row_idx in 0..num_rows {
        if row_idx % 20 == 7 {
            sparse_empty.push(
                format!(
                    "utm_campaign=launch_{row_idx:05}_segment_{:04x}",
                    row_idx * 37
                )
                .into_bytes(),
            );
        } else {
            sparse_empty.push(Vec::new());
        }
    }
    let empty_refs: Vec<&[u8]> = sparse_empty.iter().map(Vec::as_slice).collect();
    let block_direct = codec.encode(&empty_refs).unwrap();
    verify_block_roundtrip_and_queries(&block_direct, &empty_refs, None);
}
