use frse::{FrseBlock, FrseBlockRef, FrseCodec, ReadOptions, SeedDictionary};
use proptest::prelude::*;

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

/// Strategy producing columns exercising SIMD boundary lengths (0, 1, 7, 8, 12, 13, 15, 16, 17,
/// 31, 32, 33, 48, 63, 64, 65), structured prefixes, hex/UUID + PFOR outliers, and arbitrary bytes.
fn arbitrary_column() -> impl Strategy<Value = Vec<Option<Vec<u8>>>> {
    let boundary_lengths = prop::sample::select(vec![
        0usize, 1, 2, 7, 8, 12, 13, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65,
    ]);
    prop_oneof![
        // 1. General arbitrary binary + UTF-8 rows with SIMD boundary lengths & random NULLs.
        prop::collection::vec(
            prop::option::weighted(
                0.82,
                boundary_lengths.prop_flat_map(|len| prop::collection::vec(any::<u8>(), len)),
            ),
            0..90
        ),
        // 2. Structured prefix + suffix (triggers PrefixDictionary / Stride8Prefix + Symbol /
        //    Nibble16 + PFOR).
        prop::collection::vec(
            (
                0u8..4,
                prop::option::weighted(
                    0.85,
                    prop::collection::vec(
                        prop::sample::select(b"0123456789abcdef".to_vec()),
                        0..40
                    )
                ),
                any::<bool>(),
            ),
            1..96
        )
        .prop_map(|items| {
            let prefixes = [
                b"https://alpha.example.org/v1/".as_slice(),
                b"https://beta.example.org/v2/".as_slice(),
                b"arn:aws:s3:::prod-bucket/".as_slice(),
                b"".as_slice(),
            ];
            items
                .into_iter()
                .enumerate()
                .map(|(row_idx, (prefix_idx, opt_suffix, make_dirty))| {
                    opt_suffix.map(|mut suffix| {
                        let mut row = prefixes[prefix_idx as usize].to_vec();
                        if make_dirty && row_idx % 23 == 0 {
                            row.extend_from_slice(b"N/A!dirty");
                        } else {
                            row.append(&mut suffix);
                        }
                        row
                    })
                })
                .collect()
        }),
        // 3. Low-cardinality WholeDictionary with NULLs and "".
        prop::collection::vec(
            prop::sample::select(vec![
                None,
                Some(Vec::new()),
                Some(b"small".to_vec()),
                Some(b"twelve_bytes".to_vec()),
                Some(b"longer_than_twelve_bytes_value_A".to_vec()),
                Some(b"longer_than_twelve_bytes_value_B".to_vec()),
            ]),
            0..96
        ),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 48,
        ..ProptestConfig::default()
    })]

    /// Differential property test: compare FRSE
    /// encode/decode/wire/ref/range/indices/filters/pruning against naive `Vec<Option<Vec<u8>>>`
    /// ground truth.
    #[test]
    fn differential_roundtrip_columnar_ref_and_queries(
        column in arbitrary_column(),
        checksum in any::<bool>(),
        use_u8_only in any::<bool>(),
        probe in prop::collection::vec(any::<u8>(), 0..20),
    ) {
        let raw_slices: Vec<&[u8]> = column
            .iter()
            .map(|opt| opt.as_deref().unwrap_or(&[]))
            .collect();
        let mask: Vec<bool> = column.iter().map(Option::is_some).collect();
        let has_any_null = mask.iter().any(|&valid| !valid);
        let validity_bytes = build_validity(&mask);

        let config = crate::test_config(if use_u8_only { 256 } else { 1024 }, 2)
            .with_checksum(checksum);
        let codec = FrseCodec::with_config(config);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&raw_slices).with_optional_validity(has_any_null.then_some(validity_bytes.as_slice())), frse::EncodeOptions::new())
            .unwrap();

        // 1. Wire roundtrip + exact accounting + framing + FrseBlockRef parity.
        let wire = block.to_bytes();
        prop_assert_eq!(block.compressed_bytes(), wire.len() as u64);
        let roundtrip = FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap();
        prop_assert_eq!(roundtrip.to_bytes(), wire.as_slice());

        let block_ref = if checksum {
            FrseBlockRef::from_bytes_checksummed(&wire, &ReadOptions::default()).unwrap()
        } else {
            FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap()
        };
        prop_assert_eq!(block_ref.row_count() as usize, column.len());
        prop_assert_eq!(
            block_ref.null_count() as usize,
            column.iter().filter(|opt| opt.is_none()).count()
        );

        // 2. Sequential decode_all, range, indices, exact RA.
        let mut decoded_data = Vec::new();
        let mut offsets = Vec::new();
        roundtrip.decode().all(&mut decoded_data, &mut offsets);
        prop_assert_eq!(offsets.len(), column.len() + 1);

        let mut row_buf = Vec::new();
        for (row_idx, expected_opt) in (0u32..).zip(&column) {
            prop_assert_eq!(roundtrip.is_valid(row_idx).unwrap(), expected_opt.is_some());
            let row = row_idx as usize;
            let actual = &decoded_data[offsets[row] as usize..offsets[row + 1] as usize];
            let valid = roundtrip.decode().row(row_idx, &mut row_buf).unwrap();
            let mut exact_buf = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
            let exact_result = roundtrip.decode().row_into(row_idx, &mut exact_buf).unwrap();
            let mut ref_exact_buf = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
            let ref_result = block_ref
                .as_block()
                .unwrap()
                .decode()
                .row_into(row_idx, &mut ref_exact_buf)
                .unwrap();
            match expected_opt {
                Some(expected_bytes) => {
                    prop_assert_eq!(actual, expected_bytes.as_slice());
                    prop_assert!(valid);
                    prop_assert_eq!(row_buf.as_slice(), expected_bytes.as_slice());
                    prop_assert_eq!(
                        exact_result.map(|len| len as usize),
                        Some(expected_bytes.len())
                    );
                    prop_assert_eq!(exact_buf.as_slice(), expected_bytes.as_slice());
                    prop_assert_eq!(
                        ref_result.map(|len| len as usize),
                        Some(expected_bytes.len())
                    );
                    prop_assert_eq!(ref_exact_buf.as_slice(), expected_bytes.as_slice());
                }
                None => {
                    prop_assert!(actual.is_empty());
                    prop_assert!(!valid);
                    prop_assert_eq!(exact_result, None);
                    prop_assert_eq!(ref_result, None);
                }
            }
        }

        if !column.is_empty() {
            let num_rows = u32::try_from(column.len()).unwrap();
            let mid = num_rows / 2;
            let mut range_data = Vec::new();
            let mut range_offsets = Vec::new();
            roundtrip
                .decode().range(mid..num_rows, &mut range_data, &mut range_offsets)
                .unwrap();
            for (local_idx, row_idx) in (mid..num_rows).enumerate() {
                let (start, end) = (range_offsets[local_idx], range_offsets[local_idx + 1]);
                let actual = &range_data[start as usize..end as usize];
                prop_assert_eq!(actual, column[row_idx as usize].as_deref().unwrap_or(&[]));
            }

            let indices: Vec<u32> = vec![num_rows - 1, 0, mid, 0];
            let mut indexed_data = Vec::new();
            let mut indexed_offsets = Vec::new();
            roundtrip
                .decode().indices(&indices, &mut indexed_data, &mut indexed_offsets)
                .unwrap();
            for (local_idx, &row_id) in indices.iter().enumerate() {
                let actual = &indexed_data
                    [indexed_offsets[local_idx] as usize..indexed_offsets[local_idx + 1] as usize];
                prop_assert_eq!(actual, column[row_id as usize].as_deref().unwrap_or(&[]));
            }
        }

        // 3. Zone-map / pruning zero-false-negative invariant.
        let true_min = column.iter().filter_map(Option::as_deref).min();
        let true_max = column.iter().filter_map(Option::as_deref).max();
        prop_assert_eq!(roundtrip.prune().value_min(), true_min);
        prop_assert_eq!(roundtrip.prune().value_max(), true_max);
        for row in column.iter().filter_map(Option::as_deref) {
            prop_assert!(roundtrip.prune().might_contain(row));
            prop_assert!(block_ref.might_contain(row));
            prop_assert!(block_ref.might_contain_prefix(&row[..row.len() / 2]));
            prop_assert!(block_ref.might_contain_substring(&row[row.len() / 2..]));
        }

        // 4. Filter operators with & without selection_mask match naive ground truth.
        let word_count = column.len().div_ceil(64);
        let alternating_mask = vec![0x5555_AAAA_5555_AAAAu64; word_count];
        let mut bitmap = Vec::new();
        for selection_mask in [None, Some(alternating_mask.as_slice())] {
            let is_allowed = |row_idx: usize| match selection_mask {
                None => true,
                Some(mask_words) => {
                    (row_idx >> 6) < mask_words.len()
                        && ((mask_words[row_idx >> 6] >> (row_idx & 63)) & 1) != 0
                }
            };

            roundtrip
                .filter().with_optional_selection_mask(selection_mask).eq(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx) && opt_row.as_deref() == Some(probe.as_slice())
                );
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).ne(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row != probe.as_slice())
                );
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).lt(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row < probe.as_slice())
                );
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).le(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row <= probe.as_slice())
                );
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).starts_with(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row.starts_with(&probe))
                );
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).ends_with(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row.ends_with(&probe))
                );
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).contains(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                let expected_match = is_allowed(row_idx)
                    && opt_row.as_deref().is_some_and(|row| {
                        probe.is_empty()
                            || row.windows(probe.len()).any(|window| window == probe.as_slice())
                    });
                prop_assert_eq!(bit_is_set(&bitmap, row_idx), expected_match);
            }
            roundtrip
                .filter().with_optional_selection_mask(selection_mask).is_null(&mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in column.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx) && opt_row.is_none()
                );
            }
        }
    }

    /// Arbitrary untrusted bytes must NEVER panic in any deserialization entry point.
    #[test]
    fn arbitrary_untrusted_bytes_never_panic(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let _ = FrseBlock::from_bytes(&data, &ReadOptions::default());
        let _ = FrseBlockRef::from_bytes_trusted(&data, &ReadOptions::default());
        let _ = FrseBlockRef::from_bytes_checksummed(&data, &ReadOptions::default());
        let _ = SeedDictionary::from_bytes(&data);
    }
}
