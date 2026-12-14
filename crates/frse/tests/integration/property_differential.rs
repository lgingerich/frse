use crate::{bit_is_set, build_validity};
use frse::{DecodeOptions, FrseCodec, FrsePage};
use proptest::prelude::*;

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
        // 4. Shared `const_prefix` with exact-prefix matches, valid empty strings, NULLs, and
        //    mixed tails (triggers `const_prefix` with `ALLOWS_EMPTY ∈ {0,1}` × Direct/Delta16 ×
        //    Raw/Symbol/Radix).
        (
            prop::sample::select(vec![
                b"https://const-prefix.example.org/api/".to_vec(),
                b"urn:uuid:".to_vec(),
                b"0x".to_vec(),
                b"/".to_vec(),
            ]),
            prop::collection::vec(
                prop::option::weighted(
                    0.85,
                    prop_oneof![
                        2 => Just(None), // valid empty ""
                        2 => Just(Some(Vec::new())), // exact const_prefix match (body_len == 0)
                        6 => prop::collection::vec(
                            prop::sample::select(b"0123456789abcdef".to_vec()),
                            1..36
                        ).prop_map(Some),
                        3 => prop::collection::vec(any::<u8>(), 1..24).prop_map(Some),
                    ],
                ),
                4..96,
            ),
        )
            .prop_map(|(cp, items)| {
                items
                    .into_iter()
                    .map(|opt_row| {
                        opt_row.map(|opt_body| match opt_body {
                            None => Vec::new(),
                            Some(body) => {
                                let mut row = cp.clone();
                                row.extend_from_slice(&body);
                                row
                            }
                        })
                    })
                    .collect()
            }),
        // 5. Nested `LongPrefix` (`17..=72 B`) + unmatched + empty + NULLs (exercises `SymbolTable`
        //    token-0 `LongPrefix` mining, pruning, decode, and NFA/Verdict queries).
        prop::collection::vec(
            (
                0u8..6,
                prop::option::weighted(
                    0.85,
                    prop::collection::vec(
                        prop::sample::select(b"abcdefghijklmnopqrstuvwxyz0123456789/_-".to_vec()),
                        0..32
                    )
                ),
            ),
            8..110
        )
        .prop_map(|items| {
            let prefixes = [
                b"https://service.example.org/v1/".as_slice(),
                b"https://service.example.org/v1/orders/us-east-1/".as_slice(),
                b"https://service.example.org/v2/catalog/eu-west-1/".as_slice(),
                b"arn:aws:lambda:us-west-2:123456789012:function:".as_slice(),
                b"unmatched_".as_slice(),
                b"".as_slice(),
            ];
            items
                .into_iter()
                .map(|(pidx, opt_tail)| {
                    opt_tail.map(|mut tail| {
                        let mut row = prefixes[pidx as usize].to_vec();
                        row.append(&mut tail);
                        row
                    })
                })
                .collect()
        }),
        // 6. `RadixMultiPrefix` (multiple URL/ARN prefixes + hex/Base64url tails + outliers +
        //    NULLs + valid empty rows).
        (
            any::<bool>(),
            prop::collection::vec(
                (
                    0u8..5,
                    prop::option::weighted(0.88, prop::collection::vec(any::<u8>(), 16..33)),
                    any::<bool>(),
                ),
                16..110,
            ),
        )
            .prop_map(|(use_b64, items)| {
                let prefixes = [
                    b"https://s3.us-east-1.example.org/obj/".as_slice(),
                    b"https://s3.eu-west-1.example.org/obj/".as_slice(),
                    b"arn:aws:s3:::prod-lake/blob/".as_slice(),
                    b"gs://archive-bucket/sha/".as_slice(),
                    b"".as_slice(),
                ];
                let alpha: &[u8] = if use_b64 {
                    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                } else {
                    b"0123456789abcdef"
                };
                items
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (pidx, opt_seed, dirty))| {
                        opt_seed.map(|seed| {
                            if pidx == 4 && idx % 17 == 0 {
                                return Vec::new();
                            }
                            let mut row = prefixes[pidx as usize].to_vec();
                            if dirty && idx % 29 == 0 {
                                row.extend_from_slice(b"OUTLIER!?");
                            } else {
                                for b in seed {
                                    row.push(alpha[(b as usize) % alpha.len()]);
                                }
                            }
                            row
                        })
                    })
                    .collect()
            }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        ..ProptestConfig::default()
    })]

    /// Differential property test: compare FRSE
    /// encode/decode/wire/ref/range/indices/filters/pruning against naive `Vec<Option<Vec<u8>>>`
    /// ground truth across both `store_validity(true)` and `store_validity(false)`.
    #[test]
    fn differential_roundtrip_columnar_ref_and_queries(
        column in arbitrary_column(),
        checksum in any::<bool>(),
        use_u8_only in any::<bool>(),
        store_validity in any::<bool>(),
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
            .with_checksum(checksum)
            .with_store_validity(store_validity);
        let codec = FrseCodec::with_config(config);
        let mut input = frse::EncodeInput::slices(&raw_slices);
        if has_any_null {
            input = input.with_validity(validity_bytes.as_slice());
        }
        let buf = codec.encode_with(input).unwrap();

        // When `store_validity(false)`, NULLs are stored as valid empty `b""` (except all-NULL
        // blocks without validity still decode every row as valid `b""`).
        let expected_col: Vec<Option<Vec<u8>>> = if store_validity {
            column
        } else {
            column
                .into_iter()
                .map(|opt| Some(opt.unwrap_or_default()))
                .collect()
        };
        let expected_has_nulls = store_validity && has_any_null;

        // 1. Wire roundtrip + exact accounting + trusted/checksummed/untrusted parity.
        let wire = buf.as_bytes();
        prop_assert_eq!(buf.compressed_bytes(), wire.len());
        let roundtrip = FrsePage::open(wire, &DecodeOptions::default()).unwrap();
        let trusted = FrsePage::open_trusted(wire).unwrap();
        if checksum {
            trusted.verify_checksum().unwrap();
        }
        prop_assert_eq!(trusted.row_count() as usize, expected_col.len());
        prop_assert_eq!(trusted.has_nulls(), expected_has_nulls);

        // 2. Sequential decode_all, range, indices, exact RA.
        let mut decoded_data = Vec::new();
        let mut offsets = Vec::new();
        roundtrip.decode().all(&mut decoded_data, &mut offsets);
        prop_assert_eq!(offsets.len(), expected_col.len() + 1);

        let mut row_buf = Vec::new();
        for (row_idx, expected_opt) in (0u32..).zip(&expected_col) {
            prop_assert_eq!(roundtrip.rows().is_valid(row_idx).unwrap(), expected_opt.is_some());
            let row = row_idx as usize;
            let actual = &decoded_data[offsets[row] as usize..offsets[row + 1] as usize];
            let valid = roundtrip.decode().row(row_idx, &mut row_buf).unwrap();
            let mut exact_buf = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
            let exact_result = roundtrip.decode().row_into(row_idx, &mut exact_buf).unwrap();
            let mut ref_exact_buf = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
            let ref_result = trusted.decode().row_into(row_idx, &mut ref_exact_buf).unwrap();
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

        if !expected_col.is_empty() {
            let num_rows = u32::try_from(expected_col.len()).unwrap();
            let mid = num_rows / 2;
            let mut range_data = Vec::new();
            let mut range_offsets = Vec::new();
            roundtrip
                .decode().range(mid..num_rows, &mut range_data, &mut range_offsets)
                .unwrap();
            for (local_idx, row_idx) in (mid..num_rows).enumerate() {
                let (start, end) = (range_offsets[local_idx], range_offsets[local_idx + 1]);
                let actual = &range_data[start as usize..end as usize];
                prop_assert_eq!(actual, expected_col[row_idx as usize].as_deref().unwrap_or(&[]));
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
                prop_assert_eq!(actual, expected_col[row_id as usize].as_deref().unwrap_or(&[]));
            }
        }

        // 3. Zone-map / pruning zero-false-negative invariant.
        let true_min = expected_col.iter().filter_map(Option::as_deref).min();
        let true_max = expected_col.iter().filter_map(Option::as_deref).max();
        let expected_mm = true_min
            .zip(true_max)
            .map(|(lo, hi)| (lo.to_vec(), hi.to_vec()));
        prop_assert_eq!(roundtrip.compute_min_max(), expected_mm);
        for row in expected_col.iter().filter_map(Option::as_deref) {
            prop_assert!(roundtrip.prune().might_contain(row));
            prop_assert!(trusted.prune().might_contain(row));
            prop_assert!(trusted.prune().might_contain_prefix(&row[..row.len() / 2]));
            let mut sub_like = vec![b'%'];
            for &b in &row[row.len() / 2..] {
                if matches!(b, b'%' | b'_' | b'\\') {
                    sub_like.push(b'\\');
                }
                sub_like.push(b);
            }
            prop_assert!(trusted.prune().might_contain_like(&sub_like));
        }

        // 4. Filter operators with & without selection_mask match naive ground truth.
        let word_count = expected_col.len().div_ceil(64);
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

            let mut filter = roundtrip.filter();
            if let Some(sel_mask) = selection_mask {
                filter = filter.with_selection_mask(sel_mask);
            }
            filter
                .eq(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx) && opt_row.as_deref() == Some(probe.as_slice())
                );
            }
            filter
                .ne(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row != probe.as_slice())
                );
            }
            filter
                .lt(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row < probe.as_slice())
                );
            }
            filter
                .le(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row <= probe.as_slice())
                );
            }
            filter
                .starts_with(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row.starts_with(&probe))
                );
            }
            filter
                .ends_with(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                prop_assert_eq!(
                    bit_is_set(&bitmap, row_idx),
                    is_allowed(row_idx)
                        && opt_row.as_deref().is_some_and(|row| row.ends_with(&probe))
                );
            }
            filter
                .contains(&probe, &mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
                let expected_match = is_allowed(row_idx)
                    && opt_row.as_deref().is_some_and(|row| {
                        probe.is_empty()
                            || row.windows(probe.len()).any(|window| window == probe.as_slice())
                    });
                prop_assert_eq!(bit_is_set(&bitmap, row_idx), expected_match);
            }
            filter
                .is_null(&mut bitmap)
                .expect("selection mask covers every row");
            for (row_idx, opt_row) in expected_col.iter().enumerate() {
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
        let _ = FrsePage::open(&data, &DecodeOptions::default());
        if let Ok(page) = FrsePage::open_trusted(&data) {
            let _ = page.verify_checksum();
        }
    }
}
