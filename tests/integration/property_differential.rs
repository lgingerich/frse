use frse::{FrseBlock, FrseBlockRef, FrseCodec, ReadOptions, SeedDictionary};
use proptest::prelude::*;

fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0u8; mask.len().div_ceil(8)];
    for (i, &valid) in mask.iter().enumerate() {
        if valid {
            bytes[i >> 3] |= 1u8 << (i & 7);
        }
    }
    bytes
}

fn bit_is_set(bm: &[u64], row: usize) -> bool {
    ((bm[row >> 6] >> (row & 63)) & 1) != 0
}

/// Strategy producing columns exercising SIMD boundary lengths (0, 1, 7, 8, 12, 13, 15, 16, 17,
/// 31, 32, 33, 48, 63, 64, 65), structured prefixes, hex/UUID + PFOR outliers, and arbitrary bytes.
fn arb_column() -> impl Strategy<Value = Vec<Option<Vec<u8>>>> {
    let boundary_lens = prop::sample::select(vec![
        0usize, 1, 2, 7, 8, 12, 13, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65,
    ]);
    prop_oneof![
        // 1. General arbitrary binary + UTF-8 rows with SIMD boundary lengths & random NULLs.
        prop::collection::vec(
            prop::option::weighted(
                0.82,
                boundary_lens.prop_flat_map(|len| prop::collection::vec(any::<u8>(), len)),
            ),
            0..90
        ),
        // 2. Structured prefix + suffix (triggers PrefixDict / Stride8Prefix + Sym / Nibble16 + PFOR).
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
                .map(|(i, (p, opt_suf, make_dirty))| {
                    opt_suf.map(|mut suf| {
                        let mut row = prefixes[p as usize].to_vec();
                        if make_dirty && i % 23 == 0 {
                            row.extend_from_slice(b"N/A!dirty");
                        } else {
                            row.append(&mut suf);
                        }
                        row
                    })
                })
                .collect()
        }),
        // 3. Low-cardinality WholeDict with NULLs and "".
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

    /// Differential property test: compare FRSE encode/decode/wire/ref/range/indices/filters/pruning
    /// against naive `Vec<Option<Vec<u8>>>` ground truth.
    #[test]
    fn differential_roundtrip_columnar_ref_and_queries(
        col in arb_column(),
        checksum in any::<bool>(),
        use_u8_only in any::<bool>(),
        probe in prop::collection::vec(any::<u8>(), 0..20),
    ) {
        let raw_slices: Vec<&[u8]> = col
            .iter()
            .map(|o| o.as_deref().unwrap_or(&[]))
            .collect();
        let mask: Vec<bool> = col.iter().map(Option::is_some).collect();
        let has_any_null = mask.iter().any(|&v| !v);
        let val_bytes = build_validity(&mask);

        let cfg = crate::test_config(if use_u8_only { 256 } else { 1024 }, 2).with_checksum(checksum);
        let codec = FrseCodec::with_config(cfg);
        let blk = codec
            .encode_nullable(&raw_slices, has_any_null.then_some(val_bytes.as_slice()))
            .unwrap();

        // 1. Wire roundtrip + exact accounting + framing + FrseBlockRef parity.
        let wire = blk.to_bytes();
        prop_assert_eq!(blk.compressed_bytes(), wire.len());
        let rt = FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap();
        prop_assert_eq!(rt.to_bytes(), wire.as_slice());

        let bref = if checksum {
            FrseBlockRef::from_bytes_checksummed(&wire, &ReadOptions::default()).unwrap()
        } else {
            FrseBlockRef::from_bytes(&wire, &ReadOptions::default()).unwrap()
        };
        prop_assert_eq!(bref.num_rows(), col.len());
        prop_assert_eq!(bref.null_count(), col.iter().filter(|o| o.is_none()).count());

        // 2. Sequential decode_all, range, indices, exact RA.
        let mut out = Vec::new();
        let mut offs = Vec::new();
        rt.decode_all(&mut out, &mut offs);
        prop_assert_eq!(offs.len(), col.len() + 1);

        let mut row_buf = Vec::new();
        for (i, want) in col.iter().enumerate() {
            prop_assert_eq!(rt.is_valid(i).unwrap(), want.is_some());
            let got = &out[offs[i] as usize..offs[i + 1] as usize];
            let valid = rt.decode_row(i, &mut row_buf).unwrap();
            let mut exact = vec![0u8; want.as_ref().map_or(0, Vec::len)];
            let exact_res = rt.decode_row_exact(i, &mut exact).unwrap();
            let mut ref_exact = vec![0u8; want.as_ref().map_or(0, Vec::len)];
            let ref_res = bref.decode_row_exact(i, &mut ref_exact).unwrap();
            match want {
                Some(w) => {
                    prop_assert_eq!(got, w.as_slice());
                    prop_assert!(valid);
                    prop_assert_eq!(row_buf.as_slice(), w.as_slice());
                    prop_assert_eq!(exact_res, Some(w.len()));
                    prop_assert_eq!(exact.as_slice(), w.as_slice());
                    prop_assert_eq!(ref_res, Some(w.len()));
                    prop_assert_eq!(ref_exact.as_slice(), w.as_slice());
                }
                None => {
                    prop_assert!(got.is_empty());
                    prop_assert!(!valid);
                    prop_assert_eq!(exact_res, None);
                    prop_assert_eq!(ref_res, None);
                }
            }
        }

        if !col.is_empty() {
            let mid = col.len() / 2;
            let mut rout = Vec::new();
            let mut roffs = Vec::new();
            rt.decode_range(mid..col.len(), &mut rout, &mut roffs).unwrap();
            for (k, i) in (mid..col.len()).enumerate() {
                let got = &rout[roffs[k] as usize..roffs[k + 1] as usize];
                prop_assert_eq!(got, col[i].as_deref().unwrap_or(&[]));
            }

            let idxs: Vec<u32> = [col.len() - 1, 0, mid, 0].into_iter().map(|x| x as u32).collect();
            let mut iout = Vec::new();
            let mut ioffs = Vec::new();
            rt.decode_indices(&idxs, &mut iout, &mut ioffs).unwrap();
            for (k, &row_id) in idxs.iter().enumerate() {
                let got = &iout[ioffs[k] as usize..ioffs[k + 1] as usize];
                prop_assert_eq!(got, col[row_id as usize].as_deref().unwrap_or(&[]));
            }
        }

        // 3. Zone-map / pruning zero-false-negative invariant.
        let true_min = col.iter().filter_map(Option::as_deref).min();
        let true_max = col.iter().filter_map(Option::as_deref).max();
        prop_assert_eq!(rt.min_value(), true_min);
        prop_assert_eq!(rt.max_value(), true_max);
        prop_assert_eq!(bref.min_value().unwrap(), true_min);
        prop_assert_eq!(bref.max_value().unwrap(), true_max);
        for row in col.iter().filter_map(Option::as_deref) {
            prop_assert!(rt.might_contain(row));
            prop_assert!(bref.might_contain(row).unwrap());
        }

        // 4. Filter operators with & without in_mask match naive ground truth.
        let nw = col.len().div_ceil(64);
        let alt_mask = vec![0x5555_AAAA_5555_AAAAu64; nw];
        let mut bm = Vec::new();
        for in_mask in [None, Some(alt_mask.as_slice())] {
            let allowed = |i: usize| match in_mask {
                None => true,
                Some(m) => (i >> 6) < m.len() && ((m[i >> 6] >> (i & 63)) & 1) != 0,
            };

            rt.filter_eq(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.as_deref() == Some(probe.as_slice()));
            }
            rt.filter_ne(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.as_deref().is_some_and(|r| r != probe.as_slice()));
            }
            rt.filter_lt(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.as_deref().is_some_and(|r| r < probe.as_slice()));
            }
            rt.filter_le(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.as_deref().is_some_and(|r| r <= probe.as_slice()));
            }
            rt.filter_starts_with(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.as_deref().is_some_and(|r| r.starts_with(&probe)));
            }
            rt.filter_ends_with(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.as_deref().is_some_and(|r| r.ends_with(&probe)));
            }
            rt.filter_contains(&probe, in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                let want = allowed(i) && opt.as_deref().is_some_and(|r| {
                    probe.is_empty() || r.windows(probe.len()).any(|w| w == probe.as_slice())
                });
                prop_assert_eq!(bit_is_set(&bm, i), want);
            }
            rt.filter_is_null(in_mask, &mut bm);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(bit_is_set(&bm, i), allowed(i) && opt.is_none());
            }
        }
    }

    /// Arbitrary untrusted bytes must NEVER panic in any deserialization entry point.
    #[test]
    fn arbitrary_untrusted_bytes_never_panic(data in prop::collection::vec(any::<u8>(), 0..512)) {
        let _ = FrseBlock::from_bytes(&data, &ReadOptions::default());
        let _ = FrseBlockRef::from_bytes(&data, &ReadOptions::default());
        let _ = FrseBlockRef::from_bytes_checksummed(&data, &ReadOptions::default());
        let _ = SeedDictionary::from_bytes(&data);
    }
}
