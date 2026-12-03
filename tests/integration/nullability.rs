use frse::{AnchorMode, CodecConfig, CodecError, FrseBlock, FrseCodec, ReadOptions, ResidualMode};
use std::cmp::Ordering;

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

fn assert_bm(rows: &[Option<&[u8]>], bm: &[u64], pred: impl Fn(Option<&[u8]>) -> bool, ctx: &str) {
    assert_eq!(bm.len(), rows.len().div_ceil(64), "{ctx}: word count");
    for (i, &opt) in rows.iter().enumerate() {
        assert_eq!(bit_is_set(bm, i), pred(opt), "{ctx}: row {i}");
    }
    let rem = rows.len() % 64;
    if rem != 0
        && let Some(&last) = bm.last()
    {
        assert_eq!(last >> rem, 0, "{ctx}: dirty tail bits");
    }
}

fn verify_nullable_block_full(blk: &FrseBlock, expected: &[Option<&[u8]>], label: &str) {
    let n = expected.len();
    let want_nulls = expected.iter().filter(|o| o.is_none()).count();
    assert_eq!(blk.num_rows(), n, "{label}: num_rows");
    assert_eq!(blk.null_count(), want_nulls, "{label}: null_count");
    assert_eq!(blk.has_nulls(), want_nulls > 0, "{label}: has_nulls");

    // Wire roundtrip & exact accounting.
    let wire = blk.to_bytes();
    assert_eq!(blk.compressed_bytes(), wire.len(), "{label}: wire len");
    let rt = FrseBlock::from_bytes(&wire, &ReadOptions::default())
        .expect("nullable wire roundtrip must succeed");
    assert_eq!(rt.null_count(), want_nulls, "{label}: rt null_count");
    assert_eq!(rt.to_bytes(), wire, "{label}: rt canonical wire");

    for (tag, b) in [("orig", blk), ("rt", &rt)] {
        // Sequential decode_all + validity bitmap.
        let mut out = Vec::new();
        let mut offs = Vec::new();
        b.decode_all(&mut out, &mut offs);
        assert_eq!(offs.len(), n + 1);
        for (i, &want) in expected.iter().enumerate() {
            assert_eq!(
                b.is_valid(i).unwrap(),
                want.is_some(),
                "{label}/{tag}: is_valid({i})"
            );
            assert_eq!(
                b.is_null(i).unwrap(),
                want.is_none(),
                "{label}/{tag}: is_null({i})"
            );
            let slice = &out[offs[i] as usize..offs[i + 1] as usize];
            match want {
                Some(w) => {
                    assert_eq!(slice, w, "{label}/{tag}: decode_all row {i}");
                    assert_eq!(
                        b.byte_len(i).unwrap(),
                        w.len(),
                        "{label}/{tag}: byte_len({i})"
                    );
                }
                None => {
                    assert!(
                        slice.is_empty(),
                        "{label}/{tag}: NULL decode_all slice must be empty"
                    );
                    assert_eq!(
                        b.byte_len(i).unwrap(),
                        0,
                        "{label}/{tag}: NULL byte_len({i})"
                    );
                }
            }
        }

        // O(1) decode_row / decode_row_into_slice / decode_row_exact.
        let mut row_buf = Vec::new();
        let mut padded = vec![0u8; b.max_row_len() + 64];
        for (i, &want) in expected.iter().enumerate() {
            let valid = b.decode_row(i, &mut row_buf).unwrap();
            let slice_res = b.decode_row_into_slice(i, &mut padded).unwrap();
            let mut exact = vec![0u8; want.map_or(0, |w| w.len())];
            let exact_res = b.decode_row_exact(i, &mut exact).unwrap();
            match want {
                Some(w) => {
                    assert!(valid, "{label}/{tag}: decode_row({i}) should be valid");
                    assert_eq!(row_buf.as_slice(), w);
                    assert_eq!(slice_res, Some(w.len()));
                    assert_eq!(&padded[..w.len()], w);
                    assert_eq!(exact_res, Some(w.len()));
                    assert_eq!(exact.as_slice(), w);
                    assert!(b.hash_row(i).unwrap().is_some());
                }
                None => {
                    assert!(!valid, "{label}/{tag}: decode_row({i}) should be NULL");
                    assert!(row_buf.is_empty());
                    assert_eq!(slice_res, None);
                    assert_eq!(exact_res, None);
                    assert_eq!(b.hash_row(i).unwrap(), None);
                }
            }
        }

        // SQL 3-valued scalar predicates.
        let first_valid = expected.iter().position(Option::is_some);
        let first_null = expected.iter().position(Option::is_none);
        if let Some(ni) = first_null {
            assert!(
                !b.eq(ni, b"").unwrap(),
                "{label}: NULL == \"\" must be false"
            );
            assert!(
                !b.ne(ni, b"").unwrap(),
                "{label}: NULL != \"\" must be false"
            );
            assert!(!b.lt(ni, b"z").unwrap(), "{label}: NULL < z must be false");
            assert!(!b.le(ni, b"z").unwrap(), "{label}: NULL <= z must be false");
            assert!(
                !b.gt(ni, b"").unwrap(),
                "{label}: NULL > \"\" must be false"
            );
            assert!(
                !b.ge(ni, b"").unwrap(),
                "{label}: NULL >= \"\" must be false"
            );
            assert!(
                !b.starts_with(ni, b"").unwrap(),
                "{label}: NULL starts_with \"\" must be false"
            );
            assert!(
                !b.ends_with(ni, b"").unwrap(),
                "{label}: NULL ends_with \"\" must be false"
            );
            assert!(
                !b.contains(ni, b"").unwrap(),
                "{label}: NULL contains \"\" must be false"
            );
            assert_eq!(b.cmp_bound(ni, b"").unwrap(), None);
            assert!(
                !b.row_eq(ni, ni).unwrap(),
                "{label}: NULL == NULL must be false in SQL"
            );
            assert_eq!(b.cmp_rows(ni, ni).unwrap(), None);
            if let Some(vi) = first_valid {
                assert!(!b.row_eq(ni, vi).unwrap());
                assert!(!b.row_eq(vi, ni).unwrap());
                assert_eq!(b.cmp_rows(ni, vi).unwrap(), None);
                assert_eq!(b.cmp_rows(vi, ni).unwrap(), None);
            }
        }
        if let Some(vi) = first_valid {
            let v = expected[vi].unwrap();
            assert!(b.eq(vi, v).unwrap());
            assert!(!b.ne(vi, v).unwrap());
            assert_eq!(b.cmp_bound(vi, v).unwrap(), Some(Ordering::Equal));
            assert!(b.row_eq(vi, vi).unwrap());
            assert_eq!(b.cmp_rows(vi, vi).unwrap(), Some(Ordering::Equal));
        }

        // SQL 3-valued filter predicates (NULL always produces 0 except filter_is_null).
        let mut bm = Vec::new();
        b.filter_is_null(None, &mut bm);
        assert_bm(
            expected,
            &bm,
            |o| o.is_none(),
            &format!("{label}/{tag}/is_null"),
        );

        b.filter_is_not_null(None, &mut bm);
        assert_bm(
            expected,
            &bm,
            |o| o.is_some(),
            &format!("{label}/{tag}/is_not_null"),
        );

        let mut probes: Vec<&[u8]> = vec![b"", b"a", b"zzzz_absent"];
        if let Some(vi) = first_valid
            && let Some(v) = expected[vi]
        {
            probes.push(v);
            if v.len() >= 3 {
                probes.push(&v[..2]);
                probes.push(&v[v.len() - 2..]);
            }
        }
        for probe in probes {
            b.filter_eq(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o == Some(probe),
                &format!("{label}/{tag}/eq"),
            );

            b.filter_ne(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r != probe),
                &format!("{label}/{tag}/ne"),
            );

            b.filter_lt(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r < probe),
                &format!("{label}/{tag}/lt"),
            );

            b.filter_le(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r <= probe),
                &format!("{label}/{tag}/le"),
            );

            b.filter_gt(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r > probe),
                &format!("{label}/{tag}/gt"),
            );

            b.filter_ge(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r >= probe),
                &format!("{label}/{tag}/ge"),
            );

            b.filter_starts_with(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r.starts_with(probe)),
                &format!("{label}/{tag}/sw"),
            );

            b.filter_ends_with(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| o.is_some_and(|r| r.ends_with(probe)),
                &format!("{label}/{tag}/ew"),
            );

            b.filter_contains(probe, None, &mut bm);
            assert_bm(
                expected,
                &bm,
                |o| {
                    o.is_some_and(|r| {
                        probe.is_empty() || r.windows(probe.len()).any(|w| w == probe)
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
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    fn step(r: &mut u64) -> u64 {
        *r = r
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *r
    }
    fn next_hex(r: &mut u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| b"0123456789abcdef"[(step(r) >> 60) as usize])
            .collect()
    }
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // 1. All-NULL block (0 valid rows, 130 NULL rows) -> Direct + Empty.
    {
        let raw = vec![b"ignored_for_null".as_slice(); 130];
        let val = build_validity(&[false; 130]);
        let blk = codec.encode_nullable(&raw, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Empty);
        assert_eq!(blk.null_count(), 130);
        assert_eq!(blk.min_value(), None);
        assert_eq!(blk.max_value(), None);
        let exp = vec![None; 130];
        verify_nullable_block_full(&blk, &exp, "all_null");
    }

    // 2. Mix of NULL and "" (empty string) only -> must distinguish NULL from ""!
    {
        let raw = vec![b"".as_slice(); 128];
        let mask: Vec<bool> = (0..128).map(|i| i % 2 == 0).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&raw, Some(&val)).unwrap();
        let exp: Vec<Option<&[u8]>> = mask.iter().map(|&v| v.then_some(b"".as_slice())).collect();
        verify_nullable_block_full(&blk, &exp, "null_vs_empty_only");
        assert_eq!(blk.min_value(), Some(b"".as_slice()));
        assert_eq!(blk.max_value(), Some(b"".as_slice()));
    }

    // 3. WholeDict with NULLs AND valid "" (plus a variant where "" is NOT a valid row).
    for include_empty_row in [false, true] {
        let vocab: &[&[u8]] = &[b"alpha_cat", b"beta_cat", b"gamma_cat", b"delta_cat"];
        let mut storage: Vec<Vec<u8>> = Vec::with_capacity(200);
        let mut mask = Vec::with_capacity(200);
        for i in 0..200usize {
            if i % 5 == 0 {
                storage.push(b"should_be_ignored".to_vec());
                mask.push(false);
            } else if include_empty_row && i % 17 == 1 {
                storage.push(Vec::new());
                mask.push(true);
            } else {
                storage.push(vocab[i % vocab.len()].to_vec());
                mask.push(true);
            }
        }
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::WholeDict);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, &format!("whole_dict/empty={include_empty_row}"));
        if include_empty_row {
            assert_eq!(blk.min_value(), Some(b"".as_slice()));
        } else {
            // Even if WholeDict uses "" internally for NULL slots, min_value must be "alpha_cat"!
            assert_eq!(blk.min_value(), Some(b"alpha_cat".as_slice()));
        }
        assert_eq!(blk.max_value(), Some(b"gamma_cat".as_slice()));
    }

    // 4. Direct + Raw (short high-entropy binary rows) with dense NULLs + "".
    {
        let mut storage: Vec<Vec<u8>> = (0..180usize)
            .map(|i| {
                if i == 11 {
                    Vec::new()
                } else {
                    vec![
                        i as u8,
                        (step(&mut rng) >> 56) as u8,
                        (step(&mut rng) >> 56) as u8,
                        (step(&mut rng) >> 56) as u8,
                        (step(&mut rng) >> 56) as u8,
                    ]
                }
            })
            .collect();
        let mask: Vec<bool> = (0..180).map(|i| i % 3 != 0).collect();
        // Put garbage in a NULL slot to verify encoder ignores NULL payload bytes.
        storage[0] = b"MUST_NOT_APPEAR".to_vec();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Direct);
        assert_eq!(blk.residual_mode(), ResidualMode::Raw);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "direct_raw_nullable");
    }

    // 5. Direct + Sym (U8 and U12) with sparse & dense NULLs.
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
            .map(|i| {
                if i == 7 {
                    Vec::new()
                } else {
                    format!(
                        "r{i:03}:{}-{}-{}-msg_{:04}",
                        words[i % words.len()],
                        words[(i * 3 + 1) % words.len()],
                        words[(i * 5 + 2) % words.len()],
                        (i * 97) % 1000
                    )
                    .into_bytes()
                }
            })
            .collect();
        let mask: Vec<bool> = (0..300).map(|i| i % 4 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Direct);
        assert_eq!(blk.residual_mode(), ResidualMode::Sym);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "direct_sym_nullable");
    }

    // 6. PrefixDict + Sym with NULLs + "".
    {
        let prefixes = [
            "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
            "https://cdn.global-storage.example.com/v2/blobs/immutable/",
            "gs://ml-training-artifacts-europe-west4/checkpoints/run-",
        ];
        let storage: Vec<Vec<u8>> = (0..260usize)
            .map(|i| {
                if i == 13 {
                    Vec::new()
                } else {
                    format!(
                        "{}tenant={}/item_{i:06}",
                        prefixes[i % prefixes.len()],
                        i % 19
                    )
                    .into_bytes()
                }
            })
            .collect();
        let mask: Vec<bool> = (0..260).map(|i| i % 6 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::PrefixDict);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "prefix_dict_nullable");
    }

    // 7. Stride8Prefix + Sym with NULLs (including NULL at group anchor row i % 8 == 0!).
    {
        let storage: Vec<Vec<u8>> = (0..640usize)
            .map(|i| {
                format!(
                    "https://group{:04}.tenant{:03}.archive.example.org/docs/v2/partition={:02}/item_{i:06}",
                    i / 8,
                    (i / 8 * 73) % 997,
                    i % 13
                )
                .into_bytes()
            })
            .collect();
        // Make row 0, 8, 16 (anchor rows!) NULL as well as interior rows.
        let mask: Vec<bool> = (0..640).map(|i| i % 8 != 0 && i % 11 != 3).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Stride8Prefix);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "stride8_prefix_nullable");
    }

    // 8. PFOR exception budget exclusion: 35% NULLs (> 6.25%!) in SkeletonNibble16, Nibble16,
    //    and Radix64 MUST NOT consume any PFOR exception budget!
    // 8a. SkeletonNibble16 (UUIDs) with 35% NULLs -> 0 PFOR exceptions!
    {
        let storage: Vec<Vec<u8>> = (0..400usize)
            .map(|_| {
                let mut u = Vec::with_capacity(36);
                u.extend_from_slice(&next_hex(&mut rng, 8));
                u.push(b'-');
                u.extend_from_slice(&next_hex(&mut rng, 4));
                u.push(b'-');
                u.extend_from_slice(&next_hex(&mut rng, 4));
                u.push(b'-');
                u.extend_from_slice(&next_hex(&mut rng, 4));
                u.push(b'-');
                u.extend_from_slice(&next_hex(&mut rng, 12));
                u
            })
            .collect();
        let mask: Vec<bool> = (0..400).map(|i| i % 3 != 0).collect(); // ~33.5% NULL!
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::SkeletonNibble16);
        assert_eq!(
            blk.radix_exception_count(),
            0,
            "NULL rows must NEVER consume SkeletonNibble16 PFOR exception budget"
        );
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "skeleton_nibble16_33pct_nulls");

        // Also with 33% NULLs + 2 actual dirty exception rows -> exactly 2 PFOR exceptions!
        let mut dirty_storage = storage;
        dirty_storage[1] = b"N/A".to_vec();
        dirty_storage[4] = Vec::new(); // valid "" exception, distinct from NULL!
        let drefs: Vec<&[u8]> = dirty_storage.iter().map(Vec::as_slice).collect();
        let dblk = codec.encode_nullable(&drefs, Some(&val)).unwrap();
        assert_eq!(dblk.residual_mode(), ResidualMode::SkeletonNibble16);
        assert_eq!(dblk.radix_exception_count(), 2);
        let dexp: Vec<Option<&[u8]>> = drefs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&dblk, &dexp, "skeleton_nibble16_nulls_plus_pfor");
    }

    // 8b. Nibble16 (variable-length hex) with 40% NULLs -> 0 PFOR exceptions!
    {
        let storage: Vec<Vec<u8>> = (0..400usize)
            .map(|i| next_hex(&mut rng, 24 + (i % 17)))
            .collect();
        let mask: Vec<bool> = (0..400).map(|i| i % 5 >= 2).collect(); // 40% NULL
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Nibble16);
        assert_eq!(blk.radix_exception_count(), 0);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "nibble16_40pct_nulls");
    }

    // 8c. Radix64 (base64url) with 40% NULLs -> 0 PFOR exceptions!
    {
        let storage: Vec<Vec<u8>> = (0..400usize)
            .map(|i| {
                (0..28 + (i % 15))
                    .map(|_| B64[((step(&mut rng) >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let mask: Vec<bool> = (0..400).map(|i| i % 5 >= 2).collect(); // 40% NULL
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Radix64);
        assert_eq!(blk.radix_exception_count(), 0);
        let exp: Vec<Option<&[u8]>> = refs
            .iter()
            .zip(&mask)
            .map(|(&r, &v)| v.then_some(r))
            .collect();
        verify_nullable_block_full(&blk, &exp, "radix64_40pct_nulls");
    }
}

/// Zero-overhead invariant: an all-valid validity bitmap produces the exact same wire bytes as
/// non-nullable `encode`, with `has_nulls() == false` and `validity_bitmap() == None`.
#[test]
fn all_valid_bitmap_has_zero_overhead() {
    let rows: Vec<&[u8]> = [b"alpha".as_slice(), b"beta", b"gamma", b"", b"delta"].repeat(30);
    let all_valid = build_validity(&vec![true; rows.len()]);
    let codec = FrseCodec::default();
    let blk_plain = codec.encode(&rows).unwrap();
    let blk_with_mask = codec.encode_nullable(&rows, Some(&all_valid)).unwrap();
    assert!(!blk_with_mask.has_nulls());
    assert_eq!(blk_with_mask.null_count(), 0);
    assert_eq!(blk_with_mask.validity_bitmap(), None);
    assert_eq!(blk_plain.to_bytes(), blk_with_mask.to_bytes());
}

/// Canonical wire rejection tests for malformed validity bitmaps.
#[test]
fn rejects_malformed_validity_bitmaps_on_encode_and_wire() {
    let codec = FrseCodec::default();
    let rows: Vec<&[u8]> = vec![b"a", b"b", b"c", b"d", b"e", b"f", b"g", b"h", b"i"];
    // 9 rows require ceil(9/8) = 2 validity bytes; passing 1 byte must fail cleanly.
    assert!(matches!(
        codec.encode_nullable(&rows, Some(&[0xFF])),
        Err(CodecError::InvalidInput { .. })
    ));

    // Take a valid nullable wire (9 rows, 1 NULL at row 0 -> validity = [0xFE, 0x01]) and mutate it.
    let val = build_validity(&[false, true, true, true, true, true, true, true, true]);
    let blk = codec.encode_nullable(&rows, Some(&val)).unwrap();
    let wire = blk.to_bytes();
    assert_eq!(wire[6] & 0x01, 0x01); // EXT_HAS_NULLS set

    // 1. Set dirty trailing bit (bit 1 of byte 1, row index 9 >= num_rows=9).
    let mut dirty_tail = wire.clone();
    dirty_tail[12] |= 0x02;
    assert!(matches!(
        FrseBlock::from_bytes(&dirty_tail, &ReadOptions::default()),
        Err(CodecError::CorruptBlock { .. })
    ));

    // 2. Flip bit 0 to 1 so all 9 rows are valid while EXT_HAS_NULLS is still set (non-canonical).
    let mut all_ones = wire;
    all_ones[11] |= 0x01;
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
