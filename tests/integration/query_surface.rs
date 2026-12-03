type TestBlock = (&'static str, FrseBlock, Vec<Option<Vec<u8>>>);

use std::cmp::Ordering;

use frse::{
    AnchorMode, AsciiCaseInsensitiveCollation, BinaryCollation, Collation, CompareOp, FrseBlock,
    FrseCodec, ResidualMode,
};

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

fn mask_allows(in_mask: Option<&[u64]>, row: usize) -> bool {
    match in_mask {
        None => true,
        Some(m) => {
            let w = row >> 6;
            w < m.len() && ((m[w] >> (row & 63)) & 1) != 0
        }
    }
}

fn assert_bm_masked(
    expected: &[Option<Vec<u8>>],
    in_mask: Option<&[u64]>,
    bm: &[u64],
    pred: impl Fn(&[u8]) -> bool,
    ctx: &str,
) {
    assert_eq!(bm.len(), expected.len().div_ceil(64), "{ctx}: word count");
    for (i, opt) in expected.iter().enumerate() {
        let want = mask_allows(in_mask, i) && opt.as_deref().is_some_and(&pred);
        assert_eq!(bit_is_set(bm, i), want, "{ctx}: row {i}");
    }
    let rem = expected.len() % 64;
    if rem != 0
        && let Some(&last) = bm.last()
    {
        assert_eq!(last >> rem, 0, "{ctx}: dirty tail bits");
    }
}

fn build_query_blocks() -> Vec<TestBlock> {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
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
    let mut blocks = Vec::new();

    // 1. WholeDict (nullable, mixed case + UTF-8).
    {
        let vocab: &[&[u8]] = &[
            b"Alpha_Item.json",
            b"alpha_item.JSON",
            b"Beta_Record.csv",
            b"caf\xc3\xa9_menu",
            b"CAF\xc3\x89_MENU",
            b"gamma_tail.log",
        ];
        let mut raw = Vec::new();
        let mut mask = Vec::new();
        let mut exp = Vec::new();
        for i in 0..195usize {
            if i % 13 == 0 {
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
        blocks.push(("WholeDict", blk, exp));
    }

    // 2. Direct + SkeletonNibble16 (clean UUIDs + one dirty variant).
    {
        let storage: Vec<Vec<u8>> = (0..130usize)
            .map(|_| {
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
            })
            .collect();
        let mask: Vec<bool> = (0..130).map(|i| i % 11 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::SkeletonNibble16);
        assert_eq!(blk.radix_exception_count(), 0);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        blocks.push(("Direct/SkeletonNibble16/clean", blk, exp));
    }

    // 3. Direct + Nibble16 (dirty PFOR exception).
    {
        let mut storage: Vec<Vec<u8>> = (0..130usize).map(|i| next_hex(18 + (i % 15))).collect();
        storage[5] = b"ZZ_EXCEPTION_TAIL".to_vec();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&refs).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Nibble16);
        assert_eq!(blk.radix_exception_count(), 1);
        let exp = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Nibble16/dirty", blk, exp));
    }

    // 4. Direct + Radix64 (clean).
    {
        let storage: Vec<Vec<u8>> = (0..130usize)
            .map(|i| {
                (0..16 + (i % 17))
                    .map(|_| B64[((next_u64() >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&refs).unwrap();
        assert_eq!(blk.residual_mode(), ResidualMode::Radix64);
        let exp = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Radix64/clean", blk, exp));
    }

    // 5. PrefixDict + Sym (nullable, suffixes spanning anchor+residual boundary).
    {
        let prefixes = [
            "https://Alpha.Example.COM/v1/assets/",
            "https://beta.example.com/v2/records/",
        ];
        let storage: Vec<Vec<u8>> = (0..150usize)
            .map(|i| {
                if i == 3 {
                    b"https://Alpha.Example.COM/v1/assets/".to_vec()
                } else {
                    format!("{}File_{i:04}.JSON", prefixes[i % 2]).into_bytes()
                }
            })
            .collect();
        let mask: Vec<bool> = (0..150).map(|i| i % 19 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::PrefixDict);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        blocks.push(("PrefixDict/Sym", blk, exp));
    }

    // 6. Stride8Prefix + Sym (nullable).
    {
        let storage: Vec<Vec<u8>> = (0..320usize)
            .map(|i| {
                format!(
                    "https://group{:04}.tenant{:03}.archive.example.org/docs/v2/partition={:02}/Page_{i:04}.html",
                    i / 8,
                    (i / 8 * 73) % 997,
                    i % 13
                )
                .into_bytes()
            })
            .collect();
        let mask: Vec<bool> = (0..320).map(|i| i % 13 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let val = build_validity(&mask);
        let blk = codec.encode_nullable(&refs, Some(&val)).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Stride8Prefix);
        let exp = storage
            .into_iter()
            .zip(mask)
            .map(|(v, m)| m.then_some(v))
            .collect();
        blocks.push(("Stride8Prefix/Sym", blk, exp));
    }

    // 7. Direct + Sym (mixed case + UTF-8).
    {
        let words = ["Error", "ERROR", "warn", "Info", "café", "CAFÉ", "debug"];
        let storage: Vec<Vec<u8>> = (0..160usize)
            .map(|i| {
                format!(
                    "{:03}_{}:{}:{}:tail_{i:04}",
                    i,
                    words[i % words.len()],
                    words[(i * 3 + 1) % words.len()],
                    words[(i * 5 + 2) % words.len()],
                )
                .into_bytes()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&refs).unwrap();
        assert_eq!(blk.anchor_mode(), AnchorMode::Direct);
        assert_eq!(blk.residual_mode(), ResidualMode::Sym);
        let exp = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Sym", blk, exp));
    }

    blocks
}

/// Tests `in_mask` pushdown (None, dense, sparse, short, dirty-tail) and every SQL filter operator
/// (`ne`, `le`, `gt`, `ge`, `between`, `in`, `ends_with`, ASCII-CI, collations, `filter_predicate`).
#[test]
fn all_sql_filter_operators_and_in_mask_pushdown() {
    for (name, blk, expected) in build_query_blocks() {
        let n = expected.len();
        let nw = n.div_ceil(64);
        let sample = expected.iter().find_map(Option::as_deref).unwrap();
        let sample2 = expected.iter().rev().find_map(Option::as_deref).unwrap();

        // Build diverse in_masks: None, alternating bits (with dirty high tail bits!), single-row
        // sparse mask, empty mask, and short mask (fewer words than nw).
        let mut alt_mask = vec![0xAAAA_5555_AAAA_5555u64; nw];
        if let Some(last) = alt_mask.last_mut() {
            *last |= !0u64 << (n % 64).min(63); // intentional dirty tail bits
        }
        let mut sparse_mask = vec![0u64; nw];
        sparse_mask[(n - 1) >> 6] |= 1u64 << ((n - 1) & 63);
        let short_mask = vec![0x00FF_00FF_00FF_00FFu64; 1];

        let masks: Vec<(&str, Option<&[u64]>)> = vec![
            ("none", None),
            ("alt", Some(&alt_mask)),
            ("sparse", Some(&sparse_mask)),
            ("short", Some(&short_mask)),
            ("empty", Some(&[])),
        ];

        let mut bm = Vec::new();
        for &(mtag, in_mask) in &masks {
            // eq, ne, lt, le, gt, ge
            for probe in [b"".as_slice(), sample, sample2, b"~_high_probe"] {
                blk.filter_eq(probe, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r == probe,
                    &format!("{name}/{mtag}/eq"),
                );

                blk.filter_ne(probe, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r != probe,
                    &format!("{name}/{mtag}/ne"),
                );

                blk.filter_lt(probe, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r < probe,
                    &format!("{name}/{mtag}/lt"),
                );

                blk.filter_le(probe, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r <= probe,
                    &format!("{name}/{mtag}/le"),
                );

                blk.filter_gt(probe, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r > probe,
                    &format!("{name}/{mtag}/gt"),
                );

                blk.filter_ge(probe, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r >= probe,
                    &format!("{name}/{mtag}/ge"),
                );
            }

            // between (normal, equal bounds, inverted bounds low > high)
            let (lo, hi) = if sample <= sample2 {
                (sample, sample2)
            } else {
                (sample2, sample)
            };
            for (a, b) in [(lo, hi), (lo, lo), (b"zzz".as_slice(), b"aaa".as_slice())] {
                blk.filter_between(a, b, true, true, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r >= a && r <= b,
                    &format!("{name}/{mtag}/between"),
                );
            }

            // filter_in (empty set, duplicates, mixed present + absent)
            for set in [
                vec![],
                vec![sample],
                vec![sample2, sample, sample, b"absent_key".as_slice()],
            ] {
                blk.filter_in(&set, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| set.contains(&r),
                    &format!("{name}/{mtag}/in"),
                );
            }

            // filter_ends_with (empty, 1B, 5B, full row, longer than row, cross-anchor-boundary)
            let suf1 = &sample[sample.len().saturating_sub(1)..];
            let suf5 = &sample[sample.len().saturating_sub(5)..];
            let suf_long = &sample[sample.len().saturating_sub(20)..];
            let too_long = vec![b'x'; sample.len() + 40];
            for suf in [
                b"".as_slice(),
                suf1,
                suf5,
                suf_long,
                sample,
                &too_long,
                b".JSON",
            ] {
                blk.filter_ends_with(suf, in_mask, &mut bm);
                assert_bm_masked(
                    &expected,
                    in_mask,
                    &bm,
                    |r| r.ends_with(suf),
                    &format!("{name}/{mtag}/ends_with"),
                );
            }

            // ASCII case-insensitive filters (eq, starts_with, ends_with, contains)
            let up_sample: Vec<u8> = sample.iter().map(u8::to_ascii_uppercase).collect();
            let lo_pref: Vec<u8> = sample[..sample.len().min(6)]
                .iter()
                .map(u8::to_ascii_lowercase)
                .collect();
            let up_suf: Vec<u8> = suf5.iter().map(u8::to_ascii_uppercase).collect();
            let mid_start = sample.len() / 3;
            let mid_end = (mid_start + 5).min(sample.len());
            let up_mid: Vec<u8> = sample[mid_start..mid_end]
                .iter()
                .map(u8::to_ascii_uppercase)
                .collect();

            blk.filter_eq_ignore_ascii_case(&up_sample, in_mask, &mut bm);
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| r.eq_ignore_ascii_case(&up_sample),
                &format!("{name}/{mtag}/eq_ci"),
            );

            blk.filter_starts_with_ignore_ascii_case(&lo_pref, in_mask, &mut bm);
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| r.len() >= lo_pref.len() && r[..lo_pref.len()].eq_ignore_ascii_case(&lo_pref),
                &format!("{name}/{mtag}/sw_ci"),
            );

            blk.filter_ends_with_ignore_ascii_case(&up_suf, in_mask, &mut bm);
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| {
                    r.len() >= up_suf.len()
                        && r[r.len() - up_suf.len()..].eq_ignore_ascii_case(&up_suf)
                },
                &format!("{name}/{mtag}/ew_ci"),
            );

            blk.filter_contains_ignore_ascii_case(&up_mid, in_mask, &mut bm);
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| {
                    up_mid.is_empty()
                        || r.windows(up_mid.len())
                            .any(|w| w.eq_ignore_ascii_case(&up_mid))
                },
                &format!("{name}/{mtag}/contains_ci"),
            );

            // Collation hooks & filter_predicate
            blk.filter_with_collation(
                CompareOp::Eq,
                &up_sample,
                &AsciiCaseInsensitiveCollation,
                in_mask,
                &mut bm,
            );
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| r.eq_ignore_ascii_case(&up_sample),
                &format!("{name}/{mtag}/coll_ascii_ci"),
            );
            blk.filter_with_collation(CompareOp::Le, sample, &BinaryCollation, in_mask, &mut bm);
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| r <= sample,
                &format!("{name}/{mtag}/coll_bin_le"),
            );
            blk.filter_predicate(|r| r.len() > 12 && r.contains(&b'.'), in_mask, &mut bm);
            assert_bm_masked(
                &expected,
                in_mask,
                &bm,
                |r| r.len() > 12 && r.contains(&b'.'),
                &format!("{name}/{mtag}/predicate"),
            );
        }

        // Conjunctive pipeline using previous output bitmap as in_mask.
        let mut stage1 = Vec::new();
        let mut stage2 = Vec::new();
        let pfx = &sample[..sample.len().min(4)];
        let suf = &sample[sample.len().saturating_sub(3)..];
        blk.filter_starts_with(pfx, None, &mut stage1);
        blk.filter_ends_with(suf, Some(&stage1), &mut stage2);
        assert_bm_masked(
            &expected,
            None,
            &stage2,
            |r| r.starts_with(pfx) && r.ends_with(suf),
            &format!("{name}/conjunctive_chain"),
        );
    }

    // Custom caller-defined `Collation` hook test (e.g. engine-provided locale / trimmed collation).
    struct TrimAsciiCollation;
    impl Collation for TrimAsciiCollation {
        fn compare(&self, a: &[u8], b: &[u8]) -> Ordering {
            a.trim_ascii().cmp(b.trim_ascii())
        }
    }
    let padded_rows: Vec<&[u8]> = vec![
        b"  alpha  ",
        b"alpha",
        b"\talpha\n",
        b"  beta ",
        b"beta",
        b"gamma",
    ];
    let blk = FrseCodec::default().encode(&padded_rows).unwrap();
    let mut bm = Vec::new();
    blk.filter_with_collation(CompareOp::Eq, b"alpha", &TrimAsciiCollation, None, &mut bm);
    assert_eq!(bm, [0b000_111]);
    blk.filter_with_collation(CompareOp::Ge, b"beta", &TrimAsciiCollation, None, &mut bm);
    assert_eq!(bm, [0b111_000]);
}

/// Block-level pruning (`min_value`, `max_value`, `might_contain*`): ZERO false negatives across
/// all blocks (including dirty PFOR radix and nullable blocks) plus verified positive pruning via
/// zone maps and `Alpha16`/`Alpha64` character sets.
#[test]
fn block_pruning_zone_maps_and_alphabet_rejection() {
    for (name, blk, expected) in build_query_blocks() {
        let valid_rows: Vec<&[u8]> = expected.iter().filter_map(Option::as_deref).collect();
        let true_min = valid_rows.iter().copied().min();
        let true_max = valid_rows.iter().copied().max();
        assert_eq!(blk.min_value(), true_min, "{name}: min_value");
        assert_eq!(blk.max_value(), true_max, "{name}: max_value");

        // Zero false negatives for every present row, prefix, substring, and enclosing range!
        for &row in &valid_rows {
            assert!(
                blk.might_contain(row),
                "{name}: false negative on might_contain"
            );
            assert!(
                blk.might_contain_range(Some((row, true)), Some((row, true))),
                "{name}: false negative on point range"
            );
            if !row.is_empty() {
                assert!(
                    blk.might_contain_prefix(&row[..1]),
                    "{name}: false negative on prefix"
                );
                let mid = row.len() / 2;
                assert!(
                    blk.might_contain_substring(&row[mid..(mid + 3).min(row.len())]),
                    "{name}: false negative on substring"
                );
            }
        }

        // Zone-map positive pruning: strictly below min or strictly above max must be pruned.
        assert!(
            !blk.might_contain(b"\x00\x00_below_min"),
            "{name}: below min should prune"
        );
        assert!(
            !blk.might_contain(b"\xff\xff_above_max"),
            "{name}: above max should prune"
        );
        assert!(
            !blk.might_contain_range(
                Some((b"\xff\xfe".as_slice(), true)),
                Some((b"\xff\xff".as_slice(), true))
            ),
            "{name}: out-of-range high should prune"
        );
        assert!(
            !blk.might_contain_range(
                Some((b"zzz".as_slice(), true)),
                Some((b"aaa".as_slice(), true))
            ),
            "{name}: inverted range should prune"
        );

        // Clean radix alphabet pruning (even WITHOUT zone maps!).
        if name == "Direct/SkeletonNibble16/clean" {
            assert!(
                !blk.might_contain_substring(b"Z"),
                "clean hex UUID SkeletonNibble16 must reject non-alphabet char 'Z'"
            );
            assert!(
                !blk.might_contain_prefix(b"00000000X"),
                "clean UUID SkeletonNibble16 must reject wrong delimiter 'X' at position 8"
            );
        }
        if name == "Direct/Nibble16/dirty" {
            // Dirty PFOR block contains "ZZ_EXCEPTION_TAIL", so 'Z' MUST NOT be rejected!
            assert!(
                blk.might_contain_substring(b"ZZ_EXCEPTION"),
                "dirty PFOR Nibble16 must NOT false-negative on exception characters"
            );
            assert!(blk.might_contain(b"ZZ_EXCEPTION_TAIL"));
        }
        if name == "Direct/Radix64/clean" {
            assert!(
                !blk.might_contain_substring(b"!"),
                "clean Base64url Radix64 must reject out-of-alphabet '!'"
            );
        }
    }
}

/// Pluggable & vectorized batch hashing (`hash_row`, `hash_all`, `hash_all_with`).
#[test]
fn batch_hashing_matches_row_hashing_and_custom_hasher() {
    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    for (name, blk, expected) in build_query_blocks() {
        let mut hashes = Vec::new();
        blk.hash_all(&mut hashes);
        assert_eq!(hashes.len(), expected.len(), "{name}: hash_all len");
        for (i, opt) in expected.iter().enumerate() {
            match opt {
                Some(_) => {
                    assert_eq!(
                        Some(hashes[i]),
                        blk.hash_row(i).unwrap(),
                        "{name}: hash_all vs hash_row {i}"
                    );
                }
                None => {
                    assert_eq!(blk.hash_row(i).unwrap(), None, "{name}: NULL hash_row");
                    assert_eq!(hashes[i], 0, "{name}: NULL hash_all slot");
                }
            }
        }

        let mut custom = Vec::new();
        blk.hash_all_with(fnv1a_64, &mut custom);
        assert_eq!(custom.len(), expected.len());
        for (i, opt) in expected.iter().enumerate() {
            match opt {
                Some(v) => assert_eq!(custom[i], fnv1a_64(v), "{name}: hash_all_with row {i}"),
                None => assert_eq!(custom[i], 0, "{name}: hash_all_with NULL row {i}"),
            }
        }
    }
}
