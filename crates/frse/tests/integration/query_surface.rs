type TestBlock = (&'static str, FrseBlock, Vec<Option<Vec<u8>>>);

use std::ops::Bound;

use frse::{AnchorMode, FrseBlock, FrseCodec, InSet, ResidualMode, RowError};

fn build_validity(mask: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0u8; mask.len().div_ceil(8)];
    for (row_idx, &valid) in mask.iter().enumerate() {
        if valid {
            bytes[row_idx >> 3] |= 1u8 << (row_idx & 7);
        }
    }
    bytes
}

fn bit_is_set(bitmap: &[u64], row: usize) -> bool {
    ((bitmap[row >> 6] >> (row & 63)) & 1) != 0
}

fn mask_allows(selection_mask: Option<&[u64]>, row: usize) -> bool {
    match selection_mask {
        None => true,
        Some(mask_words) => {
            let word_idx = row >> 6;
            word_idx < mask_words.len() && ((mask_words[word_idx] >> (row & 63)) & 1) != 0
        }
    }
}

fn assert_bitmap_masked(
    expected: &[Option<Vec<u8>>],
    selection_mask: Option<&[u64]>,
    bitmap: &[u64],
    predicate: impl Fn(&[u8]) -> bool,
    context: &str,
) {
    assert_eq!(
        bitmap.len(),
        expected.len().div_ceil(64),
        "{context}: word count"
    );
    for (row_idx, maybe_row) in expected.iter().enumerate() {
        let want =
            mask_allows(selection_mask, row_idx) && maybe_row.as_deref().is_some_and(&predicate);
        assert_eq!(
            bit_is_set(bitmap, row_idx),
            want,
            "{context}: row {row_idx}"
        );
    }
    let tail_bits = expected.len() % 64;
    if tail_bits != 0
        && let Some(&last_word) = bitmap.last()
    {
        assert_eq!(last_word >> tail_bits, 0, "{context}: dirty tail bits");
    }
}

fn build_query_blocks() -> Vec<TestBlock> {
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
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
    const BASE64_URL: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let codec = FrseCodec::default();
    let mut blocks = Vec::new();

    // 1. WholeDictionary (nullable, mixed case + UTF-8).
    {
        let vocab: &[&[u8]] = &[
            b"Alpha_Item.json",
            b"alpha_item.JSON",
            b"Beta_Record.csv",
            b"caf\xc3\xa9_menu",
            b"CAF\xc3\x89_MENU",
            b"gamma_tail.log",
        ];
        let mut raw_rows = Vec::new();
        let mut mask = Vec::new();
        let mut expected = Vec::new();
        for row_idx in 0..195usize {
            if row_idx % 13 == 0 {
                raw_rows.push(b"".as_slice());
                mask.push(false);
                expected.push(None);
            } else {
                let value = vocab[row_idx % vocab.len()];
                raw_rows.push(value);
                mask.push(true);
                expected.push(Some(value.to_vec()));
            }
        }
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&raw_rows).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
        blocks.push(("WholeDictionary", block, expected));
    }

    // 2. Direct + SkeletonNibble16 (clean UUIDs + one dirty variant).
    {
        let storage: Vec<Vec<u8>> = (0..130usize)
            .map(|_| {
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
            })
            .collect();
        let mask: Vec<bool> = (0..130).map(|row_idx| row_idx % 11 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.residual_mode(), ResidualMode::SkeletonNibble16);
        assert_eq!(block.radix_exception_count(), 0);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Direct/SkeletonNibble16/clean", block, expected));
    }

    // 3. Direct + Nibble16 (dirty PFOR exception).
    {
        let mut storage: Vec<Vec<u8>> = (0..130usize)
            .map(|row_idx| next_hex(18 + (row_idx % 15)))
            .collect();
        storage[5] = b"ZZ_EXCEPTION_TAIL".to_vec();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        assert_eq!(block.residual_mode(), ResidualMode::Nibble16);
        assert_eq!(block.radix_exception_count(), 1);
        let expected = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Nibble16/dirty", block, expected));
    }

    // 4. Direct + Radix64 (clean).
    {
        let storage: Vec<Vec<u8>> = (0..130usize)
            .map(|row_idx| {
                (0..16 + (row_idx % 17))
                    .map(|_| BASE64_URL[((next_u64() >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        assert_eq!(block.residual_mode(), ResidualMode::Radix64);
        let expected = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Radix64/clean", block, expected));
    }

    // 5. PrefixDictionary + Symbol (nullable, suffixes spanning anchor+residual boundary).
    {
        let prefixes = [
            "https://Alpha.Example.COM/v1/assets/",
            "https://beta.example.com/v2/records/",
        ];
        let storage: Vec<Vec<u8>> = (0..150usize)
            .map(|row_idx| {
                if row_idx == 3 {
                    b"https://Alpha.Example.COM/v1/assets/".to_vec()
                } else {
                    format!("{}File_{row_idx:04}.JSON", prefixes[row_idx % 2]).into_bytes()
                }
            })
            .collect();
        let mask: Vec<bool> = (0..150).map(|row_idx| row_idx % 19 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::PrefixDictionary);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("PrefixDictionary/Sym", block, expected));
    }

    // 6. Stride8Prefix + Symbol (nullable).
    {
        let storage: Vec<Vec<u8>> = (0..320usize)
            .map(|row_idx| {
                format!(
                    "https://group{:04}.tenant{:03}.archive.example.org/docs/v2/\
                     partition={:02}/Page_{row_idx:04}.html",
                    row_idx / 8,
                    (row_idx / 8 * 73) % 997,
                    row_idx % 13
                )
                .into_bytes()
            })
            .collect();
        let mask: Vec<bool> = (0..320).map(|row_idx| row_idx % 13 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(
                frse::EncodeInput::slices(&refs).with_validity(&validity),
                frse::EncodeOptions::new(),
            )
            .unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Stride8Prefix);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Stride8Prefix/Sym", block, expected));
    }

    // 7. Direct + Symbol (mixed case + UTF-8).
    {
        let words = ["Error", "ERROR", "warn", "Info", "café", "CAFÉ", "debug"];
        let storage: Vec<Vec<u8>> = (0..160usize)
            .map(|row_idx| {
                format!(
                    "{:03}_{}:{}:{}:tail_{row_idx:04}",
                    row_idx,
                    words[row_idx % words.len()],
                    words[(row_idx * 3 + 1) % words.len()],
                    words[(row_idx * 5 + 2) % words.len()],
                )
                .into_bytes()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        assert_eq!(block.anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.residual_mode(), ResidualMode::Symbol);
        let expected = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Sym", block, expected));
    }

    blocks
}

/// Tests `selection_mask` pushdown (None, dense, sparse, short, dirty-tail) and every SQL filter
/// operator (`ne`, `le`, `gt`, `ge`, `between`, `in`, `ends_with`, ASCII-CI, collations,
/// `filter_predicate`).
#[test]
fn all_sql_filter_operators_and_in_mask_pushdown() {
    for (name, block, expected) in build_query_blocks() {
        let num_rows = expected.len();
        let num_words = num_rows.div_ceil(64);
        let sample = expected.iter().find_map(Option::as_deref).unwrap();
        let sample2 = expected.iter().rev().find_map(Option::as_deref).unwrap();

        // Build diverse in_masks: None, alternating bits (with dirty high tail bits!), single-row
        // sparse mask, and all-zero mask. Masks shorter than num_words are rejected (see
        // `every_filter_rejects_a_selection_mask_shorter_than_the_block`).
        let mut alt_mask = vec![0xAAAA_5555_AAAA_5555u64; num_words];
        if let Some(last_word) = alt_mask.last_mut() {
            *last_word |= !0u64 << (num_rows % 64).min(63); // intentional dirty tail bits
        }
        let mut sparse_mask = vec![0u64; num_words];
        sparse_mask[(num_rows - 1) >> 6] |= 1u64 << ((num_rows - 1) & 63);
        let zero_mask = vec![0u64; num_words];

        let masks: Vec<(&str, Option<&[u64]>)> = vec![
            ("none", None),
            ("alt", Some(&alt_mask)),
            ("sparse", Some(&sparse_mask)),
            ("zero", Some(&zero_mask)),
        ];

        let mut bitmap = Vec::new();
        for &(mask_label, selection_mask) in &masks {
            // eq, ne, lt, le, gt, ge
            for probe in [b"".as_slice(), sample, sample2, b"~_high_probe"] {
                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .eq(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row == probe,
                    &format!("{name}/{mask_label}/eq"),
                );

                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .ne(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row != probe,
                    &format!("{name}/{mask_label}/ne"),
                );

                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .lt(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row < probe,
                    &format!("{name}/{mask_label}/lt"),
                );

                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .le(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row <= probe,
                    &format!("{name}/{mask_label}/le"),
                );

                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .gt(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row > probe,
                    &format!("{name}/{mask_label}/gt"),
                );

                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .ge(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row >= probe,
                    &format!("{name}/{mask_label}/ge"),
                );
            }

            // between (normal, equal bounds, inverted bounds low > high), with every
            // included/excluded/unbounded combination of the two sides
            let (low_bound, high_bound) = if sample <= sample2 {
                (sample, sample2)
            } else {
                (sample2, sample)
            };
            for (lower_value, upper_value) in [
                (low_bound, high_bound),
                (low_bound, low_bound),
                (b"zzz".as_slice(), b"aaa".as_slice()),
            ] {
                let sides = |value| {
                    [
                        Bound::Included(value),
                        Bound::Excluded(value),
                        Bound::Unbounded,
                    ]
                };
                for lower in sides(lower_value) {
                    for upper in sides(upper_value) {
                        block
                            .filter()
                            .with_optional_selection_mask(selection_mask)
                            .between(lower, upper, &mut bitmap)
                            .expect("selection mask covers every row");
                        assert_bitmap_masked(
                            &expected,
                            selection_mask,
                            &bitmap,
                            |row| std::ops::RangeBounds::contains(&(lower, upper), &row),
                            &format!("{name}/{mask_label}/between {lower:?}..{upper:?}"),
                        );
                    }
                }
            }

            // filter_in (empty set, duplicates, mixed present + absent)
            for set in [
                vec![],
                vec![sample],
                vec![sample2, sample, sample, b"absent_key".as_slice()],
            ] {
                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .in_values(&set, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| set.contains(&row),
                    &format!("{name}/{mask_label}/in"),
                );
            }

            // filter_ends_with (empty, 1B, 5B, full row, longer than row, cross-anchor-boundary)
            let suffix_1 = &sample[sample.len().saturating_sub(1)..];
            let suffix_5 = &sample[sample.len().saturating_sub(5)..];
            let suffix_long = &sample[sample.len().saturating_sub(20)..];
            let too_long = vec![b'x'; sample.len() + 40];
            for suffix in [
                b"".as_slice(),
                suffix_1,
                suffix_5,
                suffix_long,
                sample,
                &too_long,
                b".JSON",
            ] {
                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .ends_with(suffix, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row.ends_with(suffix),
                    &format!("{name}/{mask_label}/ends_with"),
                );
            }

            // ASCII case-insensitive filters (eq, starts_with, ends_with, contains)
            let upper_sample: Vec<u8> = sample.iter().map(u8::to_ascii_uppercase).collect();
            let lower_prefix: Vec<u8> = sample[..sample.len().min(6)]
                .iter()
                .map(u8::to_ascii_lowercase)
                .collect();
            let upper_suffix: Vec<u8> = suffix_5.iter().map(u8::to_ascii_uppercase).collect();
            let mid_start = sample.len() / 3;
            let mid_end = (mid_start + 5).min(sample.len());
            let upper_mid: Vec<u8> = sample[mid_start..mid_end]
                .iter()
                .map(u8::to_ascii_uppercase)
                .collect();

            block
                .filter()
                .with_optional_selection_mask(selection_mask)
                .ignore_ascii_case()
                .eq(&upper_sample, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_masked(
                &expected,
                selection_mask,
                &bitmap,
                |row| row.eq_ignore_ascii_case(&upper_sample),
                &format!("{name}/{mask_label}/eq_ci"),
            );

            block
                .filter()
                .with_optional_selection_mask(selection_mask)
                .ignore_ascii_case()
                .starts_with(&lower_prefix, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_masked(
                &expected,
                selection_mask,
                &bitmap,
                |row| {
                    row.len() >= lower_prefix.len()
                        && row[..lower_prefix.len()].eq_ignore_ascii_case(&lower_prefix)
                },
                &format!("{name}/{mask_label}/sw_ci"),
            );

            block
                .filter()
                .with_optional_selection_mask(selection_mask)
                .ignore_ascii_case()
                .ends_with(&upper_suffix, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_masked(
                &expected,
                selection_mask,
                &bitmap,
                |row| {
                    row.len() >= upper_suffix.len()
                        && row[row.len() - upper_suffix.len()..].eq_ignore_ascii_case(&upper_suffix)
                },
                &format!("{name}/{mask_label}/ew_ci"),
            );

            block
                .filter()
                .with_optional_selection_mask(selection_mask)
                .ignore_ascii_case()
                .contains(&upper_mid, &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_masked(
                &expected,
                selection_mask,
                &bitmap,
                |row| {
                    upper_mid.is_empty()
                        || row
                            .windows(upper_mid.len())
                            .any(|window| window.eq_ignore_ascii_case(&upper_mid))
                },
                &format!("{name}/{mask_label}/contains_ci"),
            );

            // Generic predicate pushdown
            block
                .filter()
                .with_optional_selection_mask(selection_mask)
                .predicate(|row| row.len() > 12 && row.contains(&b'.'), &mut bitmap)
                .expect("selection mask covers every row");
            assert_bitmap_masked(
                &expected,
                selection_mask,
                &bitmap,
                |row| row.len() > 12 && row.contains(&b'.'),
                &format!("{name}/{mask_label}/predicate"),
            );
        }

        // Conjunctive pipeline using previous output bitmap as selection_mask.
        let mut stage1 = Vec::new();
        let mut stage2 = Vec::new();
        let prefix = &sample[..sample.len().min(4)];
        let suffix = &sample[sample.len().saturating_sub(3)..];
        block
            .filter()
            .starts_with(prefix, &mut stage1)
            .expect("selection mask covers every row");
        block
            .filter()
            .with_selection_mask(&stage1)
            .ends_with(suffix, &mut stage2)
            .expect("selection mask covers every row");
        assert_bitmap_masked(
            &expected,
            None,
            &stage2,
            |row| row.starts_with(prefix) && row.ends_with(suffix),
            &format!("{name}/conjunctive_chain"),
        );
    }

    // Custom caller-defined predicate test (e.g. engine-provided locale / trimmed comparison).
    let padded_rows: Vec<&[u8]> = vec![
        b"  alpha  ",
        b"alpha",
        b"\talpha\n",
        b"  beta ",
        b"beta",
        b"gamma",
    ];
    let block = FrseCodec::default().encode(&padded_rows).unwrap();
    let mut bitmap = Vec::new();
    block
        .filter()
        .predicate(|row| row.trim_ascii() == b"alpha", &mut bitmap)
        .expect("selection mask covers every row");
    assert_eq!(bitmap, [0b000_111]);
    block
        .filter()
        .predicate(|row| row.trim_ascii() >= b"beta", &mut bitmap)
        .expect("selection mask covers every row");
    assert_eq!(bitmap, [0b111_000]);
}

/// `filter_in` gives the same rows at every needle count, so its lookup tiers (a linear scan up
/// to 16 needles, sorted binary search up to 64, then a hash set) agree with each other and with
/// a naive scan on every block layout. Each list mixes rows of the block with absent needles of
/// equal and differing lengths, and every count past a tier limit is tested.
#[test]
fn filter_in_agrees_across_needle_counts() {
    for (name, block, expected) in build_query_blocks() {
        let mut present: Vec<&[u8]> = expected.iter().filter_map(Option::as_deref).collect();
        present.sort_unstable();
        present.dedup();
        let absent: Vec<Vec<u8>> = present
            .iter()
            .map(|row| {
                let mut changed = row.to_vec();
                changed.push(b'~');
                changed
            })
            .collect();
        let mut bitmap = Vec::new();
        for count in [2, 8, 9, 16, 17, 32, 64, 65, 200] {
            // Alternate rows of the block with absent needles, spreading over the whole block.
            let needles: Vec<&[u8]> = (0..count)
                .map(|index| {
                    let spread = index * present.len() / count;
                    if index % 2 == 0 {
                        present[spread]
                    } else {
                        absent[spread].as_slice()
                    }
                })
                .collect();
            block
                .filter()
                .in_values(&needles, &mut bitmap)
                .expect("no selection mask is passed");
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |row| needles.contains(&row),
                &format!("{name}/in/{count}"),
            );
        }
    }
}

/// One [`InSet`] reused across every block layout matches `filter_in` on empty, singleton,
/// duplicate, empty-byte, linear, sorted, and hash-tier needle lists, with and without a
/// selection mask, and rejects a short selection mask with `RowError::BufferTooSmall`.
#[test]
fn filter_in_set_reused_across_layouts_matches_filter_in() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<InSet<'_>>();

    let blocks = build_query_blocks();
    let sample_rows: Vec<&[u8]> = blocks
        .iter()
        .flat_map(|(_, _, expected)| expected.iter().filter_map(Option::as_deref))
        .take(80)
        .collect();
    let extra_absent: Vec<Vec<u8>> = (0..140)
        .map(|index| format!("absent-needle-{index:04}").into_bytes())
        .collect();

    let empty_list: [&[u8]; 0] = [];
    let singleton_list: [&[u8]; 1] = [sample_rows[0]];
    let mut mixed_dup_list: Vec<&[u8]> = vec![b"", sample_rows[0], sample_rows[0], b""];
    mixed_dup_list.extend(sample_rows.iter().take(4).copied());
    let mut sorted_tier_list: Vec<&[u8]> = sample_rows.iter().take(20).copied().collect();
    sorted_tier_list.extend(extra_absent.iter().take(20).map(Vec::as_slice));
    let mut hash_tier_list: Vec<&[u8]> = sample_rows.clone();
    hash_tier_list.extend(extra_absent.iter().map(Vec::as_slice));

    let needle_lists: [(&str, &[&[u8]]); 5] = [
        ("empty", &empty_list),
        ("singleton", &singleton_list),
        ("dup_and_empty_needle", &mixed_dup_list),
        ("sorted_40", &sorted_tier_list),
        ("hash_220", &hash_tier_list),
    ];

    let mut prepared_bitmap = Vec::new();
    let mut direct_bitmap = Vec::new();
    for (list_name, needles) in needle_lists {
        let in_set = InSet::new(needles);
        assert_eq!(in_set.needles(), needles);
        // Reuse the same `InSet` across every block (including Symbol blocks, exercising the
        // lazy `OnceLock<NeedleHeads>` cache).
        for (block_name, block, expected) in &blocks {
            let word_count = (block.row_count() as usize).div_ceil(64);
            let alternating_mask: Vec<u64> = vec![0x5555_5555_5555_5555u64; word_count];
            for selection_mask in [None, Some(alternating_mask.as_slice())] {
                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .in_set(&in_set, &mut prepared_bitmap)
                    .expect("selection mask covers every row");
                block
                    .filter()
                    .with_optional_selection_mask(selection_mask)
                    .in_values(needles, &mut direct_bitmap)
                    .expect("selection mask covers every row");
                assert_eq!(
                    prepared_bitmap, direct_bitmap,
                    "{block_name}/{list_name}: filter_in_set disagrees with filter_in"
                );
                assert_bitmap_masked(
                    expected,
                    selection_mask,
                    &prepared_bitmap,
                    |row| needles.contains(&row),
                    &format!("{block_name}/in_set/{list_name}"),
                );
            }
            if word_count > 0 {
                let short_mask = vec![u64::MAX; word_count - 1];
                let err = block
                    .filter()
                    .with_selection_mask(&short_mask)
                    .in_set(&in_set, &mut prepared_bitmap)
                    .expect_err("short selection mask must be rejected");
                assert!(matches!(err, RowError::BufferTooSmall { .. }));
            }
        }
    }
}

/// Block-level pruning (`value_min`, `value_max`, `might_contain*`): ZERO false negatives across
/// all blocks (including dirty PFOR radix and nullable blocks) plus verified positive pruning via
/// zone maps and `Alphabet16`/`Alphabet64` character sets.
#[test]
fn block_pruning_zone_maps_and_alphabet_rejection() {
    for (name, block, expected) in build_query_blocks() {
        let valid_rows: Vec<&[u8]> = expected.iter().filter_map(Option::as_deref).collect();
        let true_min = valid_rows.iter().copied().min();
        let true_max = valid_rows.iter().copied().max();
        assert_eq!(block.prune().value_min(), true_min, "{name}: value_min");
        assert_eq!(block.prune().value_max(), true_max, "{name}: value_max");

        // Zero false negatives for every present row, prefix, substring, and enclosing range!
        for &row in &valid_rows {
            assert!(
                block.prune().might_contain(row),
                "{name}: false negative on might_contain"
            );
            assert!(
                block
                    .prune()
                    .might_contain_range(Bound::Included(row), Bound::Included(row)),
                "{name}: false negative on point range"
            );
            if !row.is_empty() {
                assert!(
                    block.prune().might_contain_prefix(&row[..1]),
                    "{name}: false negative on prefix"
                );
                let mid = row.len() / 2;
                assert!(
                    block
                        .prune()
                        .might_contain_substring(&row[mid..(mid + 3).min(row.len())]),
                    "{name}: false negative on substring"
                );
            }
        }

        // Zone-map positive pruning: strictly below min or strictly above max must be pruned.
        assert!(
            !block.prune().might_contain(b"\x00\x00_below_min"),
            "{name}: below min should prune"
        );
        assert!(
            !block.prune().might_contain(b"\xff\xff_above_max"),
            "{name}: above max should prune"
        );
        assert!(
            !block.prune().might_contain_range(
                Bound::Included(b"\xff\xfe".as_slice()),
                Bound::Included(b"\xff\xff".as_slice())
            ),
            "{name}: out-of-range high should prune"
        );
        assert!(
            !block.prune().might_contain_range(
                Bound::Included(b"zzz".as_slice()),
                Bound::Included(b"aaa".as_slice())
            ),
            "{name}: inverted range should prune"
        );

        // Clean radix alphabet pruning (even WITHOUT zone maps!).
        if name == "Direct/SkeletonNibble16/clean" {
            assert!(
                !block.prune().might_contain_substring(b"Z"),
                "clean hex UUID SkeletonNibble16 must reject non-alphabet char 'Z'"
            );
            assert!(
                !block.prune().might_contain_prefix(b"00000000X"),
                "clean UUID SkeletonNibble16 must reject wrong delimiter 'X' at position 8"
            );
        }
        if name == "Direct/Nibble16/dirty" {
            // Dirty PFOR block contains "ZZ_EXCEPTION_TAIL", so 'Z' MUST NOT be rejected!
            assert!(
                block.prune().might_contain_substring(b"ZZ_EXCEPTION"),
                "dirty PFOR Nibble16 must NOT false-negative on exception characters"
            );
            assert!(block.prune().might_contain(b"ZZ_EXCEPTION_TAIL"));
        }
        if name == "Direct/Radix64/clean" {
            assert!(
                !block.prune().might_contain_substring(b"!"),
                "clean Base64url Radix64 must reject out-of-alphabet '!'"
            );
        }
    }
}

/// Pluggable & vectorized batch hashing (`hash_row`, `hash_all`, `hash_all_with`).
#[test]
fn batch_hashing_matches_row_hashing_and_custom_hasher() {
    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }

    for (name, block, expected) in build_query_blocks() {
        let mut custom_hashes = Vec::new();
        block.rows().hash_all_with(&mut custom_hashes, fnv1a_64);
        assert_eq!(custom_hashes.len(), expected.len());
        for (row_idx, maybe_row) in expected.iter().enumerate() {
            match maybe_row {
                Some(value) => assert_eq!(
                    custom_hashes[row_idx],
                    fnv1a_64(value),
                    "{name}: hash_all_with row {row_idx}"
                ),
                None => assert_eq!(
                    custom_hashes[row_idx], 0,
                    "{name}: hash_all_with NULL row {row_idx}"
                ),
            }
        }
    }
}

/// `hash_all_with` parity on empty blocks, `Direct + Empty` (non-null, nullable, all-NULL),
/// `WholeDictionary` with 8-bit packed IDs, and multi-batch framed streaming (`> 2048` rows and
/// `> 64 KiB` raw bytes).
#[test]
fn hash_all_with_covers_empty_bitwidth8_and_multibatch_streaming() {
    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }

    let codec = FrseCodec::default();
    let assert_hashes = |name: &str, block: &frse::FrseBlock, expected: &[Option<&[u8]>]| {
        let mut hashes = vec![0xDEAD_BEEF_u64; 7];
        block.rows().hash_all_with(&mut hashes, fnv1a_64);
        assert_eq!(hashes.len(), expected.len(), "{name}: length mismatch");
        for (idx, maybe_row) in expected.iter().enumerate() {
            let want = maybe_row.map_or(0, fnv1a_64);
            assert_eq!(hashes[idx], want, "{name}: row {idx}");
        }
    };

    // Empty block (0 rows).
    let empty_block = codec.encode(&[] as &[&[u8]]).unwrap();
    assert_hashes("empty", &empty_block, &[]);

    // Direct + Empty (all empty strings): non-null, nullable, and all-NULL.
    let no_wd_codec =
        FrseCodec::with_config(frse::CodecConfig::default().with_whole_dictionary(false));
    let empty_rows = vec![b"".as_slice(); 80];
    let direct_empty = no_wd_codec.encode(&empty_rows).unwrap();
    assert_hashes(
        "Direct+Empty/non-null",
        &direct_empty,
        &vec![Some(b"".as_slice()); 80],
    );

    let mask: Vec<bool> = (0..80).map(|i| i % 3 != 0).collect();
    let validity = build_validity(&mask);
    let direct_empty_nullable = no_wd_codec
        .encode_with(
            frse::EncodeInput::slices(&empty_rows).with_validity(&validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    let expected_nullable: Vec<Option<&[u8]>> =
        mask.iter().map(|&v| v.then_some(b"".as_slice())).collect();
    assert_hashes(
        "Direct+Empty/nullable",
        &direct_empty_nullable,
        &expected_nullable,
    );

    let all_null_validity = vec![0u8; 10];
    let direct_empty_all_null = no_wd_codec
        .encode_with(
            frse::EncodeInput::slices(&empty_rows).with_validity(&all_null_validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    assert_hashes(
        "Direct+Empty/all-null",
        &direct_empty_all_null,
        &vec![None; 80],
    );

    // WholeDictionary with bit_width == 8 (200 distinct values -> 129..=256 anchors).
    let vocab: Vec<Vec<u8>> = (0..200usize)
        .map(|i| format!("dict_entry_{i:04}").into_bytes())
        .collect();
    let wd_rows: Vec<&[u8]> = (0..1024usize)
        .map(|i| vocab[(i * 37) % vocab.len()].as_slice())
        .collect();
    let wd_non_null = codec.encode(&wd_rows).unwrap();
    assert_eq!(wd_non_null.anchor_mode(), AnchorMode::WholeDictionary);
    let wd_expected: Vec<Option<&[u8]>> = wd_rows.iter().copied().map(Some).collect();
    assert_hashes("WholeDictionary/u8/non-null", &wd_non_null, &wd_expected);

    let wd_mask: Vec<bool> = (0..wd_rows.len()).map(|i| i % 17 != 0).collect();
    let wd_validity = build_validity(&wd_mask);
    let wd_nullable = codec
        .encode_with(
            frse::EncodeInput::slices(&wd_rows).with_validity(&wd_validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    assert_eq!(wd_nullable.anchor_mode(), AnchorMode::WholeDictionary);
    let wd_expected_null: Vec<Option<&[u8]>> = wd_rows
        .iter()
        .zip(&wd_mask)
        .map(|(&r, &v)| v.then_some(r))
        .collect();
    assert_hashes(
        "WholeDictionary/u8/nullable",
        &wd_nullable,
        &wd_expected_null,
    );

    // Multi-batch framed streaming (> 2048 rows and > 64 KiB raw bytes, triggering both the
    // row-limit and byte-limit binary-search paths in `stream_batch_end`).
    let framed_storage: Vec<Vec<u8>> = (0..2500usize)
        .map(|i| {
            format!(
                "https://cdn.example.com/assets/2026/shard-{:02}/object-{i:06}-payload-data",
                i % 16
            )
            .into_bytes()
        })
        .collect();
    let framed_refs: Vec<&[u8]> = framed_storage.iter().map(Vec::as_slice).collect();
    let framed_non_null = codec.encode(&framed_refs).unwrap();
    assert_ne!(framed_non_null.anchor_mode(), AnchorMode::WholeDictionary);
    let framed_expected: Vec<Option<&[u8]>> = framed_refs.iter().copied().map(Some).collect();
    assert_hashes(
        "Framed/multibatch/non-null",
        &framed_non_null,
        &framed_expected,
    );

    let framed_mask: Vec<bool> = (0..framed_refs.len()).map(|i| i % 19 != 0).collect();
    let framed_validity = build_validity(&framed_mask);
    let framed_nullable = codec
        .encode_with(
            frse::EncodeInput::slices(&framed_refs).with_validity(&framed_validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    let framed_expected_null: Vec<Option<&[u8]>> = framed_refs
        .iter()
        .zip(&framed_mask)
        .map(|(&r, &v)| v.then_some(r))
        .collect();
    assert_hashes(
        "Framed/multibatch/nullable",
        &framed_nullable,
        &framed_expected_null,
    );
}

/// `WholeDictionary` stores anchors in strictly sorted unsigned byte order, enabling exact
/// `O(log D)` pruning (`might_contain*` rejects missing interior values), `O(1)` ID-based
/// `compare_rows`, and ID-range filtering (including all-`0xFF` prefixes and NULL placeholders).
#[test]
fn whole_dictionary_sorted_anchors_pruning_and_range_queries() {
    let values: &[&[u8]] = &[
        b"zeta",
        b"alpha",
        b"alpha_two",
        b"delta",
        b"\xFF\xFF_high",
        b"beta",
    ];
    let mut rows: Vec<&[u8]> = Vec::with_capacity(192);
    let mut validity = vec![0xFFu8; 192 / 8];
    for row_idx in 0..192usize {
        if row_idx % 31 == 0 {
            rows.push(b"ignored_null");
            validity[row_idx >> 3] &= !(1u8 << (row_idx & 7));
        } else {
            rows.push(values[row_idx % values.len()]);
        }
    }
    let block = FrseCodec::default()
        .encode_with(
            frse::EncodeInput::slices(&rows).with_validity(&validity),
            frse::EncodeOptions::new(),
        )
        .unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);

    // Exported dictionary entries must be strictly ascending.
    let export = block.as_whole_dictionary().unwrap();
    let dictionary_count = export.dictionary_count();
    for idx in 1..dictionary_count {
        assert!(
            export.value(idx - 1).unwrap() < export.value(idx).unwrap(),
            "dictionary not strictly sorted at {idx}"
        );
    }

    // NULL placeholder anchor ("") must not leak into value_min().
    assert_eq!(block.prune().value_min(), Some(b"alpha".as_slice()));
    assert_eq!(block.prune().value_max(), Some(b"\xFF\xFF_high".as_slice()));

    // Exact O(log D) dictionary pruning rejects missing values strictly between min and max.
    assert!(!block.prune().might_contain(b"charlie"));
    assert!(!block.prune().might_contain_prefix(b"ch"));
    assert!(!block.prune().might_contain_range(
        Bound::Included(b"beta_after".as_slice()),
        Bound::Excluded(b"delta".as_slice()),
    ));
    assert!(block.prune().might_contain(b"delta"));
    assert!(block.prune().might_contain_prefix(b"\xFF\xFF"));
    assert!(block.prune().might_contain_range(
        Bound::Excluded(b"beta".as_slice()),
        Bound::Included(b"delta".as_slice()),
    ));

    // Verify filter_starts_with (including all-0xFF upper-bound edge case) and filter_between.
    let mut bitmap = Vec::new();
    for prefix in [
        b"alpha".as_slice(),
        b"\xFF\xFF".as_slice(),
        b"missing".as_slice(),
    ] {
        block
            .filter()
            .starts_with(prefix, &mut bitmap)
            .expect("selection mask covers every row");
        for row_idx in 0..rows.len() {
            let valid = (validity[row_idx >> 3] >> (row_idx & 7)) & 1 != 0;
            let want = valid && rows[row_idx].starts_with(prefix);
            let got = (bitmap[row_idx >> 6] >> (row_idx & 63)) & 1 != 0;
            assert_eq!(got, want, "starts_with({prefix:?}) mismatch at {row_idx}");
        }
    }
    block
        .filter()
        .between(
            Bound::Excluded(b"beta".as_slice()),
            Bound::Included(b"zeta".as_slice()),
            &mut bitmap,
        )
        .expect("selection mask covers every row");
    for row_idx in 0..rows.len() {
        let valid = (validity[row_idx >> 3] >> (row_idx & 7)) & 1 != 0;
        let want =
            valid && rows[row_idx] > b"beta".as_slice() && rows[row_idx] <= b"zeta".as_slice();
        let got = (bitmap[row_idx >> 6] >> (row_idx & 63)) & 1 != 0;
        assert_eq!(got, want, "between mismatch at {row_idx}");
    }
}

type FilterCall = fn(&FrseBlock, Option<&[u64]>, &mut Vec<u64>) -> Result<(), RowError>;

/// A selection mask shorter than `ceil(num_rows / 64)` words used to deselect the missing rows
/// silently. Every filter must reject it instead, and accept exact and longer masks.
#[test]
fn every_filter_rejects_a_selection_mask_shorter_than_the_block() {
    let owned: Vec<Vec<u8>> = (0..130)
        .map(|row| format!("row-{row:03}").into_bytes())
        .collect();
    let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let block = FrseCodec::default().encode(&rows).expect("encodable rows");
    let filters: [(&str, FilterCall); 18] = [
        ("eq", |b, m, o| {
            b.filter().with_optional_selection_mask(m).eq(b"row-129", o)
        }),
        ("ne", |b, m, o| {
            b.filter().with_optional_selection_mask(m).ne(b"row-129", o)
        }),
        ("in", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .in_values(&[b"row-001", b"row-129"], o)
        }),
        ("lt", |b, m, o| {
            b.filter().with_optional_selection_mask(m).lt(b"row-200", o)
        }),
        ("le", |b, m, o| {
            b.filter().with_optional_selection_mask(m).le(b"row-200", o)
        }),
        ("gt", |b, m, o| {
            b.filter().with_optional_selection_mask(m).gt(b"row-000", o)
        }),
        ("ge", |b, m, o| {
            b.filter().with_optional_selection_mask(m).ge(b"row-000", o)
        }),
        ("between", |b, m, o| {
            b.filter().with_optional_selection_mask(m).between(
                Bound::Included(b"row-000".as_slice()),
                Bound::Included(b"row-200".as_slice()),
                o,
            )
        }),
        ("starts_with", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .starts_with(b"row-1", o)
        }),
        ("ends_with", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .ends_with(b"9", o)
        }),
        ("contains", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .contains(b"w-12", o)
        }),
        ("eq_ci", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .ignore_ascii_case()
                .eq(b"ROW-129", o)
        }),
        ("starts_with_ci", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .ignore_ascii_case()
                .starts_with(b"ROW-1", o)
        }),
        ("ends_with_ci", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .ignore_ascii_case()
                .ends_with(b"9", o)
        }),
        ("contains_ci", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .ignore_ascii_case()
                .contains(b"W-12", o)
        }),
        ("is_null", |b, m, o| {
            b.filter().with_optional_selection_mask(m).is_null(o)
        }),
        ("is_not_null", |b, m, o| {
            b.filter().with_optional_selection_mask(m).is_not_null(o)
        }),
        ("predicate", |b, m, o| {
            b.filter()
                .with_optional_selection_mask(m)
                .predicate(|row| row.ends_with(b"9"), o)
        }),
    ];
    let short_mask = [u64::MAX; 2];
    let exact_mask = [u64::MAX; 3];
    let long_mask = [u64::MAX; 4];
    for (name, filter) in filters {
        let mut output = Vec::new();
        assert_eq!(
            filter(&block, Some(&short_mask), &mut output),
            Err(RowError::BufferTooSmall { required: 3 }),
            "{name}"
        );
        let mut unmasked = Vec::new();
        filter(&block, None, &mut unmasked).expect("no mask");
        for mask in [&exact_mask[..], &long_mask[..]] {
            filter(&block, Some(mask), &mut output).expect("mask covers every row");
            assert_eq!(output, unmasked, "{name}");
        }
    }
}

fn encode_nullable_rows(codec: &FrseCodec, rows: &[Option<Vec<u8>>]) -> frse::FrseBlock {
    let slices: Vec<&[u8]> = rows.iter().map(|r| r.as_deref().unwrap_or(&[])).collect();
    let mut val = vec![0u8; rows.len().div_ceil(8)];
    for (i, r) in rows.iter().enumerate() {
        if r.is_some() {
            val[i / 8] |= 1u8 << (i % 8);
        }
    }
    codec
        .encode_with(
            frse::EncodeInput::slices(&slices).with_validity(&val),
            frse::EncodeOptions::default(),
        )
        .expect("enc")
}

#[test]
fn compressed_prefix_suffix_paths_on_dirty_radix_and_prefix_symbol() {
    let codec = FrseCodec::default();
    let b62 = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let sparse = [0b1010_0001_0011_1101u64, 0, 0b1001_0000_0111];
    let mut bm = Vec::new();

    // 1. Odd-nibble SkeletonNibble16 with PFOR exceptions & NULLs (starts_with & ends_with).
    let mut odd_sk: Vec<Option<Vec<u8>>> = (0..140)
        .map(|i| {
            Some(
                format!(
                    "ID_{:03x}-{:04x}_Z",
                    (i * 17) & 0xFFF,
                    (i * 31 + 5) & 0xFFFF
                )
                .into_bytes(),
            )
        })
        .collect();
    odd_sk[4] = Some(b"ID_ERR_Z".to_vec());
    odd_sk[9] = None;
    odd_sk[128] = None;
    let odd_b = encode_nullable_rows(&codec, &odd_sk);
    assert_eq!(
        (odd_b.anchor_mode(), odd_b.residual_mode()),
        (AnchorMode::Direct, ResidualMode::SkeletonNibble16)
    );
    let o1 = odd_sk[1].as_deref().unwrap();
    for m in [None, Some(sparse.as_slice())] {
        for p in [b"ID".as_slice(), &o1[..5], o1, b"ID_ERR", b"NOPE"] {
            odd_b
                .filter()
                .with_optional_selection_mask(m)
                .starts_with(p, &mut bm)
                .unwrap();
            assert_bitmap_masked(&odd_sk, m, &bm, |r| r.starts_with(p), "odd_sw");
        }
        for s in [b"Z".as_slice(), &o1[7..], o1, b"ERR_Z", b"NOPE"] {
            odd_b
                .filter()
                .with_optional_selection_mask(m)
                .ends_with(s, &mut bm)
                .unwrap();
            assert_bitmap_masked(&odd_sk, m, &bm, |r| r.ends_with(s), "odd_ew");
        }
    }

    // 2. Dirty Direct + Radix64 ends_with with PFOR exceptions & NULLs.
    let mut r64: Vec<Option<Vec<u8>>> = (0..160usize)
        .map(|i| {
            let mut st = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            Some(
                (0..10 + (i % 15))
                    .map(|_| {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        b62[((st >> 32) as usize) % b62.len()]
                    })
                    .collect(),
            )
        })
        .collect();
    r64[3] = Some(b"***err***".to_vec());
    r64[11] = None;
    let r64_b = encode_nullable_rows(&codec, &r64);
    assert_eq!(
        (r64_b.anchor_mode(), r64_b.residual_mode()),
        (AnchorMode::Direct, ResidualMode::Radix64)
    );
    let rs = r64[5].as_deref().unwrap();
    for m in [None, Some(sparse.as_slice())] {
        for s in [&rs[rs.len() - 1..], &rs[rs.len() - 5..], rs, b"***"] {
            r64_b
                .filter()
                .with_optional_selection_mask(m)
                .ends_with(s, &mut bm)
                .unwrap();
            assert_bitmap_masked(&r64, m, &bm, |r| r.ends_with(s), "r64_ew");
        }
    }

    // 3. PrefixFrame + Symbol: empty/short residual & prefix-only '@' byte.
    let mut psym: Vec<Option<Vec<u8>>> = (0..160)
        .map(|i| {
            let tail = match i % 8 {
                0 => String::new(),
                1 => format!("x{}", i % 10),
                _ => format!(
                    "item/order-summary-detail-{i:04}/status-active-region-us-east-{}",
                    i % 7
                ),
            };
            Some(
                format!(
                    "https://tenant-{:02}@api.example.com/v1/resource/{tail}",
                    i / 8
                )
                .into_bytes(),
            )
        })
        .collect();
    psym[15] = None;
    let psym_b = encode_nullable_rows(&codec, &psym);
    assert!(matches!(
        psym_b.anchor_mode(),
        AnchorMode::Stride8Prefix | AnchorMode::PrefixDictionary
    ));
    assert_eq!(psym_b.residual_mode(), ResidualMode::Symbol);
    let (probe, pfx) = (
        psym[2].as_deref().unwrap(),
        b"https://tenant-00@api.example.com/v1/resource/x",
    );
    for m in [None, Some(sparse.as_slice())] {
        for s in [
            b"us-east-3".as_slice(),
            b"resource/",
            b"@api.example.com/v1/resource/x1",
            b"never_~~~",
        ] {
            psym_b
                .filter()
                .with_optional_selection_mask(m)
                .ends_with(s, &mut bm)
                .unwrap();
            assert_bitmap_masked(&psym, m, &bm, |r| r.ends_with(s), "psym_ew");
        }
        psym_b
            .filter()
            .with_optional_selection_mask(m)
            .eq(probe, &mut bm)
            .unwrap();
        assert_bitmap_masked(&psym, m, &bm, |r| r == probe, "psym_eq");
        psym_b
            .filter()
            .with_optional_selection_mask(m)
            .lt(probe, &mut bm)
            .unwrap();
        assert_bitmap_masked(&psym, m, &bm, |r| r < probe, "psym_lt");
        psym_b
            .filter()
            .with_optional_selection_mask(m)
            .starts_with(pfx, &mut bm)
            .unwrap();
        assert_bitmap_masked(&psym, m, &bm, |r| r.starts_with(pfx), "psym_sw");
    }
}

#[test]
fn between_empty_lower_mask_and_symbol_contains_long_needle_sparse_mask() {
    let codec = FrseCodec::default();
    let needle = b"extraordinary-substring-match-token";
    let mut rows: Vec<Option<Vec<u8>>> = (0..200)
        .map(|i| {
            let s = if i % 19 == 0 {
                format!(
                    "event-{i:03} payload has {} inside log #{i} alpha beta gamma",
                    std::str::from_utf8(needle).unwrap()
                )
            } else {
                format!("event-{i:03} ordinary log number {i} alpha beta gamma delta")
            };
            Some(s.into_bytes())
        })
        .collect();
    rows[0] = None;
    rows[19] = None;
    let block = encode_nullable_rows(&codec, &rows);
    assert_eq!(
        (block.anchor_mode(), block.residual_mode()),
        (AnchorMode::Direct, ResidualMode::Symbol)
    );

    let mut bm = vec![u64::MAX; 10];
    block
        .filter()
        .between(
            Bound::Included(b"zzzz_above_all".as_slice()),
            Bound::Included(b"zzzz_upper".as_slice()),
            &mut bm,
        )
        .unwrap();
    assert_eq!(bm, vec![0u64; rows.len().div_ceil(64)]);

    let sparse = [0b1000_0001u64, 0, 0b1000_0000_0000_0010, 1];
    let dense = [
        0xFFFF_00FF_00FF_FFFFu64,
        0x00FF_00FF_00FF_00FF,
        u64::MAX,
        0xFF,
    ];
    for m in [None, Some(sparse.as_slice()), Some(dense.as_slice())] {
        block
            .filter()
            .with_optional_selection_mask(m)
            .contains(needle, &mut bm)
            .unwrap();
        assert_bitmap_masked(
            &rows,
            m,
            &bm,
            |r| r.windows(needle.len()).any(|w| w == needle),
            "sym_contains",
        );
    }
}

#[test]
fn compare_rows_and_contains_empty_and_proper_prefix_edge_cases() {
    let codec = FrseCodec::default();
    let check_cmp = |blk: &frse::FrseBlock, rows: &[Option<Vec<u8>>], limit: u32, null_id: u32| {
        for l in 0..limit {
            for r in 0..limit {
                let want = rows[l as usize]
                    .as_ref()
                    .zip(rows[r as usize].as_ref())
                    .map(|(a, b)| a.cmp(b));
                assert_eq!(blk.rows().compare(l, r).unwrap(), want);
            }
        }
        assert_eq!(
            blk.rows().compare(null_id, 999),
            Err(RowError::IdOutOfBounds { id: 999 })
        );
    };

    // 1. Direct + Empty
    let empty: Vec<Option<Vec<u8>>> = vec![Some(vec![]), None, Some(vec![]), Some(vec![])];
    let eb = encode_nullable_rows(&codec, &empty);
    assert_eq!(
        (eb.anchor_mode(), eb.residual_mode()),
        (AnchorMode::Direct, ResidualMode::Empty)
    );
    check_cmp(&eb, &empty, 4, 1);
    assert!(!eb.rows().contains(0, b"a").unwrap() && eb.rows().contains(0, b"").unwrap());

    // 2. Stride8Prefix with proper-prefix pairs
    let mut s8: Vec<Option<Vec<u8>>> = Vec::new();
    for g in 0..20 {
        let base = format!("https://sorted-host-{g:02}.example.com/path/to/item/");
        for t in [
            "abca-anchor",
            "abca",
            "abcd",
            "abc",
            "ab",
            "abz",
            "abca-anchor",
        ] {
            s8.push(Some(format!("{base}{t}").into_bytes()));
        }
        s8.push((g != 0).then(|| format!("{base}abca-tail-{g}").into_bytes()));
    }
    let s8b = encode_nullable_rows(&codec, &s8);
    assert_eq!(s8b.anchor_mode(), AnchorMode::Stride8Prefix);
    check_cmp(&s8b, &s8, 16, 7);

    // 3. PrefixDictionary with proper-prefix anchors
    let pfxs = [
        "https://api.service.example.com/",
        "https://api.service.example.com/v1/",
        "https://cdn.static.example.org/assets/",
    ];
    let mut pd: Vec<Option<Vec<u8>>> = (0..150)
        .map(|i| {
            let tail = match i {
                2 => String::new(),
                _ if i % 4 == 0 => format!("zzz-{i:04}"),
                _ if i % 4 == 1 => format!("aaa-{i:04}"),
                _ => format!("res-{i:04}-payload"),
            };
            Some(format!("{}{tail}", pfxs[(i * 7) % 3]).into_bytes())
        })
        .collect();
    pd[6] = None;
    let pdb = encode_nullable_rows(&codec, &pd);
    assert_eq!(pdb.anchor_mode(), AnchorMode::PrefixDictionary);
    check_cmp(&pdb, &pd, 20, 6);
}

fn assert_byte_lengths_match_scalar(block: &FrseBlock, label: &str) {
    let row_count = block.row_count();
    let rows = block.rows();
    let expected: Vec<u32> = (0..row_count).map(|r| rows.byte_len(r).unwrap()).collect();

    // Full-block `byte_lengths` with trailing sentinel preserved.
    let sentinel = 0xDEAD_BEEFu32;
    let mut out = vec![sentinel; row_count as usize + 3];
    rows.byte_lengths(&mut out).unwrap();
    assert_eq!(&out[..row_count as usize], &expected[..], "{label}: full");
    assert_eq!(
        &out[row_count as usize..],
        &[sentinel; 3],
        "{label}: trailing sentinel"
    );

    // Representative sub-ranges: empty, single-row, mid-group, cross-group, tail.
    let mut ranges = vec![0..0, row_count..row_count, 0..row_count];
    if row_count > 0 {
        ranges.push(0..1);
        ranges.push((row_count - 1)..row_count);
    }
    for &(start, end) in &[
        (1, 5),
        (5, 63),
        (0, 64),
        (60, 68),
        (63, 65),
        (64, 128),
        (65, 190),
        (127, 193),
        (130, 140),
        (192, row_count),
        (200, row_count),
    ] {
        if start <= end && end <= row_count {
            ranges.push(start..end);
        }
    }
    for range in ranges {
        let len = (range.end - range.start) as usize;
        let mut buf = vec![sentinel; len + 2];
        rows.byte_lengths_range(range.clone(), &mut buf).unwrap();
        assert_eq!(
            &buf[..len],
            &expected[range.start as usize..range.end as usize],
            "{label}: range {range:?}"
        );
        assert_eq!(
            &buf[len..],
            &[sentinel; 2],
            "{label}: range {range:?} sentinel"
        );
    }
}

#[test]
fn bulk_byte_lengths_match_scalar_across_all_block_layouts() {
    for (label, block, expected) in build_query_blocks() {
        assert_byte_lengths_match_scalar(&block, label);
        let mut out = vec![0u32; block.row_count() as usize];
        block.rows().byte_lengths(&mut out).unwrap();
        for (idx, (got, maybe_row)) in out.iter().zip(&expected).enumerate() {
            let want = maybe_row
                .as_ref()
                .map_or(0, |v| u32::try_from(v.len()).unwrap());
            assert_eq!(*got, want, "{label}: row {idx}");
        }
    }
}

#[test]
fn bulk_byte_lengths_whole_dictionary_constant_sparse_packed_and_nullable() {
    let codec = FrseCodec::default();

    // 1. Mixed Constant + Sparse + Packed (bit_width != 8) + partial tail (275 rows) + NULLs.
    let mut rows_mixed: Vec<Option<Vec<u8>>> = Vec::with_capacity(275);
    // Group 0 (0..64): Constant
    for _ in 0..64 {
        rows_mixed.push(Some(b"constant-group-value".to_vec()));
    }
    // Group 1 (64..128): Sparse (base with exceptions at lanes 0, 17, 40, 63, including a NULL)
    for lane in 0..64 {
        match lane {
            0 => rows_mixed.push(Some(b"exc0".to_vec())),
            17 => rows_mixed.push(None),
            40 => rows_mixed.push(Some(b"exception-forty-longer".to_vec())),
            63 => rows_mixed.push(Some(b"x".to_vec())),
            _ => rows_mixed.push(Some(b"sparse-base".to_vec())),
        }
    }
    // Group 2 (128..192): Sparse with exceptions only in the first half (lanes 2, 5)
    for lane in 0..64 {
        if lane == 2 || lane == 5 {
            rows_mixed.push(Some(b"early-exc".to_vec()));
        } else {
            rows_mixed.push(Some(b"sparse-base".to_vec()));
        }
    }
    // Group 3 (192..256): Packed (varied values + NULLs)
    let vocab = [
        &b"a"[..],
        &b"bb"[..],
        &b"ccc"[..],
        &b"dddd"[..],
        &b"eeeee"[..],
        &b"ffffff"[..],
    ];
    for lane in 0..64 {
        if lane % 11 == 0 {
            rows_mixed.push(None);
        } else {
            rows_mixed.push(Some(vocab[(lane * 5 + 1) % vocab.len()].to_vec()));
        }
    }
    // Group 4 (256..275): Partial tail (19 rows, sparse with exception at lane 18 and NULL at 7)
    for lane in 0..19 {
        match lane {
            7 => rows_mixed.push(None),
            18 => rows_mixed.push(Some(b"tail-exception".to_vec())),
            _ => rows_mixed.push(Some(b"sparse-base".to_vec())),
        }
    }

    let block_mixed = encode_nullable_rows(&codec, &rows_mixed);
    assert_eq!(block_mixed.anchor_mode(), AnchorMode::WholeDictionary);
    assert_byte_lengths_match_scalar(&block_mixed, "WholeDictionary mixed");

    // Exhaustive sub-range check inside Sparse group 1 & 2 (every interesting lane window).
    for range in [
        64..65,
        65..80,
        65..82,
        80..105,
        104..128,
        105..127,
        127..128,
        128..131,
        134..192,
        256..275,
        260..274,
    ] {
        let len = (range.end - range.start) as usize;
        let mut buf = vec![0u32; len];
        block_mixed
            .rows()
            .byte_lengths_range(range.clone(), &mut buf)
            .unwrap();
        for (i, r) in range.enumerate() {
            assert_eq!(buf[i], block_mixed.rows().byte_len(r).unwrap());
        }
    }

    // 2. WholeDictionary with bit_width == 8 (180 distinct values) and partial tail.
    let vocab_u8: Vec<Vec<u8>> = (0..180usize)
        .map(|i| format!("dict-u8-{i:03}-{}", "x".repeat(i % 13)).into_bytes())
        .collect();
    let rows_u8: Vec<&[u8]> = (0..1000usize)
        .map(|i| vocab_u8[(i * 37 + 3) % vocab_u8.len()].as_slice())
        .collect();
    let block_u8 = codec.encode(&rows_u8).unwrap();
    assert_eq!(block_u8.anchor_mode(), AnchorMode::WholeDictionary);
    assert_byte_lengths_match_scalar(&block_u8, "WholeDictionary u8");

    // 3. WholeDictionary with bit_width == 9 (300 distinct values) and partial tail.
    let vocab_u9: Vec<Vec<u8>> = (0..300usize)
        .map(|i| format!("dict-u9-{i:03}-{}", "y".repeat(i % 17)).into_bytes())
        .collect();
    let rows_u9: Vec<&[u8]> = (0..1500usize)
        .map(|i| vocab_u9[(i * 53 + 7) % vocab_u9.len()].as_slice())
        .collect();
    let block_u9 = codec.encode(&rows_u9).unwrap();
    assert_eq!(block_u9.anchor_mode(), AnchorMode::WholeDictionary);
    assert_byte_lengths_match_scalar(&block_u9, "WholeDictionary u9");
}

#[test]
fn bulk_byte_lengths_error_cases_and_empty_block() {
    let codec = FrseCodec::default();

    // Empty block.
    let empty = codec.encode(&[]).unwrap();
    assert_eq!(empty.rows().byte_lengths(&mut []), Ok(()));
    assert_eq!(empty.rows().byte_lengths_range(0..0, &mut []), Ok(()));
    assert_eq!(
        empty.rows().byte_lengths_range(0..1, &mut [0]),
        Err(RowError::RangeOutOfBounds { start: 0, end: 1 })
    );

    // Non-empty block.
    let rows: Vec<&[u8]> = vec![b"alpha", b"beta", b"gamma", b"delta", b"epsilon"];
    let block = codec.encode(&rows).unwrap();
    assert_eq!(
        block.rows().byte_lengths(&mut [0u32; 4]),
        Err(RowError::BufferTooSmall { required: 5 })
    );
    assert_eq!(
        block.rows().byte_lengths_range(1..4, &mut [0u32; 2]),
        Err(RowError::BufferTooSmall { required: 3 })
    );
    assert_eq!(
        block
            .rows()
            .byte_lengths_range(std::ops::Range { start: 4, end: 3 }, &mut [0u32; 5]),
        Err(RowError::RangeOutOfBounds { start: 4, end: 3 })
    );
    assert_eq!(
        block.rows().byte_lengths_range(0..6, &mut [0u32; 6]),
        Err(RowError::RangeOutOfBounds { start: 0, end: 6 })
    );
    assert_eq!(
        block.rows().byte_lengths_range(u32::MAX..u32::MAX, &mut []),
        Err(RowError::RangeOutOfBounds {
            start: u32::MAX,
            end: u32::MAX
        })
    );
    // Empty range inside bounds succeeds even with empty output slice.
    assert_eq!(block.rows().byte_lengths_range(3..3, &mut []), Ok(()));
    assert_eq!(block.rows().byte_lengths_range(5..5, &mut []), Ok(()));
}
