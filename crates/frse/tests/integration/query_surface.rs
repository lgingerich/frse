use std::ops::Bound;

use crate::{TestBlock, TestRng, bit_is_set, build_validity};
use frse::{AnchorMode, FrseBuf, FrseCodec, FrseError, FrsePage, PageFilter, ResidualMode};

fn filter_with_mask<'a>(page: FrsePage<'a>, mask: Option<&'a [u64]>) -> PageFilter<'a> {
    let filter = page.filter();
    match mask {
        Some(m) => filter.with_selection_mask(m),
        None => filter,
    }
}

fn like_contains_pattern(needle: &[u8]) -> Vec<u8> {
    let mut pat = Vec::with_capacity(needle.len() + 2);
    pat.push(b'%');
    for &b in needle {
        if matches!(b, b'%' | b'_' | b'\\') {
            pat.push(b'\\');
        }
        pat.push(b);
    }
    pat.push(b'%');
    pat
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
    let mut rng = TestRng::new(0x9E37_79B9_7F4A_7C15);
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
            .encode_with(frse::EncodeInput::slices(&raw_rows).with_validity(&validity))
            .unwrap();
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        blocks.push(("WholeDictionary", block, expected));
    }

    // 2. Direct + SkeletonNibble16 (clean UUIDs + one dirty variant).
    {
        let storage: Vec<Vec<u8>> = (0..130usize)
            .map(|_| {
                let mut uuid = Vec::with_capacity(36);
                uuid.extend_from_slice(&rng.next_hex(8));
                uuid.push(b'-');
                uuid.extend_from_slice(&rng.next_hex(4));
                uuid.push(b'-');
                uuid.extend_from_slice(&rng.next_hex(4));
                uuid.push(b'-');
                uuid.extend_from_slice(&rng.next_hex(4));
                uuid.push(b'-');
                uuid.extend_from_slice(&rng.next_hex(12));
                uuid
            })
            .collect();
        let mask: Vec<bool> = (0..130).map(|row_idx| row_idx % 11 != 0).collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let validity = build_validity(&mask);
        let block = codec
            .encode_with(frse::EncodeInput::slices(&refs).with_validity(&validity))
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
        blocks.push(("Direct/SkeletonNibble16/clean", block, expected));
    }

    // 3. Direct + Nibble16 (dirty PFOR exception).
    {
        let mut storage: Vec<Vec<u8>> = (0..130usize)
            .map(|row_idx| rng.next_hex(18 + (row_idx % 15)))
            .collect();
        storage[5] = b"ZZ_EXCEPTION_TAIL".to_vec();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Nibble16);
        let expected = storage.into_iter().map(Some).collect();
        blocks.push(("Direct/Nibble16/dirty", block, expected));
    }

    // 4. Direct + Radix64 (clean).
    {
        let storage: Vec<Vec<u8>> = (0..130usize)
            .map(|row_idx| {
                (0..16 + (row_idx % 17))
                    .map(|_| BASE64_URL[((rng.next_u64() >> 58) & 63) as usize])
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Radix64);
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
            .encode_with(frse::EncodeInput::slices(&refs).with_validity(&validity))
            .unwrap();
        assert!(matches!(
            block.as_page().anchor_mode(),
            AnchorMode::Direct | AnchorMode::Delta16
        ));
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Framed/Sym", block, expected));
    }

    // 6. Delta16 + Symbol (nullable).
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
            .encode_with(frse::EncodeInput::slices(&refs).with_validity(&validity))
            .unwrap();
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::Delta16);
        let expected = storage
            .into_iter()
            .zip(mask)
            .map(|(value, is_valid)| is_valid.then_some(value))
            .collect();
        blocks.push(("Delta16/Sym", block, expected));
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
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::Direct);
        assert_eq!(block.as_page().residual_mode(), ResidualMode::Symbol);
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

        let page = block.as_page();
        let mut bitmap = Vec::new();
        for &(mask_label, selection_mask) in &masks {
            let filter = filter_with_mask(page, selection_mask);
            // eq, ne, lt, le, gt, ge
            for probe in [b"".as_slice(), sample, sample2, b"~_high_probe"] {
                filter
                    .eq(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row == probe,
                    &format!("{name}/{mask_label}/eq"),
                );

                filter
                    .ne(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row != probe,
                    &format!("{name}/{mask_label}/ne"),
                );

                filter
                    .lt(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row < probe,
                    &format!("{name}/{mask_label}/lt"),
                );

                filter
                    .le(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row <= probe,
                    &format!("{name}/{mask_label}/le"),
                );

                filter
                    .gt(probe, &mut bitmap)
                    .expect("selection mask covers every row");
                assert_bitmap_masked(
                    &expected,
                    selection_mask,
                    &bitmap,
                    |row| row > probe,
                    &format!("{name}/{mask_label}/gt"),
                );

                filter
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
                        filter
                            .between(lower, upper, &mut bitmap)
                            .expect("selection mask covers every row");
                        assert_bitmap_masked(
                            &expected,
                            selection_mask,
                            &bitmap,
                            |row| std::ops::RangeBounds::<&[u8]>::contains(&(lower, upper), &row),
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
                filter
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
                filter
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

            filter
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

            filter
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

            filter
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

            filter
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
        }

        // Conjunctive pipeline using previous output bitmap as selection_mask.
        let mut stage1 = Vec::new();
        let mut stage2 = Vec::new();
        let prefix = &sample[..sample.len().min(4)];
        let suffix = &sample[sample.len().saturating_sub(3)..];
        page.filter()
            .starts_with(prefix, &mut stage1)
            .expect("selection mask covers every row");
        page.filter()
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
                .as_page()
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

/// `filter().in_values(...)` across every block layout on empty, singleton, duplicate, empty-byte,
/// linear, sorted, and hash-tier needle lists, with and without a selection mask, and rejecting a
/// short selection mask with `FrseError::BufferTooSmall`.
#[test]
fn filter_in_values_across_layouts_all_tiers() {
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

    let mut direct_bitmap = Vec::new();
    for (list_name, needles) in needle_lists {
        for (block_name, block, expected) in &blocks {
            let page = block.as_page();
            let word_count = (page.row_count() as usize).div_ceil(64);
            let alternating_mask: Vec<u64> = vec![0x5555_5555_5555_5555u64; word_count];
            for selection_mask in [None, Some(alternating_mask.as_slice())] {
                for ignore_case in [false, true] {
                    let mut filter = filter_with_mask(page, selection_mask);
                    if ignore_case {
                        filter = filter.ignore_ascii_case();
                    }
                    filter
                        .in_values(needles, &mut direct_bitmap)
                        .expect("selection mask covers every row");
                    assert_bitmap_masked(
                        expected,
                        selection_mask,
                        &direct_bitmap,
                        |row| {
                            if ignore_case {
                                needles.iter().any(|&n| row.eq_ignore_ascii_case(n))
                            } else {
                                needles.contains(&row)
                            }
                        },
                        &format!("{block_name}/in_values/{list_name}/ci={ignore_case}"),
                    );
                }
            }
            if word_count > 0 {
                let short_mask = vec![u64::MAX; word_count - 1];
                let err = page
                    .filter()
                    .with_selection_mask(&short_mask)
                    .in_values(needles, &mut direct_bitmap)
                    .expect_err("short selection mask must be rejected");
                assert!(matches!(err, FrseError::BufferTooSmall { .. }));
            }
        }
    }
}

/// Block-level pruning (`compute_min_max`, `prune().might_contain*`): ZERO false negatives across
/// all blocks (including dirty PFOR radix and nullable blocks) plus verified positive pruning via
/// dictionary binary search and `Alphabet16`/`Alphabet64` character sets.
#[test]
fn block_pruning_zone_maps_and_alphabet_rejection() {
    for (name, block, expected) in build_query_blocks() {
        let page = block.as_page();
        let pruner = page.prune();
        let valid_rows: Vec<&[u8]> = expected.iter().filter_map(Option::as_deref).collect();
        let true_min = valid_rows.iter().copied().min();
        let true_max = valid_rows.iter().copied().max();
        let min_max = page.compute_min_max();
        assert_eq!(
            min_max.as_ref().map(|(lo, _)| lo.as_slice()),
            true_min,
            "{name}: compute_min_max min"
        );
        assert_eq!(
            min_max.as_ref().map(|(_, hi)| hi.as_slice()),
            true_max,
            "{name}: compute_min_max max"
        );

        // Zero false negatives for every present row, prefix, substring, and enclosing range!
        for &row in &valid_rows {
            assert!(
                pruner.might_contain(row),
                "{name}: false negative on might_contain"
            );
            assert!(
                pruner.might_contain_range(Bound::Included(row), Bound::Included(row)),
                "{name}: false negative on point range"
            );
            if !row.is_empty() {
                assert!(
                    pruner.might_contain_prefix(&row[..1]),
                    "{name}: false negative on prefix"
                );
                let mid = row.len() / 2;
                let sub_pat = like_contains_pattern(&row[mid..(mid + 3).min(row.len())]);
                assert!(
                    pruner.might_contain_like(&sub_pat),
                    "{name}: false negative on substring LIKE"
                );
            }
        }

        // Inverted range must always prune.
        assert!(
            !pruner.might_contain_range(
                Bound::Included(b"zzz".as_slice()),
                Bound::Included(b"aaa".as_slice())
            ),
            "{name}: inverted range should prune"
        );

        // WholeDictionary exact pruning: strictly below min or strictly above max must prune.
        if page.anchor_mode() == AnchorMode::WholeDictionary {
            assert!(
                !pruner.might_contain(b"\x00\x00_below_min"),
                "{name}: below min should prune"
            );
            assert!(
                !pruner.might_contain(b"\xff\xff_above_max"),
                "{name}: above max should prune"
            );
            assert!(
                !pruner.might_contain_range(
                    Bound::Included(b"\xff\xfe".as_slice()),
                    Bound::Included(b"\xff\xff".as_slice())
                ),
                "{name}: out-of-range high should prune"
            );
        }

        // Clean radix alphabet pruning.
        if name == "Direct/SkeletonNibble16/clean" {
            assert!(
                !pruner.might_contain_like(b"%Z%"),
                "clean hex UUID SkeletonNibble16 must reject non-alphabet char 'Z'"
            );
            assert!(
                !pruner.might_contain_prefix(b"00000000X"),
                "clean UUID SkeletonNibble16 must reject wrong delimiter 'X' at position 8"
            );
        }
        if name == "Direct/Nibble16/dirty" {
            // Dirty PFOR block contains "ZZ_EXCEPTION_TAIL", so 'Z' MUST NOT be rejected!
            assert!(
                pruner.might_contain_like(&like_contains_pattern(b"ZZ_EXCEPTION")),
                "dirty PFOR Nibble16 must NOT false-negative on exception characters"
            );
            assert!(pruner.might_contain(b"ZZ_EXCEPTION_TAIL"));
        }
        if name == "Direct/Radix64/clean" {
            assert!(
                !pruner.might_contain_like(b"%!%"),
                "clean Base64url Radix64 must reject out-of-alphabet '!'"
            );
        }
    }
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
        .encode_with(frse::EncodeInput::slices(&rows).with_validity(&validity))
        .unwrap();
    let page = block.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);

    // Exported dictionary entries must be strictly ascending.
    let export = page.whole_dictionary().unwrap();
    let dictionary_count = export.dictionary_count();
    let mut prev = Vec::new();
    let mut cur = Vec::new();
    export.dictionary_entry_into(0, &mut prev).unwrap();
    for idx in 1..dictionary_count {
        export.dictionary_entry_into(idx, &mut cur).unwrap();
        assert!(prev < cur, "dictionary not strictly sorted at {idx}");
        std::mem::swap(&mut prev, &mut cur);
    }

    // NULL placeholder anchor ("") must not leak into compute_min_max().
    assert_eq!(
        page.compute_min_max(),
        Some((b"alpha".to_vec(), b"\xFF\xFF_high".to_vec()))
    );

    // Exact O(log D) dictionary pruning rejects missing values strictly between min and max.
    let pruner = page.prune();
    assert!(!pruner.might_contain(b"charlie"));
    assert!(!pruner.might_contain_prefix(b"ch"));
    assert!(!pruner.might_contain_range(
        Bound::Included(b"beta_after".as_slice()),
        Bound::Excluded(b"delta".as_slice()),
    ));
    assert!(pruner.might_contain(b"delta"));
    assert!(pruner.might_contain_prefix(b"\xFF\xFF"));
    assert!(pruner.might_contain_range(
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
        page.filter()
            .starts_with(prefix, &mut bitmap)
            .expect("selection mask covers every row");
        for row_idx in 0..rows.len() {
            let valid = (validity[row_idx >> 3] >> (row_idx & 7)) & 1 != 0;
            let want = valid && rows[row_idx].starts_with(prefix);
            let got = (bitmap[row_idx >> 6] >> (row_idx & 63)) & 1 != 0;
            assert_eq!(got, want, "starts_with({prefix:?}) mismatch at {row_idx}");
        }
    }
    page.filter()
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

type FilterCall = fn(FrsePage<'_>, Option<&[u64]>, &mut Vec<u64>) -> Result<(), FrseError>;

/// A selection mask shorter than `ceil(num_rows / 64)` words used to deselect the missing rows
/// silently. Every filter must reject it instead, and accept exact and longer masks.
#[test]
fn every_filter_rejects_a_selection_mask_shorter_than_the_block() {
    let owned: Vec<Vec<u8>> = (0..130)
        .map(|row| format!("row-{row:03}").into_bytes())
        .collect();
    let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let block = FrseCodec::default().encode(&rows).expect("encodable rows");
    let page = block.as_page();
    let filters: [(&str, FilterCall); 17] = [
        ("eq", |b, m, o| filter_with_mask(b, m).eq(b"row-129", o)),
        ("ne", |b, m, o| filter_with_mask(b, m).ne(b"row-129", o)),
        ("in", |b, m, o| {
            filter_with_mask(b, m).in_values(&[b"row-001", b"row-129"], o)
        }),
        ("lt", |b, m, o| filter_with_mask(b, m).lt(b"row-200", o)),
        ("le", |b, m, o| filter_with_mask(b, m).le(b"row-200", o)),
        ("gt", |b, m, o| filter_with_mask(b, m).gt(b"row-000", o)),
        ("ge", |b, m, o| filter_with_mask(b, m).ge(b"row-000", o)),
        ("between", |b, m, o| {
            filter_with_mask(b, m).between(
                Bound::Included(b"row-000".as_slice()),
                Bound::Included(b"row-200".as_slice()),
                o,
            )
        }),
        ("starts_with", |b, m, o| {
            filter_with_mask(b, m).starts_with(b"row-1", o)
        }),
        ("ends_with", |b, m, o| {
            filter_with_mask(b, m).ends_with(b"9", o)
        }),
        ("contains", |b, m, o| {
            filter_with_mask(b, m).contains(b"w-12", o)
        }),
        ("eq_ci", |b, m, o| {
            filter_with_mask(b, m).ignore_ascii_case().eq(b"ROW-129", o)
        }),
        ("starts_with_ci", |b, m, o| {
            filter_with_mask(b, m)
                .ignore_ascii_case()
                .starts_with(b"ROW-1", o)
        }),
        ("ends_with_ci", |b, m, o| {
            filter_with_mask(b, m)
                .ignore_ascii_case()
                .ends_with(b"9", o)
        }),
        ("contains_ci", |b, m, o| {
            filter_with_mask(b, m)
                .ignore_ascii_case()
                .contains(b"W-12", o)
        }),
        ("is_null", |b, m, o| filter_with_mask(b, m).is_null(o)),
        ("is_not_null", |b, m, o| {
            filter_with_mask(b, m).is_not_null(o)
        }),
    ];
    let short_mask = [u64::MAX; 2];
    let exact_mask = [u64::MAX; 3];
    let long_mask = [u64::MAX; 4];
    for (name, filter) in filters {
        let mut output = Vec::new();
        assert_eq!(
            filter(page, Some(&short_mask), &mut output),
            Err(FrseError::BufferTooSmall { required: 3 }),
            "{name}"
        );
        let mut unmasked = Vec::new();
        filter(page, None, &mut unmasked).expect("no mask");
        for mask in [&exact_mask[..], &long_mask[..]] {
            filter(page, Some(mask), &mut output).expect("mask covers every row");
            assert_eq!(output, unmasked, "{name}");
        }
    }
}

fn encode_nullable_rows(codec: &FrseCodec, rows: &[Option<Vec<u8>>]) -> FrseBuf<Vec<u8>> {
    let slices: Vec<&[u8]> = rows.iter().map(|r| r.as_deref().unwrap_or(&[])).collect();
    let mut val = vec![0u8; rows.len().div_ceil(8)];
    for (i, r) in rows.iter().enumerate() {
        if r.is_some() {
            val[i / 8] |= 1u8 << (i % 8);
        }
    }
    codec
        .encode_with(frse::EncodeInput::slices(&slices).with_validity(&val))
        .expect("enc")
}

#[test]
fn compressed_prefix_suffix_paths_on_dirty_radix_and_prefix_symbol() {
    let codec = FrseCodec::default();
    let b62 = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let sparse = [0b1010_0001_0011_1101u64, 0, 0b1001_0000_0111];
    let mut bm = Vec::new();

    // 1. Odd-nibble SkeletonNibble16 with const_prefix, PFOR exceptions & NULLs (starts_with &
    //    ends_with). Use hashed hex digits so entropy genuinely prefers SkeletonNibble16 over
    //    Symbol even after stripping `const_prefix = "ID_"`.
    let mut odd_sk: Vec<Option<Vec<u8>>> = (0..140u64)
        .map(|i| {
            let h = i
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xD1B5_4A32_D192_ED03);
            let h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            Some(format!("ID_{:03x}-{:04x}_Z", (h >> 20) & 0xFFF, (h >> 4) & 0xFFFF).into_bytes())
        })
        .collect();
    odd_sk[4] = Some(b"ID_ERR_Z".to_vec());
    odd_sk[9] = None;
    odd_sk[128] = None;
    let odd_b = encode_nullable_rows(&codec, &odd_sk);
    let odd_p = odd_b.as_page();
    assert_eq!(
        (odd_p.anchor_mode(), odd_p.residual_mode()),
        (AnchorMode::Direct, ResidualMode::SkeletonNibble16)
    );
    let o1 = odd_sk[1].as_deref().unwrap();
    for m in [None, Some(sparse.as_slice())] {
        let f = filter_with_mask(odd_p, m);
        for p in [b"ID".as_slice(), &o1[..5], o1, b"ID_ERR", b"NOPE"] {
            f.starts_with(p, &mut bm).unwrap();
            assert_bitmap_masked(&odd_sk, m, &bm, |r| r.starts_with(p), "odd_sw");
        }
        for s in [b"Z".as_slice(), &o1[7..], o1, b"ERR_Z", b"NOPE"] {
            f.ends_with(s, &mut bm).unwrap();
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
    let r64_p = r64_b.as_page();
    assert_eq!(
        (r64_p.anchor_mode(), r64_p.residual_mode()),
        (AnchorMode::Direct, ResidualMode::Radix64)
    );
    let rs = r64[5].as_deref().unwrap();
    for m in [None, Some(sparse.as_slice())] {
        let f = filter_with_mask(r64_p, m);
        for s in [&rs[rs.len() - 1..], &rs[rs.len() - 5..], rs, b"***"] {
            f.ends_with(s, &mut bm).unwrap();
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
    let psym_p = psym_b.as_page();
    assert_eq!(psym_p.anchor_mode(), AnchorMode::Delta16);
    assert_eq!(psym_p.residual_mode(), ResidualMode::Symbol);
    let (probe, pfx) = (
        psym[2].as_deref().unwrap(),
        b"https://tenant-00@api.example.com/v1/resource/x",
    );
    for m in [None, Some(sparse.as_slice())] {
        let f = filter_with_mask(psym_p, m);
        for s in [
            b"us-east-3".as_slice(),
            b"resource/",
            b"@api.example.com/v1/resource/x1",
            b"never_~~~",
        ] {
            f.ends_with(s, &mut bm).unwrap();
            assert_bitmap_masked(&psym, m, &bm, |r| r.ends_with(s), "psym_ew");
        }
        f.eq(probe, &mut bm).unwrap();
        assert_bitmap_masked(&psym, m, &bm, |r| r == probe, "psym_eq");
        f.lt(probe, &mut bm).unwrap();
        assert_bitmap_masked(&psym, m, &bm, |r| r < probe, "psym_lt");
        f.starts_with(pfx, &mut bm).unwrap();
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
    let page = block.as_page();
    assert_eq!(
        (page.anchor_mode(), page.residual_mode()),
        (AnchorMode::Direct, ResidualMode::Symbol)
    );

    let mut bm = vec![u64::MAX; 10];
    page.filter()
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
        filter_with_mask(page, m).contains(needle, &mut bm).unwrap();
        assert_bitmap_masked(
            &rows,
            m,
            &bm,
            |r| r.windows(needle.len()).any(|w| w == needle),
            "sym_contains",
        );
    }
}

fn assert_byte_lengths_match_scalar(page: FrsePage<'_>, label: &str) {
    let row_count = page.row_count();
    let rows = page.rows();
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
        let page = block.as_page();
        assert_byte_lengths_match_scalar(page, label);
        let mut out = vec![0u32; page.row_count() as usize];
        page.rows().byte_lengths(&mut out).unwrap();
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
    let page_mixed = block_mixed.as_page();
    assert_eq!(page_mixed.anchor_mode(), AnchorMode::WholeDictionary);
    assert_byte_lengths_match_scalar(page_mixed, "WholeDictionary mixed");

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
        page_mixed
            .rows()
            .byte_lengths_range(range.clone(), &mut buf)
            .unwrap();
        for (i, r) in range.enumerate() {
            assert_eq!(buf[i], page_mixed.rows().byte_len(r).unwrap());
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
    assert_eq!(
        block_u8.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert_byte_lengths_match_scalar(block_u8.as_page(), "WholeDictionary u8");

    // 3. WholeDictionary with bit_width == 9 (300 distinct values) and partial tail.
    let vocab_u9: Vec<Vec<u8>> = (0..300usize)
        .map(|i| format!("dict-u9-{i:03}-{}", "y".repeat(i % 17)).into_bytes())
        .collect();
    let rows_u9: Vec<&[u8]> = (0..1500usize)
        .map(|i| vocab_u9[(i * 53 + 7) % vocab_u9.len()].as_slice())
        .collect();
    let block_u9 = codec.encode(&rows_u9).unwrap();
    assert_eq!(
        block_u9.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert_byte_lengths_match_scalar(block_u9.as_page(), "WholeDictionary u9");
}

#[test]
fn bulk_byte_lengths_error_cases_and_empty_block() {
    let codec = FrseCodec::default();

    // Empty block.
    let empty_buf = codec.encode(&[]).unwrap();
    let empty = empty_buf.as_page();
    assert_eq!(empty.rows().byte_lengths(&mut []), Ok(()));
    assert_eq!(empty.rows().byte_lengths_range(0..0, &mut []), Ok(()));
    assert_eq!(
        empty.rows().byte_lengths_range(0..1, &mut [0]),
        Err(FrseError::RangeOutOfBounds { start: 0, end: 1 })
    );

    // Non-empty block.
    let rows: Vec<&[u8]> = vec![b"alpha", b"beta", b"gamma", b"delta", b"epsilon"];
    let block_buf = codec.encode(&rows).unwrap();
    let block = block_buf.as_page();
    assert_eq!(
        block.rows().byte_lengths(&mut [0u32; 4]),
        Err(FrseError::BufferTooSmall { required: 5 })
    );
    assert_eq!(
        block.rows().byte_lengths_range(1..4, &mut [0u32; 2]),
        Err(FrseError::BufferTooSmall { required: 3 })
    );
    assert_eq!(
        block
            .rows()
            .byte_lengths_range(std::ops::Range { start: 4, end: 3 }, &mut [0u32; 5]),
        Err(FrseError::RangeOutOfBounds { start: 4, end: 3 })
    );
    assert_eq!(
        block.rows().byte_lengths_range(0..6, &mut [0u32; 6]),
        Err(FrseError::RangeOutOfBounds { start: 0, end: 6 })
    );
    assert_eq!(
        block.rows().byte_lengths_range(u32::MAX..u32::MAX, &mut []),
        Err(FrseError::RangeOutOfBounds {
            start: u32::MAX,
            end: u32::MAX
        })
    );
    // Empty range inside bounds succeeds even with empty output slice.
    assert_eq!(block.rows().byte_lengths_range(3..3, &mut []), Ok(()));
    assert_eq!(block.rows().byte_lengths_range(5..5, &mut []), Ok(()));
}

fn assert_opt_bitmap(
    label: &str,
    op: &str,
    rows: &[Option<Vec<u8>>],
    got: &[u64],
    mut want: impl FnMut(&[u8]) -> bool,
) {
    for (idx, row) in rows.iter().enumerate() {
        let actual = ((got[idx >> 6] >> (idx & 63)) & 1) != 0;
        let expected = row.as_deref().is_some_and(&mut want);
        assert_eq!(actual, expected, "{label} {op} row {idx}");
    }
}

fn filter_with_ci(page: FrsePage<'_>, ci: bool) -> frse::PageFilter<'_> {
    if ci {
        page.filter().ignore_ascii_case()
    } else {
        page.filter()
    }
}

#[test]
fn direct_radix_compressed_filters_match_reference_across_codecs_and_exceptions() {
    let codec = FrseCodec::default();
    let hex = b"0123456789abcdef";
    let b64 = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    let mut state = 0x5EED_CAFE_1234_5678u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // 1. Nibble16 (mixed odd/even lengths + empty + NULL + PFOR exceptions + const_prefix).
    let nib_rows: Vec<Option<Vec<u8>>> = (0..400usize)
        .map(|i| {
            if i == 3 {
                return None;
            }
            if i == 7 {
                return Some(Vec::new());
            }
            if i == 11 {
                return Some(b"pfx-".to_vec());
            }
            if i == 19 {
                return Some(b"pfx-ZZZ_EXCEPTION_1!".to_vec());
            }
            if i == 211 {
                return Some(b"pfx-a".to_vec());
            }
            let len = 1 + (i % 31);
            let mut s = b"pfx-".to_vec();
            for _ in 0..len {
                s.push(hex[(next_u64() & 15) as usize]);
            }
            Some(s)
        })
        .collect();
    // 2. SkeletonNibble16 (UUIDs with PFOR exceptions, empty, NULL).
    let skel_rows: Vec<Option<Vec<u8>>> = (0..400usize)
        .map(|i| {
            if i == 5 {
                return None;
            }
            if i == 13 {
                return Some(Vec::new());
            }
            if i == 29 {
                return Some(b"00000000-0000-4000-8000-00000000ZZZZ".to_vec());
            }
            let mut u = [0u8; 36];
            let mut pos = 0usize;
            for _ in 0..32usize {
                if matches!(pos, 8 | 13 | 18 | 23) {
                    u[pos] = b'-';
                    pos += 1;
                }
                u[pos] = if pos == 14 {
                    b'4'
                } else {
                    hex[(next_u64() & 15) as usize]
                };
                pos += 1;
            }
            Some(u.to_vec())
        })
        .collect();
    // 3. Mixed-case Radix64 (Base64 with ambiguous ASCII case + exceptions).
    let r64_rows: Vec<Option<Vec<u8>>> = (0..400usize)
        .map(|i| {
            if i == 2 {
                return None;
            }
            if i == 37 {
                return Some(b"bad~exception~row!".to_vec());
            }
            let len = 1 + (i % 33);
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                s.push(b64[(next_u64() & 63) as usize]);
            }
            Some(s)
        })
        .collect();
    let datasets = [
        ("Nibble16+cp", nib_rows.as_slice(), ResidualMode::Nibble16),
        (
            "SkeletonNibble16",
            skel_rows.as_slice(),
            ResidualMode::SkeletonNibble16,
        ),
        (
            "Radix64-mixed-case",
            r64_rows.as_slice(),
            ResidualMode::Radix64,
        ),
    ];

    for (label, rows, expected_mode) in datasets {
        let buf = encode_nullable_rows(&codec, rows);
        let page = buf.as_page();
        assert_eq!(page.anchor_mode(), AnchorMode::Direct, "{label}");
        assert_eq!(page.residual_mode(), expected_mode, "{label}");

        let sample = rows[40].as_deref().unwrap();
        let sample_upper: Vec<u8> = sample.iter().map(u8::to_ascii_uppercase).collect();
        let mut bm = Vec::new();

        for (ci, target) in [(false, sample), (true, sample_upper.as_slice())] {
            filter_with_ci(page, ci).eq(target, &mut bm).unwrap();
            assert_opt_bitmap(label, "eq", rows, &bm, |r| {
                if ci {
                    r.eq_ignore_ascii_case(target)
                } else {
                    r == target
                }
            });
            for plen in [1usize, 2, 5, target.len()] {
                let p = &target[..plen.min(target.len())];
                filter_with_ci(page, ci).starts_with(p, &mut bm).unwrap();
                assert_opt_bitmap(label, "starts_with", rows, &bm, |r| {
                    r.len() >= p.len()
                        && if ci {
                            r[..p.len()].eq_ignore_ascii_case(p)
                        } else {
                            &r[..p.len()] == p
                        }
                });
            }
            for slen in [1usize, 2, 5, target.len()] {
                let s = &target[target.len().saturating_sub(slen)..];
                filter_with_ci(page, ci).ends_with(s, &mut bm).unwrap();
                assert_opt_bitmap(label, "ends_with", rows, &bm, |r| {
                    r.len() >= s.len()
                        && if ci {
                            r[r.len() - s.len()..].eq_ignore_ascii_case(s)
                        } else {
                            &r[r.len() - s.len()..] == s
                        }
                });
            }
        }

        // Between with Included/Excluded and short 1B/2B boundary ties.
        let lo_full = rows[20].as_deref().unwrap();
        let hi_full = rows[60].as_deref().unwrap();
        let (lo_b, hi_b) = if lo_full <= hi_full {
            (lo_full, hi_full)
        } else {
            (hi_full, lo_full)
        };
        let bound_cases = [
            (Bound::Included(lo_b), Bound::Included(hi_b)),
            (Bound::Excluded(lo_b), Bound::Excluded(hi_b)),
            (
                Bound::Included(&lo_b[..1]),
                Bound::Excluded(&hi_b[..2.min(hi_b.len())]),
            ),
            (Bound::Unbounded, Bound::Included(b"0")),
            (Bound::Included(b"\x00"), Bound::Included(b"\xFF")),
        ];
        for (lo, hi) in bound_cases {
            page.filter().between(lo, hi, &mut bm).unwrap();
            assert_opt_bitmap(label, "between", rows, &bm, |r| {
                let lok = match lo {
                    Bound::Unbounded => true,
                    Bound::Included(b) => r >= b,
                    Bound::Excluded(b) => r > b,
                };
                let hok = match hi {
                    Bound::Unbounded => true,
                    Bound::Included(b) => r <= b,
                    Bound::Excluded(b) => r < b,
                };
                lok && hok
            });
        }

        // Contains (exact & CI, including constant-only `-`, `-4`, delimiter-spanning, prefix-overlapping, and exception needles).
        let needles: [&[u8]; 7] = [
            b"-",
            b"-4",
            b"FX-A",
            b"EXC",
            b"r_a",
            &sample[sample.len() / 3..(sample.len() / 3 + 6).min(sample.len())],
            &sample_upper[sample.len() / 3..(sample.len() / 3 + 6).min(sample.len())],
        ];
        for n in needles {
            for ci in [false, true] {
                filter_with_ci(page, ci).contains(n, &mut bm).unwrap();
                assert_opt_bitmap(label, "contains", rows, &bm, |r| {
                    if n.is_empty() {
                        true
                    } else if ci {
                        r.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
                    } else {
                        r.windows(n.len()).any(|w| w == n)
                    }
                });
            }
        }

        // IN values (exact & CI across 16 needles including exceptions).
        let in_needles: Vec<Vec<u8>> = (0..16).filter_map(|k| rows[k * 19 + 1].clone()).collect();
        let in_upper: Vec<Vec<u8>> = in_needles
            .iter()
            .map(|v| v.iter().map(u8::to_ascii_uppercase).collect())
            .collect();
        for (ci, list) in [(false, &in_needles), (true, &in_upper)] {
            let refs: Vec<&[u8]> = list.iter().map(Vec::as_slice).collect();
            filter_with_ci(page, ci).in_values(&refs, &mut bm).unwrap();
            assert_opt_bitmap(label, "in_values", rows, &bm, |r| {
                refs.iter().any(|&n| {
                    if ci {
                        r.eq_ignore_ascii_case(n)
                    } else {
                        r == n
                    }
                })
            });
        }
    }
}

#[test]
fn delta16_lcp_propagating_and_suffix_filters_match_reference() {
    let codec = FrseCodec::default();
    // Sorted URLs with shared const_prefix, multi-row prefix chains, exact-cp rows, empty rows,
    // and NULLs to exercise Delta16+Symbol LCP propagation, backward-walk ends_with, and >16B NFA.
    let mut rows: Vec<Option<Vec<u8>>> = Vec::new();
    let hosts = [
        "https://alpha.example.com/v1/items/",
        "https://bravo.example.com/v2/orders/",
        "https://charlie.example.com/v3/users/",
    ];
    for (hi, host) in hosts.iter().enumerate() {
        for sub in 0..24usize {
            let tag = (hi * 1000 + sub).wrapping_mul(0x9E37_79B9) & 0xFFFF_FFFF;
            for k in 0..16usize {
                let s = format!(
                    "{host}tenant_{tag:08x}/bucket_{sub:02}/entry_{hi}_{sub:02}_{k:03}.json"
                );
                rows.push(Some(s.into_bytes()));
            }
        }
    }
    // Inject special boundary rows inside quarters (empty, exact const_prefix, NULL, duplicates).
    rows.insert(0, None);
    rows.insert(3, Some(Vec::new()));
    rows.insert(7, Some(b"https://".to_vec()));
    rows.insert(19, Some(rows[18].clone().unwrap()));
    rows.insert(
        20,
        Some(b"https://alpha.example.com/v1/items/tenant_00000000".to_vec()),
    );
    rows.insert(
        21,
        Some(b"https://alpha.example.com/v1/items/tenant_00000000/".to_vec()),
    );

    let buf = encode_nullable_rows(&codec, &rows);
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Delta16);
    assert_eq!(page.residual_mode(), ResidualMode::Symbol);

    let mut bm = Vec::new();
    let target = rows[25].as_deref().unwrap();
    let target_upper: Vec<u8> = target.iter().map(u8::to_ascii_uppercase).collect();

    // eq & starts_with (exact & CI, including exact-cp and prefix-tie targets).
    for (ci, needle) in [
        (false, target),
        (true, target_upper.as_slice()),
        (false, b"https://".as_slice()),
        (
            false,
            b"https://alpha.example.com/v1/items/tenant_00000000".as_slice(),
        ),
    ] {
        filter_with_ci(page, ci).eq(needle, &mut bm).unwrap();
        assert_opt_bitmap("delta16", "eq", &rows, &bm, |r| {
            if ci {
                r.eq_ignore_ascii_case(needle)
            } else {
                r == needle
            }
        });
        filter_with_ci(page, ci)
            .starts_with(needle, &mut bm)
            .unwrap();
        assert_opt_bitmap("delta16", "starts_with", &rows, &bm, |r| {
            r.len() >= needle.len()
                && if ci {
                    r[..needle.len()].eq_ignore_ascii_case(needle)
                } else {
                    &r[..needle.len()] == needle
                }
        });
    }

    // between / lt / le / gt / ge across exact ties, strict bounds, and empty bounds.
    let lo = b"https://alpha.example.com/v1/items/tenant_00000000".as_slice();
    let hi = rows[420].as_deref().unwrap();
    let bound_cases = [
        (Bound::Included(lo), Bound::Included(hi)),
        (Bound::Excluded(lo), Bound::Excluded(hi)),
        (Bound::Unbounded, Bound::Included(lo)),
        (Bound::Excluded(lo), Bound::Unbounded),
        (
            Bound::Included(b"https://".as_slice()),
            Bound::Excluded(b"https://alpha.example.com/v1/items/tenant_00000000/".as_slice()),
        ),
    ];
    for (b_lo, b_hi) in bound_cases {
        page.filter().between(b_lo, b_hi, &mut bm).unwrap();
        assert_opt_bitmap("delta16", "between", &rows, &bm, |r| {
            let lok = match b_lo {
                Bound::Unbounded => true,
                Bound::Included(b) => r >= b,
                Bound::Excluded(b) => r > b,
            };
            let hok = match b_hi {
                Bound::Unbounded => true,
                Bound::Included(b) => r <= b,
                Bound::Excluded(b) => r < b,
            };
            lok && hok
        });
    }

    // ends_with: short suffix inside S_lane, long suffix spanning backward across Delta16 chain,
    // and full-row suffix spanning into const_prefix.
    let suffixes: [&[u8]; 5] = [
        b".json",
        b"_005.JSON",
        b"bucket_01/entry_0_01_005.json",
        b"https://alpha.example.com/v1/items/tenant_00000000",
        b"://",
    ];
    for suf in suffixes {
        for ci in [false, true] {
            filter_with_ci(page, ci).ends_with(suf, &mut bm).unwrap();
            assert_opt_bitmap("delta16", "ends_with", &rows, &bm, |r| {
                r.len() >= suf.len()
                    && if ci {
                        r[r.len() - suf.len()..].eq_ignore_ascii_case(suf)
                    } else {
                        &r[r.len() - suf.len()..] == suf
                    }
            });
        }
    }

    // contains >16B (exact & CI, including needles whose first 16B appear in const_prefix or shared prefix).
    let long_needles: [&[u8]; 4] = [
        &target[8..36],
        &target_upper[8..36],
        &hi[..32],
        b"bucket_07/entry_2_07_015.json",
    ];
    for needle in long_needles {
        for ci in [false, true] {
            filter_with_ci(page, ci).contains(needle, &mut bm).unwrap();
            assert_opt_bitmap("delta16", "contains_long", &rows, &bm, |r| {
                if ci {
                    r.windows(needle.len())
                        .any(|w| w.eq_ignore_ascii_case(needle))
                } else {
                    r.windows(needle.len()).any(|w| w == needle)
                }
            });
        }
    }
}

struct RowRangeQueries<'a> {
    probe: &'a [u8],
    lo: &'a [u8],
    hi: &'a [u8],
    prefix: &'a [u8],
    suffix: &'a [u8],
    substr: &'a [u8],
    like_pat: &'a [u8],
}

fn check_row_range_suite(
    label: &str,
    page: FrsePage<'_>,
    rows: &[Option<Vec<u8>>],
    q: RowRangeQueries<'_>,
) {
    let RowRangeQueries {
        probe,
        lo,
        hi,
        prefix,
        suffix,
        substr,
        like_pat,
    } = q;
    let n = u32::try_from(rows.len()).unwrap();
    let mut ranges = vec![0..0, 0..n.min(5), n.saturating_sub(3)..n];
    for (s, e) in [(63, 65), (64, 128), (67, 130), (67, 132), (127, 257)] {
        if e <= n {
            ranges.push(s..e);
        }
    }
    let needles: Vec<&[u8]> = vec![probe, lo, hi];
    let mut bm = Vec::new();
    for range in ranges {
        let len = (range.end - range.start) as usize;
        let mask_words = len.div_ceil(64);
        let alt_mask: Vec<u64> = (0..mask_words)
            .map(|w| {
                if w % 2 == 0 {
                    0xA55A_33CC_0F0F_F0F0
                } else {
                    0x5AA5_CC33_F0F0_0F0F
                }
            })
            .collect();
        for use_mask in [false, true] {
            let mask_opt = use_mask.then_some(alt_mask.as_slice());
            let build = || {
                let mut f = page.filter().with_row_range(range.clone());
                if let Some(m) = mask_opt {
                    f = f.with_selection_mask(m);
                }
                f
            };
            let check = |op: &str, got: &[u64], pred: &dyn Fn(Option<&[u8]>) -> bool| {
                assert_eq!(
                    got.len(),
                    mask_words,
                    "{label}/{op}/{range:?}/mask={use_mask}: len"
                );
                for rel in 0..len {
                    let allowed = mask_opt.is_none_or(|m| ((m[rel / 64] >> (rel % 64)) & 1) == 1);
                    let expected = allowed && pred(rows[range.start as usize + rel].as_deref());
                    let actual = ((got[rel / 64] >> (rel % 64)) & 1) == 1;
                    assert_eq!(
                        actual,
                        expected,
                        "{label}/{op}/{range:?}/mask={use_mask} mismatch at rel={rel} (row={})",
                        range.start as usize + rel
                    );
                }
                if !len.is_multiple_of(64) && !got.is_empty() {
                    let tail_unused = !((1u64 << (len % 64)) - 1);
                    assert_eq!(
                        got[mask_words - 1] & tail_unused,
                        0,
                        "{label}/{op}/{range:?}: dirty tail bits"
                    );
                }
            };

            build().eq(probe, &mut bm).unwrap();
            check("eq", &bm, &|r| r.is_some_and(|b| b == probe));
            build().ne(probe, &mut bm).unwrap();
            check("ne", &bm, &|r| r.is_some_and(|b| b != probe));
            build().ignore_ascii_case().eq(probe, &mut bm).unwrap();
            check("eq_ci", &bm, &|r| {
                r.is_some_and(|b| b.eq_ignore_ascii_case(probe))
            });
            build().lt(hi, &mut bm).unwrap();
            check("lt", &bm, &|r| r.is_some_and(|b| b < hi));
            build().ge(lo, &mut bm).unwrap();
            check("ge", &bm, &|r| r.is_some_and(|b| b >= lo));
            build()
                .between(Bound::Included(lo), Bound::Excluded(hi), &mut bm)
                .unwrap();
            check("between", &bm, &|r| r.is_some_and(|b| b >= lo && b < hi));
            build().starts_with(prefix, &mut bm).unwrap();
            check("sw", &bm, &|r| r.is_some_and(|b| b.starts_with(prefix)));
            build().ends_with(suffix, &mut bm).unwrap();
            check("ew", &bm, &|r| r.is_some_and(|b| b.ends_with(suffix)));
            build().contains(substr, &mut bm).unwrap();
            check("cnt", &bm, &|r| {
                r.is_some_and(|b| b.windows(substr.len()).any(|w| w == substr))
            });
            build()
                .ignore_ascii_case()
                .contains(substr, &mut bm)
                .unwrap();
            check("cnt_ci", &bm, &|r| {
                r.is_some_and(|b| {
                    b.windows(substr.len())
                        .any(|w| w.eq_ignore_ascii_case(substr))
                })
            });
            build().in_values(&needles, &mut bm).unwrap();
            check("in", &bm, &|r| r.is_some_and(|b| needles.contains(&b)));
            build().like(like_pat, &mut bm).unwrap();
            check("like", &bm, &|r| {
                r.is_some_and(|b| {
                    let parts: Vec<&[u8]> = like_pat
                        .split(|&c| c == b'%')
                        .filter(|p| !p.is_empty())
                        .collect();
                    let mut pos = 0usize;
                    for p in parts {
                        let Some(idx) = b[pos..].windows(p.len()).position(|w| w == p) else {
                            return false;
                        };
                        pos += idx + p.len();
                    }
                    true
                })
            });
            build().is_null(&mut bm).unwrap();
            check("is_null", &bm, &|r| r.is_none());
            build().is_not_null(&mut bm).unwrap();
            check("is_not_null", &bm, &|r| r.is_some());
        }
    }
}

#[test]
fn with_row_range_and_small_page_filters_match_reference() {
    let codec = FrseCodec::default();

    // 1. WholeDictionary
    let wd_rows: Vec<Option<Vec<u8>>> = (0..300)
        .map(|i| {
            if i % 29 == 0 {
                None
            } else {
                Some(format!("status_code_{:02}_region_east", i % 12).into_bytes())
            }
        })
        .collect();
    let wd_block = encode_nullable_rows(&codec, &wd_rows);
    assert_eq!(
        wd_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    check_row_range_suite(
        "whole_dict",
        wd_block.as_page(),
        &wd_rows,
        RowRangeQueries {
            probe: b"status_code_05_region_east",
            lo: b"status_code_03_region_east",
            hi: b"status_code_09_region_east",
            prefix: b"status_code_0",
            suffix: b"region_east",
            substr: b"_05_",
            like_pat: b"%code_05%east%",
        },
    );

    // 2. Direct + Symbol (large & small 4 KiB page hitting active*2 < S and active*16 < S)
    let words = [
        "analytics",
        "billing",
        "checkout",
        "dashboard",
        "inventory",
        "payments",
        "shipping",
        "telemetry",
    ];
    let make_sym_rows = |n: usize| -> Vec<Option<Vec<u8>>> {
        (0..n)
            .map(|i| {
                if i % 31 == 0 {
                    None
                } else {
                    Some(
                        format!(
                            "https://service-{:02}.example.com/{}/items/row-{i:04}/{}_payload_{:02}.json",
                            i % 7,
                            words[i % words.len()],
                            words[(i * 3 + 1) % words.len()],
                            i % 13
                        )
                        .into_bytes(),
                    )
                }
            })
            .collect()
    };
    for (label, count) in [("direct_sym_large", 320usize), ("direct_sym_4kb", 48usize)] {
        let rows = make_sym_rows(count);
        let block = encode_nullable_rows(&codec, &rows);
        assert_eq!(
            (
                block.as_page().anchor_mode(),
                block.as_page().residual_mode()
            ),
            (AnchorMode::Direct, ResidualMode::Symbol),
            "{label}"
        );
        let p = rows[10].as_deref().unwrap();
        let lo = rows[5].as_deref().unwrap();
        let hi = rows[count - 5].as_deref().unwrap();
        check_row_range_suite(
            label,
            block.as_page(),
            &rows,
            RowRangeQueries {
                probe: p,
                lo,
                hi,
                prefix: b"https://service-03",
                suffix: b"payload_04.json",
                substr: b"items/row-00",
                like_pat: b"%service-03%items%json%",
            },
        );
    }

    // 3. Direct + Radix with PFOR exceptions before, inside, and after row ranges.
    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut rad_rows: Vec<Option<Vec<u8>>> = (0..320)
        .map(|i| {
            if i % 41 == 0 {
                return None;
            }
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let a = state;
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let b = state;
            Some(format!("{a:016x}{b:016x}").into_bytes())
        })
        .collect();
    for exc in [1usize, 68, 129, 250] {
        rad_rows[exc] = Some(format!("EXCEPTION-ROW-{exc:04}-NONHEX-ZZZ").into_bytes());
    }
    let rad_block = encode_nullable_rows(&codec, &rad_rows);
    assert_eq!(rad_block.as_page().anchor_mode(), AnchorMode::Direct);
    assert!(matches!(
        rad_block.as_page().residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16 | ResidualMode::Radix64
    ));
    check_row_range_suite(
        "direct_radix_exc",
        rad_block.as_page(),
        &rad_rows,
        RowRangeQueries {
            probe: rad_rows[68].as_deref().unwrap(),
            lo: b"40000000000000000000000000000000",
            hi: b"c0000000000000000000000000000000",
            prefix: b"a",
            suffix: b"0",
            substr: b"EXCEPTION",
            like_pat: b"%EXCEPTION%ZZZ%",
        },
    );

    // 4. Delta16 + Symbol
    let d16_words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"];
    let mut d16_raw: Vec<Vec<u8>> = (0..320usize)
        .map(|i| {
            format!(
                "https://sorted.example.com/tenant_{}_{:02}/bucket_{}_{:02}/item_{i:04}_{}.json",
                d16_words[i / 64 % d16_words.len()],
                i / 64,
                d16_words[(i / 8) % d16_words.len()],
                (i / 8) % 8,
                d16_words[i % d16_words.len()]
            )
            .into_bytes()
        })
        .collect();
    d16_raw.sort();
    let d16_rows: Vec<Option<Vec<u8>>> = d16_raw
        .into_iter()
        .enumerate()
        .map(|(i, s)| if i % 37 == 0 { None } else { Some(s) })
        .collect();
    let d16_block = encode_nullable_rows(&codec, &d16_rows);
    assert_eq!(
        (
            d16_block.as_page().anchor_mode(),
            d16_block.as_page().residual_mode()
        ),
        (AnchorMode::Delta16, ResidualMode::Symbol)
    );
    check_row_range_suite(
        "delta16_sym",
        d16_block.as_page(),
        &d16_rows,
        RowRangeQueries {
            probe: d16_rows[100].as_deref().unwrap(),
            lo: d16_rows[65].as_deref().unwrap(),
            hi: d16_rows[200].as_deref().unwrap(),
            prefix: b"https://sorted.example.com/tenant_bravo",
            suffix: b"_echo.json",
            substr: b"bucket_charlie",
            like_pat: b"%tenant_bravo%bucket%json%",
        },
    );
}

#[test]
fn like_fast_paths_row_lz_prefix_and_between_verdicts_match_reference() {
    let codec = FrseCodec::default();
    let mut bm = Vec::new();

    // 1. StartsAndEnds overlap rejection (`ab%ba` must reject `"aba"` and accept `"abba"`),
    //    pure-`_` CharLen on ASCII vs multi-byte UTF-8, and CI non-ASCII reject on ASCII page.
    let mut ascii_rows: Vec<Option<Vec<u8>>> = vec![
        None,
        Some(b"".to_vec()),
        Some(b"ab".to_vec()),
        Some(b"aba".to_vec()),
        Some(b"abba".to_vec()),
        Some(b"ABxyzBA".to_vec()),
        Some(b"abc".to_vec()),
        Some(b"abcd".to_vec()),
        Some(b"ab_long_payload_middle_ba".to_vec()),
    ];
    for i in 0..200 {
        ascii_rows.push(Some(
            format!("ab_row_{i:03}_segment_{:02}_ba", i % 17).into_bytes(),
        ));
    }
    let ascii_block = encode_nullable_rows(&codec, &ascii_rows);
    let ap = ascii_block.as_page();
    assert!(ap.is_ascii());

    for ci in [false, true] {
        filter_with_ci(ap, ci).like(b"ab%ba", &mut bm).unwrap();
        assert_opt_bitmap("ascii_sae", "ab%ba", &ascii_rows, &bm, |r| {
            r.len() >= 4
                && if ci {
                    r[..2].eq_ignore_ascii_case(b"ab")
                        && r[r.len() - 2..].eq_ignore_ascii_case(b"ba")
                } else {
                    r.starts_with(b"ab") && r.ends_with(b"ba")
                }
        });
        filter_with_ci(ap, ci).like(b"___", &mut bm).unwrap();
        assert_opt_bitmap("ascii_charlen_exact", "___", &ascii_rows, &bm, |r| {
            r.len() == 3
        });
        filter_with_ci(ap, ci).like(b"____%", &mut bm).unwrap();
        assert_opt_bitmap("ascii_charlen_min", "____%", &ascii_rows, &bm, |r| {
            r.len() >= 4
        });
        // Non-ASCII needle on all-ASCII page must reject under both exact and CI.
        let non_ascii = "café".as_bytes();
        filter_with_ci(ap, ci).eq(non_ascii, &mut bm).unwrap();
        assert!(bm.iter().all(|&w| w == 0));
        filter_with_ci(ap, ci)
            .starts_with(non_ascii, &mut bm)
            .unwrap();
        assert!(bm.iter().all(|&w| w == 0));
        filter_with_ci(ap, ci)
            .ends_with(non_ascii, &mut bm)
            .unwrap();
        assert!(bm.iter().all(|&w| w == 0));
        filter_with_ci(ap, ci).contains(non_ascii, &mut bm).unwrap();
        assert!(bm.iter().all(|&w| w == 0));
    }

    // 2. Multi-byte UTF-8 page: `CharLen` must count UTF-8 chars, NOT byte length.
    let utf8_rows: Vec<Option<Vec<u8>>> = vec![
        None,
        Some("é".as_bytes().to_vec()),    // 1 char, 2 bytes
        Some("éé".as_bytes().to_vec()),   // 2 chars, 4 bytes
        Some("🦀".as_bytes().to_vec()),   // 1 char, 4 bytes
        Some("a🦀b".as_bytes().to_vec()), // 3 chars, 6 bytes
        Some("abc".as_bytes().to_vec()),  // 3 chars, 3 bytes
    ];
    let utf8_block = encode_nullable_rows(&codec, &utf8_rows);
    let up = utf8_block.as_page();
    assert!(!up.is_ascii());
    up.filter().like(b"_", &mut bm).unwrap();
    assert_opt_bitmap("utf8_charlen_1", "_", &utf8_rows, &bm, |r| {
        std::str::from_utf8(r).unwrap().chars().count() == 1
    });
    up.filter().like(b"___", &mut bm).unwrap();
    assert_opt_bitmap("utf8_charlen_3", "___", &utf8_rows, &bm, |r| {
        std::str::from_utf8(r).unwrap().chars().count() == 3
    });
    up.filter().like(b"__%", &mut bm).unwrap();
    assert_opt_bitmap("utf8_charlen_2p", "__%", &utf8_rows, &bm, |r| {
        std::str::from_utf8(r).unwrap().chars().count() >= 2
    });

    // 3. Direct + RowLz with rows sharing >64-byte prefixes (exercising both the 64B stack probe
    //    and the >64B tie-breaker decode path on eq, starts_with, and between).
    let shared_80 = "x".repeat(72);
    let lz_rows: Vec<Option<Vec<u8>>> = (0..140usize)
        .map(|i| {
            if i == 0 {
                return None;
            }
            let head = match i % 4 {
                0 => format!("aaa_{shared_80}_variant_{i:04}"),
                1 => format!("mmm_{shared_80}_variant_{i:04}"),
                2 => format!("mmm_{shared_80}_variant_{:04}", i + 500),
                _ => format!("zzz_{shared_80}_variant_{i:04}"),
            };
            let mut rng = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
            let mut unique_chunk = String::with_capacity(260);
            for _ in 0..32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                unique_chunk.push_str(&format!("{:08x}", rng & 0xFFFF_FFFF));
            }
            let body = format!(
                "{{\"header\":\"{head}\",\"payload\":\"{}\"}}",
                unique_chunk.repeat(8)
            );
            Some(body.into_bytes())
        })
        .collect();
    let lz_block = encode_nullable_rows(&codec, &lz_rows);
    let lp = lz_block.as_page();
    assert_eq!(
        (lp.anchor_mode(), lp.residual_mode()),
        (AnchorMode::Direct, ResidualMode::RowLz)
    );
    let lz_eq = lz_rows[5].as_deref().unwrap();
    let lz_lo = lz_rows[5].as_deref().unwrap();
    let lz_hi = lz_rows[42].as_deref().unwrap();
    lp.filter().eq(lz_eq, &mut bm).unwrap();
    assert_opt_bitmap("row_lz", "eq", &lz_rows, &bm, |r| r == lz_eq);
    lp.filter().starts_with(&lz_eq[..84], &mut bm).unwrap();
    assert_opt_bitmap("row_lz", "sw84", &lz_rows, &bm, |r| {
        r.starts_with(&lz_eq[..84])
    });
    for (b_lo, b_hi) in [
        (Bound::Included(lz_lo), Bound::Included(lz_hi)),
        (Bound::Excluded(lz_lo), Bound::Excluded(lz_hi)),
        (Bound::Included(&lz_lo[..84]), Bound::Excluded(&lz_hi[..84])),
        (Bound::Unbounded, Bound::Excluded(lz_hi)),
        (Bound::Included(lz_lo), Bound::Unbounded),
    ] {
        lp.filter().between(b_lo, b_hi, &mut bm).unwrap();
        assert_opt_bitmap("row_lz", "between", &lz_rows, &bm, |r| {
            let lok = match b_lo {
                Bound::Unbounded => true,
                Bound::Included(b) => r >= b,
                Bound::Excluded(b) => r > b,
            };
            let hok = match b_hi {
                Bound::Unbounded => true,
                Bound::Included(b) => r <= b,
                Bound::Excluded(b) => r < b,
            };
            lok && hok
        });
    }
}

#[test]
fn simd_miniblock_tiled_mask_decode_and_pruner_range_bounds() {
    let codec = FrseCodec::default();
    let mut bm = Vec::new();

    // 1. WholeDictionary across bit widths 1, 2, 4, 6, 8, 10 (exercising SIMD u8x16, nibble
    //    swizzle_dyn, 5..=8 branchless LUT, and u32x4 packed filters).
    for (label, card) in [
        ("bw1", 2usize),
        ("bw2", 4),
        ("bw4", 16),
        ("bw6", 50),
        ("bw8", 200),
        ("bw10", 600),
    ] {
        let rows: Vec<Option<Vec<u8>>> = (0..1800usize)
            .map(|i| {
                if i % 97 == 0 {
                    None
                } else {
                    let id = (i.wrapping_mul(37).wrapping_add(i / 7)) % card;
                    Some(format!("val_{id:04}").into_bytes())
                }
            })
            .collect();
        let block = encode_nullable_rows(&codec, &rows);
        let p = block.as_page();
        assert_eq!(p.anchor_mode(), AnchorMode::WholeDictionary, "{label}");
        let target = format!("val_{:04}", card / 2).into_bytes();
        let lo = format!("val_{:04}", card / 4).into_bytes();
        let hi = format!("val_{:04}", (card * 3) / 4).into_bytes();
        p.filter().eq(&target, &mut bm).unwrap();
        assert_opt_bitmap(label, "eq", &rows, &bm, |r| r == target.as_slice());
        p.filter()
            .between(Bound::Included(&lo), Bound::Excluded(&hi), &mut bm)
            .unwrap();
        assert_opt_bitmap(label, "between", &rows, &bm, |r| {
            r >= lo.as_slice() && r < hi.as_slice()
        });
        p.filter().contains(b"000", &mut bm).unwrap();
        assert_opt_bitmap(label, "contains", &rows, &bm, |r| {
            r.windows(3).any(|w| w == b"000")
        });
    }

    // 2. Adaptive tiled `decode().mask` / `mask_range` parity across mixed tile densities
    //    (0%, 10% sparse, 50% alternating, 90% dense, 100% full-tile) + `PagePruner` range &
    //    constant-length pruning + streaming `compute_min_max`.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let hex = b"0123456789abcdef";
    let uuid_rows: Vec<Option<Vec<u8>>> = (0..1200usize)
        .map(|i| {
            if i % 53 == 0 {
                return None;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let a = rng;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let b = rng;
            let mut u = [0u8; 36];
            let mut pos = 0usize;
            for k in 0..32usize {
                if matches!(pos, 8 | 13 | 18 | 23) {
                    u[pos] = b'-';
                    pos += 1;
                }
                let nib = if k < 16 {
                    ((a >> (k * 4)) & 0xF) as usize
                } else {
                    ((b >> ((k - 16) * 4)) & 0xF) as usize
                };
                u[pos] = if pos == 14 { b'4' } else { hex[nib] };
                pos += 1;
            }
            Some(u.to_vec())
        })
        .collect();
    let uuid_block = encode_nullable_rows(&codec, &uuid_rows);
    let up = uuid_block.as_page();
    assert_eq!(up.residual_mode(), ResidualMode::SkeletonNibble16);

    // PagePruner: upper-bound range pruning works even on nullable pages (`"" < "g"`), while
    // lower-bound (`< "0"`) and fixed-length pruning trigger on non-null fixed-length pages.
    assert!(
        !up.prune()
            .might_contain_range(Bound::Included(b"g"), Bound::Unbounded)
    );
    assert!(
        up.prune()
            .might_contain_range(Bound::Included(b"0"), Bound::Included(b"f"))
    );

    let non_null_uuids: Vec<&[u8]> = uuid_rows.iter().flatten().map(Vec::as_slice).collect();
    let nn_block = codec.encode(&non_null_uuids).unwrap();
    let nnp = nn_block.as_page();
    assert_eq!(nnp.residual_mode(), ResidualMode::SkeletonNibble16);
    assert!(!nnp.prune().might_contain(b"short"));
    assert!(!nnp.prune().might_contain_prefix(&[b'0'; 40]));
    assert!(
        !nnp.prune()
            .might_contain_like(b"%0000000000000000000000000000000000000%")
    );
    assert!(
        !nnp.prune()
            .might_contain_range(Bound::Unbounded, Bound::Excluded(b"0"))
    );
    assert!(
        !nnp.prune()
            .might_contain_range(Bound::Included(b"g"), Bound::Unbounded)
    );
    assert!(
        nnp.prune()
            .might_contain_range(Bound::Included(b"0"), Bound::Included(b"f"))
    );

    // Streaming compute_min_max parity across >1000 rows (multiple 256-row tiles).
    let expected_min = uuid_rows.iter().flatten().min().unwrap().clone();
    let expected_max = uuid_rows.iter().flatten().max().unwrap().clone();
    assert_eq!(up.compute_min_max(), Some((expected_min, expected_max)));

    // Mixed-density mask across 1200 rows: tile 0=0%, tile 1=10%, tile 2=50%, tile 3=100%, tile 4=90%.
    let words = uuid_rows.len().div_ceil(64);
    let mut mixed_mask = vec![0u64; words];
    for r in 0..uuid_rows.len() {
        let sel = match r / 256 {
            0 => false,
            1 => r % 10 == 0,
            2 => r % 2 == 0,
            3 => true,
            _ => r % 10 != 0,
        };
        if sel {
            mixed_mask[r / 64] |= 1u64 << (r % 64);
        }
    }
    let mut out_mask = Vec::new();
    let mut off_mask = Vec::new();
    let mut out_idx = Vec::new();
    let mut off_idx = Vec::new();
    up.decode()
        .mask(&mixed_mask, &mut out_mask, &mut off_mask)
        .unwrap();
    let ids: Vec<u32> = (0..u32::try_from(uuid_rows.len()).unwrap())
        .filter(|&r| ((mixed_mask[r as usize / 64] >> (r % 64)) & 1) == 1)
        .collect();
    up.decode()
        .indices(&ids, &mut out_idx, &mut off_idx)
        .unwrap();
    assert_eq!(out_mask, out_idx);
    assert_eq!(off_mask, off_idx);

    // Also test unaligned `mask_range(137..1111)` hitting tiled path.
    let sub_len: usize = 1111 - 137;
    let sub_mask = vec![0x5555_5555_FFFF_FFFFu64; sub_len.div_ceil(64)];
    up.decode()
        .mask_range(137..1111, &sub_mask, &mut out_mask, &mut off_mask)
        .unwrap();
    let sub_ids: Vec<u32> = (0..sub_len)
        .filter(|&i| ((sub_mask[i / 64] >> (i % 64)) & 1) == 1)
        .map(|i| 137 + u32::try_from(i).unwrap())
        .collect();
    up.decode()
        .indices(&sub_ids, &mut out_idx, &mut off_idx)
        .unwrap();
    assert_eq!(out_mask, out_idx);
    assert_eq!(off_mask, off_idx);
}

#[test]
fn direct_raw_contains_rejects_boundary_straddles_and_handles_ranges() {
    // High-entropy payloads force `Direct + Raw` while embedding boundary-straddling "STRADDLE"
    // across row[i] ("...STRA") + row[i+1] ("DDLE..."), plus real interior hits.
    let mut rng = TestRng::new(0x5EED_CAFE_1234_5678);
    let mut rand_bytes = |n: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            // Avoid 'S'/'s' so random bytes cannot accidentally create "STRADDLE".
            let mut b = ((rng.next_u64() >> 32) & 0xFF) as u8;
            if b == b'S' || b == b's' {
                b = b'X';
            }
            out.push(b);
        }
        out
    };
    let mut var_rows: Vec<Vec<u8>> = Vec::with_capacity(600);
    for i in 0..600 {
        let row = match i % 67 {
            0 => b"".to_vec(),
            1 => {
                let mut r = rand_bytes(80 + (i % 13));
                r.extend_from_slice(b"STRA");
                r
            }
            2 => {
                let mut r = b"DDLE".to_vec();
                r.extend_from_slice(&rand_bytes(80 + (i % 11)));
                r
            }
            3 => {
                let mut r = rand_bytes(40 + (i % 7));
                r.extend_from_slice(b"STRADDLE");
                r.extend_from_slice(&rand_bytes(40));
                r
            }
            4 => {
                let mut r = rand_bytes(40 + (i % 5));
                r.extend_from_slice(b"stRaDdLe");
                r.extend_from_slice(&rand_bytes(40));
                r
            }
            _ => rand_bytes(80 + (i % 17)),
        };
        var_rows.push(row);
    }
    let mut const_rows: Vec<Vec<u8>> = Vec::with_capacity(600);
    for i in 0..600 {
        let row = match i % 61 {
            0 => {
                let mut r = rand_bytes(92);
                r.extend_from_slice(b"STRA");
                r
            }
            1 => {
                let mut r = b"DDLE".to_vec();
                r.extend_from_slice(&rand_bytes(92));
                r
            }
            2 => {
                let mut r = rand_bytes(44);
                r.extend_from_slice(b"STRADDLE");
                r.extend_from_slice(&rand_bytes(44));
                r
            }
            3 => {
                let mut r = rand_bytes(44);
                r.extend_from_slice(b"StRaDdLe");
                r.extend_from_slice(&rand_bytes(44));
                r
            }
            _ => rand_bytes(96),
        };
        assert_eq!(row.len(), 96);
        const_rows.push(row);
    }

    let codec = FrseCodec::default();
    for (name, rows) in [("var_raw", &var_rows), ("const_raw", &const_rows)] {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        let page = block.as_page();
        assert_eq!(
            (page.anchor_mode(), page.residual_mode()),
            (AnchorMode::Direct, ResidualMode::Raw),
            "{name} must select Direct+Raw"
        );
        let expected: Vec<Option<Vec<u8>>> = rows.iter().cloned().map(Some).collect();
        let mut out = Vec::new();
        for ignore_case in [false, true] {
            let mut f = page.filter();
            if ignore_case {
                f = f.ignore_ascii_case();
            }
            f.contains(b"STRADDLE", &mut out).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &out,
                |r| {
                    if ignore_case {
                        r.windows(8).any(|w| w.eq_ignore_ascii_case(b"STRADDLE"))
                    } else {
                        r.windows(8).any(|w| w == b"STRADDLE")
                    }
                },
                &format!("{name}/contains/ci={ignore_case}"),
            );

            // Also verify unaligned sub-range `with_row_range(67..181)` across group boundaries.
            let mut rf = page.filter().with_row_range(67..181);
            if ignore_case {
                rf = rf.ignore_ascii_case();
            }
            rf.contains(b"STRADDLE", &mut out).unwrap();
            for row_idx in 67..181usize {
                let got = ((out[(row_idx - 67) / 64] >> ((row_idx - 67) % 64)) & 1) == 1;
                let want = if ignore_case {
                    rows[row_idx]
                        .windows(8)
                        .any(|w| w.eq_ignore_ascii_case(b"STRADDLE"))
                } else {
                    rows[row_idx].windows(8).any(|w| w == b"STRADDLE")
                };
                assert_eq!(got, want, "{name}/range/row={row_idx}/ci={ignore_case}");
            }
        }
    }
}

#[test]
fn in_values_shared_prefix_suffix_bloom_and_row_lz_parity() {
    // 1) Shared-prefix URLs -> `Direct+Symbol` (exercises `NeedleTails` + `WordBloom` `FromEnd`).
    let sym_rows: Vec<Vec<u8>> = (0..300)
        .map(|i| {
            format!(
                "https://shared-prefix.example.com/api/v1/resource/item_{i:04}_payload_{:08x}",
                i * 2654435761usize
            )
            .into_bytes()
        })
        .collect();
    // 2) Repetitive long JSON rows -> `Direct+RowLz` (exercises `filter_in_direct_row_lz`).
    let lz_rows: Vec<Vec<u8>> = (0..200)
        .map(|i| {
            let mut rng = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xE703_7ED1_A0B4_28DB;
            let mut unique_chunk = String::with_capacity(260);
            for _ in 0..32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                unique_chunk.push_str(&format!("{:08x}", rng & 0xFFFF_FFFF));
            }
            format!(
                "{{\"id\":\"item_{i:04}_{:08x}\",\"body\":\"{}\"}}",
                i * 2654435761usize,
                unique_chunk.repeat(8)
            )
            .into_bytes()
        })
        .collect();

    let codec = FrseCodec::default();
    for (name, rows, want_res) in [
        ("symbol", &sym_rows, ResidualMode::Symbol),
        ("row_lz", &lz_rows, ResidualMode::RowLz),
    ] {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        let block = codec.encode(&refs).unwrap();
        let page = block.as_page();
        assert_eq!(
            (page.anchor_mode(), page.residual_mode()),
            (AnchorMode::Direct, want_res),
            "{name} layout mismatch"
        );
        let mut needles_owned: Vec<Vec<u8>> = (0..25)
            .map(|k| rows[(k * 7) % rows.len()].clone())
            .collect();
        for k in 0..175 {
            let mut miss = rows[k % rows.len()].clone();
            let last = miss.len() - 1;
            miss[last] ^= 0x01;
            needles_owned.push(miss);
        }
        let needles: Vec<&[u8]> = needles_owned.iter().map(Vec::as_slice).collect();
        let expected: Vec<Option<Vec<u8>>> = rows.iter().cloned().map(Some).collect();
        let mut out = Vec::new();
        for ignore_case in [false, true] {
            let mut f = page.filter();
            if ignore_case {
                f = f.ignore_ascii_case();
            }
            f.in_values(&needles, &mut out).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &out,
                |r| {
                    if ignore_case {
                        needles.iter().any(|&n| r.eq_ignore_ascii_case(n))
                    } else {
                        needles.contains(&r)
                    }
                },
                &format!("{name}/shared_prefix_in200/ci={ignore_case}"),
            );
        }
    }
}

type RangeBoundPair<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

fn verify_range_bounds_suite(
    label: &str,
    page: frse::FrsePage<'_>,
    rows: &[Option<Vec<u8>>],
    bounds: &[RangeBoundPair<'_>],
) {
    let mut out = Vec::new();
    let check_match = |r: &[u8], lo: Bound<&[u8]>, hi: Bound<&[u8]>| -> bool {
        let lo_ok = match lo {
            Bound::Unbounded => true,
            Bound::Included(b) => r >= b,
            Bound::Excluded(b) => r > b,
        };
        let hi_ok = match hi {
            Bound::Unbounded => true,
            Bound::Included(b) => r <= b,
            Bound::Excluded(b) => r < b,
        };
        lo_ok && hi_ok
    };
    for &(lo, hi) in bounds {
        page.filter().between(lo, hi, &mut out).unwrap();
        assert_bitmap_masked(
            rows,
            None,
            &out,
            |r| check_match(r, lo, hi),
            &format!("{label}/full/{lo:?}..{hi:?}"),
        );
        if rows.len() > 140 {
            let range = 19..137u32;
            let words = (range.end - range.start).div_ceil(64) as usize;
            let mask = vec![0xA5A5_5A5A_3C3C_C3C3u64; words];
            page.filter()
                .with_row_range(range.clone())
                .with_selection_mask(&mask)
                .between(lo, hi, &mut out)
                .unwrap();
            for (rel, row) in rows[range.start as usize..range.end as usize]
                .iter()
                .enumerate()
            {
                let selected = ((mask[rel / 64] >> (rel % 64)) & 1) == 1;
                let got = ((out[rel / 64] >> (rel % 64)) & 1) == 1;
                let want = selected && row.as_deref().is_some_and(|r| check_match(r, lo, hi));
                assert_eq!(got, want, "{label}/scoped/rel={rel}/{lo:?}..{hi:?}");
            }
        }
    }
}

#[test]
fn range_fast_paths_edge_cases_match_reference() {
    let codec = FrseCodec::default();
    let mut rng = TestRng::new(0x1234_5678_9ABC_DEF0);

    // 1) Direct + Raw (const-len 24B with 0x00/0xFF/<8B/==8B/>8B/head8 ties).
    let mut raw_const: Vec<Vec<u8>> = (0..200)
        .map(|i| match i {
            0 => vec![0x00; 24],
            1 => vec![0xFF; 24],
            2 => b"abcdefgh0000000000000000".to_vec(),
            3 => b"abcdefgh1111111111111111".to_vec(),
            4 => {
                b"abcdefgh\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff".to_vec()
            }
            _ => (0..24)
                .map(|_| ((rng.next_u64() >> 32) & 0xFF) as u8)
                .collect(),
        })
        .collect();
    raw_const[5] = b"0123456789abcdef01234567".to_vec();
    let raw_const_refs: Vec<&[u8]> = raw_const.iter().map(Vec::as_slice).collect();
    let raw_const_blk = codec.encode(&raw_const_refs).unwrap();
    assert_eq!(raw_const_blk.as_page().residual_mode(), ResidualMode::Raw);
    let raw_const_opt: Vec<Option<Vec<u8>>> = raw_const.iter().cloned().map(Some).collect();
    let raw_bounds: &[RangeBoundPair<'_>] = &[
        (Bound::Unbounded, Bound::Excluded(b"")),
        (Bound::Unbounded, Bound::Included(b"")),
        (
            Bound::Unbounded,
            Bound::Excluded(b"\x00\x00\x00\x00\x00\x00\x00\x00"),
        ),
        (
            Bound::Unbounded,
            Bound::Included(b"\x00\x00\x00\x00\x00\x00\x00\x00"),
        ),
        (
            Bound::Included(b"\xff\xff\xff\xff\xff\xff\xff\xff"),
            Bound::Unbounded,
        ),
        (
            Bound::Excluded(b"\xff\xff\xff\xff\xff\xff\xff\xff"),
            Bound::Unbounded,
        ),
        (Bound::Included(b"abc"), Bound::Included(b"abc")),
        (Bound::Excluded(b"abc"), Bound::Excluded(b"abd")),
        (Bound::Included(b"abcdefgh"), Bound::Included(b"abcdefgh")),
        (
            Bound::Excluded(b"abcdefgh"),
            Bound::Included(b"abcdefgh1111111111111111"),
        ),
        (
            Bound::Included(b"abcdefgh0000000000000000"),
            Bound::Excluded(b"abcdefgh1111111111111111"),
        ),
        (Bound::Included(b"z"), Bound::Included(b"a")),
    ];
    verify_range_bounds_suite(
        "raw_const",
        raw_const_blk.as_page(),
        &raw_const_opt,
        raw_bounds,
    );

    // 2) Direct + Nibble16 (32-char hex).
    let hex_rows: Vec<Vec<u8>> = (0..220u64)
        .map(|i| {
            format!(
                "{:016x}{:016x}",
                i.wrapping_mul(0x0123_4567_89ab_cdefu64),
                rng.next_u64()
            )
            .into_bytes()
        })
        .collect();
    let hex_refs: Vec<&[u8]> = hex_rows.iter().map(Vec::as_slice).collect();
    let hex_blk = codec.encode(&hex_refs).unwrap();
    assert_eq!(hex_blk.as_page().residual_mode(), ResidualMode::Nibble16);
    let hex_opt: Vec<Option<Vec<u8>>> = hex_rows.iter().cloned().map(Some).collect();
    let h5 = hex_rows[5].as_slice();
    let h5_16 = &h5[..16];
    let hex_bounds: &[RangeBoundPair<'_>] = &[
        (Bound::Unbounded, Bound::Excluded(b"/")),
        (Bound::Unbounded, Bound::Included(b":")),
        (Bound::Included(b"g"), Bound::Unbounded),
        (Bound::Included(b"0"), Bound::Excluded(b"f")),
        (
            Bound::Included(b"0000000000000000"),
            Bound::Included(b"ffffffffffffffff"),
        ),
        (Bound::Included(h5_16), Bound::Included(h5_16)),
        (Bound::Excluded(h5_16), Bound::Included(h5)),
        (Bound::Included(h5), Bound::Excluded(h5)),
        (Bound::Included(h5), Bound::Included(h5)),
        (
            Bound::Unbounded,
            Bound::Excluded(b"80000000000000000000000000000000"),
        ),
        (
            Bound::Included(b"3a00000000000000"),
            Bound::Excluded(b"9f00000000000000"),
        ),
    ];
    verify_range_bounds_suite("nibble16", hex_blk.as_page(), &hex_opt, hex_bounds);

    // 3) Direct + SkeletonNibble16 (36-char UUIDs, bounds differing at '-' and variable positions).
    let uuid_rows: Vec<Vec<u8>> = (0..220)
        .map(|_| {
            let a = rng.next_u64();
            let b = rng.next_u64();
            format!(
                "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
                a >> 32,
                (a >> 16) & 0xFFFF,
                a & 0xFFFF,
                b >> 48,
                b & 0xFFFF_FFFF_FFFF
            )
            .into_bytes()
        })
        .collect();
    let uuid_refs: Vec<&[u8]> = uuid_rows.iter().map(Vec::as_slice).collect();
    let uuid_blk = codec.encode(&uuid_refs).unwrap();
    assert_eq!(
        uuid_blk.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    let uuid_opt: Vec<Option<Vec<u8>>> = uuid_rows.iter().cloned().map(Some).collect();
    let u7 = uuid_rows[7].as_slice();
    let mut u7_const_lo = u7.to_vec();
    u7_const_lo[8] = b',';
    let mut u7_const_hi = u7.to_vec();
    u7_const_hi[8] = b'.';
    let uuid_bounds: &[RangeBoundPair<'_>] = &[
        (Bound::Included(&u7_const_lo), Bound::Excluded(&u7_const_hi)),
        (Bound::Included(u7), Bound::Included(u7)),
        (Bound::Excluded(u7), Bound::Unbounded),
        (
            Bound::Unbounded,
            Bound::Excluded(b"80000000-0000-0000-0000-000000000000"),
        ),
        (
            Bound::Included(b"20000000-0000-"),
            Bound::Included(b"c0000000-ffff-"),
        ),
    ];
    verify_range_bounds_suite("skeleton", uuid_blk.as_page(), &uuid_opt, uuid_bounds);

    // 4) Direct + Radix64 (32-char base64/ULID, 1000 rows so Direct+Radix64 beats WholeDict).
    const B64: &[u8; 64] = b"+/0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let r64_rows: Vec<Vec<u8>> = (0..220)
        .map(|_| {
            (0..32)
                .map(|_| B64[usize::from(((rng.next_u64() >> 32) & 63) as u8)])
                .collect()
        })
        .collect();
    let r64_refs: Vec<&[u8]> = r64_rows.iter().map(Vec::as_slice).collect();
    let r64_blk = codec.encode(&r64_refs).unwrap();
    assert_eq!(r64_blk.as_page().residual_mode(), ResidualMode::Radix64);
    let r64_opt: Vec<Option<Vec<u8>>> = r64_rows.iter().cloned().map(Some).collect();
    let r3 = r64_rows[3].as_slice();
    let r64_bounds: &[RangeBoundPair<'_>] = &[
        (Bound::Unbounded, Bound::Excluded(b"*")),
        (Bound::Included(b"{"), Bound::Unbounded),
        (Bound::Included(&r3[..4]), Bound::Included(r3)),
        (Bound::Excluded(&r3[..4]), Bound::Excluded(r3)),
        (Bound::Included(b"A000"), Bound::Excluded(b"mzzz")),
    ];
    verify_range_bounds_suite("radix64", r64_blk.as_page(), &r64_opt, r64_bounds);

    // 5) RadixMultiPrefix (uniform 8B prefix + 16B hex tail).
    let prefixes = [b"alpha://", b"bravo://", b"delta://", b"omega://"];
    let rmp_rows: Vec<Vec<u8>> = (0..240)
        .map(|i| {
            let mut r = prefixes[i % prefixes.len()].to_vec();
            r.extend_from_slice(format!("{:016x}", rng.next_u64()).as_bytes());
            r
        })
        .collect();
    let rmp_refs: Vec<&[u8]> = rmp_rows.iter().map(Vec::as_slice).collect();
    let rmp_blk = codec.encode(&rmp_refs).unwrap();
    let rmp_opt: Vec<Option<Vec<u8>>> = rmp_rows.iter().cloned().map(Some).collect();
    let rmp_bounds: &[RangeBoundPair<'_>] = &[
        (
            Bound::Unbounded,
            Bound::Excluded(b"bravo://8000000000000000"),
        ),
        (
            Bound::Included(b"alpha://8000000000000000"),
            Bound::Excluded(b"delta://8000000000000000"),
        ),
        (Bound::Included(b"bravo://"), Bound::Excluded(b"delta://")),
        (
            Bound::Included(b"charlie://"),
            Bound::Included(b"charlie://zzzz"),
        ),
    ];
    verify_range_bounds_suite("rmp", rmp_blk.as_page(), &rmp_opt, rmp_bounds);

    // 6) Direct + Symbol with const_prefix + empty rows + exact-cp rows + NULLs.
    let sym_rows: Vec<Option<Vec<u8>>> = (0..220usize)
        .map(|i| match i % 11 {
            0 => None,
            1 => Some(b"".to_vec()),
            2 => Some(b"https://example.com/".to_vec()),
            _ => Some(
                format!(
                    "https://example.com/item_{:04}_{:08x}",
                    i % 37,
                    i.wrapping_mul(2_654_435_761usize)
                )
                .into_bytes(),
            ),
        })
        .collect();
    let sym_blk = encode_nullable_rows(&codec, &sym_rows);
    let sym_bounds: &[RangeBoundPair<'_>] = &[
        (
            Bound::Included(b""),
            Bound::Included(b"https://example.com/"),
        ),
        (
            Bound::Excluded(b""),
            Bound::Included(b"https://example.com/"),
        ),
        (
            Bound::Included(b""),
            Bound::Excluded(b"https://example.com/"),
        ),
        (
            Bound::Included(b"https://example.com/"),
            Bound::Excluded(b"https://example.com/item_0020"),
        ),
        (Bound::Excluded(b"https://example.com/"), Bound::Unbounded),
        (
            Bound::Unbounded,
            Bound::Excluded(b"https://example.com/item_0015"),
        ),
    ];
    verify_range_bounds_suite(
        "symbol_cp_empty_null",
        sym_blk.as_page(),
        &sym_rows,
        sym_bounds,
    );

    // 7) WholeDict bw = 1 (2 distinct values) and bw = 5 (20 distinct values).
    for (name, distinct) in [("wd_bw1", 2usize), ("wd_bw5", 20usize)] {
        let wd_rows: Vec<Option<Vec<u8>>> = (0..220)
            .map(|i| Some(format!("cat_{:02}_whole_dict_payload_entry", i % distinct).into_bytes()))
            .collect();
        let wd_refs: Vec<&[u8]> = wd_rows.iter().flatten().map(Vec::as_slice).collect();
        let wd_blk = codec.encode(&wd_refs).unwrap();
        assert_eq!(wd_blk.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        let wd_bounds: &[RangeBoundPair<'_>] = &[
            (
                Bound::Unbounded,
                Bound::Excluded(b"cat_00_whole_dict_payload_entry"),
            ),
            (
                Bound::Unbounded,
                Bound::Included(b"cat_00_whole_dict_payload_entry"),
            ),
            (
                Bound::Included(b"cat_01_whole_dict_payload_entry"),
                Bound::Unbounded,
            ),
            (
                Bound::Included(b"cat_00_whole_dict_payload_entry"),
                Bound::Included(b"cat_01_whole_dict_payload_entry"),
            ),
            (
                Bound::Included(b"cat_03_whole_dict_payload_entry"),
                Bound::Excluded(b"cat_12_whole_dict_payload_entry"),
            ),
        ];
        verify_range_bounds_suite(name, wd_blk.as_page(), &wd_rows, wd_bounds);
    }
}

fn verify_affix_suite(
    label: &str,
    page: FrsePage<'_>,
    rows: &[Option<Vec<u8>>],
    prefixes: &[&[u8]],
    suffixes: &[&[u8]],
) {
    let n = rows.len();
    let ranges: &[std::ops::Range<usize>] = &[0..n, 0..1.min(n), 3..n.saturating_sub(5).max(3)];
    let mut out = Vec::new();
    for range in ranges {
        if range.start >= range.end {
            continue;
        }
        let rlen = range.end - range.start;
        let dense_mask = vec![u64::MAX; rlen.div_ceil(64)];
        let mut sparse_mask = vec![0u64; rlen.div_ceil(64)];
        for i in (0..rlen).step_by(17) {
            sparse_mask[i / 64] |= 1u64 << (i % 64);
        }
        for mask in [
            None,
            Some(dense_mask.as_slice()),
            Some(sparse_mask.as_slice()),
        ] {
            for &ci in &[false, true] {
                for &p in prefixes {
                    let u32_range =
                        u32::try_from(range.start).unwrap()..u32::try_from(range.end).unwrap();
                    let mut f = page.filter().with_row_range(u32_range);
                    if let Some(m) = mask {
                        f = f.with_selection_mask(m);
                    }
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.starts_with(p, &mut out).unwrap();
                    for (local_i, row_opt) in rows[range.clone()].iter().enumerate() {
                        let mask_ok =
                            mask.is_none_or(|m| ((m[local_i / 64] >> (local_i % 64)) & 1) != 0);
                        let expected = mask_ok
                            && row_opt.as_ref().is_some_and(|r| {
                                r.len() >= p.len()
                                    && if ci {
                                        r[..p.len()].eq_ignore_ascii_case(p)
                                    } else {
                                        &r[..p.len()] == p
                                    }
                            });
                        let got = ((out[local_i / 64] >> (local_i % 64)) & 1) != 0;
                        assert_eq!(
                            got,
                            expected,
                            "{label} starts_with ci={ci} p={p:?} range={range:?} row={}",
                            range.start + local_i
                        );
                    }
                }
                for &s in suffixes {
                    let u32_range =
                        u32::try_from(range.start).unwrap()..u32::try_from(range.end).unwrap();
                    let mut f = page.filter().with_row_range(u32_range);
                    if let Some(m) = mask {
                        f = f.with_selection_mask(m);
                    }
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.ends_with(s, &mut out).unwrap();
                    for (local_i, row_opt) in rows[range.clone()].iter().enumerate() {
                        let mask_ok =
                            mask.is_none_or(|m| ((m[local_i / 64] >> (local_i % 64)) & 1) != 0);
                        let expected = mask_ok
                            && row_opt.as_ref().is_some_and(|r| {
                                r.len() >= s.len()
                                    && if ci {
                                        r[r.len() - s.len()..].eq_ignore_ascii_case(s)
                                    } else {
                                        &r[r.len() - s.len()..] == s
                                    }
                            });
                        let got = ((out[local_i / 64] >> (local_i % 64)) & 1) != 0;
                        assert_eq!(
                            got,
                            expected,
                            "{label} ends_with ci={ci} s={s:?} range={range:?} row={}",
                            range.start + local_i
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn prefix_suffix_fast_paths_edge_cases_match_reference() {
    let codec = FrseCodec::default();
    let b62 = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    // 1) Direct + Raw (high-entropy binary + ASCII mix) testing every length bucket 0..=24 + non-ASCII.
    let raw_rows: Vec<Vec<u8>> = (0..180u64)
        .map(|i| {
            let mut st = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xCAFE_BABE_1234_5678;
            let mut row = Vec::with_capacity(20);
            for _ in 0..20 {
                st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                row.push((st >> 56) as u8);
            }
            if i % 9 == 0 {
                row[..8].copy_from_slice(b"AbCd1234");
                row[12..20].copy_from_slice(b"ZyXw9876");
            }
            row
        })
        .collect();
    let raw_refs: Vec<&[u8]> = raw_rows.iter().map(Vec::as_slice).collect();
    let raw_blk = codec.encode(&raw_refs).unwrap();
    assert_eq!(raw_blk.as_page().residual_mode(), ResidualMode::Raw);
    let raw_opt: Vec<Option<Vec<u8>>> = raw_rows.iter().cloned().map(Some).collect();
    let sample = &raw_rows[0];
    let raw_prefixes: &[&[u8]] = &[
        b"",
        &sample[..1],
        &sample[..2],
        &sample[..3],
        &sample[..4],
        &sample[..5],
        &sample[..7],
        &sample[..8],
        &sample[..9],
        &sample[..15],
        &sample[..16],
        &sample[..17],
        sample.as_slice(),
        b"abcd1234",
        b"ABCD1",
        b"way_longer_than_any_20_byte_row_here",
        &[0xFF, 0xFE, 0xFD],
    ];
    let raw_suffixes: &[&[u8]] = &[
        b"",
        &sample[19..],
        &sample[18..],
        &sample[17..],
        &sample[16..],
        &sample[15..],
        &sample[13..],
        &sample[12..],
        &sample[11..],
        &sample[5..],
        &sample[4..],
        &sample[3..],
        sample.as_slice(),
        b"zyxw9876",
        b"XW9876",
        b"way_longer_than_any_20_byte_row_here",
        &[0xFF, 0xFE, 0xFD],
    ];
    verify_affix_suite(
        "raw_const_len",
        raw_blk.as_page(),
        &raw_opt,
        raw_prefixes,
        raw_suffixes,
    );

    // 2) Clean const-length Radix64 across all `res_len % 4` remainders (16, 17, 18, 19).
    for rlen in [16usize, 17, 18, 19] {
        let r64_rows: Vec<Vec<u8>> = (0..180u64)
            .map(|i| {
                let mut st = i.wrapping_mul(0x517C_C1B7_2722_0A95) ^ (rlen as u64);
                (0..rlen)
                    .map(|_| {
                        st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        b62[((st >> 32) as usize) % b62.len()]
                    })
                    .collect()
            })
            .collect();
        let r64_refs: Vec<&[u8]> = r64_rows.iter().map(Vec::as_slice).collect();
        let r64_blk = codec.encode(&r64_refs).unwrap();
        assert_eq!(r64_blk.as_page().residual_mode(), ResidualMode::Radix64);
        let r64_opt: Vec<Option<Vec<u8>>> = r64_rows.iter().cloned().map(Some).collect();
        let s0 = &r64_rows[0];
        let s1 = &r64_rows[73];
        verify_affix_suite(
            &format!("radix64_len{rlen}"),
            r64_blk.as_page(),
            &r64_opt,
            &[
                b"",
                &s0[..1],
                &s0[..4],
                &s1[..7],
                s0.as_slice(),
                b"!!!",
                b"zzzzzzzzzzzzzzzzzzzzzz",
            ],
            &[
                b"",
                &s0[rlen - 1..],
                &s0[rlen - 4..],
                &s1[rlen - 7..],
                s0.as_slice(),
                b"!!!",
                b"zzzzzzzzzzzzzzzzzzzzzz",
            ],
        );
    }

    // 3) Clean const-length Nibble16 (odd & even lengths) and RadixMultiPrefix.
    for rlen in [15usize, 16] {
        let hex_rows: Vec<Vec<u8>> = (0..180u64)
            .map(|i| {
                let h = i
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0xD1B5_4A32_D192_ED03);
                let h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                format!("{h:016x}").as_bytes()[..rlen].to_vec()
            })
            .collect();
        let hex_refs: Vec<&[u8]> = hex_rows.iter().map(Vec::as_slice).collect();
        let hex_blk = codec.encode(&hex_refs).unwrap();
        assert_eq!(hex_blk.as_page().residual_mode(), ResidualMode::Nibble16);
        let hex_opt: Vec<Option<Vec<u8>>> = hex_rows.iter().cloned().map(Some).collect();
        let s0 = &hex_rows[0];
        verify_affix_suite(
            &format!("nibble16_len{rlen}"),
            hex_blk.as_page(),
            &hex_opt,
            &[b"", &s0[..1], &s0[..2], &s0[..5], s0.as_slice(), b"ZZ"],
            &[
                b"",
                &s0[rlen - 1..],
                &s0[rlen - 2..],
                &s0[rlen - 5..],
                s0.as_slice(),
                b"ZZ",
            ],
        );
    }

    // RadixMultiPrefix with uniform prefix len (plen = 8): plen > prefix, plen == prefix, plen < prefix.
    let rmp_prefixes = ["alpha://", "bravo://", "delta://", "gamma://"];
    let rmp_rows: Vec<Vec<u8>> = (0..220u64)
        .map(|i| {
            let h = i
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xD1B5_4A32_D192_ED03);
            let h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            format!(
                "{}{h:016x}",
                rmp_prefixes[usize::try_from(i).unwrap() % rmp_prefixes.len()]
            )
            .into_bytes()
        })
        .collect();
    let rmp_refs: Vec<&[u8]> = rmp_rows.iter().map(Vec::as_slice).collect();
    let rmp_blk = codec.encode(&rmp_refs).unwrap();
    let rmp_opt: Vec<Option<Vec<u8>>> = rmp_rows.iter().cloned().map(Some).collect();
    let r0 = &rmp_rows[0];
    verify_affix_suite(
        "rmp_uniform",
        rmp_blk.as_page(),
        &rmp_opt,
        &[
            b"",
            b"al",
            b"ALPHA://",
            b"bravo://",
            &r0[..11],
            r0.as_slice(),
            b"omega://",
            b"alpha://zzzzzzzzzzzzzzzzzzzz",
        ],
        &[
            b"",
            &r0[23..],
            &r0[20..],
            &r0[12..],
            &r0[6..], // straddles prefix/residual boundary
            r0.as_slice(),
            b"ZZ",
        ],
    );

    // 4) Direct + Symbol with const_prefix (both straddling and non-straddling ends_with), empty rows, NULLs.
    let sym_rows: Vec<Option<Vec<u8>>> = (0..200usize)
        .map(|i| match i % 13 {
            0 => None,
            1 => Some(b"".to_vec()),
            2 => Some(b"https://api.example.com/".to_vec()),
            3 => Some(b"https://api.example.com/v1".to_vec()),
            _ => Some(
                format!(
                    "https://api.example.com/item_{:04}_{:08x}.json",
                    i % 29,
                    i.wrapping_mul(2_654_435_761usize)
                )
                .into_bytes(),
            ),
        })
        .collect();
    let sym_blk = encode_nullable_rows(&codec, &sym_rows);
    assert_eq!(sym_blk.as_page().residual_mode(), ResidualMode::Symbol);
    verify_affix_suite(
        "symbol_cp_straddle",
        sym_blk.as_page(),
        &sym_rows,
        &[
            b"",
            b"https://",
            b"HTTPS://API.EXAMPLE.COM/",
            b"https://api.example.com/v1",
            b"https://api.example.com/item_0005",
            b"http://other",
        ],
        &[
            b"",
            b".json",
            b".JSON",
            b".com/",          // matches exact-cp row
            b"example.com/v1", // straddles cp | body boundary
            b"not_present",
        ],
    );

    // 5) WholeDict exact & CI starts_with/ends_with including 0xFF upper-bound edge case.
    let wd_vals: &[&[u8]] = &[
        b"alpha_01",
        b"alpha_02",
        b"BETA_01",
        b"gamma_end",
        &[0xFF, 0xFF],
    ];
    let wd_rows: Vec<Option<Vec<u8>>> = (0..180usize)
        .map(|i| Some(wd_vals[i % wd_vals.len()].to_vec()))
        .collect();
    let wd_refs: Vec<&[u8]> = wd_rows.iter().flatten().map(Vec::as_slice).collect();
    let wd_blk = codec.encode(&wd_refs).unwrap();
    assert_eq!(wd_blk.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    verify_affix_suite(
        "whole_dict",
        wd_blk.as_page(),
        &wd_rows,
        &[
            b"",
            b"alpha",
            b"ALPHA",
            b"beta",
            &[0xFF],
            &[0xFF, 0xFF],
            b"zzz",
        ],
        &[b"", b"_01", b"_END", &[0xFF], b"zzz"],
    );
}

#[test]
fn contains_fast_paths_edge_cases_match_reference() {
    fn ref_contains(hay: &[u8], needle: &[u8], ci: bool) -> bool {
        if needle.is_empty() {
            return true;
        }
        hay.windows(needle.len()).any(|w| {
            if ci {
                w.eq_ignore_ascii_case(needle)
            } else {
                w == needle
            }
        })
    }

    fn verify_contains_suite(
        label: &str,
        page: FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        needles: &[&[u8]],
    ) {
        let n = u32::try_from(rows.len()).unwrap();
        let dense_mask: Vec<u64> = (0..rows.len().div_ceil(64))
            .map(|w| {
                if w % 2 == 0 {
                    0x5555_5555_5555_5555
                } else {
                    u64::MAX
                }
            })
            .collect();
        let sparse_mask: Vec<u64> = (0..rows.len().div_ceil(64))
            .map(|w| {
                if w % 2 == 0 {
                    1u64 << 3 | 1u64 << 61
                } else {
                    1u64 << 17
                }
            })
            .collect();
        let ranges = [0..n, 1..n.saturating_sub(1), 17..n.min(143)];
        let mut bm = Vec::new();
        for &needle in needles {
            for ci in [false, true] {
                // Full-page exact & masked
                for mask in [
                    None,
                    Some(dense_mask.as_slice()),
                    Some(sparse_mask.as_slice()),
                ] {
                    let mut f = page.filter();
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    if let Some(m) = mask {
                        f = f.with_selection_mask(m);
                    }
                    f.contains(needle, &mut bm).unwrap();
                    assert_bitmap_masked(
                        rows,
                        mask,
                        &bm,
                        |r| ref_contains(r, needle, ci),
                        &format!("{label} ci={ci} needle={needle:?}"),
                    );
                }
                // Unaligned row ranges
                for range in &ranges {
                    if range.start >= range.end {
                        continue;
                    }
                    let mut f = page.filter().with_row_range(range.clone());
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.contains(needle, &mut bm).unwrap();
                    let sub_rows = &rows[range.start as usize..range.end as usize];
                    assert_bitmap_masked(
                        sub_rows,
                        None,
                        &bm,
                        |r| ref_contains(r, needle, ci),
                        &format!("{label} range={range:?} ci={ci} needle={needle:?}"),
                    );
                }
            }
        }
    }

    let codec = FrseCodec::default();

    // 1) Clean fixed-stride Nibble16 (flat 64B SIMD pair2/pair1 + <3B fixed-stride + boundary matches).
    let nib_rows: Vec<Option<Vec<u8>>> = (0..200usize)
        .map(|i| {
            let a = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let b = a.rotate_left(19).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let mut s = format!("{a:016x}{b:016x}");
            if i == 0 || i == 63 || i == 64 || i == 199 {
                s.replace_range(0..8, "deadbeef");
            } else if i == 17 || i == 131 {
                s.replace_range(1..9, "deadbeef"); // odd nibble alignment
            } else if i == 95 {
                s.replace_range(24..32, "cafe0123"); // end of row
            }
            Some(s.into_bytes())
        })
        .collect();
    let nib_refs: Vec<&[u8]> = nib_rows.iter().flatten().map(Vec::as_slice).collect();
    let nib_blk = codec.encode(&nib_refs).unwrap();
    assert_eq!(nib_blk.as_page().residual_mode(), ResidualMode::Nibble16);
    verify_contains_suite(
        "nibble16_clean",
        nib_blk.as_page(),
        &nib_rows,
        &[
            b"",
            b"d",
            b"de",
            b"dea",
            b"dead",
            b"deadb",
            b"deadbeef",
            b"DEADBEEF",
            b"cafe0123",
            b"0123456789abcdef0123",
            b"zzzz",
            "café".as_bytes(),
        ],
    );

    // 2) Clean SkeletonNibble16 (UUIDs: ExactU128 1/2/3/4/5+ alignments, AllClean, NoneClean).
    let skel_rows: Vec<Option<Vec<u8>>> = (0..200usize)
        .map(|i| {
            let a = (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
            let b = a.rotate_left(23).wrapping_mul(0x94D0_49BB_1331_11EB);
            let s = if i == 5 || i == 198 {
                "12345678-4a1b-5678-9abc-def012345678".to_string()
            } else {
                format!(
                    "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
                    (a >> 32) as u32,
                    ((a >> 16) & 0xFFFF) as u16,
                    (a & 0xFFFF) as u16,
                    ((b >> 48) & 0xFFFF) as u16,
                    b & 0xFFFF_FFFF_FFFF
                )
            };
            Some(s.into_bytes())
        })
        .collect();
    let skel_refs: Vec<&[u8]> = skel_rows.iter().flatten().map(Vec::as_slice).collect();
    let skel_blk = codec.encode(&skel_refs).unwrap();
    assert_eq!(
        skel_blk.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    verify_contains_suite(
        "skeleton_clean",
        skel_blk.as_page(),
        &skel_rows,
        &[
            b"",
            b"-",
            b"-4a1b-",
            b"-4A1B-",
            b"-4a1b-5678-9abc-def0",
            b"4a1b",
            b"12345678",
            b"def012345678",
            b"not-hex",
        ],
    );

    // 3) Clean Radix64 (res_len = 24 % 4 == 0: register-only 6-bit digit scan + tail rows).
    const B64: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
    let r64_rows: Vec<Option<Vec<u8>>> = (0..205usize)
        .map(|i| {
            let mut row = Vec::with_capacity(24);
            let mut state = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for _ in 0..4 {
                state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (state >> 29);
                let mut w = state;
                for _ in 0..6 {
                    row.push(B64[(w & 63) as usize]);
                    w >>= 6;
                }
            }
            if i == 0 || i == 63 || i == 204 {
                row[0..6].copy_from_slice(b"AbCdEf");
            } else if i == 203 {
                row[18..24].copy_from_slice(b"AbCdEf");
            } else if i == 100 {
                row[2..22].copy_from_slice(b"0123456789ABCDEFghij");
            }
            Some(row)
        })
        .collect();
    let r64_refs: Vec<&[u8]> = r64_rows.iter().flatten().map(Vec::as_slice).collect();
    let r64_blk = codec.encode(&r64_refs).unwrap();
    assert_eq!(r64_blk.as_page().residual_mode(), ResidualMode::Radix64);
    verify_contains_suite(
        "radix64_clean",
        r64_blk.as_page(),
        &r64_rows,
        &[
            b"",
            b"A",
            b"Ab",
            b"AbCdEf",
            b"abcdef",
            b"0123456789ABCDEFghij",
            b"!!!",
        ],
    );

    // 4) RadixMultiPrefix (Accept, single/multi Overlap, BodyOnly, body-covered & uncovered, exceptions).
    let rmp_prefixes = [
        "usr_", "ord_", "txn_", "ses_", "inv_", "shp_", "pay_", "evt_",
    ];
    let mut rmp_rows: Vec<Option<Vec<u8>>> = (0..220usize)
        .map(|i| {
            let p = rmp_prefixes[i % rmp_prefixes.len()];
            let a = (i as u64 + 7).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let b = a.rotate_left(13).wrapping_mul(0x94D0_49BB_1331_11EB);
            let mut s = format!("{p}{a:016x}{b:016x}");
            if i == 1 || i == 129 {
                s = "ord_0123456789abcdef0000111122223333".to_string();
            } else if i == 9 || i == 73 {
                s = "ord_deadbeef000011112222333344445555".to_string();
            }
            Some(s.into_bytes())
        })
        .collect();
    let rmp_refs: Vec<&[u8]> = rmp_rows.iter().flatten().map(Vec::as_slice).collect();
    let rmp_clean_blk = codec.encode(&rmp_refs).unwrap();
    verify_contains_suite(
        "rmp_clean",
        rmp_clean_blk.as_page(),
        &rmp_rows,
        &[
            b"",
            b"ord_",                 // Accept prefix
            b"ORD_",                 // CI Accept prefix
            b"ord_0123456789abcdef", // Single uniform Overlap, body-uncovered
            b"ORD_0123456789ABCDEF", // CI Overlap
            b"_dead",                // Multi-prefix uniform Overlap
            b"d_dead",               // Single-prefix Overlap
            b"deadbeef",             // BodyOnly (flat Nibble16)
            b"d", // Body-covered + Overlap (ord_ ends in nothing? no, 'd' is in ord_!)
            b"not_here",
        ],
    );
    // Add exception rows + NULLs to exercise RMP general/exception paths.
    rmp_rows[3] = None;
    rmp_rows[10] = Some(b"ord_EXCEPTION_ROW_WITH_MARKER".to_vec());
    rmp_rows[70] = Some(b"custom_outlier_ord_0123456789abcdef".to_vec());
    let rmp_dirty_blk = encode_nullable_rows(&codec, &rmp_rows);
    verify_contains_suite(
        "rmp_dirty",
        rmp_dirty_blk.as_page(),
        &rmp_rows,
        &[
            b"ord_",
            b"ord_0123456789abcdef",
            b"_dead",
            b"deadbeef",
            b"MARKER",
        ],
    );

    // 5) Direct + Symbol with long (>16B) & short (<=16B) needles, const_prefix straddling, NULLs.
    let sym_rows: Vec<Option<Vec<u8>>> = (0..200usize)
        .map(|i| {
            if i == 0 || i == 65 {
                None
            } else {
                let path = if i % 19 == 0 {
                    "/api/v2/checkout"
                } else {
                    "/api/v2/orders"
                };
                let status = if i % 11 == 0 { 500 } else { 200 };
                Some(
                    format!(
                        "{{\"ts\":\"2026-04-12T10:00:00Z\",\"path\":\"{path}/{i}\",\"status\":{status}}}"
                    )
                    .into_bytes(),
                )
            }
        })
        .collect();
    let sym_blk = encode_nullable_rows(&codec, &sym_rows);
    assert_eq!(sym_blk.as_page().residual_mode(), ResidualMode::Symbol);
    verify_contains_suite(
        "direct_symbol_nfa",
        sym_blk.as_page(),
        &sym_rows,
        &[
            b"",
            b"\"status\":500",
            b"\"STATUS\":500",
            b"\"path\":\"/api/v2/checkout/",
            b"\"PATH\":\"/API/V2/CHECKOUT/",
            b"2026-04-12T10:00:00Z\",\"path\":\"/api/v2/checkout",
            b"absent_needle_xyz",
        ],
    );
}

#[test]
fn radix_simd_and_compressed_fast_paths_edge_cases() {
    fn bitmap_to_bools(words: &[u64], len: usize) -> Vec<bool> {
        (0..len)
            .map(|i| ((words[i / 64] >> (i % 64)) & 1) != 0)
            .collect()
    }
    fn verify_contains_suite(
        label: &str,
        page: FrsePage<'_>,
        rows: &[Option<Vec<u8>>],
        needles: &[&[u8]],
    ) {
        let mut out = Vec::new();
        for &needle in needles {
            for ci in [false, true] {
                for range in [0..rows.len(), 7..rows.len().min(135)] {
                    let r_u32 = u32::try_from(range.start).expect("fits")
                        ..u32::try_from(range.end).expect("fits");
                    let mut f = page.filter().with_row_range(r_u32);
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.contains(needle, &mut out).expect("contains");
                    let exp: Vec<bool> = rows[range.clone()]
                        .iter()
                        .map(|r| {
                            r.as_deref().is_some_and(|s| {
                                needle.is_empty()
                                    || s.windows(needle.len()).any(|w| {
                                        if ci {
                                            w.eq_ignore_ascii_case(needle)
                                        } else {
                                            w == needle
                                        }
                                    })
                            })
                        })
                        .collect();
                    assert_eq!(
                        bitmap_to_bools(&out, range.len()),
                        exp,
                        "{label} ci={ci} needle={:?} range={range:?}",
                        String::from_utf8_lossy(needle)
                    );
                }
            }
        }
    }

    let codec = FrseCodec::default();
    const B64: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";

    // 1) Radix64 across all `res_len % 4` residues (17, 18, 19, 20), testing:
    //    - `Radix64NeedleSimd` (3B & 4B+ needles at every phase 0..4, boundary straddle rejection)
    //    - `eq_ci` ambiguous mixed-case fast path
    //    - `starts_with` / `ends_with` 2-byte `u16` fast paths (exact & CI)
    //    - `like_complex` with 2-byte & 3-byte literals
    for &res_len in &[17usize, 18, 19, 20] {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (res_len as u64);
        let mut rows: Vec<Option<Vec<u8>>> = (0..180usize)
            .map(|i| {
                let mut row = Vec::with_capacity(res_len);
                for _ in 0..res_len {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    row.push(B64[((rng >> 58) & 63) as usize]);
                }
                // Inject phase-0,1,2,3 hits for 3-byte & 4-byte needles, plus boundary straddle:
                if i == 10 {
                    row[0..4].copy_from_slice(b"AbCd");
                } else if i == 25 {
                    row[1..5].copy_from_slice(b"AbCd");
                } else if i == 40 {
                    row[2..6].copy_from_slice(b"AbCd");
                } else if i == 55 {
                    row[3..7].copy_from_slice(b"AbCd");
                } else if i == 70 {
                    row[res_len - 4..res_len].copy_from_slice(b"xYz9");
                } else if i == 71 {
                    // End of row 71 + start of row 72 forms "AbCd" across boundary (must NOT match).
                    row[res_len - 2..res_len].copy_from_slice(b"Ab");
                } else if i == 72 {
                    row[0..2].copy_from_slice(b"Cd");
                } else if i == 100 {
                    row[0..4].copy_from_slice(b"aBcD");
                    row[res_len - 4..res_len].copy_from_slice(b"XyZ9");
                }
                Some(row)
            })
            .collect();
        let slices: Vec<&[u8]> = rows.iter().map(|r| r.as_deref().expect("some")).collect();
        let blk = codec.encode(&slices).expect("encode radix64");
        let page = blk.as_page();
        assert_eq!(page.residual_mode(), ResidualMode::Radix64);

        verify_contains_suite(
            "radix64_nibble_lut",
            page,
            &rows,
            &[b"Ab", b"AbC", b"AbCd", b"xYz", b"xYz9", b"abcd", b"xyz9"],
        );
        // Verify eq_ci, starts_with, ends_with, like_complex on full, unaligned range, and mask.
        let target_eq = rows[10].as_deref().expect("row 10").to_vec();
        let target_eq_flipped: Vec<u8> = target_eq
            .iter()
            .map(|&b| if b.is_ascii_alphabetic() { b ^ 0x20 } else { b })
            .collect();
        let mut out = Vec::new();
        for ci in [false, true] {
            for range in [0..rows.len(), 7..135] {
                let r_u32 = u32::try_from(range.start).expect("fits")
                    ..u32::try_from(range.end).expect("fits");
                {
                    let mut f = page.filter().with_row_range(r_u32.clone());
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.eq(&target_eq_flipped, &mut out).expect("eq");
                    let exp: Vec<bool> = rows[range.clone()]
                        .iter()
                        .map(|r| {
                            let s = r.as_deref().expect("some");
                            if ci {
                                s.eq_ignore_ascii_case(&target_eq_flipped)
                            } else {
                                s == target_eq_flipped.as_slice()
                            }
                        })
                        .collect();
                    assert_eq!(
                        bitmap_to_bools(&out, range.len()),
                        exp,
                        "eq res_len={res_len} ci={ci}"
                    );
                }

                for pre in [&b"AbC"[..], &b"AbCd"[..], &b"aBc"[..]] {
                    let mut f = page.filter().with_row_range(r_u32.clone());
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.starts_with(pre, &mut out).expect("starts_with");
                    let exp: Vec<bool> = rows[range.clone()]
                        .iter()
                        .map(|r| {
                            let s = r.as_deref().expect("some");
                            s.len() >= pre.len()
                                && if ci {
                                    s[..pre.len()].eq_ignore_ascii_case(pre)
                                } else {
                                    &s[..pre.len()] == pre
                                }
                        })
                        .collect();
                    assert_eq!(
                        bitmap_to_bools(&out, range.len()),
                        exp,
                        "sw res_len={res_len}"
                    );
                }

                for suf in [&b"xYz"[..], &b"Yz9"[..], &b"xYz9"[..], &b"XyZ9"[..]] {
                    let mut f = page.filter().with_row_range(r_u32.clone());
                    if ci {
                        f = f.ignore_ascii_case();
                    }
                    f.ends_with(suf, &mut out).expect("ends_with");
                    let exp: Vec<bool> = rows[range.clone()]
                        .iter()
                        .map(|r| {
                            let s = r.as_deref().expect("some");
                            s.len() >= suf.len()
                                && if ci {
                                    s[s.len() - suf.len()..].eq_ignore_ascii_case(suf)
                                } else {
                                    &s[s.len() - suf.len()..] == suf
                                }
                        })
                        .collect();
                    assert_eq!(
                        bitmap_to_bools(&out, range.len()),
                        exp,
                        "ew res_len={res_len}"
                    );
                }
            }
        }
        // Keep `rows` mutably unused warning away.
        rows.clear();
    }

    // 2) Nibble16 2-byte SIMD contains (`decoded_len` in {31, 32, 33, 65}, including `0x0f`/`ff`
    //    sentinel and `00` odd-tail padding check) + `like_complex` with 2-byte literals.
    for &hex_len in &[31usize, 32, 33, 65] {
        let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ (hex_len as u64);
        let hex = b"0123456789abcdef";
        let rows: Vec<Option<Vec<u8>>> = (0..180usize)
            .map(|i| {
                let mut row = Vec::with_capacity(hex_len);
                for _ in 0..hex_len {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    row.push(hex[((rng >> 60) & 15) as usize]);
                }
                if i == 5 {
                    row[hex_len - 1] = b'0';
                } else if i == 12 {
                    row[hex_len - 2..hex_len].copy_from_slice(b"ff");
                } else if i == 30 {
                    row[1..5].copy_from_slice(b"de0d");
                    row[hex_len - 3..hex_len - 1].copy_from_slice(b"ef");
                }
                Some(row)
            })
            .collect();
        let slices: Vec<&[u8]> = rows.iter().map(|r| r.as_deref().expect("some")).collect();
        let blk = codec.encode(&slices).expect("encode nibble16");
        let page = blk.as_page();
        assert_eq!(page.residual_mode(), ResidualMode::Nibble16);
        verify_contains_suite(
            "nibble16_len2_simd",
            page,
            &rows,
            &[b"00", b"ff", b"de", b"ef", b"f0", b"0f", b"dead"],
        );
        let mut out = Vec::new();
        page.filter().like(b"%de_d%ef%", &mut out).expect("like");
        let exp: Vec<bool> = slices
            .iter()
            .map(|s| {
                // Match `%de_d%ef%`:
                (0..s.len().saturating_sub(3)).any(|p| {
                    &s[p..p + 2] == b"de"
                        && s[p + 3] == b'd'
                        && s[p + 4..].windows(2).any(|w| w == b"ef")
                })
            })
            .collect();
        assert_eq!(
            bitmap_to_bools(&out, rows.len()),
            exp,
            "like hex_len={hex_len}"
        );
    }

    // 3) RadixMultiPrefix `in_values` combined-tail fast path with cross-prefix identical tails
    //    (ensuring a row with prefix A and tail T does NOT match needle prefix B + tail T).
    let prefixes = [
        "usr_", "ord_", "txn_", "ses_", "inv_", "shp_", "pay_", "evt_",
    ];
    let mut rmp_rows: Vec<Vec<u8>> = (0..256usize)
        .map(|i| {
            format!(
                "{}{:016x}{:016x}",
                prefixes[i % 8],
                i as u64,
                (i as u64) * 17
            )
            .into_bytes()
        })
        .collect();
    // Row 0 has "usr_" + tail T; Row 1 has "ord_" + SAME tail T!
    let shared_tail = b"0123456789abcdef0123456789abcdef";
    rmp_rows[0] = [b"usr_".as_slice(), shared_tail.as_slice()].concat();
    rmp_rows[1] = [b"ord_".as_slice(), shared_tail.as_slice()].concat();
    let rmp_slices: Vec<&[u8]> = rmp_rows.iter().map(Vec::as_slice).collect();
    let rmp_blk = codec.encode(&rmp_slices).expect("encode rmp");
    let rmp_page = rmp_blk.as_page();
    // Needles span all 8 prefixes, including "ord_" + shared_tail (NOT "usr_" + shared_tail).
    let needles: Vec<&[u8]> = (1..=16).map(|i| rmp_slices[i]).collect();
    let mut out = Vec::new();
    rmp_page
        .filter()
        .in_values(&needles, &mut out)
        .expect("rmp in");
    let exp: Vec<bool> = rmp_slices.iter().map(|r| needles.contains(r)).collect();
    assert_eq!(bitmap_to_bools(&out, rmp_slices.len()), exp);
    assert!(
        !bitmap_to_bools(&out, rmp_slices.len())[0],
        "usr_ + shared_tail must not match ord_ + shared_tail"
    );
    assert!(
        bitmap_to_bools(&out, rmp_slices.len())[1],
        "ord_ + shared_tail must match"
    );
    // Exercise sparse `with_selection_mask` + unaligned `with_row_range` on RMP combined-tail.
    let sparse_mask = vec![0x5555_5555_5555_5555u64; rmp_slices.len().div_ceil(64)];
    rmp_page
        .filter()
        .with_row_range(1..200)
        .with_selection_mask(&sparse_mask)
        .in_values(&needles, &mut out)
        .expect("rmp in masked");
    let exp_masked: Vec<bool> = (1..200)
        .enumerate()
        .map(|(rel, i)| {
            ((sparse_mask[rel >> 6] >> (rel & 63)) & 1) != 0 && needles.contains(&rmp_slices[i])
        })
        .collect();
    assert_eq!(bitmap_to_bools(&out, 199), exp_masked);

    // 4) SkeletonNibble16 half-u64 and straddling-u128 alignments (1, 2, 3, 4 alignments).
    let mut rng = 0x5005_1234u64;
    let skel_rows: Vec<Option<Vec<u8>>> = (0..180usize)
        .map(|i| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = rng;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = rng;
            let mut s = format!(
                "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
                (a >> 32) as u32,
                ((a >> 16) & 0xFFFF) as u16,
                (a & 0xFFFF) as u16,
                ((b >> 48) & 0xFFFF) as u16,
                b & 0xFFFF_FFFF_FFFF
            )
            .into_bytes();
            if i == 15 {
                s[8..14].copy_from_slice(b"-4a1b-");
            } else if i == 45 {
                s[13..19].copy_from_slice(b"-4a1b-");
            } else if i == 90 {
                s[18..24].copy_from_slice(b"-4a1b-");
            }
            Some(s)
        })
        .collect();
    let skel_slices: Vec<&[u8]> = skel_rows
        .iter()
        .map(|r| r.as_deref().expect("some"))
        .collect();
    let skel_blk = codec.encode(&skel_slices).expect("encode skeleton");
    let skel_page = skel_blk.as_page();
    assert_eq!(skel_page.residual_mode(), ResidualMode::SkeletonNibble16);
    verify_contains_suite(
        "skeleton_half_u64",
        skel_page,
        &skel_rows,
        &[b"-4a1b-", b"-a", b"c-", b"-1234-5678-9abc-def0"],
    );
    // Exercise sparse `with_selection_mask` + unaligned `with_row_range` on SkeletonNibble16.
    let skel_mask = vec![0xAAAA_AAAA_AAAA_AAAAu64; skel_slices.len().div_ceil(64)];
    skel_page
        .filter()
        .with_row_range(5..150)
        .with_selection_mask(&skel_mask)
        .contains(b"-4a1b-", &mut out)
        .expect("skeleton contains masked");
    let exp_skel_masked: Vec<bool> = (5..150)
        .enumerate()
        .map(|(rel, i)| {
            ((skel_mask[rel >> 6] >> (rel & 63)) & 1) != 0
                && skel_slices[i].windows(6).any(|w| w == b"-4a1b-")
        })
        .collect();
    assert_eq!(bitmap_to_bools(&out, 145), exp_skel_masked);
}

#[test]
fn raw_const_len_in_single_byte_contains_and_symbol_local_nfa_edge_cases() {
    let codec = FrseCodec::default();
    let mut out = Vec::new();
    let bitmap_to_bools = |bm: &[u64], len: usize| -> Vec<bool> {
        (0..len)
            .map(|i| ((bm[i >> 6] >> (i & 63)) & 1) != 0)
            .collect()
    };
    let matches_a_any_b_c = |s: &[u8]| -> bool {
        // Exact reference for LIKE `%a_b%c%` over arbitrary bytes (single UTF-8 char or byte for `_`).
        let mut i = 0usize;
        while i < s.len() {
            if s[i] == b'a' {
                let rem = &s[i + 1..];
                let step = if let Some(&first) = rem.first() {
                    if first < 0x80 {
                        1
                    } else if let Ok(st) = std::str::from_utf8(rem) {
                        st.chars().next().map_or(1, char::len_utf8)
                    } else {
                        1
                    }
                } else {
                    break;
                };
                if i + 1 + step < s.len()
                    && s[i + 1 + step] == b'b'
                    && s[i + 2 + step..].contains(&b'c')
                {
                    return true;
                }
            }
            i += 1;
        }
        false
    };

    // 1. Direct + Raw constant-length pages across step = 1, 7, 16, 48, 72 (non-ASCII binary):
    //    exercise `scan_contains_direct_raw_const_single`, `Fast8Prefilter::{Small, Bloom}`,
    //    and non-ASCII `like_complex` prefilter continuation.
    for step in [1usize, 7, 16, 48, 72] {
        let n_rows = 140usize;
        let mut rng = 0x517C_C1B7_2722_0A95u64 ^ (step as u64);
        let mut rows: Vec<Option<Vec<u8>>> = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            if i == 0 || i == 63 || i == 64 || i == 139 {
                rows.push(None);
                continue;
            }
            let mut row = Vec::with_capacity(step);
            for j in 0..step {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let mut b = ((rng >> 32) & 0xFF) as u8;
                // Ensure non-ASCII high bytes so Raw is chosen and `!is_ascii()`.
                if j == 0 && step >= 2 {
                    b |= 0x80;
                }
                row.push(b);
            }
            // Inject multiple `'a'`/`'A'` hits inside the same row and chunk.
            if i % 11 == 0 {
                row[0] = b'a';
                if step >= 3 {
                    row[step - 1] = b'a';
                }
            } else if i % 13 == 0 {
                row[step / 2] = b'A';
            }
            if step >= 16 && i % 17 == 0 {
                row[2] = b'a';
                row[4] = b'b';
                row[10] = b'c';
            }
            rows.push(Some(row));
        }
        let blk = encode_nullable_rows(&codec, &rows);
        let page = blk.as_page();

        // 1-byte `contains` (exact + CI) across full page and unaligned row ranges.
        for ci in [false, true] {
            for range in [0..140u32, 3..137, 63..66, 65..130] {
                let mut f = page.filter().with_row_range(range.clone());
                if ci {
                    f = f.ignore_ascii_case();
                }
                f.contains(b"a", &mut out).expect("1-byte contains");
                let expected: Vec<bool> = (range.start as usize..range.end as usize)
                    .map(|i| {
                        rows[i].as_deref().is_some_and(|r| {
                            if ci {
                                r.iter().any(|b| b.eq_ignore_ascii_case(&b'a'))
                            } else {
                                r.contains(&b'a')
                            }
                        })
                    })
                    .collect();
                assert_eq!(
                    bitmap_to_bools(&out, expected.len()),
                    expected,
                    "step={step} ci={ci} range={range:?}"
                );
            }
        }

        // `in_values` small (4 needles) & large (32 needles) exact + CI.
        let non_null: Vec<&[u8]> = rows.iter().filter_map(|r| r.as_deref()).collect();
        let small: Vec<&[u8]> = [1, 15, 65, 110]
            .into_iter()
            .map(|i| non_null[i % non_null.len()])
            .collect();
        let large: Vec<&[u8]> = (0..32)
            .map(|i| non_null[(i * 4) % non_null.len()])
            .collect();
        for (label, needles) in [("small", &small), ("large", &large)] {
            for ci in [false, true] {
                let mut f = page.filter().with_row_range(5..135);
                if ci {
                    f = f.ignore_ascii_case();
                }
                f.in_values(needles, &mut out).expect("in_values");
                let expected: Vec<bool> = (5..135)
                    .map(|i| {
                        rows[i].as_deref().is_some_and(|r| {
                            needles.iter().any(|n| {
                                if ci {
                                    r.eq_ignore_ascii_case(n)
                                } else {
                                    r == *n
                                }
                            })
                        })
                    })
                    .collect();
                assert_eq!(
                    bitmap_to_bools(&out, expected.len()),
                    expected,
                    "in_{label} step={step} ci={ci}"
                );
            }
        }

        // Non-ASCII `like_complex` (`%a_b%c%`).
        if step >= 16 {
            page.filter()
                .like(b"%a_b%c%", &mut out)
                .expect("like_complex");
            let expected: Vec<bool> = rows
                .iter()
                .map(|r| r.as_deref().is_some_and(matches_a_any_b_c))
                .collect();
            assert_eq!(
                bitmap_to_bools(&out, n_rows),
                expected,
                "like_complex step={step}"
            );
        }
    }

    // 2. Direct + RowLz (repeated long padding) AND Direct + Symbol (varied long rows with
    //    > 2*nlen + 1 tokens) exercising padded RowLz decode and local-window NFA verification:
    //    start/cp-straddling hit, middle hit, end hit, early false-positive window + later true
    //    full match, and false-positive window with no true full match.
    let needle = b"alpha-bravo-charlie-delta-echo-foxtrot";
    let fp_prefix = &needle[..20];
    let pad_chunk = "0123456789abcdef_padding_segment_xyz_";
    let make_long_rows = |varied: bool| -> Vec<Option<Vec<u8>>> {
        let mut out_rows = Vec::with_capacity(140);
        for i in 0..140usize {
            let pad = |reps: usize, salt: usize| -> String {
                if !varied {
                    return pad_chunk.repeat(reps);
                }
                let mut s = String::with_capacity(reps * 16);
                for k in 0..reps {
                    let v = (i * 17 + k * 31 + salt * 13) % 97;
                    let w = (i * 23 + k * 7 + salt * 5) % 89;
                    s.push_str(&format!("seg{v:02}_tok{w:02}_"));
                }
                s
            };
            let body = match i % 7 {
                0 => format!(
                    "pfx:{}-{i:04}-{}",
                    std::str::from_utf8(needle).unwrap(),
                    pad(18, 1)
                ),
                1 => format!(
                    "pfx:{}-{i:04}-{}{}",
                    pad(8, 2),
                    std::str::from_utf8(needle).unwrap(),
                    pad(8, 3)
                ),
                2 => format!(
                    "pfx:{}-{i:04}-{}",
                    pad(18, 4),
                    std::str::from_utf8(needle).unwrap()
                ),
                3 => format!(
                    "pfx:{}__NOPE_{i:04}__{}{}{}",
                    std::str::from_utf8(fp_prefix).unwrap(),
                    pad(14, 5),
                    std::str::from_utf8(needle).unwrap(),
                    pad(2, 6)
                ),
                4 => format!(
                    "pfx:{}__NOPE_{i:04}__{}",
                    std::str::from_utf8(fp_prefix).unwrap(),
                    pad(16, 7)
                ),
                5 => format!("pfx:row-{i:04}-{}", pad(16, 8)),
                _ => format!("pfx:short-{i:04}"),
            };
            out_rows.push(Some(body.into_bytes()));
        }
        out_rows[10] = None;
        out_rows
    };

    for (varied, want_mode) in [(false, ResidualMode::RowLz), (true, ResidualMode::Symbol)] {
        let long_rows = make_long_rows(varied);
        let long_blk = encode_nullable_rows(&codec, &long_rows);
        let long_page = long_blk.as_page();
        assert_eq!(long_page.residual_mode(), want_mode);
        for ci in [false, true] {
            let probe: Vec<u8> = if ci {
                needle.iter().map(u8::to_ascii_uppercase).collect()
            } else {
                needle.to_vec()
            };
            for range in [0..140u32, 2..138, 60..70] {
                let mut f = long_page.filter().with_row_range(range.clone());
                if ci {
                    f = f.ignore_ascii_case();
                }
                f.contains(&probe, &mut out).expect("long contains");
                let expected: Vec<bool> = (range.start as usize..range.end as usize)
                    .map(|i| {
                        long_rows[i].as_deref().is_some_and(|r| {
                            r.windows(needle.len()).any(|w| {
                                if ci {
                                    w.eq_ignore_ascii_case(&probe)
                                } else {
                                    w == probe.as_slice()
                                }
                            })
                        })
                    })
                    .collect();
                assert_eq!(
                    bitmap_to_bools(&out, expected.len()),
                    expected,
                    "{want_mode:?} ci={ci} range={range:?}"
                );
            }
        }
    }
}

#[test]
fn pruner_zero_false_negatives_and_compute_min_max_parity_across_layouts() {
    let codec = FrseCodec::default();

    // 1. WholeDict with >128 sorted entries (spans multiple 64-row & 16-row Delta16 groups),
    //    const_prefix, empty string at entry 0, and partial NULLs.
    let mut wd_vocab: Vec<Vec<u8>> = Vec::with_capacity(145);
    wd_vocab.push(Vec::new());
    wd_vocab.push(b"svc://prod/".to_vec());
    for i in 0..143u32 {
        wd_vocab.push(format!("svc://prod/node-{:03}/shard-{:02}", i / 3, i % 3).into_bytes());
    }
    wd_vocab.sort();
    wd_vocab.dedup();
    let mut wd_rows: Vec<Option<Vec<u8>>> = Vec::with_capacity(2048);
    for i in 0..2048usize {
        if i % 19 == 0 {
            wd_rows.push(None);
        } else {
            wd_rows.push(Some(wd_vocab[i % wd_vocab.len()].clone()));
        }
    }
    let wd_buf = encode_nullable_rows(&codec, &wd_rows);
    let wd_page = wd_buf.as_page();
    assert_eq!(wd_page.anchor_mode(), AnchorMode::WholeDictionary);

    // Verify exact compute_min_max against brute force.
    let expected_wd_mm = {
        let mut valid: Vec<&[u8]> = wd_rows.iter().filter_map(|r| r.as_deref()).collect();
        valid.sort_unstable();
        Some((valid[0].to_vec(), valid[valid.len() - 1].to_vec()))
    };
    assert_eq!(wd_page.compute_min_max(), expected_wd_mm);

    // Exhaustively check WholeDict single-search might_contain_range & might_contain_prefix at
    // group boundaries (0, 1, 15, 16, 17, 63, 64, 65, last) and misses.
    let pruner = wd_page.prune();
    let probe_indices = [
        0usize,
        1,
        2,
        15,
        16,
        17,
        31,
        32,
        63,
        64,
        65,
        wd_vocab.len() - 1,
    ];
    let mut probes: Vec<Vec<u8>> = probe_indices.iter().map(|&i| wd_vocab[i].clone()).collect();
    probes.extend([
        b"".to_vec(),
        b"\x00".to_vec(),
        b"svc://".to_vec(),
        b"svc://prod/node-005/shard-01!".to_vec(),
        b"svc://prod/node-021/shard-00!".to_vec(),
        b"zzz".to_vec(),
        vec![0xFFu8; 8],
    ]);

    for p in &probes {
        let oracle_eq = wd_vocab.iter().any(|v| v == p);
        assert_eq!(pruner.might_contain(p), oracle_eq, "eq {p:?}");
        let oracle_pfx = wd_vocab.iter().any(|v| v.starts_with(p));
        assert_eq!(pruner.might_contain_prefix(p), oracle_pfx, "pfx {p:?}");
    }

    for lo_val in &probes {
        for hi_val in &probes {
            let lowers = [
                Bound::Unbounded,
                Bound::Included(lo_val.as_slice()),
                Bound::Excluded(lo_val.as_slice()),
            ];
            let uppers = [
                Bound::Unbounded,
                Bound::Included(hi_val.as_slice()),
                Bound::Excluded(hi_val.as_slice()),
            ];
            for lo in lowers {
                for hi in uppers {
                    let oracle = wd_vocab.iter().any(|v| {
                        let s = v.as_slice();
                        let lok = match lo {
                            Bound::Unbounded => true,
                            Bound::Included(x) => s >= x,
                            Bound::Excluded(x) => s > x,
                        };
                        let uok = match hi {
                            Bound::Unbounded => true,
                            Bound::Included(x) => s <= x,
                            Bound::Excluded(x) => s < x,
                        };
                        lok && uok
                    });
                    assert_eq!(
                        pruner.might_contain_range(lo, hi),
                        oracle,
                        "range lo={lo:?} hi={hi:?}"
                    );
                }
            }
        }
    }

    // 2. Direct+Raw (with embedded 0x00, short <8B, 0xFF, and NULLs), Direct+Symbol (with
    //    const_prefix, empty rows, NULLs), Delta16+Symbol, and RowLz compute_min_max + LIKE
    //    pruner zero-false-negative parity (including escapes and >256B escaped patterns).
    let mut raw_rows: Vec<Option<Vec<u8>>> = Vec::new();
    for i in 0..200u32 {
        if i % 11 == 0 {
            raw_rows.push(None);
        } else if i == 5 {
            raw_rows.push(Some(b"ab".to_vec()));
        } else if i == 6 {
            raw_rows.push(Some(b"ab\x00".to_vec()));
        } else if i == 7 {
            raw_rows.push(Some(b"ab\x00\x01".to_vec()));
        } else if i == 8 {
            raw_rows.push(Some(vec![0xFF, 0xFE, 0x00, 0x01]));
        } else {
            let mut v = Vec::with_capacity(12);
            let mut s = u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF;
            for _ in 0..12 {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                v.push((s >> 56) as u8);
            }
            raw_rows.push(Some(v));
        }
    }
    let sym_rows: Vec<Option<Vec<u8>>> = (0..300u32)
        .map(|i| match i {
            0 => Some(Vec::new()),
            1 => Some(b"{\"env\":\"prod\",".to_vec()),
            k if k % 17 == 0 => None,
            k => Some(
                format!(
                    "{{\"env\":\"prod\",\"req\":\"{:04x}\",\"code\":{}}}",
                    k.wrapping_mul(37) & 0xFFFF,
                    200 + (k % 5) * 100
                )
                .into_bytes(),
            ),
        })
        .collect();
    let const_raw_rows: Vec<Option<Vec<u8>>> = (0..180u32)
        .map(|i| {
            if i % 13 == 0 {
                None
            } else {
                let mut v = [0u8; 16];
                let mut s = u64::from(i).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0x1234_5678;
                for slot in &mut v {
                    s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    *slot = (s >> 56) as u8;
                }
                Some(v.to_vec())
            }
        })
        .collect();

    let long_escaped: Vec<u8> = {
        let mut p = Vec::with_capacity(320);
        p.extend_from_slice(b"%");
        for _ in 0..140 {
            p.extend_from_slice(b"\\a");
        }
        p.push(b'%');
        p
    };

    for (name, dataset) in [
        ("raw_var", &raw_rows),
        ("raw_const", &const_raw_rows),
        ("direct_symbol", &sym_rows),
    ] {
        let buf = encode_nullable_rows(&codec, dataset);
        let page = buf.as_page();
        let mut valid: Vec<&[u8]> = dataset.iter().filter_map(|r| r.as_deref()).collect();
        valid.sort_unstable();
        let expected_mm = Some((valid[0].to_vec(), valid[valid.len() - 1].to_vec()));
        assert_eq!(
            page.compute_min_max(),
            expected_mm,
            "{name} compute_min_max"
        );

        // Zero-false-negative LIKE pruning checks including escapes, trailing `\`, and >256B.
        let p = page.prune();
        assert!(p.might_contain_like(b"%"), "{name} %");
        for sample in [valid[0], valid[valid.len() / 2], valid[valid.len() - 1]] {
            if !sample.is_empty() {
                let mut escaped_exact = Vec::with_capacity(sample.len() * 2);
                for &b in sample {
                    if matches!(b, b'%' | b'_' | b'\\') {
                        escaped_exact.push(b'\\');
                    }
                    escaped_exact.push(b);
                }
                assert!(
                    p.might_contain_like(&escaped_exact),
                    "{name} exact escaped row must not false-negative"
                );
            }
        }
        // Long >256B escaped pattern must not panic.
        let _ = p.might_contain_like(&long_escaped);
        let _ = p.might_contain_like(b"trailing\\");
    }
}

#[test]
fn long_interior_body_phrases_u8_and_u12_query_and_ra_parity() {
    let mut rng = crate::TestRng::new(0x51A0_128B);
    let mut rows: Vec<Vec<u8>> = Vec::with_capacity(600);
    let bodies = [
        "INFO [http-nio-8080-exec] c.e.o.controller.OrderController - Completed request method=POST path=/api/v2/orders/checkout status=200",
        "WARN [grpc-default-executor] c.e.o.client.RetryInterceptor - Upstream deadline soft-exceeded target=checkout.prod.svc.cluster.local",
        "ERROR [kafka-consumer-group] c.e.o.stream.EventHandler - Failed to deserialize message topic=orders.events.v2 err=\"connection reset\"",
    ];
    for i in 0..600usize {
        let head = rng.next_u64();
        let tail = rng.next_u64();
        let body = bodies[i % bodies.len()];
        rows.push(format!("{head:016x}::{body}::{tail:016x}").into_bytes());
    }
    let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let expected: Vec<Option<Vec<u8>>> = rows.iter().cloned().map(Some).collect();

    for (label, max_syms) in [("u8", 256u16), ("u12", 4096u16)] {
        let cfg = crate::test_config(max_syms, 3);
        let buf = FrseCodec::with_config(cfg).encode(&refs).unwrap();
        let wire = buf.as_bytes();
        assert_eq!(
            buf.as_page().residual_mode(),
            ResidualMode::Symbol,
            "{label}"
        );

        // Verify `[1] SYMBOL_TABLE` actually emits `len_max > 16` interior body phrases.
        let (s1_off, s1_len) = crate::section_span(wire, 1).expect("symbol table section");
        let s1 = &wire[s1_off..s1_off + s1_len];
        let body_count = u16::from_le_bytes([s1[0], s1[1]]) as usize;
        let has_lp = (s1[2] & 0x80) != 0;
        let lens_off = if has_lp { 5 } else { 3 };
        let max_body_len = s1[lens_off..lens_off + body_count]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        assert!(
            max_body_len > 16,
            "{label}: expected long interior body phrase (> 16 B), got max_body_len={max_body_len}"
        );

        // Full decode + wire re-open parity.
        let opened = FrsePage::open(wire, &frse::DecodeOptions::new()).unwrap();
        let mut out = Vec::new();
        let mut offs = Vec::new();
        opened.decode().all(&mut out, &mut offs);
        assert_eq!(offs.len(), rows.len() + 1, "{label} offsets len");
        for (i, row) in rows.iter().enumerate() {
            let s = offs[i] as usize;
            let e = offs[i + 1] as usize;
            assert_eq!(&out[s..e], row.as_slice(), "{label} decode all row {i}");
        }

        // Random access across every row.
        let mut ra_buf = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            ra_buf.clear();
            let valid = opened
                .decode()
                .row(u32::try_from(i).unwrap(), &mut ra_buf)
                .unwrap();
            assert!(valid, "{label} RA row {i} valid");
            assert_eq!(ra_buf.as_slice(), row.as_slice(), "{label} RA row {i}");
        }

        // Predicate pushdown parity (`eq`, `starts_with`, `ends_with`, `lt`, `between`, `contains`, `like`).
        let mut bitmap = Vec::new();
        let f = opened.filter();
        for &probe in &[
            rows[0].as_slice(),
            rows[1].as_slice(),
            rows[2].as_slice(),
            b"absent".as_slice(),
        ] {
            f.eq(probe, &mut bitmap).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |r| r == probe,
                &format!("{label}/eq"),
            );
            f.lt(probe, &mut bitmap).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |r| r < probe,
                &format!("{label}/lt"),
            );
        }
        let (lo, hi) = if rows[0] <= rows[1] {
            (rows[0].as_slice(), rows[1].as_slice())
        } else {
            (rows[1].as_slice(), rows[0].as_slice())
        };
        f.between(Bound::Included(lo), Bound::Included(hi), &mut bitmap)
            .unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r >= lo && r <= hi,
            &format!("{label}/between"),
        );

        for &needle in &[
            b"OrderController - Completed request".as_slice(),
            b"RetryInterceptor".as_slice(),
            b"connection reset".as_slice(),
            b"ZZZ_NEVER_MATCHES".as_slice(),
        ] {
            f.contains(needle, &mut bitmap).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |r| r.windows(needle.len()).any(|w| w == needle),
                &format!("{label}/contains"),
            );
        }
        f.starts_with(&rows[0][..24], &mut bitmap).unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r.starts_with(&rows[0][..24]),
            &format!("{label}/starts_with"),
        );
        f.ends_with(&rows[2][rows[2].len() - 20..], &mut bitmap)
            .unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r.ends_with(&rows[2][rows[2].len() - 20..]),
            &format!("{label}/ends_with"),
        );
        f.like(b"%OrderController%status=200%", &mut bitmap)
            .unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| {
                r.windows(15).any(|w| w == b"OrderController")
                    && r.windows(10).any(|w| w == b"status=200")
            },
            &format!("{label}/like"),
        );
    }
}

#[test]
fn huff12_direct_and_delta16_roundtrip_query_and_wire_safety() {
    // Generate a skewed structured log workload (~64 KiB) that triggers `SymbolWidth::Huff12`
    // under both unsorted (`Direct`) and sorted (`Delta16`) layouts.
    let mut rng = crate::TestRng::new(0x00FF_1212);
    let services = [
        "checkout-service",
        "payment-processor",
        "inventory-worker",
        "auth-gateway",
    ];
    let mut rows: Vec<Vec<u8>> = Vec::with_capacity(1600);
    for i in 0..1600usize {
        let svc = services[i % services.len()];
        let trace = rng.next_u64();
        let span = rng.next_u64();
        let s = format!(
            "{{\"service.name\":\"{svc}\",\"service.namespace\":\"production\",\"cloud.provider\":\"aws\",\"cloud.region\":\"us-east-1\",\"http.response.status_code\":200,\"trace.id\":\"{trace:016x}{span:016x}\",\"seq\":{i:04}}}"
        );
        rows.push(s.into_bytes());
    }
    let mut sorted_rows = rows.clone();
    sorted_rows.sort();

    for (label, dataset) in [("direct_huff12", &rows), ("delta16_huff12", &sorted_rows)] {
        let refs: Vec<&[u8]> = dataset.iter().map(Vec::as_slice).collect();
        let expected: Vec<Option<Vec<u8>>> = dataset.iter().cloned().map(Some).collect();
        let buf = FrseCodec::default().encode(&refs).unwrap();
        let wire = buf.as_bytes();
        assert_eq!(
            buf.as_page().residual_mode(),
            ResidualMode::Symbol,
            "{label}"
        );

        // Verify `[1] SYMBOL_TABLE` actually emitted `SymbolWidth::Huff12` (`width_tag & 0x7F == 2`).
        let (s1_off, s1_len) = crate::section_span(wire, 1).expect("symbol table section");
        let s1 = &wire[s1_off..s1_off + s1_len];
        assert_eq!(
            s1[2] & 0x7F,
            2,
            "{label}: expected SymbolWidth::Huff12 (width_tag base 2), got {:#x}",
            s1[2]
        );

        // Wire re-open + full decode + random access parity.
        let opened = FrsePage::open(wire, &frse::DecodeOptions::new()).unwrap();
        let mut out = Vec::new();
        let mut offs = Vec::new();
        opened.decode().all(&mut out, &mut offs);
        assert_eq!(offs.len(), dataset.len() + 1, "{label} offsets len");
        for (i, row) in dataset.iter().enumerate() {
            assert_eq!(
                &out[offs[i] as usize..offs[i + 1] as usize],
                row.as_slice(),
                "{label} decode all row {i}"
            );
        }
        let mut ra_buf = Vec::new();
        for (i, row) in dataset.iter().enumerate() {
            ra_buf.clear();
            assert!(
                opened
                    .decode()
                    .row(u32::try_from(i).unwrap(), &mut ra_buf)
                    .unwrap()
            );
            assert_eq!(ra_buf.as_slice(), row.as_slice(), "{label} RA row {i}");
        }

        // Full predicate pushdown parity (`eq`, `lt`, `between`, `in_values`, `starts_with`,
        // `ends_with`, `contains`, `like`, `compute_min_max`).
        let mut bitmap = Vec::new();
        let f = opened.filter();
        let p0 = dataset[0].as_slice();
        let p1 = dataset[17].as_slice();
        let p2 = dataset[dataset.len() - 1].as_slice();
        for &probe in &[p0, p1, p2, b"absent_probe".as_slice()] {
            f.eq(probe, &mut bitmap).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |r| r == probe,
                &format!("{label}/eq"),
            );
            f.lt(probe, &mut bitmap).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |r| r < probe,
                &format!("{label}/lt"),
            );
        }
        let (lo, hi) = if p0 <= p1 { (p0, p1) } else { (p1, p0) };
        f.between(Bound::Included(lo), Bound::Included(hi), &mut bitmap)
            .unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r >= lo && r <= hi,
            &format!("{label}/between"),
        );
        f.in_values(&[p0, p2, b"missing".as_slice()], &mut bitmap)
            .unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r == p0 || r == p2,
            &format!("{label}/in_values"),
        );
        f.starts_with(&p0[..32], &mut bitmap).unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r.starts_with(&p0[..32]),
            &format!("{label}/starts_with"),
        );
        f.ends_with(&p2[p2.len() - 12..], &mut bitmap).unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| r.ends_with(&p2[p2.len() - 12..]),
            &format!("{label}/ends_with"),
        );
        for &needle in &[
            b"payment-processor".as_slice(),
            b"us-east-1".as_slice(),
            b"status_code\":200".as_slice(),
            b"ZZZ_NEVER_MATCHES".as_slice(),
        ] {
            f.contains(needle, &mut bitmap).unwrap();
            assert_bitmap_masked(
                &expected,
                None,
                &bitmap,
                |r| r.windows(needle.len()).any(|w| w == needle),
                &format!("{label}/contains"),
            );
        }
        f.like(b"%payment-processor%status_code\":200%", &mut bitmap)
            .unwrap();
        assert_bitmap_masked(
            &expected,
            None,
            &bitmap,
            |r| {
                r.windows(17).any(|w| w == b"payment-processor")
                    && r.windows(16).any(|w| w == b"status_code\":200")
            },
            &format!("{label}/like"),
        );

        let min_row = dataset.iter().min().unwrap().clone();
        let max_row = dataset.iter().max().unwrap().clone();
        assert_eq!(
            opened.compute_min_max(),
            Some((min_row, max_row)),
            "{label} min_max"
        );

        // Wire safety: corrupting the Huff12 code-length table must be rejected cleanly.
        let mut corrupt_lut = wire.to_vec();
        corrupt_lut[s1_off + s1_len - 1] ^= 0xFF;
        assert!(
            FrsePage::open(&corrupt_lut, &frse::DecodeOptions::new()).is_err(),
            "{label}: corrupt Huff12 code lengths must be rejected"
        );
    }
}
