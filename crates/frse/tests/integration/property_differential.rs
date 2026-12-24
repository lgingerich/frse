use std::ops::Bound;

use crate::{bit_is_set, build_validity};
use frse::{
    CodecConfig, DecodeOptions, EncodeInput, FrseCodec, FrseEncoder, FrsePage, PageDecoder,
};
use proptest::prelude::*;

/// Decode a single 16-byte German-string view against `data` and verify all structural invariants
/// (inline `<= 12B` zero-padding, out-of-line `> 12B` 4-byte prefix + `buffer_id` + bounds).
fn verify_and_extract_view(
    view: u128,
    expected_buffer_id: u32,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let bytes = view.to_le_bytes();
    let len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    if len <= 12 {
        // Trailing bytes after `4 + len` in an inline view must be zeroed.
        if bytes[4 + len..16].iter().any(|&b| b != 0) {
            return Err(format!(
                "inline view len={len} has non-zero padding: {:?}",
                &bytes[4 + len..16]
            ));
        }
        Ok(bytes[4..4 + len].to_vec())
    } else {
        let prefix = &bytes[4..8];
        let buf_id = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let offset = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if buf_id != expected_buffer_id {
            return Err(format!(
                "view buffer_id={buf_id} != expected {expected_buffer_id}"
            ));
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| format!("view offset={offset} + len={len} overflowed"))?;
        if end > data.len() {
            return Err(format!(
                "view slice {offset}..{end} out of bounds for data.len()={}",
                data.len()
            ));
        }
        let slice = &data[offset..end];
        if &slice[..4] != prefix {
            return Err(format!(
                "view prefix {prefix:?} != actual prefix {:?}",
                &slice[..4]
            ));
        }
        Ok(slice.to_vec())
    }
}

fn verify_views_match(
    views: &[u128],
    has_out_of_line: bool,
    buffer_id: u32,
    data: &[u8],
    expected: &[&[u8]],
    label: &str,
) -> Result<(), TestCaseError> {
    prop_assert_eq!(views.len(), expected.len(), "{}: view count", label);
    let mut saw_ool = false;
    for (idx, (&v, &want)) in views.iter().zip(expected).enumerate() {
        let got = verify_and_extract_view(v, buffer_id, data)
            .map_err(|e| TestCaseError::fail(format!("{label}[{idx}]: {e}")))?;
        prop_assert_eq!(got.as_slice(), want, "{}[{}]: view bytes", label, idx);
        if want.len() > 12 {
            saw_ool = true;
        }
    }
    prop_assert_eq!(has_out_of_line, saw_ool, "{}: has_out_of_line flag", label);
    if !has_out_of_line {
        prop_assert!(
            data.is_empty(),
            "{}: data must be empty when all views are inline",
            label
        );
    }
    Ok(())
}

fn utf8_char_len(bytes: &[u8]) -> usize {
    let first = bytes[0];
    if first < 0x80 {
        return 1;
    }
    let width = match first {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 1,
    };
    if bytes.len() >= width && std::str::from_utf8(&bytes[..width]).is_ok() {
        width
    } else {
        1
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LikeTok {
    AnySeq,
    AnyChar,
    Byte(u8),
}

fn like_matches_oracle(haystack: &[u8], pattern: &[u8], ignore_ascii_case: bool) -> bool {
    let mut tokens = Vec::with_capacity(pattern.len());
    let mut it = pattern.iter().copied();
    while let Some(b) = it.next() {
        let tok = match b {
            b'%' => {
                if tokens.last() == Some(&LikeTok::AnySeq) {
                    continue;
                }
                LikeTok::AnySeq
            }
            b'_' => LikeTok::AnyChar,
            b'\\' => LikeTok::Byte(it.next().unwrap_or(b'\\')),
            other => LikeTok::Byte(other),
        };
        tokens.push(tok);
    }

    let n = haystack.len();
    let mut dp = vec![false; n + 1];
    let mut next = vec![false; n + 1];
    dp[0] = true;
    for (ti, &tok) in tokens.iter().enumerate() {
        next.fill(false);
        match tok {
            LikeTok::AnySeq => {
                if matches!(tokens.get(ti + 1), Some(LikeTok::AnyChar)) {
                    for start in 0..=n {
                        if dp[start] && !next[start] {
                            let mut k = start;
                            next[k] = true;
                            while k < n {
                                k += utf8_char_len(&haystack[k..]);
                                if next[k] {
                                    break;
                                }
                                next[k] = true;
                            }
                        }
                    }
                } else {
                    let mut seen = false;
                    for j in 0..=n {
                        seen |= dp[j];
                        next[j] = seen;
                    }
                }
            }
            LikeTok::AnyChar => {
                for j in 0..n {
                    if dp[j] {
                        let step = utf8_char_len(&haystack[j..]);
                        next[j + step] = true;
                    }
                }
            }
            LikeTok::Byte(expected) => {
                for j in 0..n {
                    if dp[j] {
                        let eq = if ignore_ascii_case {
                            haystack[j].eq_ignore_ascii_case(&expected)
                        } else {
                            haystack[j] == expected
                        };
                        if eq {
                            next[j + 1] = true;
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut dp, &mut next);
    }
    dp[n]
}

fn contains_oracle(haystack: &[u8], needle: &[u8], ignore_ascii_case: bool) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| {
        if ignore_ascii_case {
            w.eq_ignore_ascii_case(needle)
        } else {
            w == needle
        }
    })
}

/// Strategy producing adversarial columns covering all `PageKind`s, PR #15 flags
/// (`FLAG_CONSTANT`, `FLAG_FOLDED_VALIDITY`, `FLAG_LEX_SORTED_SYMS`, `SHARED_POOL_FLAG`,
/// 4-quarter `tok_index`), 64-row `block_dir` boundaries (`63/64/65/127/128/129`), `11/12/13B`
/// inline view thresholds, multibyte UTF-8, LIKE metacharacters, and arbitrary binary bytes.
fn arbitrary_column() -> impl Strategy<Value = Vec<Option<Vec<u8>>>> {
    let boundary_lengths = prop::sample::select(vec![
        0usize, 1, 2, 7, 8, 11, 12, 13, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65,
    ]);
    let boundary_row_counts =
        prop::sample::select(vec![0usize, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129]);
    prop_oneof![
        // 1. General arbitrary binary + UTF-8 rows with SIMD & inline-view boundary lengths.
        prop::collection::vec(
            prop::option::weighted(
                0.82,
                boundary_lengths
                    .clone()
                    .prop_flat_map(|len| prop::collection::vec(any::<u8>(), len)),
            ),
            0..135
        ),
        // 2. `FLAG_CONSTANT` pages (all non-null rows identical) with 0%, sparse, dense, or 100%
        //    NULLs across 64-row boundary counts and inline/out-of-line string lengths.
        (
            boundary_row_counts.clone(),
            boundary_lengths
                .clone()
                .prop_flat_map(|len| prop::collection::vec(any::<u8>(), len)),
            prop::sample::select(vec![0u8, 1, 2, 3, 4]), // null pattern selector
        )
            .prop_map(|(n, val, null_mode)| {
                (0..n)
                    .map(|i| {
                        let is_valid = match null_mode {
                            0 => true,                           // 0% NULL
                            1 => false,                          // 100% NULL
                            2 => i != 0 && i != n / 2,           // sparse NULLs (folded validity)
                            3 => i == n.saturating_sub(1),       // single non-null at end
                            _ => i % 3 != 0,                     // scattered NULLs
                        };
                        is_valid.then(|| val.clone())
                    })
                    .collect()
            }),
        // 3. `FLAG_FOLDED_VALIDITY` + 4-quarter `tok_index` + `FLAG_LEX_SORTED_SYMS` +
        //    `SHARED_POOL_FLAG`: >= 64 rows of structured log/URL strings with 1-3 sparse NULLs.
        (
            prop::sample::select(vec![63usize, 64, 65, 127, 128, 129, 140]),
            prop::collection::vec(0usize..140, 0..4),
            any::<bool>(),
        )
            .prop_map(|(n, null_positions, sorted)| {
                let mut rows: Vec<Vec<u8>> = (0..n)
                    .map(|i| {
                        format!(
                            "svc=auth-gateway region=us-east-{} path=/v1/users/{:04}/profile?lang=en&ok={}",
                            i % 4,
                            (i * 37) % 1000,
                            i % 2
                        )
                        .into_bytes()
                    })
                    .collect();
                if sorted {
                    rows.sort();
                }
                rows.into_iter()
                    .enumerate()
                    .map(|(i, r)| (!null_positions.contains(&i)).then_some(r))
                    .collect()
            }),
        // 4. Structured prefix + suffix (triggers Direct/Delta16 + Symbol / Nibble16 + PFOR).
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
            1..132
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
        // 5. Low-cardinality WholeDictionary with NULLs, "", 11/12/13B cutoff, and long strings.
        prop::collection::vec(
            prop::sample::select(vec![
                None,
                Some(Vec::new()),
                Some(b"small".to_vec()),
                Some(b"eleven_byte".to_vec()),
                Some(b"twelve_bytes".to_vec()),
                Some(b"thirteen_byte".to_vec()),
                Some(b"longer_than_twelve_bytes_value_A".to_vec()),
                Some(b"longer_than_twelve_bytes_value_B".to_vec()),
            ]),
            0..132
        ),
        // 6. Shared `const_prefix` with exact-prefix matches, valid empty strings, NULLs, and
        //    mixed tails (triggers `const_prefix` with `ALLOWS_EMPTY in {0,1}`).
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
                4..132,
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
        // 7. Nested `LongPrefix` (`17..=72 B`) + unmatched + empty + NULLs.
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
            8..132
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
        // 8. Multibyte UTF-8, mixed ASCII case, and LIKE metacharacters (`%`, `_`, `\`).
        prop::collection::vec(
            prop::option::weighted(
                0.85,
                prop::collection::vec(
                    prop::sample::select(vec![
                        "AbC", "abc", "XYZ", "xyz", "%", "_", "\\", "café", "🦀", "İ", "K", "0",
                        "/", "prefix_long_",
                    ]),
                    0..8
                )
                .prop_map(|parts| parts.concat().into_bytes()),
            ),
            0..130
        ),
    ]
}

/// Strategy generating realistic and adversarial SQL LIKE / ILIKE patterns.
fn arbitrary_like_pattern() -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(
        prop::sample::select(vec![
            b"%".to_vec(),
            b"_".to_vec(),
            b"\\".to_vec(),
            b"\\%".to_vec(),
            b"\\_".to_vec(),
            b"\\\\".to_vec(),
            b"a".to_vec(),
            b"A".to_vec(),
            b"v1".to_vec(),
            b"https".to_vec(),
            "é".as_bytes().to_vec(),
            "🦀".as_bytes().to_vec(),
            b"\x00".to_vec(),
        ]),
        0..6,
    )
    .prop_map(|parts| parts.concat())
}

fn check_pinned_parity(
    pinned: &PageDecoder<'_>,
    expected_col: &[Option<Vec<u8>>],
    range: std::ops::Range<u32>,
    indices: &[u32],
) -> Result<(), TestCaseError> {
    let expected_bytes: Vec<&[u8]> = expected_col
        .iter()
        .map(|o| o.as_deref().unwrap_or(&[]))
        .collect();

    // 1. pinned.all
    let (mut data, mut offs) = (Vec::new(), Vec::new());
    pinned.all(&mut data, &mut offs);
    prop_assert_eq!(offs.len(), expected_col.len() + 1);
    for (i, &want) in expected_bytes.iter().enumerate() {
        prop_assert_eq!(&data[offs[i] as usize..offs[i + 1] as usize], want);
    }

    // 2. pinned.all_views
    let (mut vdata, mut views) = (Vec::new(), Vec::new());
    let all_has_ool = pinned.all_views(7, &mut vdata, &mut views);
    verify_views_match(
        &views,
        all_has_ool,
        7,
        &vdata,
        &expected_bytes,
        "pinned.all_views",
    )?;

    // 3. pinned.range & pinned.range_views
    let range_expected = &expected_bytes[range.start as usize..range.end as usize];
    pinned.range(range.clone(), &mut data, &mut offs).unwrap();
    prop_assert_eq!(offs.len(), range_expected.len() + 1);
    for (i, &want) in range_expected.iter().enumerate() {
        prop_assert_eq!(&data[offs[i] as usize..offs[i + 1] as usize], want);
    }
    let range_has_ool = pinned
        .range_views(range, 3, &mut vdata, &mut views)
        .unwrap();
    verify_views_match(
        &views,
        range_has_ool,
        3,
        &vdata,
        range_expected,
        "pinned.range_views",
    )?;

    // 4. pinned.indices & pinned.indices_views
    let idx_expected: Vec<&[u8]> = indices
        .iter()
        .map(|&id| expected_bytes[id as usize])
        .collect();
    pinned.indices(indices, &mut data, &mut offs).unwrap();
    prop_assert_eq!(offs.len(), indices.len() + 1);
    for (i, &want) in idx_expected.iter().enumerate() {
        prop_assert_eq!(&data[offs[i] as usize..offs[i + 1] as usize], want);
    }
    let idx_has_ool = pinned
        .indices_views(indices, 5, &mut vdata, &mut views)
        .unwrap();
    verify_views_match(
        &views,
        idx_has_ool,
        5,
        &vdata,
        &idx_expected,
        "pinned.indices_views",
    )?;

    // 5. pinned.row & pinned.row_into
    let mut row_buf = Vec::new();
    for (row_idx, expected_opt) in (0u32..).zip(expected_col) {
        let valid = pinned.row(row_idx, &mut row_buf).unwrap();
        let mut exact = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
        let written = pinned.row_into(row_idx, &mut exact).unwrap();
        match expected_opt {
            Some(want) => {
                prop_assert!(valid);
                prop_assert_eq!(row_buf.as_slice(), want.as_slice());
                prop_assert_eq!(written.map(|l| l as usize), Some(want.len()));
                prop_assert_eq!(exact.as_slice(), want.as_slice());
            }
            None => {
                prop_assert!(!valid);
                prop_assert!(row_buf.is_empty());
                prop_assert_eq!(written, None);
            }
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        ..ProptestConfig::default()
    })]

    /// Comprehensive differential property test: compares FRSE encode/decode/pinned/views/mask/
    /// rows/filters/pruning against a naive `Vec<Option<Vec<u8>>>` oracle across all PR #15 modes.
    #[test]
    fn differential_roundtrip_columnar_ref_and_queries(
        column in arbitrary_column(),
        checksum in any::<bool>(),
        use_u8_only in any::<bool>(),
        store_validity in any::<bool>(),
        whole_dictionary in any::<bool>(),
        probe in prop::collection::vec(any::<u8>(), 0..20),
        probe2 in prop::collection::vec(any::<u8>(), 0..20),
        like_pat in arbitrary_like_pattern(),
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
            .with_store_validity(store_validity)
            .with_whole_dictionary(whole_dictionary);
        let codec = FrseCodec::with_config(config);
        let mut input = EncodeInput::slices(&raw_slices);
        if has_any_null {
            input = input.with_validity(validity_bytes.as_slice());
        }
        let buf = codec.encode_with(input).unwrap();

        let expected_col: Vec<Option<Vec<u8>>> = if store_validity {
            column
        } else {
            column
                .into_iter()
                .map(|opt| Some(opt.unwrap_or_default()))
                .collect()
        };
        let expected_has_nulls = store_validity && has_any_null;
        let expected_bytes: Vec<&[u8]> = expected_col
            .iter()
            .map(|o| o.as_deref().unwrap_or(&[]))
            .collect();

        // 1. Wire roundtrip + exact accounting + trusted/untrusted parity.
        let wire = buf.as_bytes();
        prop_assert_eq!(buf.compressed_bytes(), wire.len());
        let roundtrip = FrsePage::open(wire, &DecodeOptions::default()).unwrap();
        let trusted = FrsePage::open_trusted(wire).unwrap();
        if checksum {
            trusted.verify_checksum().unwrap();
        }
        prop_assert_eq!(trusted.row_count() as usize, expected_col.len());
        prop_assert_eq!(trusted.has_nulls(), expected_has_nulls);
        let expected_total_bytes: usize = expected_col
            .iter()
            .filter_map(Option::as_deref)
            .map(<[u8]>::len)
            .sum();
        prop_assert_eq!(roundtrip.total_raw_bytes() as usize, expected_total_bytes);

        // 2. Sequential decode().all, all_into (dirty slack), all_views, and PageRows.
        let mut decoded_data = Vec::new();
        let mut offsets = Vec::new();
        roundtrip.decode().all(&mut decoded_data, &mut offsets);
        prop_assert_eq!(offsets.len(), expected_col.len() + 1);

        let mut dirty_data = vec![0xAAu8; expected_total_bytes + 32];
        let mut dirty_offs = vec![u32::MAX; expected_col.len() + 1];
        let written = roundtrip
            .decode()
            .all_into(&mut dirty_data, &mut dirty_offs)
            .unwrap();
        prop_assert_eq!(written as usize, expected_total_bytes);
        prop_assert!(dirty_data[expected_total_bytes..].iter().all(|&b| b == 0xAA));
        prop_assert_eq!(&dirty_data[..expected_total_bytes], decoded_data.as_slice());
        prop_assert_eq!(dirty_offs.as_slice(), offsets.as_slice());

        let (mut vdata, mut views) = (Vec::new(), Vec::new());
        let all_has_ool = roundtrip.decode().all_views(2, &mut vdata, &mut views);
        verify_views_match(&views, all_has_ool, 2, &vdata, &expected_bytes, "decode.all_views")?;

        let mut byte_lens = vec![0u32; expected_col.len()];
        roundtrip.rows().byte_lengths(&mut byte_lens).unwrap();
        let mut row_buf = Vec::new();
        for (row_idx, expected_opt) in (0u32..).zip(&expected_col) {
            let row = row_idx as usize;
            prop_assert_eq!(roundtrip.rows().is_valid(row_idx).unwrap(), expected_opt.is_some());
            prop_assert_eq!(
                roundtrip.rows().byte_len(row_idx).unwrap() as usize,
                expected_opt.as_ref().map_or(0, Vec::len)
            );
            prop_assert_eq!(byte_lens[row] as usize, expected_opt.as_ref().map_or(0, Vec::len));
            prop_assert_eq!(
                roundtrip.rows().eq(row_idx, &probe).unwrap(),
                expected_opt.as_deref() == Some(probe.as_slice())
            );
            prop_assert_eq!(
                roundtrip.rows().ne(row_idx, &probe).unwrap(),
                expected_opt.as_deref().is_some_and(|r| r != probe.as_slice())
            );

            let actual = &decoded_data[offsets[row] as usize..offsets[row + 1] as usize];
            let valid = roundtrip.decode().row(row_idx, &mut row_buf).unwrap();
            let mut exact_buf = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
            let exact_result = roundtrip.decode().row_into(row_idx, &mut exact_buf).unwrap();
            let mut ref_exact_buf = vec![0u8; expected_opt.as_ref().map_or(0, Vec::len)];
            let ref_result = trusted.decode().row_into(row_idx, &mut ref_exact_buf).unwrap();
            match expected_opt {
                Some(want_bytes) => {
                    prop_assert_eq!(actual, want_bytes.as_slice());
                    prop_assert!(valid);
                    prop_assert_eq!(row_buf.as_slice(), want_bytes.as_slice());
                    prop_assert_eq!(exact_result.map(|len| len as usize), Some(want_bytes.len()));
                    prop_assert_eq!(exact_buf.as_slice(), want_bytes.as_slice());
                    prop_assert_eq!(ref_result.map(|len| len as usize), Some(want_bytes.len()));
                    prop_assert_eq!(ref_exact_buf.as_slice(), want_bytes.as_slice());
                }
                None => {
                    prop_assert!(actual.is_empty());
                    prop_assert!(!valid);
                    prop_assert_eq!(exact_result, None);
                    prop_assert_eq!(ref_result, None);
                }
            }
        }

        // 3. Range, indices, mask, mask_range, views, and FrsePinnedPage full parity.
        let num_rows = u32::try_from(expected_col.len()).unwrap();
        let (sub_range, indices) = if num_rows > 0 {
            let start = num_rows / 3;
            let end = (num_rows * 2 / 3).max(start + 1).min(num_rows);
            (start..end, vec![num_rows - 1, 0, start, 0, end - 1])
        } else {
            (0..0, Vec::new())
        };

        let pinned = roundtrip.decode();
        check_pinned_parity(&pinned, &expected_col, sub_range.clone(), &indices)?;

        if num_rows > 0 {
            let mut range_data = Vec::new();
            let mut range_offsets = Vec::new();
            roundtrip
                .decode()
                .range(sub_range.clone(), &mut range_data, &mut range_offsets)
                .unwrap();
            for (local_idx, row_idx) in sub_range.clone().enumerate() {
                let (s, e) = (range_offsets[local_idx], range_offsets[local_idx + 1]);
                prop_assert_eq!(&range_data[s as usize..e as usize], expected_bytes[row_idx as usize]);
            }
            let range_has_ool = roundtrip
                .decode()
                .range_views(sub_range.clone(), 4, &mut vdata, &mut views)
                .unwrap();
            verify_views_match(
                &views,
                range_has_ool,
                4,
                &vdata,
                &expected_bytes[sub_range.start as usize..sub_range.end as usize],
                "decode.range_views",
            )?;

            roundtrip
                .decode()
                .indices(&indices, &mut range_data, &mut range_offsets)
                .unwrap();
            let idx_expected: Vec<&[u8]> = indices.iter().map(|&id| expected_bytes[id as usize]).collect();
            for (local_idx, &want) in idx_expected.iter().enumerate() {
                let (s, e) = (range_offsets[local_idx], range_offsets[local_idx + 1]);
                prop_assert_eq!(&range_data[s as usize..e as usize], want);
            }
            let idx_has_ool = roundtrip
                .decode()
                .indices_views(&indices, 6, &mut vdata, &mut views)
                .unwrap();
            verify_views_match(
                &views,
                idx_has_ool,
                6,
                &vdata,
                &idx_expected,
                "decode.indices_views",
            )?;
        }

        // Mask & mask_range & mask_views & mask_range_views (with dirty trailing bits in mask).
        let word_count = expected_col.len().div_ceil(64);
        let alternating_mask = vec![0x5555_AAAA_5555_AAAAu64; word_count];
        let mask_expected: Vec<&[u8]> = (0..expected_col.len())
            .filter(|&i| ((alternating_mask[i >> 6] >> (i & 63)) & 1) != 0)
            .map(|i| expected_bytes[i])
            .collect();
        roundtrip
            .decode()
            .mask(&alternating_mask, &mut decoded_data, &mut offsets)
            .unwrap();
        prop_assert_eq!(offsets.len(), mask_expected.len() + 1);
        for (i, &want) in mask_expected.iter().enumerate() {
            prop_assert_eq!(&decoded_data[offsets[i] as usize..offsets[i + 1] as usize], want);
        }
        let mask_has_ool = roundtrip
            .decode()
            .mask_views(&alternating_mask, 9, &mut vdata, &mut views)
            .unwrap();
        verify_views_match(&views, mask_has_ool, 9, &vdata, &mask_expected, "decode.mask_views")?;

        if num_rows > 0 {
            let range_len = (sub_range.end - sub_range.start) as usize;
            let rmask = vec![0xA5A5_5A5A_FFFF_00FFu64; range_len.div_ceil(64)];
            let rmask_expected: Vec<&[u8]> = (0..range_len)
                .filter(|&local| ((rmask[local >> 6] >> (local & 63)) & 1) != 0)
                .map(|local| expected_bytes[sub_range.start as usize + local])
                .collect();
            roundtrip
                .decode()
                .mask_range(sub_range.clone(), &rmask, &mut decoded_data, &mut offsets)
                .unwrap();
            prop_assert_eq!(offsets.len(), rmask_expected.len() + 1);
            for (i, &want) in rmask_expected.iter().enumerate() {
                prop_assert_eq!(&decoded_data[offsets[i] as usize..offsets[i + 1] as usize], want);
            }
            let rmask_has_ool = roundtrip
                .decode()
                .mask_range_views(sub_range.clone(), &rmask, 11, &mut vdata, &mut views)
                .unwrap();
            verify_views_match(
                &views,
                rmask_has_ool,
                11,
                &vdata,
                &rmask_expected,
                "decode.mask_range_views",
            )?;
        }

        // 4. Zone-map / pruning zero-false-negative invariant.
        let true_min = expected_col.iter().filter_map(Option::as_deref).min();
        let true_max = expected_col.iter().filter_map(Option::as_deref).max();
        let expected_mm = true_min.zip(true_max).map(|(lo, hi)| (lo.to_vec(), hi.to_vec()));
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

        // 5. Filter operators: full page, with_selection_mask, and with_row_range,
        //    both case-sensitive and ignore_ascii_case().
        let mut bitmap = Vec::new();
        let (lo, hi) = if probe <= probe2 {
            (probe.as_slice(), probe2.as_slice())
        } else {
            (probe2.as_slice(), probe.as_slice())
        };
        let in_list = [probe.as_slice(), probe2.as_slice()];

        for (use_range, selection_mask) in [
            (false, None),
            (false, Some(alternating_mask.as_slice())),
            (true, None),
        ] {
            let active_range = if use_range {
                sub_range.clone()
            } else {
                0..num_rows
            };
            let active_len = (active_range.end - active_range.start) as usize;
            let is_allowed = |local_idx: usize| match selection_mask {
                None => true,
                Some(mask_words) => {
                    (local_idx >> 6) < mask_words.len()
                        && ((mask_words[local_idx >> 6] >> (local_idx & 63)) & 1) != 0
                }
            };
            let make_filter = || {
                let mut f = roundtrip.filter();
                if use_range {
                    f = f.with_row_range(active_range.clone());
                }
                if let Some(m) = selection_mask {
                    f = f.with_selection_mask(m);
                }
                f
            };
            let check_pred = |bm: &[u64], pred: &dyn Fn(&[u8]) -> bool, name: &str| -> Result<(), TestCaseError> {
                for local_idx in 0..active_len {
                    let row_idx = active_range.start as usize + local_idx;
                    let want = is_allowed(local_idx)
                        && expected_col[row_idx].as_deref().is_some_and(pred);
                    prop_assert_eq!(bit_is_set(bm, local_idx), want, "{} row {}", name, row_idx);
                }
                Ok(())
            };

            make_filter().eq(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r == probe.as_slice(), "eq")?;

            make_filter().ne(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r != probe.as_slice(), "ne")?;

            make_filter().lt(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r < probe.as_slice(), "lt")?;

            make_filter().le(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r <= probe.as_slice(), "le")?;

            make_filter().gt(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r > probe.as_slice(), "gt")?;

            make_filter().ge(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r >= probe.as_slice(), "ge")?;

            make_filter()
                .between(Bound::Included(lo), Bound::Excluded(hi), &mut bitmap)
                .unwrap();
            check_pred(&bitmap, &|r| r >= lo && r < hi, "between")?;

            make_filter().in_values(&in_list, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| in_list.contains(&r), "in_values")?;

            make_filter().starts_with(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r.starts_with(&probe), "starts_with")?;

            make_filter().ends_with(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r.ends_with(&probe), "ends_with")?;

            make_filter().contains(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| contains_oracle(r, &probe, false), "contains")?;

            make_filter().like(&like_pat, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| like_matches_oracle(r, &like_pat, false), "like")?;

            // ASCII case-insensitive (`ignore_ascii_case`) parity.
            make_filter().ignore_ascii_case().eq(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| r.eq_ignore_ascii_case(&probe), "eq_ci")?;

            make_filter().ignore_ascii_case().ne(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| !r.eq_ignore_ascii_case(&probe), "ne_ci")?;

            make_filter().ignore_ascii_case().in_values(&in_list, &mut bitmap).unwrap();
            check_pred(
                &bitmap,
                &|r| in_list.iter().any(|n| r.eq_ignore_ascii_case(n)),
                "in_values_ci",
            )?;

            make_filter().ignore_ascii_case().starts_with(&probe, &mut bitmap).unwrap();
            check_pred(
                &bitmap,
                &|r| r.len() >= probe.len() && r[..probe.len()].eq_ignore_ascii_case(&probe),
                "starts_with_ci",
            )?;

            make_filter().ignore_ascii_case().ends_with(&probe, &mut bitmap).unwrap();
            check_pred(
                &bitmap,
                &|r| r.len() >= probe.len() && r[r.len() - probe.len()..].eq_ignore_ascii_case(&probe),
                "ends_with_ci",
            )?;

            make_filter().ignore_ascii_case().contains(&probe, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| contains_oracle(r, &probe, true), "contains_ci")?;

            make_filter().ignore_ascii_case().like(&like_pat, &mut bitmap).unwrap();
            check_pred(&bitmap, &|r| like_matches_oracle(r, &like_pat, true), "ilike")?;

            make_filter().is_null(&mut bitmap).unwrap();
            for local_idx in 0..active_len {
                let row_idx = active_range.start as usize + local_idx;
                let want = is_allowed(local_idx) && expected_col[row_idx].is_none();
                prop_assert_eq!(bit_is_set(&bitmap, local_idx), want, "is_null row {}", row_idx);
            }

            make_filter().is_not_null(&mut bitmap).unwrap();
            for local_idx in 0..active_len {
                let row_idx = active_range.start as usize + local_idx;
                let want = is_allowed(local_idx) && expected_col[row_idx].is_some();
                prop_assert_eq!(bit_is_set(&bitmap, local_idx), want, "is_not_null row {}", row_idx);
            }
        }
    }

    /// Reusing one `FrseEncoder` across heterogeneous pages (exercises cached `SymbolTable`
    /// invalidation/retraining) must always roundtrip identically to stateless decoding.
    #[test]
    fn reused_encoder_heterogeneous_pages_roundtrip(
        col_a in arbitrary_column(),
        col_b in arbitrary_column(),
    ) {
        let mut encoder = FrseEncoder::with_config(CodecConfig::default());
        for col in [&col_a, &col_b] {
            let slices: Vec<&[u8]> = col.iter().map(|o| o.as_deref().unwrap_or(&[])).collect();
            let mask: Vec<bool> = col.iter().map(Option::is_some).collect();
            let validity = build_validity(&mask);
            let mut input = EncodeInput::slices(&slices);
            if mask.iter().any(|&v| !v) {
                input = input.with_validity(&validity);
            }
            let buf = encoder.encode(input).unwrap();
            let page = FrsePage::open(buf.as_bytes(), &DecodeOptions::default()).unwrap();
            let (mut data, mut offs) = (Vec::new(), Vec::new());
            page.decode().all(&mut data, &mut offs);
            prop_assert_eq!(offs.len(), col.len() + 1);
            for (i, opt) in col.iter().enumerate() {
                prop_assert_eq!(page.rows().is_valid(u32::try_from(i).unwrap()).unwrap(), opt.is_some());
                prop_assert_eq!(
                    &data[offs[i] as usize..offs[i + 1] as usize],
                    opt.as_deref().unwrap_or(&[])
                );
            }
        }
    }

    /// Arbitrary untrusted bytes must NEVER panic in any deserialization or pinned entry point.
    #[test]
    fn arbitrary_untrusted_bytes_never_panic(data in prop::collection::vec(any::<u8>(), 0..512)) {
        if let Ok(page) = FrsePage::open(&data, &DecodeOptions::default()) {
            let _ = page.decode();
        }
        if let Ok(page) = FrsePage::open_trusted(&data) {
            let _ = page.verify_checksum();
        }
    }

    /// Adversarial differential property test across all `AnchorMode x ResidualMode` regimes
    /// exercising boundary lengths `{0, 1, 15, 16, 17, 63, 64, 65}`, 3+ shared-16B/32B-prefix
    /// `IN` clusters, empty needles/rows, mixed ASCII case, trivial `LIKE` patterns, and zero-FN
    /// pruning invariants.
    #[test]
    fn adversarial_boundaries_collisions_and_pruning_match_reference(
        seed in any::<u64>(),
        regime_idx in 0usize..9,
        toggle_case in any::<bool>(),
    ) {
        let mut st = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        let (rows_owned, cfg): (Vec<Option<Vec<u8>>>, CodecConfig) = match regime_idx {
            // 0: Direct + Raw (high-entropy boundary lengths {0,1,15,16,17,63,64,65})
            0 => {
                let lens = [0usize, 1, 15, 16, 17, 63, 64, 65];
                let rows = (0..96usize)
                    .map(|i| {
                        if i % 19 == 0 {
                            return None;
                        }
                        let l = lens[i % lens.len()];
                        let mut v = Vec::with_capacity(l);
                        for _ in 0..l {
                            v.push((next_u64() & 0xFF) as u8);
                        }
                        Some(v)
                    })
                    .collect();
                (rows, CodecConfig::default().with_whole_dictionary(false))
            }
            // 1: Direct + Symbol with const_prefix + empty rows + shared 16B/32B prefixes
            1 => {
                let cp = b"https://api.example.com/v1/items/";
                let rows = (0..128usize)
                    .map(|i| match i % 16 {
                        0 => Some(Vec::new()),
                        1 => None,
                        k => Some(format!("{}item_{:04}_tail_{}", std::str::from_utf8(cp).unwrap(), i, k).into_bytes()),
                    })
                    .collect();
                (rows, CodecConfig::default().with_whole_dictionary(false))
            }
            // 2: Delta16 + Symbol (sorted URLs)
            2 => {
                let mut rows: Vec<Vec<u8>> = (0..128usize)
                    .map(|i| format!("https://cdn.example.org/org-{:02}/path/{:06}/res_{}.json", i / 16, i, i % 7).into_bytes())
                    .collect();
                rows.sort();
                (rows.into_iter().map(Some).collect(), CodecConfig::default().with_whole_dictionary(false))
            }
            // 3: WholeDictionary (repeated boundary-length & shared-prefix values + empty)
            3 => {
                let pool = [
                    b"".as_slice(),
                    b"a",
                    b"0123456789abcde",
                    b"0123456789abcdef",
                    b"0123456789abcdefG",
                    b"0123456789abcdef0123456789abcdef_tail1",
                    b"0123456789abcdef0123456789abcdef_tail2",
                    b"0123456789abcdef0123456789abcdef_tail3",
                ];
                let rows = (0..128usize).map(|i| Some(pool[i % pool.len()].to_vec())).collect();
                (rows, CodecConfig::default())
            }
            // 4: Radix64 fixed-stride across all res_len % 4 alignments
            4 => {
                const ALPH: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
                let res_len = 12 + usize::try_from(next_u64() % 4).unwrap();
                let rows = (0..128usize)
                    .map(|_| {
                        let mut v = Vec::with_capacity(res_len);
                        for _ in 0..res_len {
                            v.push(ALPH[usize::try_from(next_u64() & 63).unwrap()]);
                        }
                        Some(v)
                    })
                    .collect();
                (rows, CodecConfig::default().with_whole_dictionary(false))
            }
            // 5: Nibble16 fixed-stride hex
            5 => {
                let rows = (0..128usize)
                    .map(|_| Some(format!("{:016x}", next_u64()).into_bytes()))
                    .collect();
                (rows, CodecConfig::default().with_whole_dictionary(false))
            }
            // 6: SkeletonNibble16 UUIDs
            6 => {
                let rows = (0..128usize)
                    .map(|_| {
                        let a = next_u64();
                        let b = next_u64();
                        Some(format!(
                            "{:08x}-{:04x}-4{:03x}-8{:03x}-{:012x}",
                            a & 0xFFFF_FFFF,
                            (a >> 32) & 0xFFFF,
                            (a >> 48) & 0x0FFF,
                            b & 0x0FFF,
                            (b >> 16) & 0xFFFF_FFFF_FFFF,
                        ).into_bytes())
                    })
                    .collect();
                (rows, CodecConfig::default().with_whole_dictionary(false))
            }
            // 7: RowLz (long repetitive JSON rows with intra-row matches)
            7 => {
                let rows = (0..64usize)
                    .map(|i| {
                        let org = format!("organization-{:03}", i % 19);
                        let repo = format!("cloud-service-mesh-gateway-{:02}", i % 13);
                        let mut s = format!(
                            r#"{{"event_id":{i:06},"repository":"{org}/{repo}","url":"https://github.com/{org}/{repo}","commits":["#
                        );
                        for c in 0..6usize {
                            let h = next_u64();
                            if c > 0 {
                                s.push(',');
                            }
                            s.push_str(&format!(
                                r#"{{"sha":"{h:016x}","email":"bot@{org}.example.org","msg":"rollout {org}/{repo} shard {c}","url":"https://github.com/{org}/{repo}/commit/{h:016x}"}}"#
                            ));
                        }
                        s.push_str("]}");
                        Some(s.into_bytes())
                    })
                    .collect();
                (rows, CodecConfig::default().with_whole_dictionary(false))
            }
            // 8: Constant page (non-empty)
            _ => {
                let val = b"constant_value_16B_plus_tail_ABC".to_vec();
                (vec![Some(val); 64], CodecConfig::default())
            }
        };

        let slices: Vec<&[u8]> = rows_owned.iter().map(|o| o.as_deref().unwrap_or(&[])).collect();
        let mask: Vec<bool> = rows_owned.iter().map(Option::is_some).collect();
        let validity = build_validity(&mask);
        let mut input = EncodeInput::slices(&slices);
        if mask.iter().any(|&v| !v) {
            input = input.with_validity(&validity);
        }
        let buf = FrseCodec::with_config(cfg).encode_with(input).unwrap();
        let page = buf.as_page();

        // Build adversarial needle list: empty, boundary lengths, 3+ shared-16B/32B prefixes,
        // and actual sampled rows (optionally case-toggled).
        let base_sample = rows_owned
            .iter()
            .flatten()
            .find(|r| r.len() >= 16)
            .cloned()
            .unwrap_or_else(|| b"0123456789abcdef0123456789abcdef".to_vec());
        let mut in_owned: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"a".to_vec(),
            base_sample[..base_sample.len().min(15)].to_vec(),
            base_sample[..base_sample.len().min(16)].to_vec(),
            base_sample.clone(),
        ];
        for suffix in [b"_c0", b"_c1", b"_c2", b"_c3"] {
            let mut s16 = base_sample[..base_sample.len().min(16)].to_vec();
            s16.extend_from_slice(suffix);
            in_owned.push(s16);
            let mut s32 = base_sample[..base_sample.len().min(32)].to_vec();
            s32.extend_from_slice(suffix);
            in_owned.push(s32);
        }
        for row in rows_owned.iter().flatten().step_by(17).take(6) {
            let mut v = row.clone();
            if toggle_case {
                v.make_ascii_uppercase();
            }
            in_owned.push(v);
        }
        let in_refs: Vec<&[u8]> = in_owned.iter().map(Vec::as_slice).collect();
        let mut bitmap = Vec::new();
        let n = rows_owned.len();

        let check_bm = |got: &[u64], pred: &dyn Fn(&[u8]) -> bool, label: &str| -> Result<(), TestCaseError> {
            for (i, opt) in rows_owned.iter().enumerate() {
                let want = opt.as_deref().is_some_and(pred);
                prop_assert_eq!(
                    bit_is_set(got, i),
                    want,
                    "{} regime={} row={}",
                    label,
                    regime_idx,
                    i
                );
            }
            Ok(())
        };

        // `in_values` exact & CI (exercises NeedleSet, SWAR in_affix verdicts, quad-decode, Radix).
        page.filter().in_values(&in_refs, &mut bitmap).unwrap();
        check_bm(&bitmap, &|r| in_refs.contains(&r), "in_cs")?;
        page.filter().ignore_ascii_case().in_values(&in_refs, &mut bitmap).unwrap();
        check_bm(&bitmap, &|r| in_refs.iter().any(|&x| r.eq_ignore_ascii_case(x)), "in_ci")?;

        // Point/affix/contains/prune checks on empty + sampled needles.
        for probe in [b"".as_slice(), base_sample.as_slice(), &base_sample[..base_sample.len().min(2)], &base_sample[base_sample.len().saturating_sub(3)..]] {
            for ci in [false, true] {
                let f = || if ci { page.filter().ignore_ascii_case() } else { page.filter() };
                f().eq(probe, &mut bitmap).unwrap();
                check_bm(&bitmap, &|r| if ci { r.eq_ignore_ascii_case(probe) } else { r == probe }, "eq")?;
                if !ci && bitmap.iter().any(|&w| w != 0) {
                    prop_assert!(page.prune().might_contain(probe), "prune might_contain FN");
                }
                f().starts_with(probe, &mut bitmap).unwrap();
                check_bm(&bitmap, &|r| r.len() >= probe.len() && if ci { r[..probe.len()].eq_ignore_ascii_case(probe) } else { &r[..probe.len()] == probe }, "sw")?;
                if !ci && bitmap.iter().any(|&w| w != 0) {
                    prop_assert!(page.prune().might_contain_prefix(probe), "prune might_contain_prefix FN");
                }
                f().ends_with(probe, &mut bitmap).unwrap();
                check_bm(&bitmap, &|r| r.len() >= probe.len() && if ci { r[r.len()-probe.len()..].eq_ignore_ascii_case(probe) } else { &r[r.len()-probe.len()..] == probe }, "ew")?;
                f().contains(probe, &mut bitmap).unwrap();
                check_bm(&bitmap, &|r| contains_oracle(r, probe, ci), "contains")?;
            }
        }

        // Trivial & complex LIKE / ILIKE patterns + zero-FN `might_contain_like`.
        let sub2 = &base_sample[..base_sample.len().min(2)];
        let tail2 = &base_sample[base_sample.len().saturating_sub(2)..];
        let pat_mid = [b"%".as_slice(), sub2, b"%"].concat();
        let pat_affix = [sub2, b"%", tail2].concat();
        for pat in [b"".as_slice(), b"%", b"%%", b"_", b"_%", b"%_", pat_mid.as_slice(), pat_affix.as_slice()] {
            page.filter().like(pat, &mut bitmap).unwrap();
            check_bm(&bitmap, &|r| like_matches_oracle(r, pat, false), "like")?;
            if bitmap.iter().any(|&w| w != 0) {
                prop_assert!(page.prune().might_contain_like(pat), "prune might_contain_like FN pat={:?}", pat);
            }
            page.filter().ignore_ascii_case().like(pat, &mut bitmap).unwrap();
            check_bm(&bitmap, &|r| like_matches_oracle(r, pat, true), "ilike")?;
        }

        // Range filter + zero-FN `might_contain_range`.
        let (lo, hi) = (Bound::Included(sub2), Bound::Included(base_sample.as_slice()));
        page.filter().between(lo, hi, &mut bitmap).unwrap();
        check_bm(&bitmap, &|r| r >= sub2 && r <= base_sample.as_slice(), "between")?;
        if (0..n).any(|i| bit_is_set(&bitmap, i)) {
            prop_assert!(page.prune().might_contain_range(lo, hi), "prune might_contain_range FN");
        }
    }
}
