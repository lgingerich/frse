use arrow_array::cast::AsArray;
use arrow_schema::ArrowError;
use frse::AnchorMode;

use super::*;

fn sample_nullable_strings() -> Vec<Option<String>> {
    (0..120usize)
        .map(|row_index| match row_index % 7 {
            0 => None,
            1 => Some(String::new()),
            2 => Some("short".to_string()),
            _ => Some(format!(
                "https://arrow.example.org/v1/partition={:02}/item_{row_index:04}",
                row_index % 5
            )),
        })
        .collect()
}

fn assert_string_views_match(views: &StringViewArray, expected: &[Option<&str>]) {
    assert_eq!(views.len(), expected.len());
    for (index, &expected_value) in expected.iter().enumerate() {
        assert_eq!(views.is_valid(index), expected_value.is_some());
        if let Some(expected_string) = expected_value {
            assert_eq!(views.value(index), expected_string);
        }
    }
}

/// Nullable `StringArray` roundtrip across unaligned and byte-aligned sliced `NullBuffer`
/// offsets, `LargeStringArray`/`StringViewArray` decodes, and `range_to_*`/`take_to_*`.
#[test]
fn string_array_sliced_nulls_range_and_take_roundtrip() {
    let codec = FrseCodec::default();
    let base_values = sample_nullable_strings();
    let full_strings = StringArray::from(base_values.clone());
    let sliced_strings = full_strings.slice(5, 100);
    let block = codec.encode_arrow(&sliced_strings).unwrap();

    let expected: Vec<Option<&str>> = base_values[5..105].iter().map(Option::as_deref).collect();
    let decoded_strings = block.to_string_array().unwrap();
    let decoded_large = block.to_large_string_array().unwrap();
    let decoded_views = block.to_string_view_array().unwrap();
    assert_eq!(decoded_strings.len(), 100);
    assert_string_views_match(&decoded_views, &expected);
    assert!(decoded_strings.iter().eq(expected.iter().copied()));
    assert!(decoded_large.iter().eq(expected.iter().copied()));

    // A byte-aligned offset borrows the null bitmap, whose last byte carries bits past the
    // slice.
    let aligned_strings = full_strings.slice(8, 100);
    let aligned_block = codec.encode_arrow(&aligned_strings).unwrap();
    assert!(
        aligned_block
            .to_string_array()
            .unwrap()
            .iter()
            .eq(aligned_strings.iter())
    );

    let range_expected = &expected[7..53];
    let range_strings = block.range_to_string_array(7..53).unwrap();
    let range_views = block.range_to_string_view_array(7..53).unwrap();
    assert!(range_strings.iter().eq(range_expected.iter().copied()));
    assert_string_views_match(&range_views, range_expected);

    let take_indices = [99u32, 0, 2, 7, 2, 50];
    let take_expected: Vec<Option<&str>> = take_indices
        .iter()
        .map(|&index| expected[index as usize])
        .collect();
    let taken_strings = block.take_to_string_array(&take_indices).unwrap();
    let taken_views = block.take_to_string_view_array(&take_indices).unwrap();
    assert!(taken_strings.iter().eq(take_expected.iter().copied()));
    assert_string_views_match(&taken_views, &take_expected);
}

/// `LargeStringArray`, `BinaryArray`, `LargeBinaryArray`, and `BinaryViewArray` roundtrip,
/// including non-UTF-8 bytes (accepted by binary decoders, rejected by string decoders).
#[test]
fn large_string_and_binary_arrays_roundtrip() {
    let codec = FrseCodec::default();
    let large_input = LargeStringArray::from(sample_nullable_strings());
    let large_block = codec.encode_arrow(&large_input).unwrap();
    assert_eq!(large_block.to_large_string_array().unwrap(), large_input);

    let binary_values: Vec<Option<&[u8]>> = vec![
        Some(&[0xFF, 0xFE, 0x00, 0x80]),
        None,
        Some(b"valid_ascii_and_more_than_12_bytes"),
        Some(b""),
    ];
    let binary_input = BinaryArray::from(binary_values.clone());
    let binary_block = codec.encode_arrow(&binary_input).unwrap();
    assert!(matches!(
        binary_block.to_string_array(),
        Err(FrseArrowError::Arrow(_))
    ));
    assert!(matches!(
        binary_block.to_string_view_array(),
        Err(FrseArrowError::Arrow(_))
    ));
    assert_eq!(binary_block.to_binary_array().unwrap(), binary_input);
    let binary_views = binary_block.to_binary_view_array().unwrap();
    assert!(binary_views.iter().eq(binary_values.iter().copied()));

    let large_binary_input = LargeBinaryArray::from(binary_values.clone());
    let large_binary_block = codec.encode_arrow(&large_binary_input).unwrap();
    assert_eq!(
        large_binary_block.to_large_binary_array().unwrap(),
        large_binary_input
    );

    let binary_view_input = BinaryViewArray::from(binary_values.clone());
    let binary_view_block = codec.encode_arrow(&binary_view_input).unwrap();
    assert_eq!(
        binary_view_block.as_bytes(),
        binary_block.as_bytes(),
        "BinaryViewArray encode_arrow must match BinaryArray bit-for-bit"
    );
    assert!(
        binary_view_block
            .to_binary_view_array()
            .unwrap()
            .iter()
            .eq(binary_values.iter().copied())
    );

    // StringViewArray (full and sliced with unaligned null offset) roundtrip.
    let base_values = sample_nullable_strings();
    let full_views = StringViewArray::from(base_values.clone());
    let full_strings = StringArray::from(base_values.clone());
    assert_eq!(
        codec.encode_arrow(&full_views).unwrap().as_bytes(),
        codec.encode_arrow(&full_strings).unwrap().as_bytes(),
        "StringViewArray encode_arrow must match StringArray bit-for-bit"
    );
    let sliced_views = full_views.slice(5, 100);
    let sliced_strings = full_strings.slice(5, 100);
    let sliced_block = codec.encode_arrow(&sliced_views).unwrap();
    assert_eq!(
        sliced_block.as_bytes(),
        codec.encode_arrow(&sliced_strings).unwrap().as_bytes(),
        "sliced StringViewArray encode_arrow must match sliced StringArray bit-for-bit"
    );
    let expected_sliced: Vec<Option<&str>> =
        base_values[5..105].iter().map(Option::as_deref).collect();
    assert_string_views_match(
        &sliced_block.to_string_view_array().unwrap(),
        &expected_sliced,
    );
}

/// `WholeDictionary` blocks export `DictionaryArray<UInt32Type>` directly and build
/// `StringViewArray` (full, range, take) against one shared dictionary buffer.
#[test]
fn whole_dictionary_exports_dictionary_and_view_arrays() {
    let codec = FrseCodec::default();
    let mut values: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
    for row_index in 0..136usize {
        values.push(match row_index % 10 {
            0 => None,
            1 | 2 => Some("region_us_east_1_primary"),
            3 | 4 => Some("region_eu_west_1_secondary"),
            _ => Some("short"),
        });
    }
    let block = codec
        .encode_arrow(&StringArray::from(values.clone()))
        .unwrap();
    assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);

    let dict_array = block
        .to_dictionary_string_array()
        .unwrap()
        .expect("WholeDictionary exports DictionaryArray");
    let dict_strings = dict_array.values().as_string::<i32>();
    let views = block.to_string_view_array().unwrap();
    let dict_bytes_len = {
        let (mut d, mut o) = (Vec::new(), Vec::new());
        block
            .as_page()
            .whole_dictionary()
            .unwrap()
            .materialize_dict(&mut d, &mut o);
        d.len()
    };
    assert_eq!(views.data_buffers()[0].len(), dict_bytes_len);
    for (row_index, &expected) in values.iter().enumerate() {
        assert_eq!(dict_array.is_valid(row_index), expected.is_some());
        if let Some(expected_string) = expected {
            let key = dict_array.keys().value(row_index) as usize;
            assert_eq!(dict_strings.value(key), expected_string);
        }
    }
    assert_string_views_match(&views, &values);

    let range_views = block.range_to_string_view_array(60..140).unwrap();
    assert_string_views_match(&range_views, &values[60..140]);

    let take_indices = [199u32, 0, 64, 65, 64];
    let take_expected: Vec<Option<&str>> = take_indices
        .iter()
        .map(|&index| values[index as usize])
        .collect();
    let take_views = block.take_to_string_view_array(&take_indices).unwrap();
    assert_string_views_match(&take_views, &take_expected);
}

/// Unaligned `range_to_string_view_array` across Constant/Sparse/Packed/tail mini-blocks and
/// non-UTF-8 `to_binary_view_array` on `WholeDictionary`.
#[test]
fn whole_dictionary_unaligned_range_views_match_across_mini_blocks() {
    let codec = FrseCodec::default();
    let mut vals: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
    vals.extend((0..64).map(|l| match l {
        5 => None,
        17 => Some("inline_val"),
        61 => Some("region_eu_west_1_secondary"),
        _ => Some("region_ap_south_1_tertiary"),
    }));
    let pool = [
        None,
        Some("short"),
        Some("region_us_east_1_primary"),
        Some("region_eu_west_1_secondary"),
        Some("region_ap_south_1_tertiary"),
        Some("inline_val"),
    ];
    vals.extend((0..72).map(|i| pool[i % pool.len()]));
    let block = codec
        .encode_arrow(&StringArray::from(vals.clone()))
        .unwrap();
    assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    for r in [0u32..0, 1..135, 63..129, 65..66, 64..128, 63..200, 191..200] {
        let views = block.range_to_string_view_array(r.clone()).unwrap();
        assert_string_views_match(&views, &vals[r.start as usize..r.end as usize]);
    }

    let bin_vals: Vec<Option<&[u8]>> = vals
        .iter()
        .enumerate()
        .map(|(i, o)| {
            o.map(|s| {
                if i % 13 == 0 {
                    &[0xFF, 0x00, 0xFE, 0x80][..]
                } else {
                    s.as_bytes()
                }
            })
        })
        .collect();
    let bin_block = codec
        .encode_arrow(&BinaryArray::from(bin_vals.clone()))
        .unwrap();
    assert_eq!(
        bin_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert!(
        bin_block
            .to_binary_view_array()
            .unwrap()
            .iter()
            .eq(bin_vals)
    );
}

/// Boundary transitions: empty arrays, all-NULL arrays, the 12-byte vs. 13-byte Arrow view
/// inline cutoff, `encode_arrow_with_options`, and out-of-bounds range/take errors on both
/// `WholeDictionary` and `Framed` layouts.
#[test]
fn empty_all_null_inline_cutoff_and_bounds_transitions() {
    let codec = FrseCodec::default();

    // Empty array (0 rows) and empty range/take.
    let empty = StringArray::from(Vec::<Option<&str>>::new());
    let empty_block = codec.encode_arrow(&empty).unwrap();
    assert_eq!(empty_block.to_string_array().unwrap().len(), 0);
    assert_eq!(empty_block.to_large_string_array().unwrap().len(), 0);
    assert_eq!(empty_block.to_binary_array().unwrap().len(), 0);
    assert_eq!(empty_block.to_large_binary_array().unwrap().len(), 0);
    assert_eq!(empty_block.to_binary_view_array().unwrap().len(), 0);
    let empty_views = empty_block.to_string_view_array().unwrap();
    assert_eq!(empty_views.len(), 0);
    assert!(empty_views.data_buffers().is_empty());
    assert_eq!(empty_block.range_to_string_array(0..0).unwrap().len(), 0);
    assert_eq!(empty_block.take_to_string_view_array(&[]).unwrap().len(), 0);

    // All-NULL array and 12-byte (inline) vs. 13-byte (buffer-backed) view cutoff.
    let all_null = StringArray::from(vec![Option::<&str>::None; 16]);
    let null_block = codec.encode_arrow(&all_null).unwrap();
    assert_eq!(null_block.to_string_array().unwrap(), all_null);
    assert!(
        null_block
            .to_string_view_array()
            .unwrap()
            .data_buffers()
            .is_empty()
    );

    let cutoff_values = [Some("123456789012"), Some("1234567890123")];
    let cutoff_block = codec
        .encode_arrow(&StringArray::from(cutoff_values.to_vec()))
        .unwrap();
    let cutoff_views = cutoff_block.to_string_view_array().unwrap();
    assert_string_views_match(&cutoff_views, &cutoff_values);
    assert_eq!(cutoff_views.data_buffers().len(), 1);
    assert!(cutoff_block.to_dictionary_string_array().unwrap().is_none());

    // Out-of-bounds take on WholeDictionary and Framed blocks.
    let dict_vals: Vec<&str> = (0..64)
        .map(|i| {
            if i % 2 == 0 {
                "same_long_value_a"
            } else {
                "same_long_value_b"
            }
        })
        .collect();
    let dict_block = codec.encode_arrow(&StringArray::from(dict_vals)).unwrap();
    assert_eq!(
        dict_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    let err = dict_block
        .take_to_string_view_array(&[64])
        .expect_err("index at row_count must be rejected");
    assert!(matches!(
        err,
        FrseArrowError::Codec(FrseError::IdOutOfBounds { id: 64 })
    ));
}

/// Non-UTF-8 bytes decoded into a `Utf8` array are Arrow's rejection, not an encoder-input
/// error: every string conversion hands back Arrow's own error as the source (P1.20).
#[test]
fn non_utf8_string_decode_reports_the_arrow_error_as_its_source() {
    let invalid: &[u8] = &[0xFF, 0xFE, 0x00, 0x80];
    let values: Vec<Option<&[u8]>> = (0..200usize)
        .map(|row_index| match row_index % 3 {
            0 => Some(invalid),
            1 => None,
            _ => Some(b"valid_ascii_and_more_than_12_bytes".as_slice()),
        })
        .collect();
    let codec = FrseCodec::default();
    let whole_dictionary_block = codec.encode_arrow(&BinaryArray::from(values)).unwrap();
    assert_eq!(
        whole_dictionary_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    let framed_block = codec
        .encode_arrow(&BinaryArray::from(vec![Some(invalid), None]))
        .unwrap();
    assert_ne!(
        framed_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );

    for block in [&whole_dictionary_block, &framed_block] {
        let results = [
            block.to_string_array().map(|_| ()),
            block.to_large_string_array().map(|_| ()),
            block.to_string_view_array().map(|_| ()),
            block.range_to_string_array(0..2).map(|_| ()),
            block.range_to_string_view_array(0..2).map(|_| ()),
            block.take_to_string_array(&[0]).map(|_| ()),
            block.take_to_string_view_array(&[0]).map(|_| ()),
        ];
        for result in results {
            let err = result.expect_err("non-UTF-8 bytes cannot form a Utf8 array");
            assert!(matches!(
                err,
                FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_))
            ));
            let source = std::error::Error::source(&err).expect("Arrow error is the source");
            assert!(source.is::<ArrowError>());
        }
    }
    let err = whole_dictionary_block
        .to_dictionary_string_array()
        .expect_err("non-UTF-8 dictionary values cannot form a Utf8 array");
    assert!(matches!(err, FrseArrowError::Arrow(_)));
}

/// All-inline (`<= 12B`) `WholeDictionary` and `Framed` views retain zero data buffers.
#[test]
fn all_inline_views_retain_no_data_buffers() {
    let codec = FrseCodec::default();
    let dict_vals: Vec<Option<&str>> = (0..256)
        .map(|i| {
            [
                None,
                Some(""),
                Some("abc"),
                Some("123456789012"),
                Some("short_val"),
            ][i % 5]
        })
        .collect();
    let dict_b = codec
        .encode_arrow(&StringArray::from(dict_vals.clone()))
        .unwrap();
    assert_eq!(dict_b.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let framed_owned: Vec<Option<String>> = (0..64)
        .map(|i| (i % 9 != 0).then(|| format!("row_{i:08}")))
        .collect();
    let framed_vals: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
    let framed_b = codec
        .encode_arrow(&StringArray::from(framed_owned.clone()))
        .unwrap();
    assert_ne!(
        framed_b.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    for (b, exp) in [(&dict_b, &dict_vals), (&framed_b, &framed_vals)] {
        let full = b.to_string_view_array().unwrap();
        assert_string_views_match(&full, exp);
        assert!(full.data_buffers().is_empty());
        assert!(b.to_binary_view_array().unwrap().data_buffers().is_empty());
        let rng = b.range_to_string_view_array(5..25).unwrap();
        assert_string_views_match(&rng, &exp[5..25]);
        assert!(rng.data_buffers().is_empty());
        let tk = b.take_to_string_view_array(&[0, 3, 12, 24, 3]).unwrap();
        assert_string_views_match(&tk, &[exp[0], exp[3], exp[12], exp[24], exp[3]]);
        assert!(tk.data_buffers().is_empty());
        assert!(
            b.range_to_string_view_array(10..10)
                .unwrap()
                .data_buffers()
                .is_empty()
        );
        assert!(
            b.take_to_string_view_array(&[])
                .unwrap()
                .data_buffers()
                .is_empty()
        );
    }
}

fn assert_empty_selection_has_no_buffers(blk: &FrseBuf<Vec<u8>>) {
    assert!(
        blk.range_to_string_view_array(5..5)
            .unwrap()
            .data_buffers()
            .is_empty()
    );
    assert!(
        blk.take_to_string_view_array(&[])
            .unwrap()
            .data_buffers()
            .is_empty()
    );
    let oob = blk.as_page().row_count();
    assert!(matches!(
        blk.take_to_string_view_array(&[0, oob]),
        Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == oob
    ));
}

/// Small `range` and `take` selections on a large `WholeDictionary` compact referenced bytes
/// (or retain zero buffers when all selected rows fit inline) and check bounds.
#[test]
fn small_whole_dictionary_range_and_take_compact_buffers() {
    let codec = FrseCodec::default();
    let big_owned: Vec<Option<String>> = (0..512)
        .map(|i| match i {
            2 => None,
            3 | 4 => Some("tiny_inline".into()),
            _ => Some(format!(
                "https://storage.example.org/warehouse/tenant_{:03}/payload_{:03}",
                i % 64,
                i % 64
            )),
        })
        .collect();
    let big_exp: Vec<Option<&str>> = big_owned.iter().map(Option::as_deref).collect();
    let big_b = codec
        .encode_arrow(&StringArray::from(big_exp.clone()))
        .unwrap();
    assert_eq!(big_b.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let full_dict_bytes = {
        let (mut d, mut o) = (Vec::new(), Vec::new());
        big_b
            .as_page()
            .whole_dictionary()
            .unwrap()
            .materialize_dict(&mut d, &mut o);
        d.len()
    };

    let sr = big_b.range_to_string_view_array(0..6).unwrap();
    assert_string_views_match(&sr, &big_exp[0..6]);
    assert!(sr.data_buffers().len() == 1 && sr.data_buffers()[0].len() < full_dict_bytes);
    assert!(
        big_b
            .range_to_string_view_array(3..5)
            .unwrap()
            .data_buffers()
            .is_empty()
    );

    let st = big_b
        .take_to_string_view_array(&[10, 2, 3, 10, 63])
        .unwrap();
    assert_string_views_match(
        &st,
        &[
            big_exp[10],
            big_exp[2],
            big_exp[3],
            big_exp[10],
            big_exp[63],
        ],
    );
    assert!(st.data_buffers().len() == 1 && st.data_buffers()[0].len() < full_dict_bytes);
    assert!(
        big_b
            .take_to_string_view_array(&[3, 4])
            .unwrap()
            .data_buffers()
            .is_empty()
    );
    assert_empty_selection_has_no_buffers(&big_b);
}

/// Non-nullable `WholeDictionary` and `Framed` range/take preserve `nulls() == None` & bounds.
#[test]
fn non_nullable_range_and_take_skip_validity_and_preserve_bounds_checks() {
    let codec = FrseCodec::default();
    let nn_dict: Vec<String> = (0..128)
        .map(|i| format!("category_value_{:02}_long_enough", i % 4))
        .collect();
    let nn_framed: Vec<String> = (0..128)
        .map(|i| format!("https://example.org/item/{i:04}/payload_bytes"))
        .collect();
    for (owned, expect_dict) in [(&nn_dict, true), (&nn_framed, false)] {
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        let blk = codec
            .encode_arrow(&StringArray::from(refs.clone()))
            .unwrap();
        assert_eq!(
            blk.as_page().anchor_mode() == AnchorMode::WholeDictionary,
            expect_dict
        );
        assert!(!blk.as_page().has_nulls());
        let n = blk.as_page().row_count();
        let rs = blk.range_to_string_array(10..42).unwrap();
        let rv = blk.range_to_string_view_array(10..42).unwrap();
        assert!(rs.nulls().is_none() && rv.nulls().is_none());
        assert_eq!(rs, StringArray::from(refs[10..42].to_vec()));
        let ids = [n - 1, 0, 17, 63, 17, 120];
        let ts = blk.take_to_string_array(&ids).unwrap();
        let tv = blk.take_to_string_view_array(&ids).unwrap();
        assert!(ts.nulls().is_none() && tv.nulls().is_none());
        assert_eq!(
            ts,
            StringArray::from(ids.iter().map(|&i| refs[i as usize]).collect::<Vec<_>>())
        );
        assert!(matches!(
            blk.range_to_string_array(0..n + 1),
            Err(FrseArrowError::Codec(FrseError::RangeOutOfBounds { .. }))
        ));
        assert!(matches!(
            blk.range_to_string_view_array(Range { start: 10, end: 5 }),
            Err(FrseArrowError::Codec(FrseError::RangeOutOfBounds { .. }))
        ));
        assert!(matches!(
            blk.take_to_string_array(&[0, n]),
            Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == n
        ));
    }
}

fn assert_all_string_decoders_reject_invalid_utf8(b: &FrseBuf<Vec<u8>>) {
    for r in [
        b.to_string_array().map(|_| ()),
        b.to_large_string_array().map(|_| ()),
        b.to_string_view_array().map(|_| ()),
        b.range_to_string_array(0..2).map(|_| ()),
        b.range_to_string_view_array(0..2).map(|_| ()),
        b.take_to_string_array(&[0, 1]).map(|_| ()),
        b.take_to_string_view_array(&[0, 1]).map(|_| ()),
        b.mask_to_string_array(&[0b11, 0]).map(|_| ()),
        b.mask_to_string_view_array(&[0b11, 0]).map(|_| ()),
    ] {
        assert!(matches!(
            r,
            Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
        ));
    }
}

/// Single-pass UTF-8 validation accepts multibyte UTF-8 and rejects invalid UTF-8 and split
/// multibyte codepoints across `WholeDictionary` (full & compacted) and `Framed` blocks.
#[test]
fn string_view_utf8_accepts_multibyte_and_rejects_split_codepoints() {
    let codec = FrseCodec::default();
    let pool = [
        Some("café"),
        Some("🦀rust"),
        Some("héllo_wörld_🦀_payload"),
        Some("日本語テキスト_payload"),
        None,
        Some("résumé_out_of_line_a"),
        Some("naïve_out_of_line_b"),
        Some("über_out_of_line_c"),
    ];
    let dict_vals: Vec<Option<&str>> = (0..128).map(|i| pool[i % 8]).collect();
    let framed_owned: Vec<Option<String>> = (0..16)
        .map(|i| (i % 5 != 0).then(|| format!("café_🦀_row_{i:04}_payload")))
        .collect();
    let framed_vals: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
    for (vals, is_dict) in [(&dict_vals, true), (&framed_vals, false)] {
        let b = codec
            .encode_arrow(&StringArray::from(vals.clone()))
            .unwrap();
        assert_eq!(
            b.as_page().anchor_mode() == AnchorMode::WholeDictionary,
            is_dict
        );
        assert_string_views_match(&b.to_string_view_array().unwrap(), vals);
        assert_string_views_match(&b.range_to_string_view_array(0..3).unwrap(), &vals[0..3]);
        assert_string_views_match(
            &b.take_to_string_view_array(&[0, 2, 4]).unwrap(),
            &[vals[0], vals[2], vals[4]],
        );
    }
    // `[0xC3], [0xA9]` concatenates to valid UTF-8 ("é"), so only `is_char_boundary` rejects it.
    let split_framed = codec
        .encode_arrow(&BinaryArray::from(vec![
            Some(&[0xC3u8][..]),
            Some(&[0xA9][..]),
        ]))
        .unwrap();
    let split_dict_rows: Vec<&[u8]> = (0..128)
        .map(|i| match i % 8 {
            0 => &[0xC3u8][..],
            1 => &[0xA9u8][..],
            2 => &[0xFFu8][..],
            k => pool[k].unwrap_or("valid_fallback_payload").as_bytes(),
        })
        .collect();
    let split_dict = codec
        .encode_arrow(&BinaryArray::from(split_dict_rows))
        .unwrap();
    assert_ne!(
        split_framed.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert_eq!(
        split_dict.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    for b in [&split_framed, &split_dict] {
        assert_all_string_decoders_reject_invalid_utf8(b);
    }
}

/// Out-of-line (`> 12B`) split codepoints across compacted `WholeDictionary` entries are
/// rejected even when their concatenation would form valid UTF-8.
#[test]
fn compacted_whole_dictionary_rejects_out_of_line_split_codepoints() {
    let codec = FrseCodec::default();
    let mut ool_a = b"prefix_123456".to_vec();
    ool_a.push(0xC3);
    let mut ool_b = vec![0xA9];
    ool_b.extend_from_slice(b"_suffix_123456");
    let ool_rows: Vec<&[u8]> = (0..128)
        .map(|i| match i % 16 {
            0 => ool_a.as_slice(),
            1 => ool_b.as_slice(),
            k => [
                b"valid_out_of_line_entry_0".as_slice(),
                b"valid_out_of_line_entry_1".as_slice(),
                b"valid_out_of_line_entry_2".as_slice(),
                b"valid_out_of_line_entry_3".as_slice(),
            ][k % 4],
        })
        .collect();
    let ool_dict = codec.encode_arrow(&BinaryArray::from(ool_rows)).unwrap();
    assert_eq!(
        ool_dict.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert!(matches!(
        ool_dict.take_to_string_view_array(&[0, 1]),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    assert!(matches!(
        ool_dict.mask_to_string_view_array(&[0b11, 0]),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
}

fn verify_zero_payload_block(codec: &FrseCodec, arr: &StringArray, label: &str) {
    let encoded = codec.encode_arrow(arr).unwrap();
    assert_eq!(
        encoded.as_page().anchor_mode(),
        AnchorMode::Direct,
        "{label}"
    );
    assert_eq!(
        encoded.as_page().residual_mode(),
        frse::ResidualMode::Empty,
        "{label}"
    );
    let block = FrsePage::open(encoded.as_bytes(), &frse::DecodeOptions::new()).unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::Direct, "{label}");
    assert_eq!(block.total_raw_bytes(), 0, "{label}");

    assert_eq!(block.to_string_array().unwrap(), *arr, "{label}");
    let expected: Vec<Option<&str>> = arr.iter().collect();
    let sv = block.to_string_view_array().unwrap();
    assert!(sv.data_buffers().is_empty(), "{label}");
    assert_string_views_match(&sv, &expected);

    let bv = block.to_binary_view_array().unwrap();
    assert!(bv.data_buffers().is_empty(), "{label}");
    assert_eq!(bv.len(), arr.len(), "{label}");

    let rv = block.range_to_string_view_array(10..70).unwrap();
    assert!(rv.data_buffers().is_empty(), "{label}");
    assert_string_views_match(&rv, &expected[10..70]);

    let tv = block.take_to_string_view_array(&[0, 1, 63, 255]).unwrap();
    assert!(tv.data_buffers().is_empty(), "{label}");
    assert_string_views_match(
        &tv,
        &[expected[0], expected[1], expected[63], expected[255]],
    );

    let mask = [0b1010_0101u64, 0, u64::MAX, 1];
    let mv = block.mask_to_string_view_array(&mask).unwrap();
    assert!(mv.data_buffers().is_empty(), "{label}");
    let ms = block.mask_to_string_array(&mask).unwrap();
    let mask_expected: Vec<Option<&str>> = ms.iter().collect();
    assert_string_views_match(&mv, &mask_expected);
}

/// All-NULL and all-empty blocks encode as `Direct/Empty` (never `WholeDictionary`), roundtrip
/// through the wire format, and take zero-payload fast paths in `frse-arrow`.
#[test]
fn zero_payload_all_null_and_all_empty_direct_empty_roundtrip() {
    let codec = FrseCodec::default();
    let all_null = StringArray::from(vec![Option::<&str>::None; 256]);
    let all_empty = StringArray::from(vec![Some(""); 256]);
    let mixed_empty: Vec<Option<&str>> = (0..256).map(|i| (i % 3 != 0).then_some("")).collect();
    let mixed_arr = StringArray::from(mixed_empty);

    verify_zero_payload_block(&codec, &all_null, "all_null");
    verify_zero_payload_block(&codec, &all_empty, "all_empty");
    verify_zero_payload_block(&codec, &mixed_arr, "mixed_null_empty");
}

fn verify_mask_parity_on_block(block: &FrseBuf<Vec<u8>>, expected: &[Option<&str>], mask: &[u64]) {
    let mut indices = Vec::new();
    for row in 0..expected.len() {
        if (mask[row / 64] >> (row % 64)) & 1 != 0 {
            indices.push(u32::try_from(row).unwrap());
        }
    }
    let expected_sel: Vec<Option<&str>> = indices.iter().map(|&i| expected[i as usize]).collect();

    let take_sa = block.take_to_string_array(&indices).unwrap();
    let mask_sa = block.mask_to_string_array(mask).unwrap();
    assert_eq!(mask_sa, take_sa);

    let mask_sv = block.mask_to_string_view_array(mask).unwrap();
    assert_string_views_match(&mask_sv, &expected_sel);

    let expected_bytes: Vec<Option<&[u8]>> = expected_sel
        .iter()
        .map(|opt| opt.map(str::as_bytes))
        .collect();
    assert!(
        block
            .mask_to_binary_array(mask)
            .unwrap()
            .iter()
            .eq(expected_bytes.iter().copied())
    );
    assert!(
        block
            .mask_to_binary_view_array(mask)
            .unwrap()
            .iter()
            .eq(expected_bytes.iter().copied())
    );
}

/// `mask_to_binary_array`, `mask_to_string_array`, `mask_to_binary_view_array`, and
/// `mask_to_string_view_array` match `take_to_*` across `WholeDictionary` and `Framed`
/// blocks (sparse, dense, empty, full, trailing bits, nulls, empty strings, multibyte UTF-8).
#[test]
fn mask_to_arrays_match_take_across_whole_dictionary_and_framed() {
    let codec = FrseCodec::default();
    let row_count = 197usize; // Non-multiple of 64 to exercise tail masking.
    let dict_owned: Vec<Option<String>> = (0..row_count)
        .map(|i| match i % 11 {
            0 => None,
            1 => Some(String::new()),
            2 => Some("café".to_string()),
            3 => Some("123456789012".to_string()),
            _ => Some(format!("héllo_🦀_tenant_{:02}_out_of_line_payload", i % 19)),
        })
        .collect();
    let framed_owned: Vec<Option<String>> = (0..row_count)
        .map(|i| match i % 9 {
            0 => None,
            1 => Some(String::new()),
            2 => Some("🦀hi".to_string()),
            _ => Some(format!(
                "https://example.org/日本語/row_{i:04}/payload_café"
            )),
        })
        .collect();

    let dict_refs: Vec<Option<&str>> = dict_owned.iter().map(Option::as_deref).collect();
    let framed_refs: Vec<Option<&str>> = framed_owned.iter().map(Option::as_deref).collect();
    let dict_block = codec
        .encode_arrow(&StringArray::from(dict_refs.clone()))
        .unwrap();
    let framed_block = codec
        .encode_arrow(&StringArray::from(framed_refs.clone()))
        .unwrap();
    assert_eq!(
        dict_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    assert_ne!(
        framed_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );

    // 4 words cover 197 rows (last word has 5 valid bits + 59 ignored tail bits).
    let masks: Vec<Vec<u64>> = vec![
        vec![0, 0, 0, 0],
        vec![u64::MAX, u64::MAX, u64::MAX, u64::MAX],
        vec![0b1, 0, 0, 1u64 << 4 | (1u64 << 63)],
        vec![0x0001_0001_0001_0001, 0x0101_0000_0000_0000, 0, 31],
        vec![
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            u64::MAX,
            0b10101,
        ],
        vec![0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xDEAD_BEEF],
    ];

    for (block, expected) in [(&dict_block, &dict_refs), (&framed_block, &framed_refs)] {
        for short_res in [
            block.mask_to_binary_array(&[0, 0, 0]).map(|_| ()),
            block.mask_to_string_array(&[0, 0, 0]).map(|_| ()),
            block.mask_to_binary_view_array(&[0, 0, 0]).map(|_| ()),
            block.mask_to_string_view_array(&[0, 0, 0]).map(|_| ()),
        ] {
            assert!(matches!(
                short_res,
                Err(FrseArrowError::Codec(FrseError::BufferTooSmall {
                    required: 4
                }))
            ));
        }
        for mask in &masks {
            verify_mask_parity_on_block(block, expected, mask);
        }
    }
}

/// `FrseEncoderArrowExt` + `FrsePageArrowExt` round-trips across `StringArray`,
/// `LargeStringArray`, `StringViewArray`, `BinaryArray`, `LargeBinaryArray`,
/// `BinaryViewArray`, `DictionaryArray` (string & binary), range/take/mask, and NULLs
/// (both partial NULLs and all-NULL).
#[test]
#[allow(
    clippy::cognitive_complexity,
    clippy::too_many_lines,
    reason = "end-to-end Arrow roundtrip test covering all page array targets"
)]
fn encoder_arrow_and_page_arrow_ext_roundtrip() {
    let mut encoder = FrseEncoder::new();

    // 1. Framed nullable StringArray (sliced with unaligned NullBuffer bit offset) +
    //    StringViewArray roundtrip, plus range / take / mask.
    let base_values = sample_nullable_strings();
    let full_strings = StringArray::from(base_values.clone());
    let sliced_strings = full_strings.slice(5, 100);
    let expected: Vec<Option<&str>> = base_values[5..105].iter().map(Option::as_deref).collect();

    let est = encoder.estimate_arrow(&sliced_strings).unwrap();
    assert!(est.estimated_bytes() >= 80);

    let buf = encoder.encode_arrow(&sliced_strings).unwrap();
    let mut reused_wire = Vec::with_capacity(4096);
    let cap_before = reused_wire.capacity();
    let into_page = encoder
        .encode_arrow_into(&sliced_strings, &mut reused_wire)
        .unwrap();
    assert_eq!(into_page.wire_bytes(), buf.as_bytes());
    assert!(reused_wire.capacity() >= cap_before);
    let page = FrsePage::open(buf.as_bytes(), &frse::DecodeOptions::new()).unwrap();

    // Verify both FrseBuf forwarding and FrsePage direct methods.
    assert!(
        FrsePageArrowExt::to_string_array(&buf)
            .unwrap()
            .iter()
            .eq(expected.iter().copied())
    );
    assert!(
        page.to_large_string_array()
            .unwrap()
            .iter()
            .eq(expected.iter().copied())
    );
    assert_string_views_match(&page.to_string_view_array().unwrap(), &expected);
    assert!(page.to_dictionary_string_array().unwrap().is_none());
    assert!(page.to_dictionary_binary_array().unwrap().is_none());

    // StringViewArray encode_arrow matches StringArray bit-for-bit.
    let full_views = StringViewArray::from(base_values.clone());
    let sliced_views = full_views.slice(5, 100);
    let views_buf = encoder.encode_arrow(&sliced_views).unwrap();
    assert_eq!(views_buf.as_bytes(), buf.as_bytes());

    // Range, take, and mask on FrsePage.
    let range_expected = &expected[7..53];
    assert!(
        page.range_to_string_array(7..53)
            .unwrap()
            .iter()
            .eq(range_expected.iter().copied())
    );
    assert_string_views_match(
        &page.range_to_string_view_array(7..53).unwrap(),
        range_expected,
    );

    let take_indices = [99u32, 0, 2, 7, 2, 50];
    let take_expected: Vec<Option<&str>> = take_indices
        .iter()
        .map(|&idx| expected[idx as usize])
        .collect();
    assert!(
        page.take_to_string_array(&take_indices)
            .unwrap()
            .iter()
            .eq(take_expected.iter().copied())
    );
    assert_string_views_match(
        &page.take_to_string_view_array(&take_indices).unwrap(),
        &take_expected,
    );

    let mask = [0x5555_5555_5555_5555u64, 0x0000_000F_FFFF_FFFFu64];
    let mask_sa = page.mask_to_string_array(&mask).unwrap();
    let mask_sv = page.mask_to_string_view_array(&mask).unwrap();
    let mask_expected: Vec<Option<&str>> = mask_sa.iter().collect();
    assert_string_views_match(&mask_sv, &mask_expected);

    // 2. BinaryArray / LargeBinaryArray / BinaryViewArray with non-UTF-8 bytes & NULLs.
    let binary_values: Vec<Option<&[u8]>> = vec![
        Some(&[0xFF, 0xFE, 0x00, 0x80]),
        None,
        Some(b"valid_ascii_and_more_than_12_bytes"),
        Some(b""),
    ];
    let binary_input = BinaryArray::from(binary_values.clone());
    let bin_buf = encoder.encode_arrow(&binary_input).unwrap();
    let bin_page = FrsePage::open_trusted(bin_buf.as_bytes()).unwrap();
    assert_eq!(bin_page.to_binary_array().unwrap(), binary_input);
    assert_eq!(
        bin_page.to_large_binary_array().unwrap(),
        LargeBinaryArray::from(binary_values.clone())
    );
    assert!(
        bin_page
            .to_binary_view_array()
            .unwrap()
            .iter()
            .eq(binary_values.iter().copied())
    );
    assert!(matches!(
        bin_page.to_string_array(),
        Err(FrseArrowError::Arrow(_))
    ));
    assert!(matches!(
        bin_page.to_string_view_array(),
        Err(FrseArrowError::Arrow(_))
    ));

    // 3. WholeDictionary: to_dictionary_string_array, to_dictionary_binary_array, views, mask.
    let mut dict_vals: Vec<Option<&str>> = vec![Some("region_us_east_1_primary"); 64];
    for row_index in 0..136usize {
        dict_vals.push(match row_index % 10 {
            0 => None,
            1 | 2 => Some("region_us_east_1_primary"),
            3 | 4 => Some("region_eu_west_1_secondary"),
            _ => Some("short"),
        });
    }
    let dict_buf = encoder
        .encode_arrow(&StringArray::from(dict_vals.clone()))
        .unwrap();
    let dict_page = dict_buf.as_page();
    assert_eq!(dict_page.anchor_mode(), AnchorMode::WholeDictionary);

    let dict_str = dict_page
        .to_dictionary_string_array()
        .unwrap()
        .expect("WholeDictionary exports string DictionaryArray");
    let dict_str_values = dict_str.values().as_string::<i32>();
    for (row_index, &exp) in dict_vals.iter().enumerate() {
        assert_eq!(dict_str.is_valid(row_index), exp.is_some());
        if let Some(s) = exp {
            assert_eq!(
                dict_str_values.value(dict_str.keys().value(row_index) as usize),
                s
            );
        }
    }

    let dict_bin = dict_page
        .to_dictionary_binary_array()
        .unwrap()
        .expect("WholeDictionary exports binary DictionaryArray");
    let dict_bin_values = dict_bin.values().as_binary::<i32>();
    for (row_index, &exp) in dict_vals.iter().enumerate() {
        assert_eq!(dict_bin.is_valid(row_index), exp.is_some());
        if let Some(s) = exp {
            assert_eq!(
                dict_bin_values.value(dict_bin.keys().value(row_index) as usize),
                s.as_bytes()
            );
        }
    }

    assert_string_views_match(&dict_page.to_string_view_array().unwrap(), &dict_vals);
    assert_string_views_match(
        &dict_page.range_to_string_view_array(60..140).unwrap(),
        &dict_vals[60..140],
    );
    let dict_take = [199u32, 0, 64, 65, 64];
    let dict_take_exp: Vec<Option<&str>> =
        dict_take.iter().map(|&i| dict_vals[i as usize]).collect();
    assert_string_views_match(
        &dict_page.take_to_string_view_array(&dict_take).unwrap(),
        &dict_take_exp,
    );
    let dict_mask = [0b10101u64, u64::MAX, 0b11, 0b1];
    let dict_mask_sa = dict_page.mask_to_string_array(&dict_mask).unwrap();
    let dict_mask_sv = dict_page.mask_to_string_view_array(&dict_mask).unwrap();
    let dict_mask_exp: Vec<Option<&str>> = dict_mask_sa.iter().collect();
    assert_string_views_match(&dict_mask_sv, &dict_mask_exp);

    // 4. All-NULL and empty pages preserve exact null buffers and zero data buffers.
    let all_null = StringArray::from(vec![Option::<&str>::None; 32]);
    let null_buf = encoder.encode_arrow(&all_null).unwrap();
    assert!(null_buf.as_page().all_null());
    assert_eq!(
        FrsePageArrowExt::to_string_array(&null_buf).unwrap(),
        all_null
    );
    let null_views = FrsePageArrowExt::to_string_view_array(&null_buf).unwrap();
    assert_eq!(null_views.len(), 32);
    assert_eq!(null_views.null_count(), 32);
    assert!(null_views.data_buffers().is_empty());

    let empty = StringArray::from(Vec::<Option<&str>>::new());
    let empty_buf = encoder.encode_arrow(&empty).unwrap();
    assert_eq!(
        FrsePageArrowExt::to_string_array(&empty_buf).unwrap().len(),
        0
    );
    assert!(
        FrsePageArrowExt::to_string_view_array(&empty_buf)
            .unwrap()
            .data_buffers()
            .is_empty()
    );
}

#[test]
fn single_pass_string_views_reject_invalid_and_split_utf8() {
    let codec = FrseCodec::default();

    // Inline-only (all rows <= 12B) invalid UTF-8 and split multi-byte UTF-8 across row boundaries.
    let inline_split: &[&[u8]] = &[b"ok", &[0xC2], &[0xA9], b"tail"];
    let buf_inline = codec.encode(inline_split).unwrap();
    assert!(matches!(
        buf_inline.to_string_view_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    assert!(matches!(
        buf_inline.range_to_string_view_array(1..3),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    // BinaryView still succeeds on the exact same page.
    let bv_inline = buf_inline.to_binary_view_array().unwrap();
    assert_eq!(bv_inline.value(1), &[0xC2]);
    assert_eq!(bv_inline.value(2), &[0xA9]);

    // Outlined (has > 12B row) where concatenated bytes are valid UTF-8 ("©" = 0xC2 0xA9)
    // but split across a row boundary.
    let outlined_split: &[&[u8]] = &[
        b"long-valid-ascii-row-to-force-outlined-buffer",
        &[0xC2],
        &[0xA9],
        b"another-valid-ascii-row-exceeding-12-bytes",
    ];
    let buf_outlined = codec.encode(outlined_split).unwrap();
    assert!(matches!(
        buf_outlined.to_string_view_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    assert!(matches!(
        buf_outlined.range_to_string_view_array(0..3),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    // Sub-range excluding the split boundary succeeds.
    let ok_sub = buf_outlined.range_to_string_view_array(0..1).unwrap();
    assert_eq!(
        ok_sub.value(0),
        "long-valid-ascii-row-to-force-outlined-buffer"
    );
}

fn wire_section_span(wire: &[u8], slot: u8) -> Option<(usize, usize)> {
    let mask = wire[5];
    if (mask & (1u8 << slot)) == 0 {
        return None;
    }
    let mut offset = 16 + 4 * (mask.count_ones() as usize);
    let mut entry_idx = 0usize;
    for s in 0u8..8 {
        if (mask & (1u8 << s)) == 0 {
            continue;
        }
        let pos = 16 + entry_idx * 4;
        let len = u32::from_le_bytes(wire[pos..pos + 4].try_into().unwrap()) as usize;
        if s == slot {
            return Some((offset, len));
        }
        offset += len;
        entry_idx += 1;
    }
    None
}

fn make_incompressible_ascii_rows(count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut state = seed;
    let mut next_byte = || -> u8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        b'!' + u8::try_from((state >> 33) % 90).unwrap()
    };
    (0..count)
        .map(|i| {
            let len = 14 + (i % 7);
            (0..len).map(|_| next_byte()).collect()
        })
        .collect()
}

/// Forged `open_trusted` `Direct + Raw` pages with mismatched `ROW_LENS` `group_cum` or
/// `total_raw_bytes` must return `Err(CorruptBlock)` on view decodes rather than producing an
/// invalid `StringViewArray`.
#[test]
fn open_trusted_corrupt_framed_views_rejected_without_invalid_utf8() {
    let codec = FrseCodec::default();
    let storage = make_incompressible_ascii_rows(66, 0xCAFE_BABE_1234_5678);
    let refs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let buf = codec.encode(&refs).unwrap();
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Direct);
    assert_eq!(page.residual_mode(), frse::ResidualMode::Raw);

    let (rl_off, _rl_len) = wire_section_span(buf.as_bytes(), 4).unwrap();
    assert_eq!(buf.as_bytes()[rl_off], 2, "ROW_LENS must use Indexed mode");

    // Corrupt group 1's cumulative offset in ROW_LENS (entry 1 at rl_off + 1 + 8 + 4) so
    // `offset_at(66) - offset_at(0)` disagrees with the sum of individual row lengths.
    let mut forged = buf.as_bytes().to_vec();
    let g1_cum_pos = rl_off + 1 + 8 + 4;
    let orig_cum = u32::from_le_bytes(forged[g1_cum_pos..g1_cum_pos + 4].try_into().unwrap());
    let new_cum = orig_cum + 4;
    forged[g1_cum_pos..g1_cum_pos + 4].copy_from_slice(&new_cum.to_le_bytes());

    let trusted = FrsePage::open_trusted(&forged).unwrap();
    assert!(matches!(
        trusted.to_string_view_array(),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    assert!(matches!(
        trusted.range_to_string_view_array(60..66),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));

    // Also deflate `header.total_raw_bytes` by 4 while leaving ROW_LENS intact.
    let mut forged_total = buf.as_bytes().to_vec();
    let orig_total = u32::from_le_bytes(forged_total[12..16].try_into().unwrap());
    forged_total[12..16].copy_from_slice(&(orig_total - 4).to_le_bytes());
    let trusted_total = FrsePage::open_trusted(&forged_total).unwrap();
    assert!(matches!(
        trusted_total.to_string_view_array(),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
}

/// `validate_utf8_views` locally rejects malformed view layouts (offset/buf_idx/prefix mismatch,
/// trailing data, non-zero inline padding, out-of-line view with `has_outlined == false`, and
/// split multi-byte UTF-8 boundaries) without relying on upstream decoder invariants.
#[test]
fn validate_utf8_views_locally_rejects_malformed_and_split_views() {
    use crate::decode::validate_utf8_views;

    let data = b"0123456789abcdef";
    let make_ool = |len: u32, prefix: [u8; 4], buf_idx: u32, offset: u32| -> u128 {
        let mut raw = [0u8; 16];
        raw[0..4].copy_from_slice(&len.to_le_bytes());
        raw[4..8].copy_from_slice(&prefix);
        raw[8..12].copy_from_slice(&buf_idx.to_le_bytes());
        raw[12..16].copy_from_slice(&offset.to_le_bytes());
        u128::from_le_bytes(raw)
    };

    let valid_ool = make_ool(16, *b"0123", 0, 0);
    assert!(validate_utf8_views(&[valid_ool], data, true).is_ok());

    // Out-of-line view when `has_outlined == false`.
    assert!(matches!(
        validate_utf8_views(&[valid_ool], &[], false),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    // Non-zero `buf_idx`.
    assert!(matches!(
        validate_utf8_views(&[make_ool(16, *b"0123", 1, 0)], data, true),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    // Wrong `offset != running_off`.
    assert!(matches!(
        validate_utf8_views(&[make_ool(13, *b"0123", 0, 1)], data, true),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    // Wrong 4-byte prefix.
    assert!(matches!(
        validate_utf8_views(&[make_ool(16, *b"XXXX", 0, 0)], data, true),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    // Trailing uncovered bytes (`running_off != data.len()`).
    assert!(matches!(
        validate_utf8_views(&[make_ool(13, *b"0123", 0, 0)], data, true),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    // Inline view with non-zero trailing padding.
    let mut bad_inline = [0u8; 16];
    bad_inline[0..4].copy_from_slice(&2u32.to_le_bytes());
    bad_inline[4..6].copy_from_slice(b"ok");
    bad_inline[15] = 1;
    assert!(matches!(
        validate_utf8_views(&[u128::from_le_bytes(bad_inline)], &[], false),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    // Out-of-line view ending mid-UTF-8 codepoint (`"0123456789ab" + [0xC3] | [0xA9]`).
    let mut split_data = b"0123456789ab".to_vec();
    split_data.extend_from_slice(&[0xC3, 0xA9]);
    let v0 = make_ool(13, *b"0123", 0, 0);
    let mut v1_raw = [0u8; 16];
    v1_raw[0..4].copy_from_slice(&1u32.to_le_bytes());
    v1_raw[4] = 0xA9;
    assert!(matches!(
        validate_utf8_views(&[v0, u128::from_le_bytes(v1_raw)], &split_data, true),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
}

fn build_flat_whole_dict_66_entries(split_utf8_at_64: bool) -> FrseBuf<Vec<u8>> {
    // 66 distinct incompressible entries sorted lexicographically; repeated 12x -> WholeDictionary
    // with a flat Direct+Raw embedded DICT_PAGE whose ROW_LENS uses `Indexed` mode (`count > 64`).
    let mut dict: Vec<Vec<u8>> = make_incompressible_ascii_rows(66, 0x1357_2468_ABCD_EF01);
    dict.sort();
    dict.dedup();
    assert_eq!(dict.len(), 66);
    if split_utf8_at_64 {
        // Make entry 63 end with 0xC3 and entry 64 start with 0xA9 (preserving sorted order),
        // so concatenated `dict_data` is valid UTF-8 ("é") while the true boundary splits it.
        dict[63].push(0xC3);
        let mut e64 = vec![0xA9];
        e64.extend_from_slice(&dict[64]);
        dict[64] = e64;
        dict[65] = "é_valid_utf8_entry_65_tail".as_bytes().to_vec();
    } else {
        // All entries valid UTF-8, with entry 64 starting with multi-byte `"é"`.
        dict[64] = "é_valid_utf8_entry_64_tail".as_bytes().to_vec();
        dict[65] = "ê_valid_utf8_entry_65_tail".as_bytes().to_vec();
    }
    let mut rows: Vec<&[u8]> = Vec::with_capacity(66 * 12);
    for _ in 0..12 {
        for entry in &dict {
            rows.push(entry.as_slice());
        }
    }
    let buf = FrseCodec::default().encode(&rows).unwrap();
    let wd = buf.as_page().whole_dictionary().unwrap();
    assert!(wd.dictionary_data().is_some(), "DICT_PAGE must be flat");
    assert_eq!(wd.dictionary_count(), 66);
    buf
}

/// Forged `open_trusted` `WholeDictionary` pages whose flat `DICT_PAGE` `ROW_LENS` `group_cum`
/// disagrees with `copy_flat_dictionary_offsets` (either hiding a split UTF-8 boundary or
/// shifting sparse lookups mid-codepoint) must return `Err(...)` across every string decoder.
#[test]
fn open_trusted_corrupt_whole_dict_offsets_rejected_without_invalid_utf8() {
    // Case A: split UTF-8 between entry 63 (..0xC3) and entry 64 (0xA9..); forge `group_cum(1)`
    // by -1 so `dictionary_offset(64)` lands on a char boundary while `copy_flat_dictionary_offsets`
    // splits the codepoint.
    let split_buf = build_flat_whole_dict_66_entries(true);
    let (dict_off, dict_len) = wire_section_span(split_buf.as_bytes(), 1).unwrap();
    let (rl_rel, _) =
        wire_section_span(&split_buf.as_bytes()[dict_off..dict_off + dict_len], 4).unwrap();
    let g1_cum_pos = dict_off + rl_rel + 1 + 8 + 4;

    let mut forged_split = split_buf.as_bytes().to_vec();
    let orig_cum = u32::from_le_bytes(forged_split[g1_cum_pos..g1_cum_pos + 4].try_into().unwrap());
    forged_split[g1_cum_pos..g1_cum_pos + 4].copy_from_slice(&(orig_cum - 1).to_le_bytes());

    let p = FrsePage::open_trusted(&forged_split).unwrap();
    let mask_all = vec![u64::MAX; (p.row_count() as usize).div_ceil(64)];
    assert!(p.to_dictionary_string_array().is_err());
    assert!(p.to_string_view_array().is_err());
    assert!(p.to_string_array().is_err());
    assert!(p.to_large_string_array().is_err());
    assert!(p.range_to_string_array(0..p.row_count()).is_err());
    assert!(p.range_to_string_view_array(0..p.row_count()).is_err());
    assert!(p.take_to_string_array(&[63, 64]).is_err());
    assert!(p.take_to_string_view_array(&[63, 64]).is_err());
    assert!(p.mask_to_string_array(&mask_all).is_err());
    assert!(p.mask_to_string_view_array(&mask_all).is_err());

    // Case B: valid UTF-8 dictionary where `group_cum(1)` is forged by +1 (landing on 0xA9 inside
    // `"é"`), which would corrupt sparse `offset_and_len_at(64)` lookups in `take`/`range`.
    let valid_buf = build_flat_whole_dict_66_entries(false);
    let (vdict_off, vdict_len) = wire_section_span(valid_buf.as_bytes(), 1).unwrap();
    let (vrl_rel, _) =
        wire_section_span(&valid_buf.as_bytes()[vdict_off..vdict_off + vdict_len], 4).unwrap();
    let vg1_cum_pos = vdict_off + vrl_rel + 1 + 8 + 4;

    let mut forged_shift = valid_buf.as_bytes().to_vec();
    let v_orig = u32::from_le_bytes(
        forged_shift[vg1_cum_pos..vg1_cum_pos + 4]
            .try_into()
            .unwrap(),
    );
    forged_shift[vg1_cum_pos..vg1_cum_pos + 4].copy_from_slice(&(v_orig + 1).to_le_bytes());
    let p_shift = FrsePage::open_trusted(&forged_shift).unwrap();
    let take_many: Vec<u32> = std::iter::repeat_n(64u32, 120).collect();
    assert!(matches!(
        p_shift.to_string_array(),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    assert!(matches!(
        p_shift.take_to_string_array(&take_many),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    assert!(matches!(
        p_shift.range_to_string_array(0..p_shift.row_count()),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
}

/// Encoding a valid Arrow `StringViewArray` or `BinaryViewArray` whose `ScalarBuffer<u128>`
/// wraps a backing `Buffer` with trailing non-multiple-of-16 bytes must succeed without panicking.
#[test]
fn encode_arrow_byte_view_array_with_non_multiple_of_16_backing_buffer() {
    use arrow_buffer::ScalarBuffer;

    let codec = FrseCodec::default();
    let values = vec![
        Some("short"),
        None,
        Some("long_string_exceeding_12_byte_inline_limit"),
        Some(""),
    ];
    let base_sv = StringViewArray::from(values.clone());

    // Build a backing buffer with 7 trailing bytes past `views.len() * 16` via `ScalarBuffer::from`.
    let mut padded_bytes = base_sv.views().inner().as_slice().to_vec();
    padded_bytes.extend_from_slice(&[0xDE; 7]);
    let padded_views = ScalarBuffer::<u128>::from(Buffer::from_vec(padded_bytes));
    let sv = StringViewArray::try_new(
        padded_views,
        base_sv.data_buffers().to_vec(),
        base_sv.nulls().cloned(),
    )
    .unwrap();
    assert_eq!(sv.views().inner().len() % 16, 7);

    let encoded_sv = codec.encode_arrow(&sv).unwrap();
    assert_string_views_match(&encoded_sv.to_string_view_array().unwrap(), &values);

    // Also test a trailing non-multiple-of-16 backing buffer on BinaryViewArray.
    let base_bv = BinaryViewArray::from(vec![
        Some(&[0xFF, 0x00, 0xFE, 0x80][..]),
        None,
        Some(&b"binary_payload_longer_than_12_bytes"[..]),
    ]);
    let mut bv_bytes = base_bv.views().inner().as_slice().to_vec();
    bv_bytes.extend_from_slice(&[0xAB; 5]);
    let bv_views = ScalarBuffer::<u128>::from(Buffer::from_vec(bv_bytes));
    let bv = BinaryViewArray::try_new(
        bv_views,
        base_bv.data_buffers().to_vec(),
        base_bv.nulls().cloned(),
    )
    .unwrap();
    assert_eq!(bv.views().inner().len() % 16, 5);

    let encoded_bv = codec.encode_arrow(&bv).unwrap();
    let decoded_bv = encoded_bv.to_binary_view_array().unwrap();
    assert!(decoded_bv.iter().eq(bv.iter()));
}

/// Selecting a valid UTF-8 subset (`range`, `take`, `mask`) from a `WholeDictionary` page that
/// also contains a non-UTF-8 entry in another row — or decoding a `WholeDictionary` page whose
/// only non-UTF-8 dictionary entry is unreferenced — must succeed across both view and string
/// array decoders.
#[test]
fn whole_dictionary_valid_utf8_subset_views_and_unreferenced_non_utf8_dict_entry() {
    let codec = FrseCodec::default();
    let mut bin_rows: Vec<Option<&[u8]>> = Vec::with_capacity(151);
    for i in 0..150usize {
        bin_rows.push(match i % 3 {
            0 => Some(b"valid_out_of_line_entry_alpha"),
            1 => Some(b"valid_out_of_line_entry_beta!"),
            _ => Some(b"inline_ok"),
        });
    }
    bin_rows.push(Some(&[0xFF, 0xFE, 0x80, 0x01, 0x02, 0x03, 0x04, 0x05]));
    let block = codec.encode_arrow(&BinaryArray::from(bin_rows)).unwrap();
    assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    assert_eq!(
        block
            .as_page()
            .whole_dictionary()
            .unwrap()
            .dictionary_count(),
        4
    );

    // Full page still rejects because row 150 is non-UTF-8.
    assert!(matches!(
        block.to_string_view_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));

    // Large subset (`selected_len = 150 >= dict_count / 2`) falls back from whole-dict views to
    // compacted subset validation and succeeds.
    let expected_150: Vec<Option<&str>> = (0..150usize)
        .map(|i| match i % 3 {
            0 => Some("valid_out_of_line_entry_alpha"),
            1 => Some("valid_out_of_line_entry_beta!"),
            _ => Some("inline_ok"),
        })
        .collect();
    assert_string_views_match(
        &block.range_to_string_view_array(0..150).unwrap(),
        &expected_150,
    );
    let take_ids: Vec<u32> = (0..12u32).collect();
    assert_string_views_match(
        &block.take_to_string_view_array(&take_ids).unwrap(),
        &expected_150[..12],
    );
    // Mask selecting rows 0..150 (excluding row 150, bit 22 of word 2).
    let mask = [u64::MAX, u64::MAX, (1u64 << 22) - 1];
    assert_string_views_match(
        &block.mask_to_string_view_array(&mask).unwrap(),
        &expected_150,
    );
    assert!(
        block
            .range_to_string_array(0..150)
            .unwrap()
            .iter()
            .eq(expected_150.iter().copied())
    );
}

/// Decoding a canonical `WholeDictionary` page whose only non-UTF-8 dictionary entry is
/// unreferenced must succeed for `to_string_array`, `to_large_string_array`, and
/// `to_string_view_array`.
#[test]
fn whole_dictionary_unreferenced_non_utf8_dict_entry_succeeds_for_string_decoders() {
    let codec = FrseCodec::default();
    let mut bin_rows: Vec<Option<&[u8]>> = vec![Some(b"valid_out_of_line_entry_alpha"); 100];
    bin_rows.push(Some(b"valid_out_of_line_entry_beta!"));
    bin_rows.push(Some(&[0xFF, 0xFE, 0x80, 0x01, 0x02, 0x03]));
    let block = codec.encode_arrow(&BinaryArray::from(bin_rows)).unwrap();
    assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);

    let (dict_off, dict_len) = wire_section_span(block.as_bytes(), 1).unwrap();
    let dict_page_bytes = &block.as_bytes()[dict_off..dict_off + dict_len];
    let mut entry0 = Vec::new();
    block
        .as_page()
        .whole_dictionary()
        .unwrap()
        .dictionary_entry_into(0, &mut entry0)
        .unwrap();
    let entry0_str = std::str::from_utf8(&entry0).unwrap();
    let total_raw = u32::try_from(entry0.len() * 64).unwrap();
    // Canonical ALL_CONST | CONST_U16 MiniBlockIds: 1 group of 64 rows all using ID 0 (bw = 2).
    let ids_bytes = [2u8, 0x03, 0, 0, 0, 0];
    let mut canonical = Vec::new();
    canonical.extend_from_slice(b"FRSE");
    canonical.push(1);
    canonical.push((1 << 1) | (1 << 2));
    canonical.extend_from_slice(&1u16.to_le_bytes());
    canonical.extend_from_slice(&64u32.to_le_bytes());
    canonical.extend_from_slice(&total_raw.to_le_bytes());
    canonical.extend_from_slice(&u32::try_from(dict_page_bytes.len()).unwrap().to_le_bytes());
    canonical.extend_from_slice(&u32::try_from(ids_bytes.len()).unwrap().to_le_bytes());
    canonical.extend_from_slice(dict_page_bytes);
    canonical.extend_from_slice(&ids_bytes);

    let page = FrsePage::open(&canonical, &frse::DecodeOptions::new()).unwrap();
    let expected_64 = vec![Some(entry0_str); 64];
    assert!(
        page.to_string_array()
            .unwrap()
            .iter()
            .eq(expected_64.iter().copied())
    );
    assert!(
        page.to_large_string_array()
            .unwrap()
            .iter()
            .eq(expected_64.iter().copied())
    );
    assert_string_views_match(&page.to_string_view_array().unwrap(), &expected_64);
}

/// `take_to_string_view_array` validates all `indices` up front before materializing or
/// UTF-8-validating a `WholeDictionary`, returning `IdOutOfBounds` even when the dictionary
/// contains non-UTF-8 entries.
#[test]
fn take_to_string_view_array_validates_indices_before_dictionary_utf8() {
    let codec = FrseCodec::default();
    let mut bin_rows: Vec<Option<&[u8]>> = vec![Some(b"valid_out_of_line_entry_alpha"); 100];
    bin_rows.push(Some(b"valid_out_of_line_entry_beta!"));
    bin_rows.push(Some(&[0xFF, 0xFE, 0x80, 0x01, 0x02, 0x03]));
    let block = codec.encode_arrow(&BinaryArray::from(bin_rows)).unwrap();
    assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let row_count = block.as_page().row_count();

    // Non-compacted path (`indices.len() >= dict_count / 2`) with an out-of-bounds index.
    assert!(matches!(
        block.take_to_string_view_array(&[0, 1, 2, 3, 4, row_count]),
        Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == row_count
    ));
    // Compacted path where the first index is non-UTF-8 and the second is out of bounds.
    assert!(matches!(
        block.take_to_string_view_array(&[row_count - 1, row_count + 5]),
        Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == row_count + 5
    ));
}

/// Compressed `WholeDictionary` pages decode via `to_string_array` / `to_large_string_array` /
/// `to_binary_array` / `to_large_binary_array` for both ASCII and multibyte UTF-8, and clustered
/// `take_to_string_view_array` exercises `PageDictIdTake`'s 64-row mini-block cache across full
/// and partial tail groups.
#[test]
fn whole_dictionary_clustered_take_views_and_compressed_dict_strings() {
    let codec = FrseCodec::default();
    let row_count = 300usize; // 4 full 64-row groups + 44-row tail group.
    for is_multibyte in [false, true] {
        let owned: Vec<Option<String>> = (0..row_count)
            .map(|i| {
                if i % 17 == 0 {
                    None
                } else if is_multibyte {
                    Some(format!(
                        "https://example.org/日本語/partition_{:02}/café_tenant_{:02}_payload",
                        (i % 40) / 8,
                        i % 40
                    ))
                } else {
                    Some(format!(
                        "https://example.org/warehouse/partition_{:02}/tenant_{:02}_payload_value",
                        (i % 40) / 8,
                        i % 40
                    ))
                }
            })
            .collect();
        let refs: Vec<Option<&str>> = owned.iter().map(Option::as_deref).collect();
        let input = StringArray::from(refs.clone());
        let block = codec.encode_arrow(&input).unwrap();
        let wd = block
            .as_page()
            .whole_dictionary()
            .expect("repetitive URLs encode as WholeDictionary");
        assert!(
            wd.dictionary_data().is_none(),
            "sorted common-prefix URLs must use a compressed dictionary"
        );

        assert_eq!(block.to_string_array().unwrap(), input);
        assert_eq!(
            block.to_large_string_array().unwrap(),
            LargeStringArray::from(refs.clone())
        );
        let bin_refs: Vec<Option<&[u8]>> = refs.iter().map(|opt| opt.map(str::as_bytes)).collect();
        assert_eq!(
            block.to_binary_array().unwrap(),
            BinaryArray::from(bin_refs.clone())
        );
        assert_eq!(
            block.to_large_binary_array().unwrap(),
            LargeBinaryArray::from(bin_refs)
        );
        assert_string_views_match(&block.to_string_view_array().unwrap(), &refs);

        // Clustered indices hitting >8 rows in group 1 (64..128), >8 rows in the partial tail
        // group 4 (256..300), scattered singletons, and revisiting the cached group.
        let mut clustered: Vec<u32> = (64..80).collect();
        clustered.extend([3, 195, 299]);
        clustered.extend(256..272);
        clustered.extend([260, 298, 256]);
        let expected: Vec<Option<&str>> = clustered.iter().map(|&i| refs[i as usize]).collect();
        assert_string_views_match(
            &block.take_to_string_view_array(&clustered).unwrap(),
            &expected,
        );

        // Compacted path (`selected_len < dict_count / 2`) with a 12-row run in group 0.
        let compact_run: Vec<u32> = (0..12).collect();
        let compact_expected: Vec<Option<&str>> =
            compact_run.iter().map(|&i| refs[i as usize]).collect();
        assert_string_views_match(
            &block.take_to_string_view_array(&compact_run).unwrap(),
            &compact_expected,
        );
    }
}

/// Inline-only (`<= 12B`) `Framed` views roundtrip with zero data buffers for both pure-ASCII
/// (branchless OR-reduction fast path) and mixed ASCII + multibyte UTF-8.
#[test]
fn inline_only_framed_views_ascii_and_multibyte_roundtrip() {
    let codec = FrseCodec::default();
    let ascii_owned: Vec<Option<String>> = (0..96)
        .map(|i| (i % 11 != 0).then(|| format!("id_{i:06}")))
        .collect();
    let ascii_refs: Vec<Option<&str>> = ascii_owned.iter().map(Option::as_deref).collect();
    let ascii_block = codec
        .encode_arrow(&StringArray::from(ascii_refs.clone()))
        .unwrap();
    assert_ne!(
        ascii_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    let ascii_views = ascii_block.to_string_view_array().unwrap();
    assert!(ascii_views.data_buffers().is_empty());
    assert_string_views_match(&ascii_views, &ascii_refs);

    let utf8_owned: Vec<Option<String>> = (0..96)
        .map(|i| match i % 7 {
            0 => None,
            1 => Some(String::new()),
            2 => Some(format!("é_{i:04}")),
            3 => Some(format!("🦀_{i:04}")),
            _ => Some(format!("ok_{i:06}")),
        })
        .collect();
    let utf8_refs: Vec<Option<&str>> = utf8_owned.iter().map(Option::as_deref).collect();
    let utf8_block = codec
        .encode_arrow(&StringArray::from(utf8_refs.clone()))
        .unwrap();
    assert_ne!(
        utf8_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    let utf8_views = utf8_block.to_string_view_array().unwrap();
    assert!(utf8_views.data_buffers().is_empty());
    assert_string_views_match(&utf8_views, &utf8_refs);
    let utf8_range = utf8_block.range_to_string_view_array(10..60).unwrap();
    assert!(utf8_range.data_buffers().is_empty());
    assert_string_views_match(&utf8_range, &utf8_refs[10..60]);
}

#[test]
fn forged_open_trusted_all_ascii_flag_still_validates_utf8() {
    let codec = FrseCodec::default();
    let bad_rows: Vec<&[u8]> = (0..64)
        .map(|i| {
            if i == 17 {
                &b"bad_\xFF_utf8_payload_long_enough"[..]
            } else {
                &b"normal_ascii_payload_0123456789"[..]
            }
        })
        .collect();
    let buf = codec.encode(&bad_rows).unwrap();
    assert!(!buf.as_page().is_ascii());
    assert!(!buf.as_page().is_validated_ascii());

    // Forge FLAG_ALL_ASCII (bit 8 in header flags at bytes 6..8) and open via open_trusted.
    let mut forged = buf.as_bytes().to_vec();
    let flags = u16::from_le_bytes([forged[6], forged[7]]) | (1u16 << 8);
    forged[6..8].copy_from_slice(&flags.to_le_bytes());

    let trusted = FrsePage::open_trusted(&forged).unwrap();
    assert!(trusted.is_ascii());
    assert!(!trusted.is_validated_ascii());
    assert!(trusted.to_string_array().is_err());
    assert!(trusted.to_string_view_array().is_err());
    assert!(trusted.range_to_string_array(0..64).is_err());
    assert!(trusted.range_to_string_view_array(0..64).is_err());
    assert!(trusted.take_to_string_array(&[17]).is_err());
    assert!(trusted.take_to_string_view_array(&[17]).is_err());
}

/// Every inline ByteView length `0..=12` and out-of-line cutoff `13..=20` roundtrips cleanly both
/// in the middle of the buffer (16B padded load) and at the unpadded tail (`< 16 B` remaining).
#[test]
fn build_views_inline_lengths_0_to_12_middle_and_tail_roundtrip() {
    let codec = FrseCodec::default();
    let all_lengths: Vec<String> = (0..=20)
        .map(|len| {
            (0..len)
                .map(|j| char::from(b'a' + u8::try_from(j % 26).expect("fits")))
                .collect()
        })
        .collect();
    // Test each length as the final row in a block (exercising the unpadded tail path).
    for final_len in 0..=20 {
        let mut rows: Vec<&str> = all_lengths.iter().map(String::as_str).collect();
        rows.push(all_lengths[final_len].as_str());
        let arr = StringArray::from(rows.clone());
        let block = codec.encode_arrow(&arr).unwrap();
        let views = block.to_string_view_array().unwrap();
        let expected: Vec<Option<&str>> = rows.iter().map(|&s| Some(s)).collect();
        assert_string_views_match(&views, &expected);
        let bin_views = block.to_binary_view_array().unwrap();
        assert!(bin_views.iter().eq(rows.iter().map(|s| Some(s.as_bytes()))));
    }
}

/// `WholeDictionary` `mask_to_string_view_array` / `mask_to_binary_view_array` across high
/// selectivity (50%, 100%), compacted-unpacked-offsets (`dict_count / 32 <= sel < dict_count / 2`),
/// and ultra-low selectivity (`< dict_count / 32`), on both flat and compressed dictionaries.
#[test]
fn whole_dictionary_mask_views_across_selectivities_flat_and_compressed() {
    let codec = FrseCodec::default();
    // Flat dictionary: ~128 distinct short/medium entries across 2048 rows.
    let flat_owned: Vec<Option<String>> = (0..2048)
        .map(|i| match i % 29 {
            0 => None,
            1 => Some(String::new()),
            2 => Some(format!("in_{:02}", i % 16)),
            _ => Some(format!("flat_dict_entry_{:03}_suffix_payload", i % 128)),
        })
        .collect();
    // Compressed dictionary: ~256 distinct long structured entries across 4096 rows.
    let comp_owned: Vec<Option<String>> = (0..4096)
        .map(|i| match i % 31 {
            0 => None,
            1 => Some("short_val".to_string()),
            _ => Some(format!(
                "https://warehouse.example.org/region=us-east-1/tenant={:03}/partition={:03}/item=value",
                (i % 256) / 16,
                i % 256
            )),
        })
        .collect();

    for owned in [&flat_owned, &comp_owned] {
        let expected: Vec<Option<&str>> = owned.iter().map(Option::as_deref).collect();
        let block = codec
            .encode_arrow(&StringArray::from(expected.clone()))
            .unwrap();
        assert_eq!(block.as_page().anchor_mode(), AnchorMode::WholeDictionary);
        let row_count = owned.len();
        let words = row_count.div_ceil(64);

        // Selectivities: ultra-low (~2 rows), compacted-unpacked (~20 rows), 50%, 100%.
        let mut ultra_low = vec![0u64; words];
        ultra_low[0] = 0b101;
        let mut compacted_mid = vec![0u64; words];
        for r in (0..row_count).step_by(row_count / 24) {
            compacted_mid[r >> 6] |= 1u64 << (r & 63);
        }
        let half = vec![0x5555_5555_5555_5555u64; words];
        let full = vec![u64::MAX; words];

        for mask in [&ultra_low, &compacted_mid, &half, &full] {
            let masked_str = block.mask_to_string_array(mask).unwrap();
            let masked_exp: Vec<Option<&str>> = masked_str.iter().collect();
            let masked_views = block.mask_to_string_view_array(mask).unwrap();
            assert_string_views_match(&masked_views, &masked_exp);
            let masked_bin_views = block.mask_to_binary_view_array(mask).unwrap();
            assert!(
                masked_bin_views
                    .iter()
                    .eq(masked_exp.iter().map(|o| o.map(str::as_bytes)))
            );
        }
    }
}

fn sample_multibyte_rows(count: usize, modulo: Option<usize>) -> Vec<String> {
    let cjk = [
        "列式存储引擎高效压缩多字节字符串数据",
        "東京データセンターのリアルタイム分析基盤",
        "高速な文字列圧縮フォーマットのベンチマーク結果",
    ];
    let arabic = [
        "محرك التخزين العمودي يضغط النصوص بسرعة فائقة",
        "تحليل البيانات في الوقت الفعلي مع الوصول العشوائي",
    ];
    let emojis = ["🚀🔥⚡", "📊📈💾", "🦀⚙️🏎️"];
    (0..count)
        .map(|i| {
            let suffix = modulo.map_or(i, |m| i % m);
            format!(
                "{} — {} {} [{}]",
                cjk[i % cjk.len()],
                arabic[i % arabic.len()],
                emojis[i % emojis.len()],
                suffix
            )
        })
        .collect()
}

/// Framed multibyte UTF-8 (`Direct + Symbol`) roundtrips across all Arrow decoders, while split
/// multi-byte codepoints across row boundaries are strictly rejected.
#[test]
fn multibyte_utf8_framed_symbol_roundtrip_and_split_rejection() {
    let framed_codec =
        FrseCodec::with_config(frse::CodecConfig::default().with_whole_dictionary(false));
    let framed_rows = sample_multibyte_rows(1024, None);
    let framed_arr = StringArray::from(framed_rows.iter().map(String::as_str).collect::<Vec<_>>());
    let framed_buf = framed_codec.encode_arrow(&framed_arr).unwrap();
    let framed_exp: Vec<Option<&str>> = framed_rows.iter().map(|s| Some(s.as_str())).collect();

    assert_eq!(framed_buf.to_string_array().unwrap(), framed_arr);
    assert_string_views_match(&framed_buf.to_string_view_array().unwrap(), &framed_exp);
    assert_string_views_match(
        &framed_buf.range_to_string_view_array(100..600).unwrap(),
        &framed_exp[100..600],
    );
    let take_ids: Vec<u32> = (0..1024u32).step_by(16).collect();
    let take_exp: Vec<Option<&str>> = take_ids
        .iter()
        .map(|&i| Some(framed_rows[i as usize].as_str()))
        .collect();
    assert!(
        framed_buf
            .take_to_string_array(&take_ids)
            .unwrap()
            .iter()
            .eq(take_exp.iter().copied())
    );
    assert_string_views_match(
        &framed_buf.take_to_string_view_array(&take_ids).unwrap(),
        &take_exp,
    );
    let mask50 = vec![0x5555_5555_5555_5555u64; 16];
    let mask_exp: Vec<Option<&str>> = (0..1024)
        .step_by(2)
        .map(|i| Some(framed_rows[i].as_str()))
        .collect();
    assert!(
        framed_buf
            .mask_to_string_array(&mask50)
            .unwrap()
            .iter()
            .eq(mask_exp.iter().copied())
    );
    assert_string_views_match(
        &framed_buf.mask_to_string_view_array(&mask50).unwrap(),
        &mask_exp,
    );

    // Split multi-byte codepoints across row boundaries on Framed Symbol MUST be rejected.
    let mut split_rows: Vec<Vec<u8>> = framed_rows
        .iter()
        .take(256)
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let euro = "€".as_bytes(); // [0xE2, 0x82, 0xAC]
    split_rows[50] = [b"prefix_split_".as_slice(), &euro[..2]].concat();
    split_rows[51] = [&euro[2..], b"_suffix_split"].concat();
    let split_arr = BinaryArray::from_iter_values(split_rows.iter().map(Vec::as_slice));
    let split_buf = framed_codec.encode_arrow(&split_arr).unwrap();
    assert!(!split_buf.as_page().is_validated_utf8());
    assert!(matches!(
        split_buf.to_string_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    assert!(matches!(
        split_buf.to_string_view_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    assert!(matches!(
        split_buf.mask_to_string_view_array(&[u64::MAX; 4]),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
}

/// Compressed `WholeDictionary` multibyte UTF-8 roundtrips across full, sparse `take`, and
/// medium `take` decoders.
#[test]
fn multibyte_utf8_compressed_whole_dictionary_take_and_views() {
    let wd_codec = FrseCodec::default();
    let wd_rows: Vec<String> = (0..4096)
        .map(|i| {
            let k = i % 160;
            format!(
                "東京データセンター/分区={:02}/項目={:03} — محرك التخزين العمودي 🚀🔥⚡ [payload_{:03}_{:03}]",
                k / 16,
                k,
                k,
                (k * 7) % 97
            )
        })
        .collect();
    let wd_arr = StringArray::from(wd_rows.iter().map(String::as_str).collect::<Vec<_>>());
    let wd_buf = wd_codec.encode_arrow(&wd_arr).unwrap();
    assert_eq!(wd_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    assert!(
        wd_buf
            .as_page()
            .whole_dictionary()
            .unwrap()
            .dictionary_data()
            .is_none(),
        "dictionary page should be compressed"
    );
    assert_eq!(wd_buf.to_string_array().unwrap(), wd_arr);
    let wd_exp: Vec<Option<&str>> = wd_rows.iter().map(|s| Some(s.as_str())).collect();
    assert_string_views_match(&wd_buf.to_string_view_array().unwrap(), &wd_exp);
    // Sparse take (< dict_count / 8) and medium take (>= dict_count / 8).
    for step in [256usize, 32] {
        let ids: Vec<u32> = (0..4096u32).step_by(step).collect();
        let exp: Vec<Option<&str>> = ids
            .iter()
            .map(|&i| Some(wd_rows[i as usize].as_str()))
            .collect();
        assert!(
            wd_buf
                .take_to_string_array(&ids)
                .unwrap()
                .iter()
                .eq(exp.iter().copied())
        );
        assert_string_views_match(&wd_buf.take_to_string_view_array(&ids).unwrap(), &exp);
    }
}

fn build_all_zero_id_whole_dict_page(
    bad_buf: &FrseBuf,
    bad_wd: &frse::WholeDictView<'_>,
    num_groups: usize,
) -> (Vec<u8>, String, usize) {
    let (dict_off, dict_len) = wire_section_span(bad_buf.as_bytes(), 1).unwrap();
    let dict_page_bytes = &bad_buf.as_bytes()[dict_off..dict_off + dict_len];
    let mut entry0 = Vec::new();
    bad_wd.dictionary_entry_into(0, &mut entry0).unwrap();
    let entry0_str = std::str::from_utf8(&entry0).unwrap().to_owned();
    let num_rows_usize = num_groups * 64;
    let num_rows = u32::try_from(num_rows_usize).unwrap();
    let total_raw = u32::try_from(entry0.len() * num_rows_usize).unwrap();
    assert!(
        u64::from(bad_wd.dictionary_total_bytes()) * 4 < u64::from(total_raw) * 3,
        "unreferenced test must enter the compressed WholeDictionary O(|dict|) fast path"
    );
    let dict_count = bad_wd.dictionary_count();
    let bit_width = u8::try_from(u32::BITS - (dict_count - 1).leading_zeros()).unwrap();
    // Canonical ALL_CONST | CONST_U16 MiniBlockIds: 4B header + `num_groups` u16 constant IDs (0).
    let mut ids_bytes = Vec::with_capacity(4 + num_groups * 2);
    ids_bytes.push(bit_width);
    ids_bytes.push(0x03); // ALL_CONST | CONST_U16
    ids_bytes.resize(4 + num_groups * 2, 0u8);
    let mut canonical = Vec::new();
    canonical.extend_from_slice(b"FRSE");
    canonical.push(1);
    canonical.push((1 << 1) | (1 << 2));
    canonical.extend_from_slice(&1u16.to_le_bytes());
    canonical.extend_from_slice(&num_rows.to_le_bytes());
    canonical.extend_from_slice(&total_raw.to_le_bytes());
    canonical.extend_from_slice(&u32::try_from(dict_page_bytes.len()).unwrap().to_le_bytes());
    canonical.extend_from_slice(&u32::try_from(ids_bytes.len()).unwrap().to_le_bytes());
    canonical.extend_from_slice(dict_page_bytes);
    canonical.extend_from_slice(&ids_bytes);
    (canonical, entry0_str, num_rows_usize)
}

/// Compressed `WholeDictionary` single-decode `O(|dict|)` UTF-8 validation covers:
/// 1. Valid multibyte UTF-8 (`to_string_array` & `to_large_string_array`),
/// 2. Invalid UTF-8 in a referenced row (rejected),
/// 3. Invalid UTF-8 only in an unreferenced dictionary entry (falls back and succeeds).
#[test]
fn compressed_whole_dict_utf8_valid_invalid_used_and_invalid_unreferenced() {
    let codec = FrseCodec::default();
    let valid_rows: Vec<String> = (0..2048)
        .map(|i| {
            let k = i % 128;
            format!(
                "東京データセンター/分区={:02}/項目={:03} — محرك التخزين العمودي 🚀 [id={:03}]",
                k / 16,
                k,
                k
            )
        })
        .collect();

    // 1. Valid multibyte UTF-8 compressed WholeDictionary (`dict_bytes < 3/4 * total_raw`).
    let valid_refs: Vec<&str> = valid_rows.iter().map(String::as_str).collect();
    let valid_arr = StringArray::from(valid_refs.clone());
    let valid_large = LargeStringArray::from(valid_refs);
    let valid_buf = codec.encode_arrow(&valid_arr).unwrap();
    let valid_wd = valid_buf.as_page().whole_dictionary().unwrap();
    assert!(valid_wd.dictionary_data().is_none());
    assert!(
        u64::from(valid_wd.dictionary_total_bytes()) * 4
            < u64::from(valid_buf.as_page().total_raw_bytes()) * 3
    );
    for page in [
        valid_buf.as_page(),
        FrsePage::open_trusted(valid_buf.as_bytes()).unwrap(),
    ] {
        assert_eq!(page.to_string_array().unwrap(), valid_arr);
        assert_eq!(page.to_large_string_array().unwrap(), valid_large);
    }

    // 2. Invalid UTF-8 in a referenced row on a compressed WholeDictionary must be rejected.
    let mut bad_rows: Vec<Vec<u8>> = valid_rows.iter().map(|s| s.as_bytes().to_vec()).collect();
    let bad_entry =
        b"\xFF\xFE_invalid_utf8_entry_compressed_dict_payload_with_shared_prefix_0123456789";
    for r in bad_rows.iter_mut().step_by(128) {
        *r = bad_entry.to_vec();
    }
    let bad_buf = codec
        .encode_arrow(&BinaryArray::from_iter_values(
            bad_rows.iter().map(Vec::as_slice),
        ))
        .unwrap();
    let bad_wd = bad_buf.as_page().whole_dictionary().unwrap();
    assert!(bad_wd.dictionary_data().is_none());
    assert!(matches!(
        bad_buf.to_string_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));
    assert!(matches!(
        bad_buf.to_large_string_array(),
        Err(FrseArrowError::Arrow(ArrowError::InvalidArgumentError(_)))
    ));

    // 3. Invalid UTF-8 ONLY in an unreferenced entry of the compressed dictionary.
    let (canonical, entry0_str, num_rows_usize) =
        build_all_zero_id_whole_dict_page(&bad_buf, &bad_wd, 8);
    let unref_page = FrsePage::open(&canonical, &frse::DecodeOptions::new()).unwrap();
    let expected = vec![Some(entry0_str.as_str()); num_rows_usize];
    assert!(
        unref_page
            .to_string_array()
            .unwrap()
            .iter()
            .eq(expected.iter().copied())
    );
    assert!(
        unref_page
            .to_large_string_array()
            .unwrap()
            .iter()
            .eq(expected.iter().copied())
    );
}

/// Regression test (Pass A #1): `Direct + Radix` and `Delta16 + Radix` with a `> 12 B`
/// `const_prefix` AND an empty string `""` must emit zero-padded inline views (`0u128`) that pass
/// `ArrayData::validate_full()` and round-trip cleanly on both validated and `open_trusted` pages.
#[test]
fn radix_const_prefix_gt_12_with_empty_row_string_view_roundtrip() {
    use frse::{CodecConfig, ResidualMode};

    let codec = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // 1. Direct + Radix with >12B const_prefix and `""`.
    let mut direct_rows: Vec<String> = (0..512)
        .map(|_| {
            format!(
                "https://example.com/item/{:016x}{:016x}",
                next_u64(),
                next_u64()
            )
        })
        .collect();
    direct_rows[0].clear();
    direct_rows[137].clear();
    let direct_arr = StringArray::from(direct_rows.iter().map(String::as_str).collect::<Vec<_>>());
    let direct_buf = codec.encode_arrow(&direct_arr).unwrap();
    assert_eq!(direct_buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert!(matches!(
        direct_buf.as_page().residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::Radix64 | ResidualMode::SkeletonNibble16
    ));

    // 2. Delta16 + Radix with >12B const_prefix and `""`.
    let mut delta_rows: Vec<String> = (0..512u32)
        .map(|i| {
            let grp = i / 16;
            format!(
                "https://example.com/item/{grp:08x}{:08x}{:08x}{:016x}",
                grp.wrapping_mul(0x9E37_79B9),
                grp.wrapping_mul(0x85EB_CA6B),
                next_u64()
            )
        })
        .collect();
    delta_rows.sort();
    delta_rows[0].clear();
    delta_rows[137].clear();
    let delta_arr = StringArray::from(delta_rows.iter().map(String::as_str).collect::<Vec<_>>());
    let delta_buf = codec.encode_arrow(&delta_arr).unwrap();
    assert_eq!(delta_buf.as_page().anchor_mode(), AnchorMode::Delta16);
    assert!(matches!(
        delta_buf.as_page().residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::Radix64 | ResidualMode::SkeletonNibble16
    ));

    for (rows, buf) in [(&direct_rows, &direct_buf), (&delta_rows, &delta_buf)] {
        let expected: Vec<Option<&str>> = rows.iter().map(|s| Some(s.as_str())).collect();
        for page in [
            buf.as_page(),
            FrsePage::open_trusted(buf.as_bytes()).unwrap(),
        ] {
            let sv = page.to_string_view_array().unwrap();
            sv.to_data().validate_full().unwrap();
            assert_string_views_match(&sv, &expected);

            let sv_range = page.range_to_string_view_array(0..150).unwrap();
            sv_range.to_data().validate_full().unwrap();
            assert_string_views_match(&sv_range, &expected[..150]);

            let bv = page.to_binary_view_array().unwrap();
            bv.to_data().validate_full().unwrap();
            assert_eq!(bv.value(0), b"");
            assert_eq!(bv.value(137), b"");
        }
    }
}

/// Regression test (Pass A #2): safe-Rust `open_trusted` page with forged `total_raw_bytes = 12`
/// on a 512-row 20B-string compressed `Framed` page must never cause release UB or panics across
/// full-selected tile, partial dense tile, sparse tile, and `range_views` inline scratch.
#[test]
fn open_trusted_forged_total_raw_bytes_mask_and_range_views_are_safe() {
    use frse::{CodecConfig, ResidualMode};

    let codec = FrseCodec::with_config(
        CodecConfig::default()
            .with_whole_dictionary(false)
            .with_checksum(false),
    );
    let rows: Vec<String> = (0..512)
        .map(|i| format!("row_payload_{i:04}_end")) // 20 bytes (> 12)
        .collect();
    let input = StringArray::from(rows.iter().map(String::as_str).collect::<Vec<_>>());
    let buf = codec.encode_arrow(&input).unwrap();
    assert_ne!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    assert!(!matches!(
        buf.as_page().residual_mode(),
        ResidualMode::Raw | ResidualMode::Empty
    ));

    let mut forged = buf.as_bytes().to_vec();
    forged[12..16].copy_from_slice(&12u32.to_le_bytes());
    let page = FrsePage::open_trusted(&forged).unwrap();

    // (a) Full-selected tile 0 (`0..256`), (b) partial dense tile 0 (`0..200`),
    // (c) sparse tile 1 inside dense mask (`0..256` + `256..264`).
    let mask_cases: [([u64; 8], Vec<&str>); 3] = [
        (
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0, 0, 0, 0],
            rows[..256].iter().map(String::as_str).collect(),
        ),
        (
            [u64::MAX, u64::MAX, u64::MAX, 0xFF, 0, 0, 0, 0],
            rows[..200].iter().map(String::as_str).collect(),
        ),
        (
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0xFF, 0, 0, 0],
            rows[..256]
                .iter()
                .chain(rows[256..264].iter())
                .map(String::as_str)
                .collect(),
        ),
    ];
    for (mask, exp) in &mask_cases {
        match page.mask_to_binary_view_array(mask) {
            Ok(bv) => {
                bv.to_data().validate_full().unwrap();
                assert_eq!(bv.len(), exp.len());
                for (i, &e) in exp.iter().enumerate() {
                    assert_eq!(bv.value(i), e.as_bytes());
                }
            }
            Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. })) => {}
            Err(other) => panic!("unexpected error: {other:?}"),
        }
        match page.mask_to_string_view_array(mask) {
            Ok(sv) => {
                sv.to_data().validate_full().unwrap();
                let exp_opt: Vec<Option<&str>> = exp.iter().copied().map(Some).collect();
                assert_string_views_match(&sv, &exp_opt);
            }
            Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. })) => {}
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    // (d) Full-page view decode (`range_views(0..512)`) enters inline scratch and returns
    // `Err(CorruptBlock)` rather than panicking or producing a dangling ByteView buffer.
    assert!(matches!(
        page.to_binary_view_array(),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
    assert!(matches!(
        page.to_string_view_array(),
        Err(FrseArrowError::Codec(FrseError::CorruptBlock { .. }))
    ));
}

fn build_forged_whole_dict_page_with_const_ids(
    dict_page_bytes: &[u8],
    bit_width: u8,
    group_const_ids: &[u16],
) -> Vec<u8> {
    let num_rows = u32::try_from(group_const_ids.len() * 64).unwrap();
    let mut ids_bytes = Vec::with_capacity(4 + group_const_ids.len() * 2);
    ids_bytes.push(bit_width);
    ids_bytes.push(0x03); // MINI_FLAG_ALL_CONST | MINI_FLAG_CONST_U16
    ids_bytes.extend_from_slice(&[0u8, 0u8]);
    for &id in group_const_ids {
        ids_bytes.extend_from_slice(&id.to_le_bytes());
    }
    let mut wire = Vec::new();
    wire.extend_from_slice(b"FRSE");
    wire.push(1);
    wire.push((1 << 1) | (1 << 2));
    wire.extend_from_slice(&1u16.to_le_bytes()); // FLAG_WHOLE_DICT
    wire.extend_from_slice(&num_rows.to_le_bytes());
    wire.extend_from_slice(&(num_rows * 64).to_le_bytes());
    wire.extend_from_slice(&u32::try_from(dict_page_bytes.len()).unwrap().to_le_bytes());
    wire.extend_from_slice(&u32::try_from(ids_bytes.len()).unwrap().to_le_bytes());
    wire.extend_from_slice(dict_page_bytes);
    wire.extend_from_slice(&ids_bytes);
    wire
}

/// Regression test (Pass A #3): `CompactedViewCache` must reject out-of-bounds dictionary IDs
/// (preventing infinite-loop DoS when distinct corrupt IDs exceed cache capacity) and must not
/// collide with `CACHE_EMPTY_KEY = u32::MAX` on either flat or compressed `WholeDictionary` pages.
#[test]
fn open_trusted_compacted_view_cache_rejects_oob_and_u32_max_sentinel() {
    crate::decode::test_compacted_cache_lookup_sentinel();

    let codec = FrseCodec::default();
    let shared_prefix = format!(
        "https://cdn.example.org/warehouse/partition_alpha/{}/item_",
        "segment_".repeat(40)
    );
    let mut dict_entries: Vec<Vec<u8>> = (0..3usize)
        .map(|k| format!("{shared_prefix}valid_entry_{k:02}_payload_0123456789abcdef").into_bytes())
        .collect();
    let mut bad_entry = shared_prefix.as_bytes().to_vec();
    bad_entry.extend_from_slice(b"zzz_\xFF\xFE_invalid_utf8_payload_0123456789abcdef");
    dict_entries.push(bad_entry);

    let comp_rows: Vec<&[u8]> = (0..256usize)
        .map(|i| dict_entries[i % 4].as_slice())
        .collect();
    let comp_buf = codec
        .encode_arrow(&BinaryArray::from_iter_values(comp_rows))
        .unwrap();
    let comp_wd = comp_buf.as_page().whole_dictionary().unwrap();
    assert_eq!(comp_wd.dictionary_count(), 4);
    assert!(comp_wd.dictionary_data().is_none());

    // (a) 17 distinct corrupt IDs `0..17` on a 4-entry compressed dictionary with invalid UTF-8
    // entry -> enters `page_whole_dict_compacted_views` and returns `IdOutOfBounds { id: 4 }`.
    let (dict_off, dict_len) = wire_section_span(comp_buf.as_bytes(), 1).unwrap();
    let corrupt_ids: Vec<u16> = (0..17u16).collect();
    let forged_comp = build_forged_whole_dict_page_with_const_ids(
        &comp_buf.as_bytes()[dict_off..dict_off + dict_len],
        2,
        &corrupt_ids,
    );
    let trusted_comp = FrsePage::open_trusted(&forged_comp).unwrap();
    assert!(matches!(
        trusted_comp.to_string_view_array(),
        Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id: 4 }))
    ));

    // (b) `dictionary_id == u32::MAX` sentinel collision check on both compressed AND flat pages.
    let flat_rows: Vec<&[u8]> = (0..128usize)
        .map(|i| match i % 4 {
            0 => &b"alpha_flat_dict_entry_long_00"[..],
            1 => &b"beta__flat_dict_entry_long_01"[..],
            2 => &b"gamma_flat_dict_entry_long_02"[..],
            _ => &b"delta_flat_dict_entry_long_03"[..],
        })
        .collect();
    let flat_buf = codec
        .encode_arrow(&BinaryArray::from_iter_values(flat_rows))
        .unwrap();
    let flat_wd = flat_buf.as_page().whole_dictionary().unwrap();
    assert!(flat_wd.dictionary_data().is_some());

    for wd in [&comp_wd, &flat_wd] {
        assert!(matches!(
            crate::decode::test_compacted_views_with_raw_ids(wd, &[u32::MAX, 0, 1]),
            Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == u32::MAX
        ));
        assert!(matches!(
            crate::decode::test_compacted_views_with_raw_ids(wd, &[0, 1, u32::MAX]),
            Err(FrseArrowError::Codec(FrseError::IdOutOfBounds { id })) if id == u32::MAX
        ));
    }
}

/// Regression test: `FLAG_CONSTANT` pages with an out-of-line (`> 12B`) value and `>= 2` valid
/// rows share a single backing copy at `offset = 0` in `PageDecoder::*_views`; `frse-arrow`'s
/// debug view-layout validator must accept shared constant views across full, range, take, and
/// mask `*view_array` decoders (with and without NULLs, and with multibyte UTF-8).
#[test]
fn constant_page_out_of_line_views_roundtrip_without_debug_panic() {
    let codec = FrseCodec::default();
    for val in ["thirteen_byte", "constant_multibyte_café_🦀_payload"] {
        let with_nulls: Vec<Option<&str>> = (0..16).map(|i| (i % 5 != 0).then_some(val)).collect();
        let all_valid: Vec<Option<&str>> = vec![Some(val); 16];
        for expected in [&with_nulls, &all_valid] {
            let buf = codec
                .encode_arrow(&StringArray::from(expected.clone()))
                .unwrap();
            assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
            assert_eq!(buf.as_page().residual_mode(), frse::ResidualMode::Empty);

            assert_string_views_match(&buf.to_string_view_array().unwrap(), expected);
            assert_eq!(buf.to_binary_view_array().unwrap().len(), expected.len());
            assert_string_views_match(
                &buf.range_to_string_view_array(0..10).unwrap(),
                &expected[0..10],
            );
            let take_ids = [15u32, 0, 1, 1, 5];
            let take_exp: Vec<Option<&str>> =
                take_ids.iter().map(|&i| expected[i as usize]).collect();
            assert_string_views_match(
                &buf.take_to_string_view_array(&take_ids).unwrap(),
                &take_exp,
            );
            let mask = [0b1011_0111u64];
            let mask_exp: Vec<Option<&str>> = (0..expected.len())
                .filter(|&i| ((mask[0] >> i) & 1) != 0)
                .map(|i| expected[i])
                .collect();
            assert_string_views_match(&buf.mask_to_string_view_array(&mask).unwrap(), &mask_exp);
            assert_eq!(
                buf.mask_to_binary_view_array(&mask).unwrap().len(),
                mask_exp.len()
            );
        }
    }
}
