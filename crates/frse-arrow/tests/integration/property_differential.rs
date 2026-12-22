use arrow_array::{
    Array, BinaryArray, BinaryViewArray, LargeBinaryArray, LargeStringArray, StringArray,
    StringViewArray, cast::AsArray,
};
use frse::{CodecConfig, DecodeOptions, FrseCodec, FrsePage};
use frse_arrow::{FrseArrowError, FrseCodecArrowExt, FrsePageArrowExt};
use proptest::prelude::*;

fn utf8_column() -> impl Strategy<Value = Vec<Option<String>>> {
    let boundary_row_counts =
        prop::sample::select(vec![0usize, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129]);
    prop_oneof![
        // 1. General UTF-8 including 0, 11, 12, 13B inline cutoffs and multibyte UTF-8.
        prop::collection::vec(
            prop::option::weighted(
                0.82,
                prop::sample::select(vec![
                    "".to_string(),
                    "a".to_string(),
                    "eleven_byte".to_string(),
                    "twelve_bytes".to_string(),
                    "thirteen_byte".to_string(),
                    "café".to_string(),
                    "🦀rust_utf8_longer_than_12".to_string(),
                    "日本語テキスト_payload_longer".to_string(),
                    "https://arrow.example.org/v1/item/0001".to_string(),
                    "https://arrow.example.org/v1/item/0002".to_string(),
                ]),
            ),
            0..135
        ),
        // 2. FLAG_CONSTANT pages (all non-null identical) across 64-row boundaries & inline/OOL.
        (
            boundary_row_counts,
            prop::sample::select(vec![
                "".to_string(),
                "short".to_string(),
                "twelve_bytes".to_string(),
                "thirteen_byte".to_string(),
                "constant_multibyte_café_🦀_payload".to_string(),
            ]),
            0u8..5,
        )
            .prop_map(|(n, val, null_mode)| {
                (0..n)
                    .map(|i| {
                        let valid = match null_mode {
                            0 => true,
                            1 => false,
                            2 => i != 0 && i != n / 2, // sparse NULLs (folded validity)
                            3 => i == n.saturating_sub(1),
                            _ => i % 3 != 0,
                        };
                        valid.then(|| val.clone())
                    })
                    .collect()
            }),
        // 3. Structured Framed / Symbol / Folded-validity columns (>= 64 rows, sparse NULLs).
        (
            prop::sample::select(vec![63usize, 64, 65, 128, 129]),
            prop::collection::vec(0usize..129, 0..4),
        )
            .prop_map(|(n, nulls)| {
                (0..n)
                    .map(|i| {
                        (!nulls.contains(&i)).then(|| {
                            format!(
                                "https://cdn.example.org/tenant={:02}/obj_{i:04}_café",
                                i % 7
                            )
                        })
                    })
                    .collect()
            }),
    ]
}

fn binary_column_with_invalid_utf8() -> impl Strategy<Value = Vec<Option<Vec<u8>>>> {
    prop::collection::vec(
        prop::option::weighted(
            0.85,
            prop::sample::select(vec![
                Vec::new(),
                vec![0xFF, 0xFE, 0x00, 0x80],
                vec![0xC3], // split UTF-8 lead byte
                vec![0xA9], // split UTF-8 continuation byte
                b"valid_12_byt".to_vec(),
                b"valid_13_byte".to_vec(),
                b"long_invalid_prefix_\xFF\xFE_suffix".to_vec(),
            ]),
        ),
        1..132,
    )
}

fn assert_string_views(
    views: &StringViewArray,
    expected: &[Option<&str>],
) -> Result<(), TestCaseError> {
    prop_assert_eq!(views.len(), expected.len());
    for (i, &want) in expected.iter().enumerate() {
        prop_assert_eq!(views.is_valid(i), want.is_some());
        if let Some(s) = want {
            prop_assert_eq!(views.value(i), s);
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        ..ProptestConfig::default()
    })]

    /// Differential property test across all `frse-arrow` UTF-8 encode & decode paths
    /// (full, sliced with unaligned/aligned NullBuffer, range, take, mask, dictionary, views).
    #[test]
    fn differential_arrow_utf8_roundtrip(
        col in utf8_column(),
        slice_off in 0usize..17,
        checksum in any::<bool>(),
        whole_dictionary in any::<bool>(),
    ) {
        let cfg = CodecConfig::default()
            .with_checksum(checksum)
            .with_whole_dictionary(whole_dictionary);
        let codec = FrseCodec::with_config(cfg);

        let full_sa = StringArray::from(col.clone());
        let full_lsa = LargeStringArray::from(col.clone());
        let full_sva = StringViewArray::from(col.clone());

        let start = slice_off.min(col.len());
        let len = col.len() - start;
        let sa = full_sa.slice(start, len);
        let lsa = full_lsa.slice(start, len);
        let sva = full_sva.slice(start, len);
        let expected: Vec<Option<&str>> = col[start..].iter().map(Option::as_deref).collect();

        let buf_sa = codec.encode_arrow(&sa).unwrap();
        let buf_lsa = codec.encode_arrow(&lsa).unwrap();
        let buf_sva = codec.encode_arrow(&sva).unwrap();
        prop_assert_eq!(buf_sa.as_bytes(), buf_lsa.as_bytes());
        prop_assert_eq!(buf_sa.as_bytes(), buf_sva.as_bytes());

        let page = FrsePage::open(buf_sa.as_bytes(), &DecodeOptions::default()).unwrap();

        // Full decodes
        let dec_sa = page.to_string_array().unwrap();
        let dec_lsa = page.to_large_string_array().unwrap();
        let dec_sva = page.to_string_view_array().unwrap();
        prop_assert!(dec_sa.iter().eq(expected.iter().copied()));
        prop_assert!(dec_lsa.iter().eq(expected.iter().copied()));
        assert_string_views(&dec_sva, &expected)?;

        // WholeDictionary export when applicable
        if let Some(dict) = page.to_dictionary_string_array().unwrap() {
            let dict_vals = dict.values().as_string::<i32>();
            prop_assert_eq!(dict.len(), expected.len());
            for (i, &want) in expected.iter().enumerate() {
                prop_assert_eq!(dict.is_valid(i), want.is_some());
                if let Some(s) = want {
                    prop_assert_eq!(dict_vals.value(dict.keys().value(i) as usize), s);
                }
            }
        }

        // Range, take, and mask decodes (including trailing garbage bits in mask)
        let n = u32::try_from(expected.len()).unwrap();
        let r_start = n / 3;
        let r_end = (n * 2 / 3).max(r_start);
        let r_exp = &expected[r_start as usize..r_end as usize];
        prop_assert!(page.range_to_string_array(r_start..r_end).unwrap().iter().eq(r_exp.iter().copied()));
        assert_string_views(&page.range_to_string_view_array(r_start..r_end).unwrap(), r_exp)?;

        let take_ids: Vec<u32> = if n == 0 {
            Vec::new()
        } else {
            vec![n - 1, 0, r_start, 0, n - 1]
        };
        let take_exp: Vec<Option<&str>> = take_ids.iter().map(|&id| expected[id as usize]).collect();
        prop_assert!(page.take_to_string_array(&take_ids).unwrap().iter().eq(take_exp.iter().copied()));
        assert_string_views(&page.take_to_string_view_array(&take_ids).unwrap(), &take_exp)?;

        let words = expected.len().div_ceil(64);
        let mask = vec![0xD5A3_5A3D_FFFF_0055u64; words];
        let mask_exp: Vec<Option<&str>> = (0..expected.len())
            .filter(|&i| ((mask[i >> 6] >> (i & 63)) & 1) != 0)
            .map(|i| expected[i])
            .collect();
        prop_assert!(page.mask_to_string_array(&mask).unwrap().iter().eq(mask_exp.iter().copied()));
        assert_string_views(&page.mask_to_string_view_array(&mask).unwrap(), &mask_exp)?;
    }

    /// Binary columns (including invalid UTF-8 and split multibyte sequences) must roundtrip
    /// through all binary decoders and cleanly reject UTF-8 string decoders when invalid bytes
    /// are present.
    #[test]
    fn differential_arrow_binary_and_utf8_rejection(
        col in binary_column_with_invalid_utf8(),
        whole_dictionary in any::<bool>(),
    ) {
        let codec = FrseCodec::with_config(
            CodecConfig::default().with_whole_dictionary(whole_dictionary),
        );
        let refs: Vec<Option<&[u8]>> = col.iter().map(Option::as_deref).collect();
        let ba = BinaryArray::from(refs.clone());
        let lba = LargeBinaryArray::from(refs.clone());
        let bva = BinaryViewArray::from(refs.clone());

        let buf_ba = codec.encode_arrow(&ba).unwrap();
        let buf_lba = codec.encode_arrow(&lba).unwrap();
        let buf_bva = codec.encode_arrow(&bva).unwrap();
        prop_assert_eq!(buf_ba.as_bytes(), buf_lba.as_bytes());
        prop_assert_eq!(buf_ba.as_bytes(), buf_bva.as_bytes());

        let page = FrsePage::open(buf_ba.as_bytes(), &DecodeOptions::default()).unwrap();
        prop_assert!(page.to_binary_array().unwrap().iter().eq(refs.iter().copied()));
        prop_assert!(page.to_large_binary_array().unwrap().iter().eq(refs.iter().copied()));
        prop_assert!(page.to_binary_view_array().unwrap().iter().eq(refs.iter().copied()));

        let all_valid_utf8 = refs
            .iter()
            .flatten()
            .all(|b| std::str::from_utf8(b).is_ok());
        if !all_valid_utf8 {
            prop_assert!(matches!(page.to_string_array(), Err(FrseArrowError::Arrow(_))));
            prop_assert!(matches!(page.to_string_view_array(), Err(FrseArrowError::Arrow(_))));
            prop_assert!(matches!(page.to_large_string_array(), Err(FrseArrowError::Arrow(_))));
        } else {
            prop_assert!(page.to_string_array().is_ok());
            prop_assert!(page.to_string_view_array().is_ok());
        }
    }
}
