use super::single_row::{
    make_german_view_padded, make_inline_view_padded, make_inline_view_scalar,
};

#[test]
fn branchless_inline_view_matches_scalar_for_all_lengths_and_tails() {
    let payload = *b"0123456789ABCDEF";
    for len in 0..=12 {
        let expected = make_inline_view_scalar(&payload[..len]);
        // Padded buffer with non-zero trailing garbage in the slop region.
        let mut padded = [0xFFu8; 32];
        for start in [0usize, 1, 7, 15, 16] {
            padded[start..start + len].copy_from_slice(&payload[..len]);
            assert_eq!(
                make_inline_view_padded(&padded, start, len),
                expected,
                "padded mismatch for len={len}, start={start}"
            );
            assert_eq!(
                make_german_view_padded(&padded, start, len, 42, 99),
                (expected, false),
                "german padded mismatch for len={len}, start={start}"
            );
            padded[start..start + len].fill(0xFF);
        }
        // Tight unpadded slice (< 16 B remaining) must fall back cleanly without panicking.
        for tail in 0..=15 {
            let mut tight = vec![0xAAu8; len + tail];
            tight[..len].copy_from_slice(&payload[..len]);
            assert_eq!(
                make_inline_view_padded(&tight, 0, len),
                expected,
                "unpadded mismatch for len={len}, tail={tail}"
            );
        }
    }
    // Outlined (> 12 B) view encodes len, 4-byte prefix, buffer_id, and offset.
    let (view, outlined) = make_german_view_padded(&payload, 0, 16, 7, 1234);
    assert!(outlined);
    let raw = view.to_le_bytes();
    assert_eq!(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]), 16);
    assert_eq!(&raw[4..8], b"0123");
    assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 7);
    assert_eq!(
        u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        1234
    );
}

#[test]
fn direct_symbol_byte_balanced_splits_roundtrip_skewed_null_and_giant_pages() {
    use crate::{CodecConfig, EncodeInput, FrseEncoder};

    let mut encoder = FrseEncoder::with_config(CodecConfig::default().with_whole_dictionary(false));

    // 1. Bimodal skewed rows: 512 short 8B rows followed by 128 long 256B rows.
    let mut bimodal: Vec<String> = Vec::with_capacity(640);
    for i in 0..512usize {
        bimodal.push(format!("k{:07}", i % 97));
    }
    for i in 0..128usize {
        let chunk = format!("payload_segment_{:03}_alpha_beta_", i % 37);
        bimodal.push(chunk.repeat(8));
    }
    let refs: Vec<&[u8]> = bimodal.iter().map(|s| s.as_bytes()).collect();
    let encoded = encoder.encode(EncodeInput::slices(&refs)).unwrap();
    let page = encoded.as_page();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    page.decode().all(&mut out, &mut offs);
    assert_eq!(offs.len(), refs.len() + 1);
    for (i, expected) in refs.iter().enumerate() {
        assert_eq!(
            &out[offs[i] as usize..offs[i + 1] as usize],
            *expected,
            "bimodal row {i}"
        );
    }

    // 2. Leading-NULL clustered page (first 512 rows NULL, remaining 256 rows non-empty).
    let mut null_rows: Vec<String> = Vec::with_capacity(768);
    let mut validity = vec![0u8; 768usize.div_ceil(8)];
    for i in 0..768usize {
        if i < 512 {
            null_rows.push(String::new());
        } else {
            validity[i / 8] |= 1u8 << (i % 8);
            null_rows.push(format!(
                "event_type=click&user_id={:06}&region=us-west-{}",
                i * 13,
                i % 4
            ));
        }
    }
    let nrefs: Vec<&[u8]> = null_rows.iter().map(|s| s.as_bytes()).collect();
    let null_encoded = encoder
        .encode(EncodeInput::slices(&nrefs).with_validity(&validity))
        .unwrap();
    let null_page = null_encoded.as_page();
    null_page.decode().all(&mut out, &mut offs);
    for i in 0..768usize {
        let slice = &out[offs[i] as usize..offs[i + 1] as usize];
        if i < 512 {
            assert!(slice.is_empty(), "null row {i}");
        } else {
            assert_eq!(slice, nrefs[i], "valid row {i}");
        }
    }

    // 3. Single giant row > 50% of page bytes (triggers balanced-split fallback to single-stream).
    let mut giant_rows: Vec<String> = Vec::with_capacity(64);
    for i in 0..63usize {
        giant_rows.push(format!("short_header_item_{:04}_ok", i));
    }
    giant_rows.push("repeated_structured_json_field_value_0123456789_".repeat(200));
    let grefs: Vec<&[u8]> = giant_rows.iter().map(|s| s.as_bytes()).collect();
    let giant_encoded = encoder.encode(EncodeInput::slices(&grefs)).unwrap();
    let giant_page = giant_encoded.as_page();
    giant_page.decode().all(&mut out, &mut offs);
    for (i, expected) in grefs.iter().enumerate() {
        assert_eq!(
            &out[offs[i] as usize..offs[i + 1] as usize],
            *expected,
            "giant-row page row {i}"
        );
    }
}

#[test]
fn unpack_delta16_view_tile_meta_rejects_prefix_exceeding_row_body() {
    use super::views::{VIEW_TILE_ROWS, unpack_delta16_view_tile_meta};
    use crate::errors::FrseError;
    use crate::util::indexed_packed::{IndexedPackedU32, write_indexed_packed};

    let mut rlens_bytes = Vec::new();
    let rlens = [10u32, 0, 12, 8];
    write_indexed_packed(&rlens[..], &mut rlens_bytes);
    let row_lens = IndexedPackedU32::open_trusted(&rlens_bytes, 4).unwrap();

    // Case 1: pl > rl - cp_len (10 - 4 = 6, pl = 7 -> must return CorruptBlock, not wrap).
    let mut plens_bad = Vec::new();
    write_indexed_packed(&[0u32, 0, 7, 9][..], &mut plens_bad);
    let plens = IndexedPackedU32::open_trusted(&plens_bad, 4).unwrap();
    let mut tile_rlens = [0u32; VIEW_TILE_ROWS];
    let mut tile_plens = [0u32; VIEW_TILE_ROWS];
    assert!(matches!(
        unpack_delta16_view_tile_meta(row_lens, plens, 4, 0..4, &mut tile_rlens, &mut tile_plens,),
        Err(FrseError::CorruptBlock { .. })
    ));

    // Case 2: cp_len > rl on a non-empty row (rl = 8, cp_len = 9 -> must return CorruptBlock).
    let mut plens_zero = Vec::new();
    write_indexed_packed(&[0u32, 0, 0, 0][..], &mut plens_zero);
    let plens0 = IndexedPackedU32::open_trusted(&plens_zero, 4).unwrap();
    assert!(matches!(
        unpack_delta16_view_tile_meta(row_lens, plens0, 9, 0..4, &mut tile_rlens, &mut tile_plens,),
        Err(FrseError::CorruptBlock { .. })
    ));

    // Case 3: valid rows including empty row (rl = 0, pl = 0) compute exact bytes and suffixes.
    let mut plens_ok = Vec::new();
    write_indexed_packed(&[0u32, 0, 5, 4][..], &mut plens_ok);
    let plens_ok = IndexedPackedU32::open_trusted(&plens_ok, 4).unwrap();
    let meta = unpack_delta16_view_tile_meta(
        row_lens,
        plens_ok,
        4,
        0..4,
        &mut tile_rlens,
        &mut tile_plens,
    )
    .unwrap();
    assert_eq!(
        (
            meta.row_count,
            meta.total_bytes,
            meta.suffix_bytes,
            meta.all_outlined
        ),
        (4, 30, 6 + 3, false)
    );

    // Case 4: every row > 12 bytes sets `all_outlined = true`.
    let mut long_rlens_wire = Vec::new();
    write_indexed_packed(&[13u32, 20, 15, 32][..], &mut long_rlens_wire);
    let long_rlens = IndexedPackedU32::open_trusted(&long_rlens_wire, 4).unwrap();
    let long_meta = unpack_delta16_view_tile_meta(
        long_rlens,
        plens_ok,
        4,
        0..4,
        &mut tile_rlens,
        &mut tile_plens,
    )
    .unwrap();
    assert_eq!(
        (
            long_meta.row_count,
            long_meta.total_bytes,
            long_meta.suffix_bytes,
            long_meta.all_outlined
        ),
        (4, 80, 9 + 16 + 6 + 24, true)
    );
}

fn materialize_german_views(data: &[u8], views: &[u128], has_outlined: bool) -> Vec<Vec<u8>> {
    if !has_outlined {
        assert!(data.is_empty(), "inline-only views must clear data buffer");
    }
    views
        .iter()
        .map(|&v| {
            let b = v.to_le_bytes();
            let len = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            if len <= 12 {
                assert!(
                    b[4 + len..].iter().all(|&pad| pad == 0),
                    "inline view trailing padding must be zero"
                );
                b[4..4 + len].to_vec()
            } else {
                assert!(has_outlined, "outlined view requires has_outlined == true");
                let buf_idx = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
                let off = u32::from_le_bytes([b[12], b[13], b[14], b[15]]) as usize;
                assert_eq!(buf_idx, 7, "buffer_id must propagate");
                assert_eq!(&b[4..8], &data[off..off + 4], "4B prefix must match");
                data[off..off + len].to_vec()
            }
        })
        .collect()
}

fn build_mask_view_datasets(row_count: usize) -> Vec<Vec<Vec<u8>>> {
    vec![
        (0..row_count)
            .map(|i| {
                format!(
                    "https://logs.example.com/service={:02}/req={i:06}/status={}",
                    i % 7,
                    if i % 5 == 0 { "ok" } else { "retry" }
                )
                .into_bytes()
            })
            .collect(),
        (0..row_count)
            .map(|i| format!("{:010x}", (i as u64).wrapping_mul(2_654_435_761)).into_bytes())
            .collect(),
        (0..row_count)
            .map(|i| match i % 5 {
                0 => Vec::new(),
                1 => format!("k{i:03}").into_bytes(),
                2 => b"exact12bytes".to_vec(),
                3 => b"exact13bytes!".to_vec(),
                _ => format!("long_mixed_payload_{i:05}_with_extra_tail").into_bytes(),
            })
            .collect(),
        (0..row_count)
            .map(|i| {
                format!("region_cluster_partition_{:02}_primary_endpoint", i % 19).into_bytes()
            })
            .collect(),
    ]
}

#[test]
fn mask_views_matches_mask_across_modes_selectivities_and_mixed_tiles() {
    use crate::{CodecConfig, EncodeInput, FrseCodec};

    let row_count = 1024usize;
    let datasets = build_mask_view_datasets(row_count);
    let mut validity = vec![0xFFu8; row_count.div_ceil(8)];
    for i in (0..row_count).step_by(13) {
        validity[i >> 3] &= !(1u8 << (i & 7));
    }
    let masks: Vec<Vec<u64>> = vec![
        vec![0u64; 16],
        vec![0x0000_0000_0000_0005u64; 16],
        vec![0x5555_5555_5555_5555u64; 16],
        vec![u64::MAX; 16],
        vec![
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0xFFFF_0000_FFFF_0000,
            0x0F0F_0F0F_0F0F_0F0F,
            1,
            0,
            0,
            0,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            0,
            0,
            0,
            0,
        ],
    ];
    let codec = FrseCodec::with_config(CodecConfig::default());
    for rows in &datasets {
        let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
        for with_nulls in [false, true] {
            let input = if with_nulls {
                EncodeInput::slices(&refs).with_validity(&validity)
            } else {
                EncodeInput::slices(&refs)
            };
            let buf = codec.encode_with(input).expect("encode");
            let page = buf.as_page();
            for mask in &masks {
                let (mut ref_data, mut ref_offs) = (Vec::new(), Vec::new());
                page.decode()
                    .mask(mask, &mut ref_data, &mut ref_offs)
                    .expect("mask");
                let expected: Vec<Vec<u8>> = ref_offs
                    .windows(2)
                    .map(|w| ref_data[w[0] as usize..w[1] as usize].to_vec())
                    .collect();
                let (mut view_data, mut views) = (Vec::new(), Vec::new());
                let has_outlined = page
                    .decode()
                    .mask_views(mask, 7, &mut view_data, &mut views)
                    .expect("mask_views");
                assert_eq!(
                    materialize_german_views(&view_data, &views, has_outlined),
                    expected
                );
                if has_outlined && page.anchor_mode() != crate::AnchorMode::WholeDictionary {
                    assert_eq!(view_data, ref_data);
                }
            }
        }
    }
}

#[test]
fn is_validated_utf8_and_narrow_id_unpack_contracts() {
    use crate::{AnchorMode, CodecConfig, FrseCodec, FrsePage};

    let codec = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));
    // Pure multibyte UTF-8 rows (`Direct + Symbol` or `Delta16 + Symbol`).
    let utf8_rows: Vec<String> = (0..512)
        .map(|i| {
            format!(
                "東京データセンター_{:02} — 🚀🔥⚡ [{}]",
                i % 4,
                (i * 37) % 509
            )
        })
        .collect();
    let utf8_refs: Vec<&[u8]> = utf8_rows.iter().map(String::as_bytes).collect();
    let utf8_buf = codec.encode(&utf8_refs).expect("encode utf8");
    let trusted = FrsePage::open_trusted(utf8_buf.as_bytes()).expect("open_trusted");
    // `open_trusted` must NEVER report `is_validated_utf8() == true`.
    assert!(!trusted.is_validated_utf8());

    // Invalid UTF-8 page must NEVER report `is_validated_utf8() == true`.
    let mut bad_rows: Vec<Vec<u8>> = utf8_rows.iter().map(|s| s.as_bytes().to_vec()).collect();
    bad_rows[123].push(0xFF);
    let bad_refs: Vec<&[u8]> = bad_rows.iter().map(Vec::as_slice).collect();
    let bad_buf = codec.encode(&bad_refs).expect("encode bad");
    assert!(!bad_buf.as_page().is_validated_utf8());

    // WholeDictionary `unpack_ids_u8_range` and `unpack_ids_u16_range`.
    let wd_codec = FrseCodec::default();
    let wd_rows: Vec<String> = (0..600)
        .map(|i| format!("dict_value_entry_long_{:03}", i % 40))
        .collect();
    let wd_refs: Vec<&[u8]> = wd_rows.iter().map(String::as_bytes).collect();
    let wd_buf = wd_codec.encode(&wd_refs).expect("encode wd");
    assert_eq!(wd_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let wd = wd_buf.as_page().whole_dictionary().expect("wd");
    let mut ids_u32 = vec![0u32; 600];
    let mut ids_u8 = vec![0u8; 600];
    let mut ids_u16 = vec![0u16; 600];
    wd.unpack_ids_range(17..583, &mut ids_u32[..566])
        .expect("u32");
    wd.unpack_ids_u8_range(17..583, &mut ids_u8[..566])
        .expect("u8");
    wd.unpack_ids_u16_range(17..583, &mut ids_u16[..566])
        .expect("u16");
    for i in 0..566 {
        assert_eq!(u32::from(ids_u8[i]), ids_u32[i]);
        assert_eq!(u32::from(ids_u16[i]), ids_u32[i]);
    }
}

fn verify_whole_dict_decode_case(label: &str, rows: &[String]) {
    use crate::page::{AnchorMode, FrseCodec};

    let codec = FrseCodec::default();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = codec.encode(&refs).expect("encode");
    let page = buf.as_page();
    assert_eq!(
        page.anchor_mode(),
        AnchorMode::WholeDictionary,
        "{label} should encode as WholeDictionary"
    );
    let dec = page.decode();
    let (mut flat, mut offs) = (Vec::new(), Vec::new());
    dec.all(&mut flat, &mut offs);
    assert_eq!(offs.len(), rows.len() + 1, "{label}: all offsets len");

    // Exact caller-sized `all_into` with zero trailing slop.
    let mut exact_out = vec![0xAAu8; page.total_raw_bytes() as usize];
    let mut exact_offs = vec![0xFFFF_FFFFu32; rows.len() + 1];
    let written = dec
        .all_into(&mut exact_out, &mut exact_offs)
        .expect("all_into");
    assert_eq!(written, page.total_raw_bytes(), "{label}: all_into written");
    assert_eq!(exact_out, flat, "{label}: all_into bytes");
    assert_eq!(exact_offs, offs, "{label}: all_into offs");

    // `append_range` preserving existing prefix and overwriting reused offsets.
    let mut appended = b"PRE:".to_vec();
    let mut app_offs = vec![999u32; 50];
    dec.append_range(13..1_111, &mut appended, &mut app_offs)
        .expect("append_range");
    assert_eq!(&appended[..4], b"PRE:", "{label}: append_range prefix");
    let expected_sub: Vec<u8> = refs[13..1_111]
        .iter()
        .flat_map(|r| r.iter().copied())
        .collect();
    assert_eq!(
        &appended[4..],
        expected_sub.as_slice(),
        "{label}: append_range bytes"
    );

    // Multi-tile `all_views`.
    let (mut vdata, mut views) = (Vec::new(), Vec::new());
    let has_outlined = dec.all_views(0, &mut vdata, &mut views);
    assert_eq!(views.len(), rows.len(), "{label}: all_views len");
    for (i, &v) in views.iter().enumerate() {
        let len = (v & 0xFFFF_FFFF) as usize;
        assert_eq!(len, refs[i].len(), "{label}: view len row {i}");
        if len <= 12 {
            assert_eq!(
                &v.to_le_bytes()[4..4 + len],
                refs[i],
                "{label}: inline row {i}"
            );
        } else {
            assert!(has_outlined, "{label}: outlined flag");
            let off = (v >> 96) as usize;
            assert_eq!(&vdata[off..off + len], refs[i], "{label}: outlined row {i}");
        }
    }
}

#[test]
fn whole_dict_all_short_mixed_and_tiled_views_parity() {
    let cases: [(&str, Vec<String>); 4] = [
        (
            "all_short_16",
            (0..2_500usize)
                .map(|i| match i % 20 {
                    0 => String::new(),
                    k => format!("k{k:02}_val"),
                })
                .collect(),
        ),
        (
            "all_short_32",
            (0..2_500usize)
                .map(|i| format!("entry_medium_len_{:02}_payload", i % 24))
                .collect(),
        ),
        (
            "mixed_16_and_long",
            (0..2_500usize)
                .map(|i| match i % 15 {
                    0 => "L".repeat(80),
                    k => format!("s{k:02}"),
                })
                .collect(),
        ),
        (
            "compressed_dict_tiled_views",
            (0..2_600usize)
                .map(|i| {
                    format!(
                        "https://cdn.example.org/service/v1/resource_{:04}/item",
                        i % 300
                    )
                })
                .collect(),
        ),
    ];

    for (label, rows) in cases {
        verify_whole_dict_decode_case(label, &rows);
    }
}

#[test]
fn whole_dict_decode_all_from_dict_parity_and_validation() {
    use crate::{AnchorMode, FrseCodec, FrseError};

    let codec = FrseCodec::default();
    let rows: Vec<String> = (0..2048)
        .map(|i| {
            format!(
                "東京データセンター/分区={:02}/項目={:03} — payload_{:03}",
                (i % 128) / 16,
                i % 128,
                i % 128
            )
        })
        .collect();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = codec.encode(&refs).expect("encode wd");
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::WholeDictionary);
    let wd = page.whole_dictionary().expect("wd");
    assert!(wd.dictionary_data().is_none(), "expected compressed dict");
    assert!(u64::from(wd.dictionary_total_bytes()) * 4 < u64::from(page.total_raw_bytes()) * 3);

    let (mut dict_data, mut dict_offsets) = (Vec::new(), Vec::new());
    wd.materialize_dict(&mut dict_data, &mut dict_offsets);
    assert_eq!(dict_data.len(), wd.dictionary_total_bytes() as usize);

    let (mut ref_data, mut ref_offsets) = (Vec::new(), Vec::new());
    page.decode().all(&mut ref_data, &mut ref_offsets);

    // Pre-filled output buffer verifies reuse overwrite semantics.
    let mut out_data = vec![0xEEu8; 32];
    let mut out_offsets = vec![99u32; 5];
    wd.decode_all_from_dict(&dict_data, &dict_offsets, &mut out_data, &mut out_offsets)
        .expect("decode_all_from_dict");
    assert_eq!(out_data, ref_data);
    assert_eq!(out_offsets, ref_offsets);

    // Invalid `dict_offsets` shapes return typed `CorruptBlock` errors instead of panicking.
    assert!(matches!(
        wd.decode_all_from_dict(
            &dict_data,
            &dict_offsets[..1],
            &mut out_data,
            &mut out_offsets
        ),
        Err(FrseError::CorruptBlock { .. })
    ));
    let mut bad_start = dict_offsets.clone();
    bad_start[0] = 1;
    assert!(matches!(
        wd.decode_all_from_dict(&dict_data, &bad_start, &mut out_data, &mut out_offsets),
        Err(FrseError::CorruptBlock { .. })
    ));
    let mut non_mono = dict_offsets.clone();
    non_mono[2] = 0;
    assert!(matches!(
        wd.decode_all_from_dict(&dict_data, &non_mono, &mut out_data, &mut out_offsets),
        Err(FrseError::CorruptBlock { .. })
    ));
    assert!(matches!(
        wd.decode_all_from_dict(
            &dict_data[..dict_data.len() - 1],
            &dict_offsets,
            &mut out_data,
            &mut out_offsets
        ),
        Err(FrseError::CorruptBlock { .. })
    ));
}

#[test]
fn direct_symbol_utf8_buf_as_page_fast_path_and_reused_indices_views_output() {
    use crate::{AnchorMode, CodecConfig, FrseCodec, ResidualMode};

    // Pure-UTF-8 `Direct + Symbol` page: `FrseBuf::as_page().is_validated_utf8()` returns `true`
    // without needing `FrsePage::open` when every emitted phrase is standalone valid UTF-8.
    let codec = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));
    let rows: Vec<String> = (0..512)
        .map(|i| match i % 2 {
            0 => format!("alpha_{i:04}_café_{}", i % 17),
            _ => format!("beta_{i:04}_Жизнь_{}", i % 19),
        })
        .collect();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = codec.encode(&refs).expect("encode direct symbol utf8");
    let page = buf.as_page();
    assert_eq!(page.anchor_mode(), AnchorMode::Direct);
    assert_eq!(page.residual_mode(), ResidualMode::Symbol);
    assert!(!page.is_ascii());
    assert!(
        page.is_validated_utf8(),
        "pure-UTF-8 Direct + Symbol FrseBuf::as_page() must hit the fast path"
    );
    let trusted = crate::FrsePage::open_trusted(buf.as_bytes()).expect("open_trusted");
    assert!(!trusted.is_validated_utf8());

    // Also verify reused `output` buffers in `indices` and `indices_views` overwrite cleanly
    // without requiring caller `.clear()`.
    let mut out_data = vec![0xDDu8; 4096];
    let mut out_views = vec![u128::MAX; 16];
    let ids = [0u32, 17, 255, 511];
    let has_ool = page
        .decode()
        .indices_views(&ids, 0, &mut out_data, &mut out_views)
        .expect("indices_views");
    assert!(has_ool);
    assert_eq!(out_views.len(), ids.len());
    let mut expected_data = Vec::new();
    let mut expected_offs = Vec::new();
    page.decode()
        .indices(&ids, &mut expected_data, &mut expected_offs)
        .expect("indices");
    assert_eq!(out_data, expected_data);
}

fn verify_views_exact(
    views: &[u128],
    data: &[u8],
    has_ool: bool,
    expected: &[&[u8]],
    buffer_id: u32,
) {
    assert_eq!(views.len(), expected.len());
    let mut saw_ool = false;
    for (row_idx, (&view, &exp)) in views.iter().zip(expected).enumerate() {
        let raw = view.to_le_bytes();
        let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        assert_eq!(len, exp.len(), "row {row_idx} length mismatch");
        if len <= 12 {
            assert_eq!(&raw[4..4 + len], exp, "row {row_idx} inline bytes mismatch");
            assert!(
                raw[4 + len..16].iter().all(|&b| b == 0),
                "row {row_idx} inline view has non-zero trailing padding: {raw:?}"
            );
        } else {
            saw_ool = true;
            assert!(has_ool, "row {row_idx} out-of-line view with has_ool=false");
            assert_eq!(&raw[4..8], &exp[..4], "row {row_idx} 4B prefix mismatch");
            let bid = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
            let off = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
            assert_eq!(bid, buffer_id, "row {row_idx} buffer_id mismatch");
            assert_eq!(
                &data[off..off + len],
                exp,
                "row {row_idx} outlined bytes mismatch"
            );
        }
    }
    assert_eq!(saw_ool, has_ool);
}

fn assert_radix_const_prefix_empty_views(label: &str, buf: &crate::FrseBuf, refs: &[&[u8]]) {
    use crate::FrsePage;

    for page in [
        buf.as_page(),
        FrsePage::open_trusted(buf.as_bytes()).expect("open_trusted"),
    ] {
        let mut data = Vec::new();
        let mut views = Vec::new();
        let has_ool = page.decode().all_views(3, &mut data, &mut views);
        verify_views_exact(&views, &data, has_ool, refs, 3);
        assert_eq!(views[0], 0u128, "{label}: empty row 0 must be zero u128");
        assert_eq!(
            views[137], 0u128,
            "{label}: empty row 137 must be zero u128"
        );

        let has_ool_range = page
            .decode()
            .range_views(0..150, 5, &mut data, &mut views)
            .expect("range_views");
        verify_views_exact(&views, &data, has_ool_range, &refs[..150], 5);
        assert_eq!(
            views[0], 0u128,
            "{label}: range empty row 0 must be zero u128"
        );
        assert_eq!(
            views[137], 0u128,
            "{label}: range empty row 137 must be zero u128"
        );
    }
}

#[test]
fn radix_views_with_const_prefix_gt_12_and_empty_row_zero_pads_inline_views() {
    use crate::{AnchorMode, CodecConfig, FrseCodec, ResidualMode};

    let codec = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // 1. Direct + Radix (unsorted high-entropy hex suffixes) with >12B const_prefix + `""`.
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
    let direct_refs: Vec<&[u8]> = direct_rows.iter().map(String::as_bytes).collect();
    let direct_buf = codec.encode(&direct_refs).expect("encode direct radix");
    assert_eq!(direct_buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert!(matches!(
        direct_buf.as_page().residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::Radix64 | ResidualMode::SkeletonNibble16
    ));
    assert_radix_const_prefix_empty_views("direct_radix", &direct_buf, &direct_refs);

    // 2. Delta16 + Radix (sorted 24-hex-char group prefix + high-entropy hex tail) with >12B
    // const_prefix + `""`.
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
    let delta_refs: Vec<&[u8]> = delta_rows.iter().map(String::as_bytes).collect();
    let delta_buf = codec.encode(&delta_refs).expect("encode delta16 radix");
    assert_eq!(delta_buf.as_page().anchor_mode(), AnchorMode::Delta16);
    assert!(matches!(
        delta_buf.as_page().residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::Radix64 | ResidualMode::SkeletonNibble16
    ));
    assert_radix_const_prefix_empty_views("delta16_radix", &delta_buf, &delta_refs);
}

#[test]
fn open_trusted_forged_total_raw_bytes_mask_and_range_views_never_corrupt() {
    use crate::{AnchorMode, CodecConfig, FrseCodec, FrseError, FrsePage, ResidualMode};

    let codec = FrseCodec::with_config(
        CodecConfig::default()
            .with_whole_dictionary(false)
            .with_checksum(false),
    );
    let rows: Vec<String> = (0..512)
        .map(|i| format!("row_payload_{i:04}_end!"))
        .collect();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = codec.encode(&refs).expect("encode framed");
    assert_ne!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    assert!(!matches!(
        buf.as_page().residual_mode(),
        ResidualMode::Raw | ResidualMode::Empty
    ));

    let mut forged = buf.as_bytes().to_vec();
    forged[12..16].copy_from_slice(&12u32.to_le_bytes());
    let page =
        FrsePage::open_trusted(&forged).expect("open_trusted accepts forged total_raw_bytes");

    let (mut data, mut views) = (Vec::new(), Vec::new());
    // (a) Full-selected tile 0 (`0..256`), tile 1 unselected -> selectivity = 50% >= 25%.
    let mask_full_tile = [u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0, 0, 0, 0];
    let has_ool = page
        .decode()
        .mask_views(&mask_full_tile, 0, &mut data, &mut views)
        .expect("forged total_raw_bytes must not trick mask_views into inline_only");
    verify_views_exact(&views, &data, has_ool, &refs[..256], 0);

    // (b) Partially selected dense tile 0 (200/256 selected) -> overall selectivity >= 25%.
    let mask_partial_dense = [u64::MAX, u64::MAX, u64::MAX, 0xFF, 0, 0, 0, 0];
    let has_ool_partial = page
        .decode()
        .mask_views(&mask_partial_dense, 0, &mut data, &mut views)
        .expect("partial dense mask_views");
    verify_views_exact(&views, &data, has_ool_partial, &refs[..200], 0);

    // (c) Sparse tile 1 inside dense mask (tile 0 full 256/256 + 8 rows in tile 1).
    let mask_sparse_tile = [u64::MAX, u64::MAX, u64::MAX, u64::MAX, 0xFF, 0, 0, 0];
    let has_ool_sparse = page
        .decode()
        .mask_views(&mask_sparse_tile, 0, &mut data, &mut views)
        .expect("sparse tile mask_views");
    let mut expected_sparse = Vec::with_capacity(264);
    expected_sparse.extend_from_slice(&refs[..256]);
    expected_sparse.extend_from_slice(&refs[256..264]);
    verify_views_exact(&views, &data, has_ool_sparse, &expected_sparse, 0);

    // (d) `range_views(0..512)` hits `decode_range_views_inline_scratch` -> `CorruptBlock`.
    assert!(matches!(
        page.decode().range_views(0..512, 0, &mut data, &mut views),
        Err(FrseError::CorruptBlock { .. })
    ));
}

#[test]
fn inline_only_tile_guards_return_corrupt_block() {
    use super::views::decode_range_views_inline_scratch;
    use super::{MaskTile, MaskTileScratch};
    use crate::page::repr::PageKind;
    use crate::{CodecConfig, FrseCodec, FrseError};

    let codec = FrseCodec::with_config(
        CodecConfig::default()
            .with_whole_dictionary(false)
            .with_checksum(false),
    );
    let rows: Vec<String> = (0..512)
        .map(|i| format!("var_row_{i:04}_{}", "x".repeat(8 + (i % 9))))
        .collect();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = codec.encode(&refs).expect("encode framed");
    let page = buf.as_page();
    let PageKind::Framed(fp) = page.kind() else {
        panic!("expected framed page");
    };
    let lens = fp.row_lens().expect("row_lens");
    let mut scratch = MaskTileScratch {
        tile_data: Vec::new(),
        tile_offs: Vec::new(),
        sparse_ids: Vec::with_capacity(256),
    };
    let (mut data, mut views) = (Vec::new(), Vec::new());
    let dec = page.decode();
    let masks: [([u64; 4], std::ops::Range<u32>, u32); 3] = [
        ([u64::MAX, u64::MAX, u64::MAX, u64::MAX], 0..256, 256),
        ([u64::MAX, u64::MAX, u64::MAX, 0xFF], 0..256, 200),
        ([0xFF, 0, 0, 0], 256..512, 8),
    ];
    for (mask, tile_range, selected) in masks {
        let tile_bytes =
            lens.offset_at(tile_range.end as usize) - lens.offset_at(tile_range.start as usize);
        assert!(matches!(
            dec.mask_views_tile_step(
                fp,
                MaskTile {
                    range: tile_range,
                    mask: &mask,
                    row_count: 256,
                    selected,
                    bytes: tile_bytes,
                },
                (0, true),
                &mut scratch,
                (&mut data, &mut views),
            ),
            Err(FrseError::CorruptBlock { .. })
        ));
    }
    views.clear();
    assert!(matches!(
        decode_range_views_inline_scratch(page, 0..1, 0, refs[0].len(), &mut views),
        Err(FrseError::CorruptBlock { .. })
    ));
}

#[test]
fn non_monotonic_row_lens_mask_returns_corrupt_block() {
    use crate::page::repr::PageKind;
    use crate::{CodecConfig, FrseCodec, FrseError, FrsePage};

    let codec = FrseCodec::with_config(
        CodecConfig::default()
            .with_whole_dictionary(false)
            .with_checksum(false),
    );
    let rows: Vec<String> = (0..512)
        .map(|i| format!("var_row_{i:04}_{}", "x".repeat(8 + (i % 9))))
        .collect();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = codec.encode(&refs).expect("encode framed");
    let PageKind::Framed(fp) = buf.as_page().kind() else {
        panic!("expected framed page");
    };
    let rl_start = fp.layout.row_lens.offset as usize;
    let mut forged = buf.as_bytes().to_vec();
    let g4_cum_pos = rl_start + 1 + 4 * 8 + 4;
    forged[g4_cum_pos..g4_cum_pos + 4].copy_from_slice(&(u32::MAX - 4).to_le_bytes());
    let page = FrsePage::open_trusted(&forged).expect("open_trusted non-monotonic row_lens");
    let mask = [u64::MAX, u64::MAX, 0, 0, u64::MAX, u64::MAX, 0, 0];
    let (mut data, mut offs, mut views) = (Vec::new(), Vec::new(), Vec::new());
    assert!(matches!(
        page.decode().mask(&mask, &mut data, &mut offs),
        Err(FrseError::CorruptBlock { .. })
    ));
    assert!(matches!(
        page.decode().mask_views(&mask, 0, &mut data, &mut views),
        Err(FrseError::CorruptBlock { .. })
    ));
}

fn assert_pinned_range_and_bulk_parity(label: &str, page: crate::FrsePage<'_>) {
    let pinned = page.into_pinned().expect("into_pinned");
    let dec = page.decode();
    let n = page.row_count();

    let (mut d_ref, mut o_ref) = (Vec::new(), Vec::new());
    let (mut d_pin, mut o_pin) = (Vec::new(), Vec::new());
    dec.all(&mut d_ref, &mut o_ref);
    pinned.all(&mut d_pin, &mut o_pin);
    assert_eq!(d_pin, d_ref, "{label}: all data");
    assert_eq!(o_pin, o_ref, "{label}: all offsets");

    let (mut vd_pin, mut v_pin) = (Vec::new(), Vec::new());
    let has_ool = pinned.all_views(7, &mut vd_pin, &mut v_pin);
    let expected_rows: Vec<Vec<u8>> = o_ref
        .windows(2)
        .map(|w| d_ref[w[0] as usize..w[1] as usize].to_vec())
        .collect();
    assert_eq!(
        materialize_german_views(&vd_pin, &v_pin, has_ool),
        expected_rows,
        "{label}: all_views"
    );

    if n > 0 {
        let r = (n / 5)..(n * 4 / 5).max(1);
        let (mut rd_ref, mut ro_ref) = (Vec::new(), Vec::new());
        let (mut rd_pin, mut ro_pin) = (Vec::new(), Vec::new());
        dec.range(r.clone(), &mut rd_ref, &mut ro_ref)
            .expect("dec range");
        pinned
            .range(r.clone(), &mut rd_pin, &mut ro_pin)
            .expect("pinned range");
        assert_eq!(rd_pin, rd_ref, "{label}: range data");
        assert_eq!(ro_pin, ro_ref, "{label}: range offsets");

        let (mut rvd, mut rv) = (Vec::new(), Vec::new());
        let r_ool = pinned
            .range_views(r, 7, &mut rvd, &mut rv)
            .expect("pinned range_views");
        let r_exp: Vec<Vec<u8>> = ro_ref
            .windows(2)
            .map(|w| rd_ref[w[0] as usize..w[1] as usize].to_vec())
            .collect();
        assert_eq!(
            materialize_german_views(&rvd, &rv, r_ool),
            r_exp,
            "{label}: range_views"
        );
    }
}

fn assert_pinned_ra_and_indices_parity(label: &str, page: crate::FrsePage<'_>) {
    use crate::FrseError;

    let pinned = page.into_pinned().expect("into_pinned");
    let dec = page.decode();
    let n = page.row_count();

    let mut r_ref = Vec::new();
    let mut r_pin = Vec::new();
    let step = (n / 32).max(1) as usize;
    for id in (0..n).step_by(step) {
        let valid_ref = dec.row(id, &mut r_ref).expect("dec row");
        let valid_pin = pinned.row(id, &mut r_pin).expect("pinned row");
        assert_eq!(valid_pin, valid_ref, "{label}: row {id} valid");
        assert_eq!(r_pin, r_ref, "{label}: row {id} bytes");

        let mut exact = vec![0xCCu8; r_ref.len()];
        let got = pinned.row_into(id, &mut exact).expect("pinned row_into");
        if valid_ref {
            assert_eq!(
                got,
                Some(u32::try_from(r_ref.len()).expect("row len fits u32")),
                "{label}: row_into {id} len"
            );
            assert_eq!(exact, r_ref, "{label}: row_into {id} bytes");
        } else {
            assert_eq!(got, None, "{label}: row_into {id} null");
        }
    }
    assert!(matches!(
        pinned.row(n, &mut r_pin),
        Err(FrseError::IdOutOfBounds { .. })
    ));

    let ids: Vec<u32> = if n == 0 {
        Vec::new()
    } else {
        (0..n.min(40))
            .map(|i: u32| (i.wrapping_mul(37) + 3) % n)
            .collect()
    };
    let (mut id_ref, mut io_ref) = (Vec::new(), Vec::new());
    let (mut id_pin, mut io_pin) = (Vec::new(), Vec::new());
    dec.indices(&ids, &mut id_ref, &mut io_ref)
        .expect("dec indices");
    pinned
        .indices(&ids, &mut id_pin, &mut io_pin)
        .expect("pinned indices");
    assert_eq!(id_pin, id_ref, "{label}: indices data");
    assert_eq!(io_pin, io_ref, "{label}: indices offsets");

    let (mut ivd, mut iv) = (Vec::new(), Vec::new());
    let i_ool = pinned
        .indices_views(&ids, 7, &mut ivd, &mut iv)
        .expect("pinned indices_views");
    let i_exp: Vec<Vec<u8>> = io_ref
        .windows(2)
        .map(|w| id_ref[w[0] as usize..w[1] as usize].to_vec())
        .collect();
    assert_eq!(
        materialize_german_views(&ivd, &iv, i_ool),
        i_exp,
        "{label}: indices_views"
    );
}

#[test]
fn pinned_page_matches_page_decoder_across_all_modes_and_edges() {
    use crate::{CodecConfig, EncodeInput, FrseCodec};

    let check = |label: &str, page: crate::FrsePage<'_>| {
        assert_pinned_range_and_bulk_parity(label, page);
        assert_pinned_ra_and_indices_parity(label, page);
    };

    let default_codec = FrseCodec::default();
    let no_wd_codec = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false));

    let empty = default_codec.encode(&[] as &[&[u8]]).expect("empty");
    check("empty", empty.as_page());
    let one = default_codec
        .encode(&[b"single_row_payload_value".as_slice()])
        .expect("one");
    check("one_row", one.as_page());
    let all_null = default_codec
        .encode_with(EncodeInput::slices(&[b"".as_slice(); 64]).with_validity(&[0u8; 8]))
        .expect("all_null");
    check("all_null", all_null.as_page());

    let wd_rows: Vec<String> = (0..1024)
        .map(|i| {
            format!(
                "https://cdn.example.com/category_{:02}/item_{:02}",
                i % 11,
                i % 7
            )
        })
        .collect();
    let wd_refs: Vec<&[u8]> = wd_rows.iter().map(String::as_bytes).collect();
    let mut wd_valid = vec![0xFFu8; 128];
    wd_valid[0] = 0b1010_1010;
    let wd_buf = default_codec
        .encode_with(EncodeInput::slices(&wd_refs).with_validity(&wd_valid))
        .expect("wd");
    check("whole_dict_nullable", wd_buf.as_page());

    let sym_rows: Vec<String> = (0..600)
        .map(|i| {
            format!(
                "https://api.service.example.org/v2/users/{i:06}/profile?lang=ja_東京_{:03}",
                (i * 19) % 997
            )
        })
        .collect();
    let sym_refs: Vec<&[u8]> = sym_rows.iter().map(String::as_bytes).collect();
    let sym_buf = no_wd_codec.encode(&sym_refs).expect("sym");
    check("framed_symbol", sym_buf.as_page());

    let uuid_rows: Vec<String> = (0..512)
        .map(|i| format!("{i:08x}-1234-5678-9abc-{:012x}", i * 7919))
        .collect();
    let uuid_refs: Vec<&[u8]> = uuid_rows.iter().map(String::as_bytes).collect();
    let uuid_buf = no_wd_codec.encode(&uuid_refs).expect("uuid");
    check("framed_radix", uuid_buf.as_page());

    let lz_rows: Vec<String> = (0..128)
        .map(|i| {
            format!(
                "{{\"id\":{i},\"payload\":\"{}\",\"tail\":\"{}\"}}",
                "abcdefghij0123456789".repeat(12),
                format!("entry_{i:04}_suffix").repeat(4)
            )
        })
        .collect();
    let lz_refs: Vec<&[u8]> = lz_rows.iter().map(String::as_bytes).collect();
    let lz_buf = no_wd_codec.encode(&lz_refs).expect("row_lz");
    check("framed_row_lz", lz_buf.as_page());
}

#[test]
fn pinned_page_matches_page_decoder_on_constant_and_folded_validity() {
    use crate::{EncodeInput, FrseCodec};

    let default_codec = FrseCodec::default();
    let const_rows = vec![b"https://constant.example.org/v2/static_endpoint".as_slice(); 3000];
    let const_buf = default_codec.encode(&const_rows).expect("const");
    assert!(const_buf.compressed_bytes() < 80);
    let mut sparse_val = vec![0u8; const_rows.len().div_ceil(8)];
    sparse_val[0] = 0b0000_0101;
    sparse_val[256] = 0xFF;
    sparse_val[374] = 0x0F;
    let const_null_buf = default_codec
        .encode_with(EncodeInput::slices(&const_rows).with_validity(&sparse_val))
        .expect("const_nullable");
    assert!(const_null_buf.as_page().layout.header().is_constant());
    assert!(const_null_buf.as_page().layout.header().folded_validity());
    for page in [const_buf.as_page(), const_null_buf.as_page()] {
        let pinned = page.into_pinned().expect("pin");
        let (mut d1, mut o1, mut d2, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        page.decode().all(&mut d1, &mut o1);
        pinned.all(&mut d2, &mut o2);
        assert_eq!((d1, o1), (d2, o2));
        let (mut vd1, mut v1, mut vd2, mut v2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let h1 = page.decode().all_views(7, &mut vd1, &mut v1);
        let h2 = pinned.all_views(7, &mut vd2, &mut v2);
        assert_eq!((h1, vd1, v1), (h2, vd2, v2));
        let ids = [0u32, 1, 2, 100, 2048, 2999];
        let (mut id1, mut io1, mut id2, mut io2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        page.decode().indices(&ids, &mut id1, &mut io1).unwrap();
        pinned.indices(&ids, &mut id2, &mut io2).unwrap();
        assert_eq!((id1, io1), (id2, io2));
    }
}

#[test]
fn phase2_folded_validity_constant_and_lex_sorted_rejections() {
    use crate::{DecodeOptions, EncodeInput, FrseCodec, FrseError, FrsePage};

    let opts = DecodeOptions::default();
    let codec = FrseCodec::default();

    // 1. Constant page filter + prune + corrupt total_raw_bytes rejection.
    let rows = vec![b"constant_alpha_value".as_slice(); 256];
    let mut val = vec![0xFFu8; 32];
    val[0] = 0b1111_1101; // row 1 is NULL
    let buf = codec
        .encode_with(EncodeInput::slices(&rows).with_validity(&val))
        .expect("encode constant");
    let page = buf.as_page();
    assert!(page.layout.header().is_constant());
    assert!(page.prune().might_contain(b"constant_alpha_value"));
    assert!(!page.prune().might_contain(b"other"));
    assert!(page.prune().might_contain_prefix(b"constant_"));
    assert!(!page.prune().might_contain_prefix(b"other_"));
    assert_eq!(
        page.compute_min_max(),
        Some((
            b"constant_alpha_value".to_vec(),
            b"constant_alpha_value".to_vec()
        ))
    );
    let mut hits = Vec::new();
    page.filter()
        .eq(b"constant_alpha_value", &mut hits)
        .unwrap();
    let count: u32 = hits.iter().map(|w| w.count_ones()).sum();
    assert_eq!(count, 255);
    page.filter().eq(b"miss", &mut hits).unwrap();
    assert!(hits.iter().all(|&w| w == 0));

    let mut bad_total = buf.as_bytes().to_vec();
    let orig_total = u32::from_le_bytes(bad_total[12..16].try_into().unwrap());
    bad_total[12..16].copy_from_slice(&(orig_total + 1).to_le_bytes());
    assert!(matches!(
        FrsePage::open(&bad_total, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));

    // 2. Unsorted symbol dictionary with FLAG_LEX_SORTED_SYMS must be rejected by open().
    let sym_table = [2u8, 0, 0, 1, 1, 1, b'z', b'a']; // "z" > "a" (unsorted!)
    let row_lens = [0u8, 1, 0, 0, 0];
    let mut residuals = vec![1u8, 0, 0, 0, 0u8, 0u8, 1, 0, 0, 0]; // stream=[0], tok_index=const(1)
    residuals.resize(residuals.len() + 16, 0); // SYMBOL_WIRE_TAIL_PAD
    let flags = (2u16 << 2)
        | crate::page::layout::FLAG_ALL_ASCII
        | crate::page::layout::FLAG_LEX_SORTED_SYMS;
    let mut wire = Vec::new();
    wire.extend_from_slice(b"FRSE");
    wire.push(1);
    wire.push((1 << 1) | (1 << 4) | (1 << 7));
    wire.extend_from_slice(&flags.to_le_bytes());
    wire.extend_from_slice(&1u32.to_le_bytes());
    wire.extend_from_slice(&1u32.to_le_bytes());
    wire.extend_from_slice(&u32::try_from(sym_table.len()).unwrap().to_le_bytes());
    wire.extend_from_slice(&u32::try_from(row_lens.len()).unwrap().to_le_bytes());
    wire.extend_from_slice(&u32::try_from(residuals.len()).unwrap().to_le_bytes());
    wire.extend_from_slice(&sym_table);
    wire.extend_from_slice(&row_lens);
    wire.extend_from_slice(&residuals);
    assert!(matches!(
        FrsePage::open(&wire, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));
}
