use super::views::{make_german_view_padded, make_inline_view_padded, make_inline_view_scalar};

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
    let (rows, bytes, suf) = unpack_delta16_view_tile_meta(
        row_lens,
        plens_ok,
        4,
        0..4,
        &mut tile_rlens,
        &mut tile_plens,
    )
    .unwrap();
    assert_eq!((rows, bytes, suf), (4, 30, 6 + 3));
}
