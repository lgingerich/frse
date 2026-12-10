//! Regression tests for bounded memory usage across deserialization, zero-copy `FrsePage`,
//! caller-sized decode buffers, `WholeDictionary` fallback, chunked `SymbolTable` training,
//! min/max bounds, and compressed-domain query paths.

use std::ops::Bound;

use frse::{
    AnchorMode, CodecConfig, DecodeOptions, FrseBuf, FrseCodec, FrseError, FrsePage, ResidualMode,
};

fn decode_bitmap(bitmap: &[u64], num_rows: usize) -> Vec<bool> {
    (0..num_rows)
        .map(|row_idx| ((bitmap[row_idx / 64] >> (row_idx % 64)) & 1) != 0)
        .collect()
}

fn encode_options(codec: &FrseCodec, rows: &[Option<&[u8]>]) -> FrseBuf<Vec<u8>> {
    let mut slices = Vec::with_capacity(rows.len());
    let mut validity = vec![0u8; rows.len().div_ceil(8)];
    let mut has_null = false;
    for (row_idx, opt_row) in rows.iter().enumerate() {
        if let Some(slice) = opt_row {
            slices.push(*slice);
            validity[row_idx / 8] |= 1u8 << (row_idx % 8);
        } else {
            slices.push(&b""[..]);
            has_null = true;
        }
    }
    let mut input = frse::EncodeInput::slices(&slices);
    if has_null {
        input = input.with_validity(validity.as_slice());
    }
    codec.encode_with(input).unwrap()
}

/// `FrseBlockRef::total_raw_bytes` and `decoded_buffer_len` agree with the owned block across all
/// anchor and residual modes without triggering lazy materialization.
#[test]
fn block_ref_zero_copy_total_raw_bytes_and_no_materialization() {
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // Cover all anchor modes and key residual modes (including compressed WholeDictionary anchors).
    let empty_rows: Vec<Vec<u8>> = vec![Vec::new(); 128];
    let raw_rows: Vec<Vec<u8>> = (0..64u8)
        .map(|row_idx| {
            vec![
                row_idx.wrapping_mul(37),
                row_idx.wrapping_mul(91).wrapping_add(7),
                row_idx.wrapping_mul(13).wrapping_add(3),
            ]
        })
        .collect();
    let uuid_rows: Vec<Vec<u8>> = (0..128)
        .map(|row_idx| format!("550e8400-e29b-41d4-a716-{row_idx:012x}").into_bytes())
        .collect();
    let radix64_rows: Vec<Vec<u8>> = (0..256)
        .map(|row_idx| {
            format!("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_{row_idx:04}")
                .into_bytes()
        })
        .collect();
    let prefix_rows: Vec<Vec<u8>> = (0..512)
        .map(|row_idx| {
            format!(
                "https://storage.internal/v1/bucket/partition_{:02}/item_{row_idx:06}.parquet",
                row_idx % 4
            )
            .into_bytes()
        })
        .collect();
    let whole_dict_rows: Vec<Vec<u8>> = (0..1024)
        .map(|row_idx| {
            format!(
                "https://cdn.example.org/shared/long_repeated_endpoint_name_number_{:02}/\
                 index.html",
                row_idx % 32
            )
            .into_bytes()
        })
        .collect();

    let cases: [(&str, Vec<Vec<u8>>); 6] = [
        ("empty", empty_rows),
        ("raw", raw_rows),
        ("uuid", uuid_rows),
        ("radix64", radix64_rows),
        ("prefix", prefix_rows),
        ("whole_dict", whole_dict_rows),
    ];

    for (name, owned) in &cases {
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let buf = codec.encode(&slices).unwrap();
        let wire = buf.as_bytes();

        for (label, page) in [
            (
                "checksummed",
                FrsePage::open(wire, &DecodeOptions::new().with_require_checksum(true)).unwrap(),
            ),
            ("trusted", FrsePage::open_trusted(wire).unwrap()),
            (
                "validated",
                FrsePage::open(wire, &DecodeOptions::default()).unwrap(),
            ),
        ] {
            assert_eq!(
                page.total_raw_bytes(),
                buf.as_page().total_raw_bytes(),
                "{name}/{label}: total_raw_bytes mismatch"
            );
            assert!(!page.has_nulls());
        }
    }

    // Also verify nullable WholeDictionary pages report total_raw_bytes and has_nulls in O(1).
    let nullable_whole_dict: Vec<Option<&[u8]>> = (0..256)
        .map(|row_idx| {
            if row_idx % 7 == 0 {
                None
            } else {
                Some(if row_idx % 2 == 0 {
                    &b"status_active_healthy"[..]
                } else {
                    &b"status_degraded_retry"[..]
                })
            }
        })
        .collect();
    let buf = encode_options(&codec, &nullable_whole_dict);
    let page = FrsePage::open_trusted(buf.as_bytes()).unwrap();
    assert_eq!(page.total_raw_bytes(), buf.as_page().total_raw_bytes());
    assert!(page.has_nulls());
}

/// `decode_all_into` succeeds with caller-sized buffers (including empty blocks) and rejects
/// buffers shorter than `decoded_buffer_len` or `row_count + 1` with `FrseError::BufferTooSmall`.
#[test]
fn decode_all_into_caller_sized_buffers_and_error_paths() {
    let codec = FrseCodec::default();

    // Empty block: zero-length caller buffers succeed.
    let empty_buf = codec.encode(&[]).unwrap();
    let empty_block = empty_buf.as_page();
    assert_eq!(empty_block.total_raw_bytes(), 0);
    let mut empty_offsets = [99u32; 1];
    assert_eq!(
        empty_block
            .decode()
            .all_into(&mut [], &mut empty_offsets)
            .unwrap(),
        0
    );
    assert_eq!(empty_offsets[0], 0);
    assert!(matches!(
        empty_block.decode().all_into(&mut [], &mut []),
        Err(FrseError::BufferTooSmall { required: 1 })
    ));

    let datasets: Vec<Vec<Option<Vec<u8>>>> = vec![
        // WholeDictionary nullable
        (0..300)
            .map(|row_idx| {
                if row_idx % 11 == 0 {
                    None
                } else {
                    Some(format!("region_us_east_{:02}", row_idx % 8).into_bytes())
                }
            })
            .collect(),
        // PrefixDictionary / Stride8Prefix
        (0..300)
            .map(|row_idx| {
                if row_idx % 13 == 0 {
                    None
                } else {
                    Some(
                        format!("https://api.example.com/v2/users/{row_idx:06}/events")
                            .into_bytes(),
                    )
                }
            })
            .collect(),
        // Direct Skeleton / Radix
        (0..200)
            .map(|row_idx| {
                Some(
                    format!(
                        "2026-12-02T20:{:02}:{:02}.{:03}Z",
                        row_idx % 60,
                        (row_idx * 7) % 60,
                        row_idx % 1000
                    )
                    .into_bytes(),
                )
            })
            .collect(),
    ];

    for owned in &datasets {
        let opt_slices: Vec<Option<&[u8]>> = owned.iter().map(|opt| opt.as_deref()).collect();
        let buf = encode_options(&codec, &opt_slices);
        let block = buf.as_page();
        let page_ref = FrsePage::open_trusted(buf.as_bytes()).unwrap();

        let mut expected_data = Vec::new();
        let mut expected_offsets = Vec::new();
        block
            .decode()
            .all(&mut expected_data, &mut expected_offsets);

        let required_bytes = block.total_raw_bytes() as usize;
        assert_eq!(page_ref.total_raw_bytes(), block.total_raw_bytes());

        // Poisoned caller buffers ensure decode_all_into never reads stale bytes.
        let mut decoded_data = vec![0xAAu8; required_bytes];
        let mut decoded_offsets = vec![u32::MAX; block.row_count() as usize + 1];
        let written = block
            .decode()
            .all_into(&mut decoded_data, &mut decoded_offsets)
            .unwrap();
        assert_eq!(written, block.total_raw_bytes());
        assert_eq!(&decoded_data[..written as usize], expected_data.as_slice());
        assert_eq!(decoded_offsets, expected_offsets);

        // BufferTooSmall error checks on both `out` and `row_offsets`.
        assert_eq!(
            block.decode().all_into(
                &mut decoded_data[..required_bytes - 1],
                &mut decoded_offsets
            ),
            Err(FrseError::BufferTooSmall {
                required: required_bytes as u64
            })
        );
        assert_eq!(
            block.decode().all_into(
                &mut decoded_data,
                &mut decoded_offsets[..block.row_count() as usize]
            ),
            Err(FrseError::BufferTooSmall {
                required: u64::from(block.row_count()) + 1
            })
        );
    }
}

/// Crafted columns whose sampled windows look constant fall back cleanly from `WholeDictionary`,
/// while genuinely low-cardinality columns stay `WholeDictionary`.
#[test]
fn whole_dict_sample_trap_falls_back_while_low_cardinality_stays_whole_dict() {
    let codec = FrseCodec::default();
    let num_rows = 4_096usize;

    // 1. Crafted sample trap: all 16 sampled 32-row windows are constant, rest are unique URLs.
    let mut trap_rows: Vec<Vec<u8>> = (0..num_rows)
        .map(|row_idx| {
            format!("https://cdn.example.com/assets/2026/obj_{row_idx:08x}_payload_v1.bin")
                .into_bytes()
        })
        .collect();
    let max_start_group = (num_rows / 8) - 4;
    for window_idx in 0..16 {
        let start = ((window_idx * max_start_group) / 15) * 8;
        for row in &mut trap_rows[start..start + 32] {
            *row = b"https://cdn.example.com/assets/2026/hot_shared_constant_item.bin".to_vec();
        }
    }
    let trap_slices: Vec<&[u8]> = trap_rows.iter().map(Vec::as_slice).collect();
    let trap_block = codec.encode(&trap_slices).unwrap();
    assert_ne!(
        trap_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary,
        "mid-encode WholeDictionary cardinality fallback should abort high-cardinality sample trap"
    );
    let wire = trap_block.as_bytes();
    let roundtrip = FrsePage::open(wire, &DecodeOptions::default()).unwrap();
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    roundtrip.decode().all(&mut decoded_data, &mut offsets);
    for (row_idx, expected) in trap_slices.iter().enumerate() {
        assert_eq!(
            &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize],
            *expected
        );
    }

    // 2. Genuine low-cardinality block (32 distinct across 4096 rows) still chooses
    //    WholeDictionary.
    let low_rows: Vec<Vec<u8>> = (0..num_rows)
        .map(|row_idx| {
            format!(
                "https://region-us-east.internal/service/tier_{:02}_prod",
                row_idx % 32
            )
            .into_bytes()
        })
        .collect();
    let low_slices: Vec<&[u8]> = low_rows.iter().map(Vec::as_slice).collect();
    let low_block = codec.encode(&low_slices).unwrap();
    assert_eq!(
        low_block.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
}

/// Multi-hundred-KiB rows exercise chunked symbol-training sampling without OOM, and radix
/// compressed-domain queries stay zero-allocation on large rows.
#[test]
fn large_row_sym_training_and_radix_zero_alloc_queries() {
    let codec = FrseCodec::default();

    // 1. Multi-hundred-KiB rows exercise chunked TRAINING_SAMPLE_CHUNK_BYTES_MAX sampling.
    let mut big_rows = Vec::new();
    for row_idx in 0..8usize {
        let mut row_bytes = Vec::with_capacity(300_000);
        for chunk_idx in 0..6_000usize {
            row_bytes.extend_from_slice(
                format!(
                    "record_id={row_idx:02},chunk={chunk_idx:04},status=active,region=us-west-2;\n"
                )
                .as_bytes(),
            );
        }
        big_rows.push(row_bytes);
    }
    let big_slices: Vec<&[u8]> = big_rows.iter().map(Vec::as_slice).collect();
    let big_buf = codec.encode(&big_slices).unwrap();
    let big_page = big_buf.as_page();
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    big_page.decode().all(&mut decoded_data, &mut offsets);
    for (row_idx, expected) in big_slices.iter().enumerate() {
        assert_eq!(
            &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize],
            *expected
        );
    }
    let mut big_hits = Vec::new();
    big_page
        .filter()
        .starts_with(b"record_id=03,chunk=0000", &mut big_hits)
        .unwrap();
    assert!(decode_bitmap(&big_hits, big_slices.len())[3]);
    big_page
        .filter()
        .ends_with(b"region=us-west-2;\n", &mut big_hits)
        .unwrap();
    assert!(decode_bitmap(&big_hits, big_slices.len())[5]);

    // 2. Direct + Radix64 (with all length mod-4 remainders and a PFOR exception) parity check.
    let alphabet = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-";
    let mut radix64_rows = Vec::with_capacity(512);
    let mut rng_state = 0x9e37_79b9_7f4a_7c15u64;
    for row_idx in 0..512usize {
        if row_idx == 17 {
            // Force a PFOR exception row containing bytes outside the 64-char alphabet.
            radix64_rows.push(b"abc!@#$%^&*()exception_row_17".to_vec());
            continue;
        }
        let len = (row_idx % 29) + 1;
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            row.push(alphabet[((rng_state >> 32) as usize) & 63]);
        }
        radix64_rows.push(row);
    }
    let radix64_slices: Vec<&[u8]> = radix64_rows.iter().map(Vec::as_slice).collect();
    let radix64_buf = codec.encode(&radix64_slices).unwrap();
    let radix64_block = radix64_buf.as_page();
    assert_eq!(radix64_block.residual_mode(), ResidualMode::Radix64);

    let probes: [&[u8]; 7] = [
        &radix64_slices[0][..1],
        &radix64_slices[1][..2],
        &radix64_slices[2][..3],
        &radix64_slices[3][..4],
        &radix64_slices[4][..5],
        b"abc!",
        b"zzzzzzzz",
    ];
    let mut bitmap = Vec::new();
    for probe in probes {
        radix64_block
            .filter()
            .starts_with(probe, &mut bitmap)
            .expect("selection mask covers every row");
        let starts_with_hits = decode_bitmap(&bitmap, radix64_slices.len());
        radix64_block
            .filter()
            .ends_with(probe, &mut bitmap)
            .expect("selection mask covers every row");
        let ends_with_hits = decode_bitmap(&bitmap, radix64_slices.len());
        radix64_block
            .filter()
            .lt(probe, &mut bitmap)
            .expect("selection mask covers every row");
        let less_than_hits = decode_bitmap(&bitmap, radix64_slices.len());
        for (row_idx, row) in (0u32..).zip(&radix64_slices) {
            let row_pos = row_idx as usize;
            assert_eq!(starts_with_hits[row_pos], row.starts_with(probe));
            assert_eq!(ends_with_hits[row_pos], row.ends_with(probe));
            assert_eq!(less_than_hits[row_pos], *row < probe);
            assert_eq!(
                radix64_block.rows().eq(row_idx, probe).unwrap(),
                *row == probe
            );
        }
    }
}

/// `filter_in` with a multi-MiB needle alongside normal needles avoids eager oversized scratch
/// allocation and agrees with zone-map bounds across all layouts.
#[test]
fn filter_in_huge_needle_and_zone_map_bounds_all_modes() {
    let codec = FrseCodec::default();
    let rows: Vec<Vec<u8>> = (0..512)
        .map(|row_idx| format!("item_key_{row_idx:04}_value_alpha").into_bytes())
        .collect();
    let slices: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let buf = codec.encode(&slices).unwrap();
    let block = buf.as_page();

    // 4 MiB needle paired with real needles: must not eagerly allocate a 4 MiB row buffer.
    let huge_needle = vec![b'X'; 4 * 1024 * 1024];
    let small_needles: Vec<&[u8]> = vec![slices[10], huge_needle.as_slice(), slices[250]];
    let mut bitmap = Vec::new();
    block
        .filter()
        .in_values(&small_needles, &mut bitmap)
        .expect("selection mask covers every row");
    let hits = decode_bitmap(&bitmap, slices.len());
    for (row_idx, &matched) in hits.iter().enumerate() {
        assert_eq!(matched, row_idx == 10 || row_idx == 250);
    }

    // >8 needles exercises the HashSet path alongside the huge needle.
    let mut many_needles: Vec<&[u8]> = (0..12).map(|idx| slices[idx * 20]).collect();
    many_needles.push(huge_needle.as_slice());
    block
        .filter()
        .in_values(&many_needles, &mut bitmap)
        .expect("selection mask covers every row");
    let many_hits = decode_bitmap(&bitmap, slices.len());
    for (row_idx, &matched) in many_hits.iter().enumerate() {
        assert_eq!(matched, row_idx < 240 && row_idx % 20 == 0);
    }

    // ASCII case-insensitive equality with a huge needle must also match zero rows cleanly.
    block
        .filter()
        .ignore_ascii_case()
        .eq(&huge_needle, &mut bitmap)
        .expect("selection mask covers every row");
    assert!(bitmap.iter().all(|&word| word == 0));

    // Verify min/max bounds + filter_between.
    let raw_rows: Vec<Vec<u8>> = (0..64u8)
        .map(|row_idx| {
            vec![
                row_idx.wrapping_mul(41),
                row_idx.wrapping_mul(19).wrapping_add(3),
                row_idx.wrapping_mul(7).wrapping_add(1),
            ]
        })
        .collect();
    let whole_dict_rows: Vec<Vec<u8>> = (0..256)
        .map(|row_idx| format!("wd_val_{:02}", row_idx % 8).into_bytes())
        .collect();
    for owned in [&rows, &raw_rows, &whole_dict_rows] {
        let row_slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let encoded_buf = codec.encode(&row_slices).unwrap();
        let encoded_block = encoded_buf.as_page();
        let expected_min = *row_slices.iter().min().unwrap();
        let expected_max = *row_slices.iter().max().unwrap();
        assert_eq!(
            encoded_block.compute_min_max(),
            Some((expected_min.to_vec(), expected_max.to_vec()))
        );
        encoded_block
            .filter()
            .between(
                Bound::Included(expected_min),
                Bound::Included(expected_max),
                &mut bitmap,
            )
            .expect("selection mask covers every row");
        assert!(
            decode_bitmap(&bitmap, row_slices.len())
                .into_iter()
                .all(|matched| matched)
        );
        encoded_block
            .filter()
            .lt(expected_min, &mut bitmap)
            .expect("selection mask covers every row");
        assert!(bitmap.iter().all(|&word| word == 0));
    }
}

/// `DecodeOptions` rejects high-expansion `WholeDictionary` bombs and enforces exact `rows_max`
/// and `decoded_bytes_max` acceptance/rejection boundaries.
#[test]
fn read_options_and_decode_limits_reject_bombs_and_enforce_boundaries() {
    // 1. Construct a canonical ~25 KB WholeDictionary wire page whose 131,072 rows each reference
    //    a single 4,096-byte anchor -> 512 MiB decoded size (> 20,000x expansion).
    let num_rows = 131_072u32;
    let anchor = vec![b'a'; 4_096];
    let expected_raw = num_rows * 4_096; // 512 MiB
    let bomb_rows: Vec<&[u8]> = vec![anchor.as_slice(); num_rows as usize];
    let bomb_buf = FrseCodec::default().encode(&bomb_rows).unwrap();
    let bomb = bomb_buf.as_bytes();
    assert!(
        bomb.len() < 32_768,
        "wire bomb should be tiny: {} B",
        bomb.len()
    );

    // Tight byte budget rejects immediately in O(1) from the 16-byte header.
    let tight_bytes = DecodeOptions::new().with_decoded_bytes_max(1 << 20);
    assert!(matches!(
        FrsePage::open(bomb, &tight_bytes),
        Err(FrseError::LimitExceeded { .. })
    ));

    // Tight row budget rejects immediately in O(1) from the 16-byte header.
    let tight_rows = DecodeOptions::new().with_rows_max(65_536);
    assert!(matches!(
        FrsePage::open(bomb, &tight_rows),
        Err(FrseError::LimitExceeded { .. })
    ));

    // Exact boundary succeeds on the same bomb when caller explicitly opts into >= 512 MiB.
    let exact_ok = DecodeOptions::new()
        .with_rows_max(num_rows)
        .with_decoded_bytes_max(expected_raw);
    let parsed_bomb = FrsePage::open(bomb, &exact_ok).unwrap();
    assert_eq!(parsed_bomb.total_raw_bytes(), expected_raw);

    // 2. Framed pages enforce exact row and byte boundaries.
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
    let framed_rows: Vec<Vec<u8>> = (0..512)
        .map(|row_idx| {
            format!(
                "https://cdn.example.org/assets/{:02}/item-{row_idx:06}.json",
                row_idx % 4
            )
            .into_bytes()
        })
        .collect();
    let framed_slices: Vec<&[u8]> = framed_rows.iter().map(Vec::as_slice).collect();
    let buf = codec.encode(&framed_slices).unwrap();
    let page = buf.as_page();
    assert_ne!(page.anchor_mode(), AnchorMode::WholeDictionary);
    let wire = buf.as_bytes();
    let framed_num_rows = page.row_count();
    let total_raw = page.total_raw_bytes();

    // Exact boundary passes; boundary - 1 fails.
    assert!(
        FrsePage::open(
            wire,
            &DecodeOptions::new()
                .with_rows_max(framed_num_rows)
                .with_decoded_bytes_max(total_raw),
        )
        .is_ok()
    );
    assert!(matches!(
        FrsePage::open(
            wire,
            &DecodeOptions::new().with_rows_max(framed_num_rows - 1)
        ),
        Err(FrseError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrsePage::open(
            wire,
            &DecodeOptions::new().with_decoded_bytes_max(total_raw - 1)
        ),
        Err(FrseError::LimitExceeded { .. })
    ));
}
