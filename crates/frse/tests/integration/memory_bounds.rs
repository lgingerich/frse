//! Regression tests for bounded memory usage across deserialization, zero-copy `FrseBlockRef`,
//! caller-sized decode buffers, `WholeDictionary` fallback, chunked `SymbolTable` training,
//! zero-copy zone maps, and compressed-domain query paths.

use std::ops::Bound;

use frse::{
    AnchorMode, CodecConfig, CodecError, CodecScratch, DECODE_BUFFER_PADDING, DecodeLimits,
    EncodeOptions, FrseBlock, FrseBlockRef, FrseCodec, ReadOptions, ResidualMode, RowError,
    SeedDictionary,
};

fn decode_bitmap(bitmap: &[u64], num_rows: usize) -> Vec<bool> {
    (0..num_rows)
        .map(|row_idx| ((bitmap[row_idx / 64] >> (row_idx % 64)) & 1) != 0)
        .collect()
}

fn encode_options(codec: &FrseCodec, rows: &[Option<&[u8]>]) -> FrseBlock {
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
    codec
        .encode_nullable(&slices, has_null.then_some(validity.as_slice()))
        .unwrap()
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
        let block = codec.encode(&slices).unwrap();
        let wire = block.to_bytes();

        for (label, block_ref) in [
            (
                "checksummed",
                FrseBlockRef::from_bytes_checksummed(&wire, &ReadOptions::default()).unwrap(),
            ),
            (
                "trusted",
                FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap(),
            ),
        ] {
            assert!(
                !block_ref.is_materialized(),
                "{name}/{label}: should not materialize on open"
            );
            assert_eq!(
                block_ref.total_raw_bytes().unwrap(),
                block.total_raw_bytes(),
                "{name}/{label}: total_raw_bytes mismatch"
            );
            assert_eq!(
                block_ref.decoded_buffer_len().unwrap(),
                block.decoded_buffer_len(),
                "{name}/{label}: decoded_buffer_len mismatch"
            );
            assert_eq!(block_ref.null_count(), 0);
            if block_ref.anchor_mode() != AnchorMode::WholeDictionary {
                assert_eq!(block_ref.byte_len(0).unwrap() as usize, slices[0].len());
                let last = u32::try_from(slices.len() - 1).unwrap();
                assert_eq!(
                    block_ref.byte_len(last).unwrap() as usize,
                    slices[slices.len() - 1].len()
                );
            }
            assert!(
                !block_ref.is_materialized(),
                "{name}/{label}: metadata + total_raw_bytes must stay zero-copy"
            );
        }
    }

    // Also verify nullable WholeDictionary blocks stay zero-copy for total_raw_bytes and
    // null_count.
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
    let block = encode_options(&codec, &nullable_whole_dict);
    let wire = block.to_bytes();
    let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();
    assert!(!block_ref.is_materialized());
    assert_eq!(
        block_ref.total_raw_bytes().unwrap(),
        block.total_raw_bytes()
    );
    assert_eq!(block_ref.null_count(), block.null_count());
    assert!(!block_ref.is_materialized());
}

/// `decode_all_into` succeeds with caller-sized buffers (including empty blocks) and rejects
/// buffers shorter than `decoded_buffer_len` or `row_count + 1` with `RowError::BufferTooSmall`.
#[test]
fn decode_all_into_caller_sized_buffers_and_error_paths() {
    let codec = FrseCodec::default();

    // Empty block: zero-length caller buffers succeed.
    let empty_block = codec.encode(&[]).unwrap();
    assert_eq!(empty_block.decoded_buffer_len(), 0);
    let mut empty_offsets = [99u32; 1];
    assert_eq!(
        empty_block
            .decode_all_into(&mut [], &mut empty_offsets)
            .unwrap(),
        0
    );
    assert_eq!(empty_offsets[0], 0);
    assert!(matches!(
        empty_block.decode_all_into(&mut [], &mut []),
        Err(CodecError::Row(RowError::BufferTooSmall { required: 1 }))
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

    let mut scratch = CodecScratch::new();
    for owned in &datasets {
        let opt_slices: Vec<Option<&[u8]>> = owned.iter().map(|opt| opt.as_deref()).collect();
        let block = encode_options(&codec, &opt_slices);
        let wire = block.to_bytes();
        let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();

        let mut expected_data = Vec::new();
        let mut expected_offsets = Vec::new();
        block.decode_all(&mut expected_data, &mut expected_offsets);

        let required_bytes = block.decoded_buffer_len();
        assert_eq!(
            required_bytes,
            u64::from(block.total_raw_bytes()) + u64::from(DECODE_BUFFER_PADDING)
        );
        assert_eq!(block_ref.decoded_buffer_len().unwrap(), required_bytes);
        let required_bytes = usize::try_from(required_bytes).unwrap();

        // Poisoned caller buffers ensure decode_all_into never reads stale bytes.
        let mut decoded_data = vec![0xAAu8; required_bytes];
        let mut decoded_offsets = vec![u32::MAX; block.row_count() as usize + 1];
        let written = block
            .decode_all_into(&mut decoded_data, &mut decoded_offsets)
            .unwrap();
        assert_eq!(written, block.total_raw_bytes());
        assert_eq!(&decoded_data[..written as usize], expected_data.as_slice());
        assert_eq!(decoded_offsets, expected_offsets);

        // With explicit CodecScratch.
        decoded_data.fill(0x55);
        decoded_offsets.fill(u32::MAX);
        let written_scratch = block
            .decode_all_into_with_scratch(&mut decoded_data, &mut decoded_offsets, &mut scratch)
            .unwrap();
        assert_eq!(written_scratch, block.total_raw_bytes());
        assert_eq!(
            &decoded_data[..written_scratch as usize],
            expected_data.as_slice()
        );
        assert_eq!(decoded_offsets, expected_offsets);

        // BufferTooSmall error checks on both `out` and `row_offsets`.
        assert_eq!(
            block.decode_all_into(
                &mut decoded_data[..required_bytes - 1],
                &mut decoded_offsets
            ),
            Err(CodecError::Row(RowError::BufferTooSmall {
                required: required_bytes as u64
            }))
        );
        assert_eq!(
            block.decode_all_into(
                &mut decoded_data,
                &mut decoded_offsets[..block.row_count() as usize]
            ),
            Err(CodecError::Row(RowError::BufferTooSmall {
                required: u64::from(block.row_count()) + 1
            }))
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
        trap_block.anchor_mode(),
        AnchorMode::WholeDictionary,
        "mid-encode WholeDictionary cardinality fallback should abort high-cardinality sample trap"
    );
    let wire = trap_block.to_bytes();
    let roundtrip = FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap();
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    roundtrip.decode_all(&mut decoded_data, &mut offsets);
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
    assert_eq!(low_block.anchor_mode(), AnchorMode::WholeDictionary);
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
    let big_block = codec.encode(&big_slices).unwrap();
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    big_block.decode_all(&mut decoded_data, &mut offsets);
    for (row_idx, expected) in big_slices.iter().enumerate() {
        assert_eq!(
            &decoded_data[offsets[row_idx] as usize..offsets[row_idx + 1] as usize],
            *expected
        );
    }
    assert!(
        big_block
            .starts_with(3, b"record_id=03,chunk=0000")
            .unwrap()
    );
    assert!(
        !big_block
            .starts_with(3, b"record_id=04,chunk=0000")
            .unwrap()
    );
    assert!(big_block.ends_with(5, b"region=us-west-2;\n").unwrap());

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
    let radix64_block = codec.encode(&radix64_slices).unwrap();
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
            .filter_starts_with(probe, None, &mut bitmap)
            .expect("selection mask covers every row");
        let starts_with_hits = decode_bitmap(&bitmap, radix64_slices.len());
        radix64_block
            .filter_ends_with(probe, None, &mut bitmap)
            .expect("selection mask covers every row");
        let ends_with_hits = decode_bitmap(&bitmap, radix64_slices.len());
        radix64_block
            .filter_lt(probe, None, &mut bitmap)
            .expect("selection mask covers every row");
        let less_than_hits = decode_bitmap(&bitmap, radix64_slices.len());
        for (row_idx, row) in (0u32..).zip(&radix64_slices) {
            let row_pos = row_idx as usize;
            assert_eq!(
                radix64_block.starts_with(row_idx, probe).unwrap(),
                row.starts_with(probe)
            );
            assert_eq!(starts_with_hits[row_pos], row.starts_with(probe));
            assert_eq!(
                radix64_block.ends_with(row_idx, probe).unwrap(),
                row.ends_with(probe)
            );
            assert_eq!(ends_with_hits[row_pos], row.ends_with(probe));
            assert_eq!(
                radix64_block.compare_bound(row_idx, probe).unwrap(),
                Some(row.cmp(&probe))
            );
            assert_eq!(less_than_hits[row_pos], *row < probe);
            assert_eq!(radix64_block.eq(row_idx, probe).unwrap(), *row == probe);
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
    let block = codec.encode(&slices).unwrap();

    // 4 MiB needle paired with real needles: must not eagerly allocate a 4 MiB row buffer.
    let huge_needle = vec![b'X'; 4 * 1024 * 1024];
    let small_needles: Vec<&[u8]> = vec![slices[10], huge_needle.as_slice(), slices[250]];
    let mut bitmap = Vec::new();
    block
        .filter_in(&small_needles, None, &mut bitmap)
        .expect("selection mask covers every row");
    let hits = decode_bitmap(&bitmap, slices.len());
    for (row_idx, &matched) in hits.iter().enumerate() {
        assert_eq!(matched, row_idx == 10 || row_idx == 250);
    }

    // >8 needles exercises the HashSet path alongside the huge needle.
    let mut many_needles: Vec<&[u8]> = (0..12).map(|idx| slices[idx * 20]).collect();
    many_needles.push(huge_needle.as_slice());
    block
        .filter_in(&many_needles, None, &mut bitmap)
        .expect("selection mask covers every row");
    let many_hits = decode_bitmap(&bitmap, slices.len());
    for (row_idx, &matched) in many_hits.iter().enumerate() {
        assert_eq!(matched, row_idx < 240 && row_idx % 20 == 0);
    }

    // ASCII case-insensitive equality with a huge needle must also match zero rows cleanly.
    block
        .filter_eq_ignore_ascii_case(&huge_needle, None, &mut bitmap)
        .expect("selection mask covers every row");
    assert!(bitmap.iter().all(|&word| word == 0));

    // Verify zone-map bounds (Zero-copy WholeDictAnchors, RawSpans, and Owned) + filter_between.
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
        let encoded_block = codec.encode(&row_slices).unwrap();
        let expected_min = *row_slices.iter().min().unwrap();
        let expected_max = *row_slices.iter().max().unwrap();
        assert_eq!(encoded_block.value_min(), Some(expected_min));
        assert_eq!(encoded_block.value_max(), Some(expected_max));
        // Cached zone-map path inside filter_between and filter_lt.
        encoded_block
            .filter_between(
                Bound::Included(expected_min),
                Bound::Included(expected_max),
                None,
                &mut bitmap,
            )
            .expect("selection mask covers every row");
        assert!(
            decode_bitmap(&bitmap, row_slices.len())
                .into_iter()
                .all(|matched| matched)
        );
        encoded_block
            .filter_lt(expected_min, None, &mut bitmap)
            .expect("selection mask covers every row");
        assert!(bitmap.iter().all(|&word| word == 0));
    }
}

/// Forged wire blocks with impossible anchor counts fail before allocating offsets or payload,
/// and large `WholeDictionary` dedup respects the anchor-bytes cap.
#[test]
fn wire_early_reject_bad_anchors_and_large_whole_dict_dedup() {
    // 1. Forge a Stride8Prefix block claiming anchor_count = u32::MAX (mismatch vs
    //    ceil(num_rows/8)): must fail immediately before reading offsets or payload.
    let mut bad_stride = Vec::new();
    bad_stride.extend_from_slice(b"FRSE");
    bad_stride.push(1); // version
    // anchor_mode = Stride8Prefix (1), residual_mode = Raw (5) => flags = 1 | (5 << 4)
    bad_stride.push(1 | (5 << 4));
    bad_stride.push(0); // ext_flags
    // num_rows = 16, so the expected anchor_count is 2.
    bad_stride.extend_from_slice(&16u32.to_le_bytes());
    bad_stride.extend_from_slice(&u32::MAX.to_le_bytes()); // forged anchor_count
    assert_eq!(
        FrseBlock::from_bytes(&bad_stride, &ReadOptions::default()).unwrap_err(),
        CodecError::CorruptBlock {
            detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
        }
    );

    // 2. Forge a PrefixDictionary block with anchor_count = 257 (out of 1..=256).
    let mut bad_prefix_dict = Vec::new();
    bad_prefix_dict.extend_from_slice(b"FRSE");
    bad_prefix_dict.push(1);
    bad_prefix_dict.push(2 | (5 << 4)); // PrefixDictionary (2) + Raw (5)
    bad_prefix_dict.push(0);
    bad_prefix_dict.extend_from_slice(&16u32.to_le_bytes());
    bad_prefix_dict.extend_from_slice(&257u32.to_le_bytes());
    assert_eq!(
        FrseBlock::from_bytes(&bad_prefix_dict, &ReadOptions::default()).unwrap_err(),
        CodecError::CorruptBlock {
            detail: "PrefixDictionary anchor count must be in 1..=256",
        }
    );

    // 3. Large WholeDictionary (> 65_536 anchors) exercises the compact 4 B/entry index-sort dedup
    //    path: verify valid 70_000-anchor wire succeeds and mutating 1 anchor to duplicate is
    //    rejected.
    let anchor_count = 70_000u32;
    let mut wire = Vec::new();
    wire.extend_from_slice(b"FRSE");
    wire.push(1);
    wire.push(0); // anchor_mode = WholeDictionary (0), residual_mode = Empty (0)
    wire.push(0); // ext_flags
    wire.extend_from_slice(&anchor_count.to_le_bytes());
    // Anchor table: anchor_count, PackedU32 lens (1_094 constant groups of [0x40, 5]), payload.
    wire.extend_from_slice(&anchor_count.to_le_bytes());
    let anchor_groups = anchor_count.div_ceil(64);
    wire.extend_from_slice(&(anchor_groups * 2).to_le_bytes());
    for _ in 0..anchor_groups {
        wire.extend_from_slice(&[0x40, 5]);
    }
    wire.extend_from_slice(&(anchor_count * 5).to_le_bytes());
    let anchor_data_start = wire.len();
    for anchor_idx in 0..anchor_count {
        wire.extend_from_slice(&format!("{anchor_idx:05}").into_bytes());
    }
    // MiniBlockIds: bit_width = 17 (min width for 70_000 anchors), group_count, bitmap, const IDs.
    let group_count = anchor_count.div_ceil(64);
    let bitmap_bytes = group_count.div_ceil(8);
    wire.push(17u8); // bit_width
    wire.extend_from_slice(&group_count.to_le_bytes());
    for byte_idx in 0..bitmap_bytes {
        let remaining_groups = group_count - byte_idx * 8;
        wire.push(if remaining_groups >= 8 {
            0xFF
        } else {
            (1u8 << remaining_groups) - 1
        });
    }
    // const_count = group_count constant IDs, each 3 bytes LE (= 0).
    wire.resize(wire.len() + group_count as usize * 3, 0u8);
    // packed payload length = 0.
    wire.extend_from_slice(&0u32.to_le_bytes());

    let valid_block = FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap();
    assert_eq!(valid_block.row_count(), anchor_count);
    assert_eq!(valid_block.total_raw_bytes(), anchor_count * 5);
    // Also verify zero-copy total_raw_bytes on this 70_000-anchor WholeDictionary block!
    let valid_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();
    assert!(!valid_ref.is_materialized());
    assert_eq!(valid_ref.total_raw_bytes().unwrap(), anchor_count * 5);
    assert!(!valid_ref.is_materialized());

    // Overwrite the last anchor with the first anchor ("00000") -> unsorted/duplicate must be
    // rejected.
    let last_offset = anchor_data_start + (anchor_count as usize - 1) * 5;
    wire[last_offset..last_offset + 5].copy_from_slice(b"00000");
    assert_eq!(
        FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap_err(),
        CodecError::CorruptBlock {
            detail: "WholeDictionary anchor table is not strictly sorted",
        }
    );
}

/// `ReadOptions` and `DecodeLimits` reject high-expansion `WholeDictionary` bombs and enforce
/// exact `rows_max` and `decoded_bytes_max` acceptance/rejection boundaries.
#[test]
fn read_options_and_decode_limits_reject_bombs_and_enforce_boundaries() {
    // 1. Construct a canonical ~6.4 KB WholeDictionary wire block whose 131,072 rows each reference
    //    a single 4,096-byte anchor -> 512 MiB decoded size (80,000x expansion).
    let num_rows = 131_072u32;
    let anchor_len = 4_096u16;
    let expected_raw = num_rows * u32::from(anchor_len); // 512 MiB
    let group_count = num_rows / 64; // 2,048 all-constant groups
    let mut bomb = Vec::new();
    bomb.extend_from_slice(b"FRSE");
    bomb.push(1);
    bomb.push(0); // anchor_mode = WholeDictionary (0), residual_mode = Empty (0)
    bomb.push(0); // ext_flags
    bomb.extend_from_slice(&num_rows.to_le_bytes());
    // Anchor table: 1 anchor of length 4096 (PackedU32 single group: min_code=2, bw=0, min=4096).
    bomb.extend_from_slice(&1u32.to_le_bytes());
    bomb.push(0x80);
    bomb.extend_from_slice(&anchor_len.to_le_bytes());
    bomb.extend_from_slice(&u32::from(anchor_len).to_le_bytes());
    bomb.resize(bomb.len() + usize::from(anchor_len), b'a');
    // MiniBlockIds: bit_width = 0 (1 distinct anchor), 2,048 all-constant groups.
    bomb.push(0u8);
    bomb.extend_from_slice(&group_count.to_le_bytes());
    bomb.resize(bomb.len() + group_count as usize / 8, 0xFF);
    bomb.resize(bomb.len() + group_count as usize, 0u8); // id_bytes = 1, all anchor 0
    bomb.extend_from_slice(&0u32.to_le_bytes()); // packed_wire_len = 0
    assert!(
        bomb.len() < 8_192,
        "wire bomb should be tiny: {} B",
        bomb.len()
    );

    // Tight byte budget rejects during parsing on FrseBlock::from_bytes.
    let tight_bytes = ReadOptions::new().with_decoded_bytes_max(1 << 20);
    assert!(matches!(
        FrseBlock::from_bytes(&bomb, &tight_bytes),
        Err(CodecError::LimitExceeded { .. })
    ));

    // Tight row budget rejects immediately from the 11-byte header on ALL constructors.
    let tight_rows = ReadOptions::new().with_rows_max(65_536);
    assert!(matches!(
        FrseBlock::from_bytes(&bomb, &tight_rows),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes_trusted(&bomb, &tight_rows),
        Err(CodecError::LimitExceeded { .. })
    ));

    // Trusted FrseBlockRef with tight_bytes opens in O(1), reports the true 512 MiB size with
    // zero allocation, and still refuses materialization/decode via retained DecodeLimits.
    let trusted_ref = FrseBlockRef::from_bytes_trusted(&bomb, &tight_bytes).unwrap();
    assert!(!trusted_ref.is_materialized());
    assert_eq!(trusted_ref.total_raw_bytes().unwrap(), expected_raw);
    assert!(!trusted_ref.is_materialized());
    assert!(matches!(
        trusted_ref.as_block(),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        trusted_ref.to_owned_block(),
        Err(CodecError::LimitExceeded { .. })
    ));

    // Exact boundary succeeds on the same bomb when caller explicitly opts into >= 512 MiB.
    let exact_ok = ReadOptions::new().with_limits(
        DecodeLimits::new()
            .with_rows_max(num_rows)
            .with_decoded_bytes_max(expected_raw),
    );
    let parsed_bomb = FrseBlock::from_bytes(&bomb, &exact_ok).unwrap();
    assert_eq!(parsed_bomb.total_raw_bytes(), expected_raw);

    // 2. Framed blocks (Direct, Stride8Prefix, PrefixDictionary) enforce exact row and byte
    //    boundaries.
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
    let block = codec.encode(&framed_slices).unwrap();
    assert_ne!(block.anchor_mode(), AnchorMode::WholeDictionary);
    let wire = block.to_bytes();
    let framed_num_rows = block.row_count();
    let total_raw = block.total_raw_bytes();

    // Exact boundary passes; boundary - 1 fails.
    assert!(
        FrseBlock::from_bytes(
            &wire,
            &ReadOptions::new()
                .with_rows_max(framed_num_rows)
                .with_decoded_bytes_max(total_raw),
        )
        .is_ok()
    );
    assert!(matches!(
        FrseBlock::from_bytes(
            &wire,
            &ReadOptions::new().with_rows_max(framed_num_rows - 1)
        ),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlock::from_bytes(
            &wire,
            &ReadOptions::new().with_decoded_bytes_max(total_raw - 1)
        ),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes_checksummed(
            &wire,
            &ReadOptions::new().with_rows_max(framed_num_rows - 1)
        ),
        Err(CodecError::LimitExceeded { .. })
    ));
    let checksummed_ref = FrseBlockRef::from_bytes_checksummed(
        &wire,
        &ReadOptions::new().with_decoded_bytes_max(total_raw - 1),
    )
    .unwrap();
    assert_eq!(checksummed_ref.total_raw_bytes().unwrap(), total_raw);
    assert!(matches!(
        checksummed_ref.as_block(),
        Err(CodecError::LimitExceeded { .. })
    ));

    // 3. Combined external SeedDictionary + DecodeLimits via ReadOptions.
    let seed = SeedDictionary::train(&framed_slices, &CodecConfig::default());
    let seeded_block = codec
        .encode_with_options(&framed_slices, EncodeOptions::new().with_seed(&seed))
        .unwrap();
    let seeded_wire = seeded_block.to_bytes();
    let seeded_total = seeded_block.total_raw_bytes();

    // Missing seed still returns MissingExternalSeed; tight limit rejects; valid seed+limit passes.
    assert_eq!(
        FrseBlock::from_bytes(&seeded_wire, &ReadOptions::default()).unwrap_err(),
        CodecError::MissingExternalSeed
    );
    assert!(matches!(
        FrseBlock::from_bytes(
            &seeded_wire,
            &ReadOptions::new()
                .with_seed(&seed)
                .with_decoded_bytes_max(seeded_total - 1),
        ),
        Err(CodecError::LimitExceeded { .. })
    ));
    let valid_seeded = FrseBlock::from_bytes(
        &seeded_wire,
        &ReadOptions::new()
            .with_seed(&seed)
            .with_decoded_bytes_max(seeded_total),
    )
    .unwrap();
    assert_eq!(valid_seeded.total_raw_bytes(), seeded_total);
}
