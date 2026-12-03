//! Regression tests for bounded memory usage across deserialization, zero-copy `FrseBlockRef`,
//! caller-sized decode buffers, `WholeDict` fallback, chunked `SymDict` training, zero-copy
//! zone maps, and compressed-domain query paths.

use frse::{
    AnchorMode, CodecConfig, CodecError, CodecScratch, DECODE_BUFFER_PADDING, DecodeLimits,
    FrseBlock, FrseBlockRef, FrseCodec, ReadOptions, ResidualMode, SeedDictionary,
};

fn decode_bitmap(bm: &[u64], n: usize) -> Vec<bool> {
    (0..n)
        .map(|i| ((bm[i / 64] >> (i % 64)) & 1) != 0)
        .collect()
}

fn encode_options(codec: &FrseCodec, rows: &[Option<&[u8]>]) -> FrseBlock {
    let mut slices = Vec::with_capacity(rows.len());
    let mut validity = vec![0u8; rows.len().div_ceil(8)];
    let mut has_null = false;
    for (i, opt) in rows.iter().enumerate() {
        if let Some(s) = opt {
            slices.push(*s);
            validity[i / 8] |= 1u8 << (i % 8);
        } else {
            slices.push(&b""[..]);
            has_null = true;
        }
    }
    codec
        .encode_nullable(&slices, has_null.then_some(validity.as_slice()))
        .unwrap()
}

#[test]
fn block_ref_zero_copy_total_raw_bytes_and_no_materialization() {
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));

    // Cover all anchor modes and key residual modes (including compressed WholeDict anchors).
    let empty_rows: Vec<Vec<u8>> = vec![Vec::new(); 128];
    let raw_rows: Vec<Vec<u8>> = (0..64)
        .map(|i| vec![(i * 37) as u8, (i * 91 + 7) as u8, (i * 13 + 3) as u8])
        .collect();
    let uuid_rows: Vec<Vec<u8>> = (0..128)
        .map(|i| format!("550e8400-e29b-41d4-a716-{i:012x}").into_bytes())
        .collect();
    let r64_rows: Vec<Vec<u8>> = (0..256)
        .map(|i| {
            format!("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_{i:04}")
                .into_bytes()
        })
        .collect();
    let prefix_rows: Vec<Vec<u8>> = (0..512)
        .map(|i| {
            format!(
                "https://storage.internal/v1/bucket/partition_{:02}/item_{i:06}.parquet",
                i % 4
            )
            .into_bytes()
        })
        .collect();
    let wd_rows: Vec<Vec<u8>> = (0..1024)
        .map(|i| {
            format!(
                "https://cdn.example.org/shared/long_repeated_endpoint_name_number_{:02}/index.html",
                i % 32
            )
            .into_bytes()
        })
        .collect();

    let cases: [(&str, Vec<Vec<u8>>); 6] = [
        ("empty", empty_rows),
        ("raw", raw_rows),
        ("uuid", uuid_rows),
        ("radix64", r64_rows),
        ("prefix", prefix_rows),
        ("whole_dict", wd_rows),
    ];

    for (name, owned) in &cases {
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let blk = codec.encode(&slices).unwrap();
        let wire = blk.to_bytes();

        for (label, bref) in [
            (
                "from_bytes",
                FrseBlockRef::from_bytes(&wire, &ReadOptions::default()).unwrap(),
            ),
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
                !bref.is_materialized(),
                "{name}/{label}: should not materialize on open"
            );
            assert_eq!(
                bref.total_raw_bytes().unwrap(),
                blk.total_raw_bytes(),
                "{name}/{label}: total_raw_bytes mismatch"
            );
            assert_eq!(
                bref.decoded_buffer_len().unwrap(),
                blk.decoded_buffer_len(),
                "{name}/{label}: decoded_buffer_len mismatch"
            );
            assert_eq!(bref.null_count(), 0);
            if bref.anchor_mode() != AnchorMode::WholeDict {
                assert_eq!(bref.byte_len(0).unwrap(), slices[0].len());
                assert_eq!(
                    bref.byte_len(slices.len() - 1).unwrap(),
                    slices[slices.len() - 1].len()
                );
            }
            assert!(
                !bref.is_materialized(),
                "{name}/{label}: metadata + total_raw_bytes must stay zero-copy"
            );
        }
    }

    // Also verify nullable WholeDict blocks stay zero-copy for total_raw_bytes and null_count.
    let nullable_wd: Vec<Option<&[u8]>> = (0..256)
        .map(|i| {
            if i % 7 == 0 {
                None
            } else {
                Some(if i % 2 == 0 {
                    &b"status_active_healthy"[..]
                } else {
                    &b"status_degraded_retry"[..]
                })
            }
        })
        .collect();
    let blk = encode_options(&codec, &nullable_wd);
    let wire = blk.to_bytes();
    let bref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();
    assert!(!bref.is_materialized());
    assert_eq!(bref.total_raw_bytes().unwrap(), blk.total_raw_bytes());
    assert_eq!(bref.null_count(), blk.null_count());
    assert!(!bref.is_materialized());
}

#[test]
fn decode_all_into_caller_sized_buffers_and_error_paths() {
    let codec = FrseCodec::default();

    // Empty block: zero-length caller buffers succeed.
    let empty = codec.encode(&[]).unwrap();
    assert_eq!(empty.decoded_buffer_len(), 0);
    let mut off_empty = [99u32; 1];
    assert_eq!(empty.decode_all_into(&mut [], &mut off_empty).unwrap(), 0);
    assert_eq!(off_empty[0], 0);
    assert!(matches!(
        empty.decode_all_into(&mut [], &mut []),
        Err(CodecError::BufferTooSmall {
            required: 1,
            provided: 0
        })
    ));

    let datasets: Vec<Vec<Option<Vec<u8>>>> = vec![
        // WholeDict nullable
        (0..300)
            .map(|i| {
                if i % 11 == 0 {
                    None
                } else {
                    Some(format!("region_us_east_{:02}", i % 8).into_bytes())
                }
            })
            .collect(),
        // PrefixDict / Stride8Prefix
        (0..300)
            .map(|i| {
                if i % 13 == 0 {
                    None
                } else {
                    Some(format!("https://api.example.com/v2/users/{i:06}/events").into_bytes())
                }
            })
            .collect(),
        // Direct Skeleton / Radix
        (0..200)
            .map(|i| {
                Some(
                    format!(
                        "2026-12-02T20:{:02}:{:02}.{:03}Z",
                        i % 60,
                        (i * 7) % 60,
                        i % 1000
                    )
                    .into_bytes(),
                )
            })
            .collect(),
    ];

    let mut scratch = CodecScratch::new();
    for owned in &datasets {
        let opt_slices: Vec<Option<&[u8]>> = owned.iter().map(|o| o.as_deref()).collect();
        let blk = encode_options(&codec, &opt_slices);
        let wire = blk.to_bytes();
        let bref = FrseBlockRef::from_bytes(&wire, &ReadOptions::default()).unwrap();

        let mut ref_out = Vec::new();
        let mut ref_offs = Vec::new();
        blk.decode_all(&mut ref_out, &mut ref_offs);

        let need_bytes = blk.decoded_buffer_len();
        assert_eq!(need_bytes, blk.total_raw_bytes() + DECODE_BUFFER_PADDING);
        assert_eq!(bref.decoded_buffer_len().unwrap(), need_bytes);

        // Poisoned caller buffers ensure decode_all_into never reads stale bytes.
        let mut out = vec![0xAAu8; need_bytes];
        let mut offs = vec![u32::MAX; blk.num_rows() + 1];
        let written = blk.decode_all_into(&mut out, &mut offs).unwrap();
        assert_eq!(written, blk.total_raw_bytes());
        assert_eq!(&out[..written], ref_out.as_slice());
        assert_eq!(offs, ref_offs);

        // With explicit CodecScratch.
        out.fill(0x55);
        offs.fill(u32::MAX);
        let written2 = blk
            .decode_all_into_with_scratch(&mut out, &mut offs, &mut scratch)
            .unwrap();
        assert_eq!(written2, blk.total_raw_bytes());
        assert_eq!(&out[..written2], ref_out.as_slice());
        assert_eq!(offs, ref_offs);

        // Via FrseBlockRef::decode_all_into.
        out.fill(0x33);
        offs.fill(u32::MAX);
        let written3 = bref.decode_all_into(&mut out, &mut offs).unwrap();
        assert_eq!(written3, blk.total_raw_bytes());
        assert_eq!(&out[..written3], ref_out.as_slice());
        assert_eq!(offs, ref_offs);

        // BufferTooSmall error checks on both `out` and `row_offsets`.
        assert_eq!(
            blk.decode_all_into(&mut out[..need_bytes - 1], &mut offs),
            Err(CodecError::BufferTooSmall {
                required: need_bytes,
                provided: need_bytes - 1,
            })
        );
        assert_eq!(
            blk.decode_all_into(&mut out, &mut offs[..blk.num_rows()]),
            Err(CodecError::BufferTooSmall {
                required: blk.num_rows() + 1,
                provided: blk.num_rows(),
            })
        );
    }
}

#[test]
fn whole_dict_sample_trap_falls_back_while_low_cardinality_stays_whole_dict() {
    let codec = FrseCodec::default();
    let n = 4_096usize;

    // 1. Crafted sample trap: all 16 sampled 32-row windows are constant, rest are unique URLs.
    let mut trap_rows: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            format!("https://cdn.example.com/assets/2026/obj_{i:08x}_payload_v1.bin").into_bytes()
        })
        .collect();
    let max_start_8g = (n / 8) - 4;
    for c in 0..16 {
        let start = ((c * max_start_8g) / 15) * 8;
        for r in &mut trap_rows[start..start + 32] {
            *r = b"https://cdn.example.com/assets/2026/hot_shared_constant_item.bin".to_vec();
        }
    }
    let trap_slices: Vec<&[u8]> = trap_rows.iter().map(Vec::as_slice).collect();
    let trap_blk = codec.encode(&trap_slices).unwrap();
    assert_ne!(
        trap_blk.anchor_mode(),
        AnchorMode::WholeDict,
        "mid-encode WholeDict cardinality fallback should abort high-cardinality sample trap"
    );
    let wire = trap_blk.to_bytes();
    let rt = FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    rt.decode_all(&mut out, &mut offs);
    for (i, want) in trap_slices.iter().enumerate() {
        assert_eq!(&out[offs[i] as usize..offs[i + 1] as usize], *want);
    }

    // 2. Genuine low-cardinality block (32 distinct across 4096 rows) still chooses WholeDict.
    let low_rows: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            format!(
                "https://region-us-east.internal/service/tier_{:02}_prod",
                i % 32
            )
            .into_bytes()
        })
        .collect();
    let low_slices: Vec<&[u8]> = low_rows.iter().map(Vec::as_slice).collect();
    let low_blk = codec.encode(&low_slices).unwrap();
    assert_eq!(low_blk.anchor_mode(), AnchorMode::WholeDict);
}

#[test]
fn large_row_sym_training_and_radix_zero_alloc_queries() {
    let codec = FrseCodec::default();

    // 1. Multi-hundred-KiB rows exercise chunked MAX_TRAINING_SAMPLE_CHUNK_BYTES sampling.
    let mut big_rows = Vec::new();
    for i in 0..8usize {
        let mut s = Vec::with_capacity(300_000);
        for j in 0..6_000usize {
            s.extend_from_slice(
                format!("record_id={i:02},chunk={j:04},status=active,region=us-west-2;\n")
                    .as_bytes(),
            );
        }
        big_rows.push(s);
    }
    let big_slices: Vec<&[u8]> = big_rows.iter().map(Vec::as_slice).collect();
    let big_blk = codec.encode(&big_slices).unwrap();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    big_blk.decode_all(&mut out, &mut offs);
    for (i, want) in big_slices.iter().enumerate() {
        assert_eq!(&out[offs[i] as usize..offs[i + 1] as usize], *want);
    }
    assert!(big_blk.starts_with(3, b"record_id=03,chunk=0000").unwrap());
    assert!(!big_blk.starts_with(3, b"record_id=04,chunk=0000").unwrap());
    assert!(big_blk.ends_with(5, b"region=us-west-2;\n").unwrap());

    // 2. Direct + Radix64 (with all length mod-4 remainders and a PFOR exception) parity check.
    let alpha = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_-";
    let mut r64_rows = Vec::with_capacity(512);
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..512usize {
        if i == 17 {
            // Force a PFOR exception row containing bytes outside the 64-char alphabet.
            r64_rows.push(b"abc!@#$%^&*()exception_row_17".to_vec());
            continue;
        }
        let len = (i % 29) + 1;
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            row.push(alpha[((x >> 32) as usize) & 63]);
        }
        r64_rows.push(row);
    }
    let r64_slices: Vec<&[u8]> = r64_rows.iter().map(Vec::as_slice).collect();
    let r64_blk = codec.encode(&r64_slices).unwrap();
    assert_eq!(r64_blk.residual_mode(), ResidualMode::Radix64);

    let probes: [&[u8]; 7] = [
        &r64_slices[0][..1],
        &r64_slices[1][..2],
        &r64_slices[2][..3],
        &r64_slices[3][..4],
        &r64_slices[4][..5],
        b"abc!",
        b"zzzzzzzz",
    ];
    let mut bm = Vec::new();
    for probe in probes {
        r64_blk.filter_starts_with(probe, None, &mut bm);
        let got_sw = decode_bitmap(&bm, r64_slices.len());
        r64_blk.filter_ends_with(probe, None, &mut bm);
        let got_ew = decode_bitmap(&bm, r64_slices.len());
        r64_blk.filter_lt(probe, None, &mut bm);
        let got_lt = decode_bitmap(&bm, r64_slices.len());
        for (i, row) in r64_slices.iter().enumerate() {
            assert_eq!(
                r64_blk.starts_with(i, probe).unwrap(),
                row.starts_with(probe)
            );
            assert_eq!(got_sw[i], row.starts_with(probe));
            assert_eq!(r64_blk.ends_with(i, probe).unwrap(), row.ends_with(probe));
            assert_eq!(got_ew[i], row.ends_with(probe));
            assert_eq!(r64_blk.cmp_bound(i, probe).unwrap(), Some(row.cmp(&probe)));
            assert_eq!(got_lt[i], *row < probe);
            assert_eq!(r64_blk.eq(i, probe).unwrap(), *row == probe);
        }
    }
}

#[test]
fn filter_in_huge_needle_and_zone_map_bounds_all_modes() {
    let codec = FrseCodec::default();
    let rows: Vec<Vec<u8>> = (0..512)
        .map(|i| format!("item_key_{i:04}_value_alpha").into_bytes())
        .collect();
    let slices: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let blk = codec.encode(&slices).unwrap();

    // 4 MiB needle paired with real needles: must not eagerly allocate a 4 MiB row buffer.
    let huge = vec![b'X'; 4 * 1024 * 1024];
    let small_needles: Vec<&[u8]> = vec![slices[10], huge.as_slice(), slices[250]];
    let mut bm = Vec::new();
    blk.filter_in(&small_needles, None, &mut bm);
    let hits = decode_bitmap(&bm, slices.len());
    for (i, &h) in hits.iter().enumerate() {
        assert_eq!(h, i == 10 || i == 250);
    }

    // >8 needles exercises the HashSet path alongside the huge needle.
    let mut many_needles: Vec<&[u8]> = (0..12).map(|k| slices[k * 20]).collect();
    many_needles.push(huge.as_slice());
    blk.filter_in(&many_needles, None, &mut bm);
    let hits2 = decode_bitmap(&bm, slices.len());
    for (i, &h) in hits2.iter().enumerate() {
        assert_eq!(h, i < 240 && i % 20 == 0);
    }

    // ASCII case-insensitive equality with a huge needle must also match zero rows cleanly.
    blk.filter_eq_ignore_ascii_case(&huge, None, &mut bm);
    assert!(bm.iter().all(|&w| w == 0));

    // Verify zone-map bounds (Zero-copy WholeDictAnchors, RawSpans, and Owned) + filter_between.
    let raw_rows: Vec<Vec<u8>> = (0..64)
        .map(|i| vec![(i * 41) as u8, (i * 19 + 3) as u8, (i * 7 + 1) as u8])
        .collect();
    let wd_rows: Vec<Vec<u8>> = (0..256)
        .map(|i| format!("wd_val_{:02}", i % 8).into_bytes())
        .collect();
    for owned in [&rows, &raw_rows, &wd_rows] {
        let sl: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let b = codec.encode(&sl).unwrap();
        let want_min = *sl.iter().min().unwrap();
        let want_max = *sl.iter().max().unwrap();
        assert_eq!(b.min_value(), Some(want_min));
        assert_eq!(b.max_value(), Some(want_max));
        // Cached zone-map path inside filter_between and filter_lt.
        b.filter_between(want_min, want_max, true, true, None, &mut bm);
        assert!(decode_bitmap(&bm, sl.len()).into_iter().all(|v| v));
        b.filter_lt(want_min, None, &mut bm);
        assert!(bm.iter().all(|&w| w == 0));
    }
}

#[test]
fn wire_early_reject_bad_anchors_and_large_whole_dict_dedup() {
    // 1. Forge a Stride8Prefix block claiming n_anc = u32::MAX (mismatch vs ceil(num_rows/8)):
    //    must fail immediately before reading offsets or payload.
    let mut bad_stride = Vec::new();
    bad_stride.extend_from_slice(b"FRSE");
    bad_stride.push(1); // version
    // anchor_mode = Stride8Prefix (1), residual_mode = Raw (5) => flags = 1 | (5 << 4)
    bad_stride.push(1 | (5 << 4));
    bad_stride.push(0); // ext_flags
    bad_stride.extend_from_slice(&16u32.to_le_bytes()); // num_rows = 16 -> expected n_anc = 2
    bad_stride.extend_from_slice(&u32::MAX.to_le_bytes()); // forged n_anc
    assert_eq!(
        FrseBlock::from_bytes(&bad_stride, &ReadOptions::default()).unwrap_err(),
        CodecError::CorruptBlock {
            detail: "Stride8Prefix anchor count does not match ceil(num_rows / 8)",
        }
    );

    // 2. Forge a PrefixDict block with n_anc = 257 (out of 1..=256).
    let mut bad_pdict = Vec::new();
    bad_pdict.extend_from_slice(b"FRSE");
    bad_pdict.push(1);
    bad_pdict.push(2 | (5 << 4)); // PrefixDict (2) + Raw (5)
    bad_pdict.push(0);
    bad_pdict.extend_from_slice(&16u32.to_le_bytes());
    bad_pdict.extend_from_slice(&257u32.to_le_bytes());
    assert_eq!(
        FrseBlock::from_bytes(&bad_pdict, &ReadOptions::default()).unwrap_err(),
        CodecError::CorruptBlock {
            detail: "PrefixDict anchor count must be in 1..=256",
        }
    );

    // 3. Large WholeDict (> 65_536 anchors) exercises the compact 4 B/entry index-sort dedup path:
    //    verify valid 70_000-anchor wire succeeds and mutating 1 anchor to duplicate is rejected.
    let n_anc = 70_000usize;
    let mut wire = Vec::new();
    wire.extend_from_slice(b"FRSE");
    wire.push(1);
    wire.push(0); // anchor_mode = WholeDict (0), residual_mode = Empty (0)
    wire.push(0); // ext_flags
    wire.extend_from_slice(&(n_anc as u32).to_le_bytes());
    // Anchor table: n_anc, compact_u32_lens (width = 1 byte, every anchor len = 5), payload.
    wire.extend_from_slice(&(n_anc as u32).to_le_bytes());
    wire.push(1); // compact width = 1
    wire.resize(wire.len() + n_anc, 5u8);
    wire.extend_from_slice(&((n_anc * 5) as u32).to_le_bytes());
    let anchor_data_start = wire.len();
    for i in 0..n_anc {
        wire.extend_from_slice(&format!("{i:05}").into_bytes());
    }
    // MiniBlockIds: bit_width = 17 (min width for 70_000 anchors), n_groups, bitmap, const IDs.
    let n_groups = n_anc.div_ceil(64);
    let bmap_bytes = n_groups.div_ceil(8);
    wire.push(17u8); // bit_width
    wire.extend_from_slice(&(n_groups as u32).to_le_bytes());
    for g in 0..bmap_bytes {
        let rem = n_groups - g * 8;
        wire.push(if rem >= 8 { 0xFF } else { (1u8 << rem) - 1 });
    }
    // n_const = n_groups constant IDs, each 3 bytes LE (= 0).
    wire.resize(wire.len() + n_groups * 3, 0u8);
    // packed payload length = 0.
    wire.extend_from_slice(&0u32.to_le_bytes());

    let ok_blk = FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap();
    assert_eq!(ok_blk.num_rows(), n_anc);
    assert_eq!(ok_blk.total_raw_bytes(), n_anc * 5);
    // Also verify zero-copy total_raw_bytes on this 70_000-anchor WholeDict block!
    let ok_ref = FrseBlockRef::from_bytes_trusted(&wire, &ReadOptions::default()).unwrap();
    assert!(!ok_ref.is_materialized());
    assert_eq!(ok_ref.total_raw_bytes().unwrap(), n_anc * 5);
    assert!(!ok_ref.is_materialized());

    // Overwrite the last anchor with the first anchor ("00000") -> duplicate must be rejected.
    let last_off = anchor_data_start + (n_anc - 1) * 5;
    wire[last_off..last_off + 5].copy_from_slice(b"00000");
    assert_eq!(
        FrseBlock::from_bytes(&wire, &ReadOptions::default()).unwrap_err(),
        CodecError::CorruptBlock {
            detail: "WholeDict anchor table contains duplicate values",
        }
    );
}

#[test]
fn read_options_and_decode_limits_reject_bombs_and_enforce_boundaries() {
    // 1. Construct a canonical ~6.4 KB WholeDict wire block whose 131,072 rows each reference
    //    a single 4,096-byte anchor -> 512 MiB decoded size (80,000x expansion).
    let num_rows = 131_072usize;
    let anc_len = 4_096usize;
    let expected_raw = num_rows * anc_len; // 512 MiB
    let n_groups = num_rows / 64; // 2,048 all-constant groups
    let mut bomb = Vec::new();
    bomb.extend_from_slice(b"FRSE");
    bomb.push(1);
    bomb.push(0); // anchor_mode = WholeDict (0), residual_mode = Empty (0)
    bomb.push(0); // ext_flags
    bomb.extend_from_slice(&(num_rows as u32).to_le_bytes());
    // Anchor table: 1 anchor of length 4096 (compact_u32 width = 2).
    bomb.extend_from_slice(&1u32.to_le_bytes());
    bomb.push(2);
    bomb.extend_from_slice(&(anc_len as u16).to_le_bytes());
    bomb.extend_from_slice(&(anc_len as u32).to_le_bytes());
    bomb.resize(bomb.len() + anc_len, b'a');
    // MiniBlockIds: bit_width = 0 (1 distinct anchor), 2,048 all-constant groups.
    bomb.push(0u8);
    bomb.extend_from_slice(&(n_groups as u32).to_le_bytes());
    bomb.resize(bomb.len() + n_groups / 8, 0xFF);
    bomb.resize(bomb.len() + n_groups, 0u8); // id_bytes = 1, all anchor 0
    bomb.extend_from_slice(&0u32.to_le_bytes()); // packed_wire_len = 0
    assert!(
        bomb.len() < 8_192,
        "wire bomb should be tiny: {} B",
        bomb.len()
    );

    // Tight byte budget rejects during parsing on both FrseBlock::from_bytes and FrseBlockRef::from_bytes.
    let tight_bytes = ReadOptions::new().with_max_decoded_bytes(1 << 20);
    assert!(matches!(
        FrseBlock::from_bytes(&bomb, &tight_bytes),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes(&bomb, &tight_bytes),
        Err(CodecError::LimitExceeded { .. })
    ));

    // Tight row budget rejects immediately from the 11-byte header on ALL constructors.
    let tight_rows = ReadOptions::new().with_max_rows(65_536);
    assert!(matches!(
        FrseBlock::from_bytes(&bomb, &tight_rows),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes(&bomb, &tight_rows),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes_trusted(&bomb, &tight_rows),
        Err(CodecError::LimitExceeded { .. })
    ));

    // Trusted FrseBlockRef with tight_bytes opens in O(1), reports the true 512 MiB size with
    // zero allocation, and still refuses materialization/decode via retained DecodeLimits.
    let tref = FrseBlockRef::from_bytes_trusted(&bomb, &tight_bytes).unwrap();
    assert!(!tref.is_materialized());
    assert_eq!(tref.total_raw_bytes().unwrap(), expected_raw);
    assert!(!tref.is_materialized());
    assert!(matches!(
        tref.as_block(),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        tref.to_owned_block(),
        Err(CodecError::LimitExceeded { .. })
    ));
    let mut out = Vec::new();
    let mut offs = Vec::new();
    assert!(matches!(
        tref.decode_all(&mut out, &mut offs),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(out.is_empty());

    // Exact boundary succeeds on the same bomb when caller explicitly opts into >= 512 MiB.
    let exact_ok = ReadOptions::new().with_limits(
        DecodeLimits::new()
            .with_max_rows(num_rows)
            .with_max_decoded_bytes(expected_raw),
    );
    let parsed_bomb = FrseBlock::from_bytes(&bomb, &exact_ok).unwrap();
    assert_eq!(parsed_bomb.total_raw_bytes(), expected_raw);

    // 2. Framed blocks (Direct, Stride8Prefix, PrefixDict) enforce exact row and byte boundaries.
    let codec = FrseCodec::with_config(CodecConfig::default().with_checksum(true));
    let framed_rows: Vec<Vec<u8>> = (0..512)
        .map(|i| {
            format!(
                "https://cdn.example.org/assets/{:02}/item-{i:06}.json",
                i % 4
            )
            .into_bytes()
        })
        .collect();
    let framed_slices: Vec<&[u8]> = framed_rows.iter().map(Vec::as_slice).collect();
    let blk = codec.encode(&framed_slices).unwrap();
    assert_ne!(blk.anchor_mode(), AnchorMode::WholeDict);
    let wire = blk.to_bytes();
    let n = blk.num_rows();
    let total = blk.total_raw_bytes();

    // Exact boundary passes; boundary - 1 fails.
    assert!(
        FrseBlock::from_bytes(
            &wire,
            &ReadOptions::new()
                .with_max_rows(n)
                .with_max_decoded_bytes(total),
        )
        .is_ok()
    );
    assert!(matches!(
        FrseBlock::from_bytes(&wire, &ReadOptions::new().with_max_rows(n - 1)),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlock::from_bytes(&wire, &ReadOptions::new().with_max_decoded_bytes(total - 1)),
        Err(CodecError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes_checksummed(&wire, &ReadOptions::new().with_max_rows(n - 1)),
        Err(CodecError::LimitExceeded { .. })
    ));
    let cref = FrseBlockRef::from_bytes_checksummed(
        &wire,
        &ReadOptions::new().with_max_decoded_bytes(total - 1),
    )
    .unwrap();
    assert_eq!(cref.total_raw_bytes().unwrap(), total);
    assert!(matches!(
        cref.as_block(),
        Err(CodecError::LimitExceeded { .. })
    ));

    // 3. Combined external SeedDictionary + DecodeLimits via ReadOptions.
    let seed = SeedDictionary::train(&framed_slices, &CodecConfig::default());
    let seeded_blk = codec.encode_with_seed(&framed_slices, &seed).unwrap();
    let seeded_wire = seeded_blk.to_bytes();
    let seeded_total = seeded_blk.total_raw_bytes();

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
                .with_max_decoded_bytes(seeded_total - 1),
        ),
        Err(CodecError::LimitExceeded { .. })
    ));
    let ok_seeded = FrseBlock::from_bytes(
        &seeded_wire,
        &ReadOptions::new()
            .with_seed(&seed)
            .with_max_decoded_bytes(seeded_total),
    )
    .unwrap();
    assert_eq!(ok_seeded.total_raw_bytes(), seeded_total);
}
