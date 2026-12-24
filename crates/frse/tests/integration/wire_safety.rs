use crate::corpus::{Regime, generate_column};
use crate::test_configs as configs;
use frse::{
    AnchorMode, CodecConfig, DecodeOptions, EncodeInput, FrseBuf, FrseCodec, FrseError, FrsePage,
    ResidualMode,
};

const FLAG_PREFIX_DELTA16: u16 = 1 << 1;
const FLAG_HAS_EXCEPTIONS: u16 = 1 << 7;
const FLAG_ALL_ASCII: u16 = 1 << 8;
const FLAG_HAS_CHECKSUM: u16 = 1 << 9;
const FLAG_SORTED_UNIQUE: u16 = 1 << 11;

fn read_flags(wire: &[u8]) -> u16 {
    u16::from_le_bytes([wire[6], wire[7]])
}

fn set_flag(wire: &mut [u8], bit: u16) {
    let flags = read_flags(wire) | bit;
    let bytes = flags.to_le_bytes();
    wire[6] = bytes[0];
    wire[7] = bytes[1];
}

/// Honest wires for every regime under every config, plus `Radix64`, `PrefixDictionary`, and dirty
/// PFOR radix blocks.
fn sample_wires(rows_per_block: usize) -> Vec<(String, Vec<u8>)> {
    let mut wires = Vec::new();
    for regime in Regime::ALL {
        let column = generate_column(regime, 32 * 1024);
        let rows = column.rows();
        let slice = &rows[..rows.len().min(rows_per_block)];
        for config in configs() {
            let wire = FrseCodec::with_config(config)
                .encode(slice)
                .unwrap()
                .into_inner();
            wires.push((format!("{regime:?}/{config:?}"), wire));
        }
    }

    // Explicitly include Direct+Radix64, PrefixDictionary, and PFOR dirty radix wires in fuzzing.
    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };
    const BASE64_URL: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let base64_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
        .map(|row_idx| {
            (0..24 + (row_idx % 13))
                .map(|_| BASE64_URL[((next_u64() >> 58) & 63) as usize])
                .collect()
        })
        .collect();
    let base64_refs: Vec<&[u8]> = base64_storage.iter().map(Vec::as_slice).collect();
    let radix64_block = FrseCodec::default().encode(&base64_refs).unwrap();
    assert_eq!(
        radix64_block.as_page().residual_mode(),
        ResidualMode::Radix64
    );
    wires.push(("Direct/Radix64".to_string(), radix64_block.into_inner()));

    // Dirty SkeletonNibble16 (UUIDs with "N/A" and "" exceptions).
    let mut next_hex = |len: usize| -> String {
        (0..len)
            .map(|_| char::from(b"0123456789abcdef"[(next_u64() >> 60) as usize]))
            .collect()
    };
    let dirty_uuid_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
        .map(|row_idx| match row_idx {
            3 => b"N/A".to_vec(),
            29 => Vec::new(),
            _ => format!(
                "{}-{}-{}-{}-{}",
                next_hex(8),
                next_hex(4),
                next_hex(4),
                next_hex(4),
                next_hex(12)
            )
            .into_bytes(),
        })
        .collect();
    let dirty_uuid_refs: Vec<&[u8]> = dirty_uuid_storage.iter().map(Vec::as_slice).collect();
    let dirty_skeleton_block = FrseCodec::default().encode(&dirty_uuid_refs).unwrap();
    assert_eq!(
        dirty_skeleton_block.as_page().residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    wires.push((
        "Direct/SkeletonNibble16+PFOR".to_string(),
        dirty_skeleton_block.into_inner(),
    ));

    // Dirty Radix64 (Base64url with "<null>" exception).
    let mut dirty_base64_storage = base64_storage;
    dirty_base64_storage[5] = b"<null>".to_vec();
    let dirty_base64_refs: Vec<&[u8]> = dirty_base64_storage.iter().map(Vec::as_slice).collect();
    let dirty_radix64_block = FrseCodec::default().encode(&dirty_base64_refs).unwrap();
    assert_eq!(
        dirty_radix64_block.as_page().residual_mode(),
        ResidualMode::Radix64
    );
    wires.push((
        "Direct/Radix64+PFOR".to_string(),
        dirty_radix64_block.into_inner(),
    ));

    let prefixes = [
        "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
        "https://cdn.global-storage.example.com/v2/blobs/immutable/",
        "gs://ml-training-artifacts-europe-west4/checkpoints/run-",
    ];
    let pdict_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
        .map(|row_idx| {
            let prefix = prefixes[(row_idx * 7 + 1) % prefixes.len()];
            format!("{prefix}tenant={}/item_{row_idx:06}", row_idx % 19).into_bytes()
        })
        .collect();
    let pdict_refs: Vec<&[u8]> = pdict_storage.iter().map(Vec::as_slice).collect();
    let pdict_block = FrseCodec::default().encode(&pdict_refs).unwrap();
    assert!(matches!(
        pdict_block.as_page().anchor_mode(),
        AnchorMode::Direct | AnchorMode::Delta16
    ));
    wires.push(("Framed/Sym".to_string(), pdict_block.into_inner()));

    // Explicitly include Direct + RowLz (long repetitive JSON-like rows with intra-row matches).
    let row_lz_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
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
            s.into_bytes()
        })
        .collect();
    let row_lz_refs: Vec<&[u8]> = row_lz_storage.iter().map(Vec::as_slice).collect();
    let row_lz_block = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&row_lz_refs)
        .unwrap();
    assert_eq!(row_lz_block.as_page().residual_mode(), ResidualMode::RowLz);
    wires.push(("Direct/RowLz".to_string(), row_lz_block.into_inner()));

    wires
}

/// Exercise every public filter, prune, and single-row path to prove zero panics / OOBs.
fn exercise_filter_prune_and_row_panic_free(page: FrsePage<'_>) {
    use std::ops::Bound;

    let n = page.row_count();
    let mut bitmap = Vec::new();
    let in_small: [&[u8]; 3] = [b"", b"probe", b"https://example.com/v1"];
    let in_large_owned: Vec<Vec<u8>> = (0..20usize)
        .map(|i| format!("https://example.com/item-{i:04}").into_bytes())
        .collect();
    let in_large: Vec<&[u8]> = in_large_owned.iter().map(Vec::as_slice).collect();

    let _ = page.filter().eq(b"probe", &mut bitmap);
    let _ = page.filter().ne(b"probe", &mut bitmap);
    let _ = page.filter().ignore_ascii_case().eq(b"PROBE", &mut bitmap);
    let _ = page.filter().in_values(&in_small, &mut bitmap);
    let _ = page.filter().in_values(&in_large, &mut bitmap);
    let _ = page
        .filter()
        .ignore_ascii_case()
        .in_values(&in_large, &mut bitmap);
    let _ = page.filter().starts_with(b"pr", &mut bitmap);
    let _ = page.filter().ends_with(b"be", &mut bitmap);
    let _ = page.filter().contains(b"abc", &mut bitmap);
    let _ = page.filter().like(b"%abc%", &mut bitmap);
    let _ = page.filter().like(b"%", &mut bitmap);
    let _ = page
        .filter()
        .ignore_ascii_case()
        .like(b"%ABC%", &mut bitmap);
    let _ = page.filter().lt(b"m", &mut bitmap);
    let _ = page.filter().between(
        Bound::Included(b"a".as_slice()),
        Bound::Excluded(b"z".as_slice()),
        &mut bitmap,
    );

    let _ = page.prune().might_contain(b"probe");
    let _ = page.prune().might_contain_prefix(b"pr");
    let _ = page.prune().might_contain_prefix(b"");
    let _ = page.prune().might_contain_range(
        Bound::Included(b"a".as_slice()),
        Bound::Included(b"z".as_slice()),
    );
    let _ = page.prune().might_contain_like(b"%abc%");
    let _ = page.prune().might_contain_like(b"%");

    let mut row_buf = Vec::new();
    let step = (n as usize / 16).max(1);
    for row_idx in (0..n).step_by(step) {
        let _ = page.rows().byte_len(row_idx);
        let _ = page.decode().row(row_idx, &mut row_buf);
        let _ = page.rows().eq(row_idx, b"probe");
        let _ = page.rows().ne(row_idx, b"probe");
    }
}

/// Exercise every public read/query/prune path on a page to prove it never panics or reads OOB.
fn exercise_page_panic_free(page: FrsePage<'_>) {
    let n = page.row_count();
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    page.decode().all(&mut decoded_data, &mut offsets);
    assert_eq!(offsets.len(), n as usize + 1);

    let (mut range_data, mut range_offs, mut views) = (Vec::new(), Vec::new(), Vec::new());
    let mid = n / 2;
    let _ = page
        .decode()
        .range(0..mid, &mut range_data, &mut range_offs);
    let _ = page
        .decode()
        .range(mid..n, &mut range_data, &mut range_offs);
    let _ = page
        .decode()
        .range_views(0..mid, 0, &mut range_data, &mut views);

    exercise_filter_prune_and_row_panic_free(page);
}

/// Truncated headers, bad magic/version, reserved flag bits, and trailing wire bytes are rejected
/// with typed `FrseError`s.
#[test]
fn rejects_bad_headers_reserved_flags_and_trailing_bytes() {
    let opts = DecodeOptions::default();

    for short in [
        b"".as_slice(),
        b"FRSE",
        b"FRSE\x01\x00\x00\x00\x00\x00",
        &[0u8; 15],
    ] {
        assert_eq!(
            FrsePage::open(short, &opts).err(),
            Some(FrseError::Truncated {
                expected: 16,
                actual: short.len() as u64
            })
        );
        assert_eq!(
            FrsePage::open_trusted(short).err(),
            Some(FrseError::Truncated {
                expected: 16,
                actual: short.len() as u64
            })
        );
    }

    let valid = FrseCodec::default().encode(&[]).unwrap().into_inner();
    assert_eq!(valid.len(), 16);

    // Bad magic must fail with InvalidHeader.
    for bad_magic in [b"FRS0", b"BAD!"] {
        let mut wire = valid.clone();
        wire[..4].copy_from_slice(bad_magic);
        assert_eq!(
            FrsePage::open(&wire, &opts).err(),
            Some(FrseError::InvalidHeader)
        );
        assert_eq!(
            FrsePage::open_trusted(&wire).err(),
            Some(FrseError::InvalidHeader)
        );
    }

    // Unsupported wire format version (byte 4 != 1) must fail with InvalidHeader.
    for bad_version in [0u8, 2u8, 3u8, 255u8] {
        let mut wire = valid.clone();
        wire[4] = bad_version;
        assert_eq!(
            FrsePage::open(&wire, &opts).err(),
            Some(FrseError::InvalidHeader)
        );
        assert_eq!(
            FrsePage::open_trusted(&wire).err(),
            Some(FrseError::InvalidHeader)
        );
    }

    // Non-zero section_mask (byte 5 != 0) on a 16-byte buffer must fail with Truncated.
    for bad_mask in [1u8, 0x80u8, 0xFFu8] {
        let mut wire = valid.clone();
        wire[5] = bad_mask;
        assert!(matches!(
            FrsePage::open(&wire, &opts),
            Err(FrseError::Truncated { .. })
        ));
        assert!(matches!(
            FrsePage::open_trusted(&wire),
            Err(FrseError::Truncated { .. })
        ));
    }

    // Reserved flag bits (bits 12, 14..=15) must fail with InvalidHeader.
    for bit in [12u16, 14, 15] {
        let mut wire = valid.clone();
        set_flag(&mut wire, 1u16 << bit);
        assert_eq!(
            FrsePage::open(&wire, &opts).err(),
            Some(FrseError::InvalidHeader)
        );
        assert_eq!(
            FrsePage::open_trusted(&wire).err(),
            Some(FrseError::InvalidHeader)
        );
    }

    // Valid empty block (ResidualMode::Empty) with FLAG_HAS_EXCEPTIONS set must be rejected.
    let mut bad_exc = valid.clone();
    set_flag(&mut bad_exc, FLAG_HAS_EXCEPTIONS);
    assert!(FrsePage::open(&bad_exc, &opts).is_err());
    assert!(FrsePage::open_trusted(&bad_exc).is_err());

    // FLAG_SORTED_UNIQUE on an unsorted Framed block must be rejected by open().
    let mut bad_sorted =
        FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&[b"zebra", b"apple"])
            .unwrap()
            .into_inner();
    set_flag(&mut bad_sorted, FLAG_SORTED_UNIQUE);
    assert!(FrsePage::open(&bad_sorted, &opts).is_err());

    // Trailing bytes must be rejected explicitly.
    let mut with_trailing = valid;
    with_trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert!(matches!(
        FrsePage::open(&with_trailing, &opts),
        Err(FrseError::TrailingBytes { .. } | FrseError::CorruptBlock { .. })
    ));
}

/// Forged wire blocks claiming huge row counts, lengths, or directory spans are rejected without
/// panicking or allocating unbounded memory.
#[test]
fn rejects_oom_and_overflow_bombs() {
    let opts = DecodeOptions::default();

    // 1. Direct Raw block claiming 2 billion rows in a tiny buffer -> must reject without OOM.
    let mut bomb = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&[b"ab"])
        .unwrap()
        .into_inner();
    bomb[8..12].copy_from_slice(&2_000_000_000u32.to_le_bytes());
    assert!(FrsePage::open(&bomb, &opts).is_err());

    // 2. Forged directory entry length pointing past end of buffer -> rejected.
    let mut bad_slot = FrseCodec::default().encode(&[b"ab"]).unwrap().into_inner();
    // Corrupt first present section length (bytes 16..20) to 1_000_000_000.
    bad_slot[16..20].copy_from_slice(&1_000_000_000u32.to_le_bytes());
    assert!(FrsePage::open(&bad_slot, &opts).is_err());
    assert!(FrsePage::open_trusted(&bad_slot).is_err());

    // 3. Tight DecodeOptions limits reject pages before any payload allocation.
    let rows: Vec<&[u8]> = vec![b"constant_value"; 256];
    let wire = FrseCodec::default().encode(&rows).unwrap().into_inner();
    assert!(matches!(
        FrsePage::open(&wire, &DecodeOptions::new().with_rows_max(100)),
        Err(FrseError::LimitExceeded { .. })
    ));
    assert!(matches!(
        FrsePage::open(&wire, &DecodeOptions::new().with_decoded_bytes_max(100)),
        Err(FrseError::LimitExceeded { .. })
    ));

    // 4. Constant block with 100_000 identical rows stays tiny (zero-ID FLAG_CONSTANT) and opens
    //    in O(1) without allocating per-row arrays.
    let many_identical = vec![b"constant_value".as_slice(); 100_000];
    let buf = FrseCodec::default().encode(&many_identical).unwrap();
    assert_eq!(buf.as_page().anchor_mode(), AnchorMode::Direct);
    assert_eq!(buf.as_page().residual_mode(), ResidualMode::Empty);
    assert!(
        buf.compressed_bytes() < 64,
        "Constant page must stay tiny: {}B",
        buf.compressed_bytes()
    );
    let roundtrip = FrseBuf::open(buf.into_inner(), &opts).unwrap();
    let page = roundtrip.as_page();
    assert_eq!(page.row_count(), 100_000);
    assert_eq!(
        page.rows().byte_len(99_999).unwrap() as usize,
        b"constant_value".len()
    );
    let mut row_buf = Vec::new();
    page.decode().row(99_999, &mut row_buf).unwrap();
    assert_eq!(row_buf, b"constant_value");
}

/// Truncating valid wire blocks of every layout at every byte offset returns an error and never
/// panics.
#[test]
fn truncation_at_every_offset_never_panics() {
    let wires = sample_wires(128);
    let opts = DecodeOptions::new();
    for (name, wire) in wires {
        assert!(FrsePage::open(&wire, &opts).is_ok());
        assert!(FrsePage::open_trusted(&wire).is_ok());
        for cut in 0..wire.len() {
            assert!(
                FrsePage::open(&wire[..cut], &opts).is_err(),
                "truncated wire at {cut}/{} for {name} must fail open_untrusted",
                wire.len()
            );
            assert!(
                FrsePage::open_trusted(&wire[..cut]).is_err(),
                "truncated wire at {cut}/{} for {name} must fail open_trusted",
                wire.len()
            );
        }
    }
}

/// Single-byte and random mutations across valid wire blocks never panic during parse, decode, or
/// query evaluation.
#[test]
fn mutated_wire_bytes_never_panic_on_decode_or_query() {
    let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    let opts = DecodeOptions::new();
    for (_, wire) in sample_wires(96) {
        // Single-byte mutations across header, directory, and payload.
        for trial in 0..120 {
            let mut mutated = wire.clone();
            let pos = if trial < 80 {
                trial % mutated.len()
            } else {
                usize::try_from(next_u64() % mutated.len() as u64).unwrap()
            };
            let delta = ((next_u64() & 0xFE) as u8) | 1;
            mutated[pos] ^= delta;

            if let Ok(page) = FrsePage::open(&mutated, &opts) {
                assert_eq!(page.wire_bytes().len(), mutated.len());
                exercise_page_panic_free(page);
            }
        }
    }
}

/// Checksummed pages detect single-bit corruption anywhere in header, directory, payload, or
/// checksum trailer.
#[test]
fn checksum_detects_single_bit_corruption() {
    let rows: Vec<String> = (0..128)
        .map(|i| format!("https://example.com/v1/resource/{i:06}/payload"))
        .collect();
    let refs: Vec<&[u8]> = rows.iter().map(String::as_bytes).collect();
    let buf = FrseCodec::with_config(CodecConfig::default().with_checksum(true))
        .encode(&refs)
        .unwrap();
    let wire = buf.as_bytes();
    assert_ne!(read_flags(wire) & FLAG_HAS_CHECKSUM, 0);
    let require_crc = DecodeOptions::new().with_require_checksum(true);
    assert!(FrsePage::open(wire, &require_crc).is_ok());
    assert!(
        FrsePage::open_trusted(wire)
            .and_then(|p| p.verify_checksum())
            .is_ok()
    );

    for pos in (0..wire.len()).step_by(7) {
        let mut corrupted = wire.to_vec();
        corrupted[pos] ^= 0x01;
        assert!(
            FrsePage::open_trusted(&corrupted)
                .and_then(|p| p.verify_checksum())
                .is_err(),
            "checksum verification must reject corruption at byte {pos}"
        );
    }
}

/// Recursive `WholeDictionary` (`SLOT_DICT_PAGE` embedded `Framed` page):
/// roundtrips byte-exact for both flat `Direct + Raw` (< 512 B) and compressed `Delta16` variants.
#[test]
fn front_coded_whole_dictionary_roundtrip_and_wire_safety() {
    let opts = DecodeOptions::default();

    // A. Small shared-prefix WholeDictionary (< 512 B fast path -> flat Direct + Raw dict_page).
    let raw_dict_values: &[&[u8]] = &[
        b"https://cdn.example.org/assets/v1/alpha",
        b"https://cdn.example.org/assets/v1/beta",
        b"https://cdn.example.org/assets/v1/gamma",
    ];
    let raw_rows: Vec<&[u8]> = (0..128)
        .map(|i| raw_dict_values[i % raw_dict_values.len()])
        .collect();
    let raw_buf = FrseCodec::default().encode(&raw_rows).unwrap();
    assert_eq!(raw_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    assert!(
        raw_buf
            .as_page()
            .whole_dictionary()
            .unwrap()
            .flat_bytes_range()
            .is_some(),
        "expected flat Direct+Raw embedded dict_page on tiny WholeDictionary"
    );
    let raw_wire = raw_buf.as_bytes();
    let raw_re = FrsePage::open(raw_wire, &opts).unwrap();
    let raw_trusted = FrsePage::open_trusted(raw_wire).unwrap();
    assert_eq!(raw_re.total_raw_bytes(), raw_trusted.total_raw_bytes());
    let mut out = Vec::new();
    let mut offs = Vec::new();
    raw_re.decode().all(&mut out, &mut offs);
    for (idx, want) in raw_rows.iter().enumerate() {
        assert_eq!(&out[offs[idx] as usize..offs[idx + 1] as usize], *want);
    }

    // B. Recursive Delta16 embedded dict_page (large variable-length shared-prefix URL dictionary + NULLs).
    let tiers = ["cold", "archive", "hot-shard", "eu-west-replica"];
    let sym_dict_values: Vec<Vec<u8>> = (0..64)
        .map(|i| {
            format!(
                "https://storage.example.net/tenant-{:02}/warehouse/events/2026/{:02}/\
                 part_{i:04}_{}.parquet",
                i / 8,
                (i / 4) + 1,
                tiers[i % tiers.len()],
            )
            .into_bytes()
        })
        .collect();
    let mut sym_rows: Vec<&[u8]> = Vec::with_capacity(512);
    let mut validity = vec![0xFFu8; 512 / 8];
    for i in 0..512usize {
        if i % 37 == 0 {
            sym_rows.push(b"ignored");
            validity[i >> 3] &= !(1u8 << (i & 7));
        } else {
            sym_rows.push(&sym_dict_values[i % sym_dict_values.len()]);
        }
    }
    let sym_buf = FrseCodec::default()
        .encode_with(EncodeInput::slices(&sym_rows).with_validity(&validity))
        .unwrap();
    assert_eq!(sym_buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let sym_wire = sym_buf.as_bytes();
    let (dict_off, dict_len) =
        crate::section_span(sym_wire, 1).expect("SLOT_DICT_PAGE must be present");
    let dict_wire = &sym_wire[dict_off..dict_off + dict_len];
    assert_ne!(
        read_flags(dict_wire) & FLAG_PREFIX_DELTA16,
        0,
        "expected embedded Delta16 dict_page on large shared-prefix WholeDictionary"
    );
    assert_ne!(
        read_flags(dict_wire) & FLAG_SORTED_UNIQUE,
        0,
        "expected FLAG_SORTED_UNIQUE on embedded dict_page"
    );
    let sym_re = FrsePage::open(sym_wire, &opts).unwrap();
    let sym_trusted = FrsePage::open_trusted(sym_wire).unwrap();
    assert_eq!(sym_re.total_raw_bytes(), sym_trusted.total_raw_bytes());
    sym_re.decode().all(&mut out, &mut offs);
    for i in 0..sym_rows.len() {
        let valid = (validity[i >> 3] >> (i & 7)) & 1 != 0;
        let got = &out[offs[i] as usize..offs[i + 1] as usize];
        if valid {
            assert_eq!(got, sym_rows[i]);
        } else {
            assert!(got.is_empty());
        }
    }

    // Tight decoded_bytes_max rejects the large front-coded page before allocating.
    let tight = DecodeOptions::new().with_decoded_bytes_max(1_024);
    assert!(matches!(
        FrsePage::open(sym_wire, &tight),
        Err(FrseError::LimitExceeded { .. })
    ));
}

#[test]
fn front_coded_inline_copy_length_tiers_and_restart_points() {
    let prefix_20 = "a".repeat(20);
    let prefix_48 = "b".repeat(48);
    let prefix_120 = "c".repeat(120);
    let prefix_300 = "d".repeat(300);
    let long_suffix_300 = "z".repeat(300);

    let dict: Vec<String> = vec![
        "!".to_string(),
        format!("{prefix_20}0"),
        format!("{prefix_20}1_suffix_10b"),
        format!("{prefix_20}2_{}", "x".repeat(24)),
        format!("{prefix_20}3_{}", "y".repeat(50)),
        format!("{prefix_20}4_{}", "w".repeat(140)),
        format!("{prefix_20}5_{long_suffix_300}"),
        format!("{prefix_48}a"),
        format!("{prefix_48}bcdefghijklm"),
        format!("{prefix_120}a"),
        format!("{prefix_120}b_{}", "m".repeat(80)),
        format!("{prefix_300}a"),
        format!("{prefix_300}b"),
    ];
    let rows: Vec<&[u8]> = (0..512).map(|i| dict[i % dict.len()].as_bytes()).collect();
    let buf = FrseCodec::default().encode(&rows).unwrap();
    assert_eq!(buf.as_page().anchor_mode(), AnchorMode::WholeDictionary);
    let wire = buf.as_bytes();

    let opts = DecodeOptions::default();
    for _ in 0..2 {
        for page in [
            FrsePage::open(wire, &opts).unwrap(),
            FrsePage::open_trusted(wire).unwrap(),
        ] {
            let wd = page.whole_dictionary().unwrap();
            assert_eq!(wd.dictionary_count() as usize, dict.len());
            let mut dict_data = Vec::new();
            let mut dict_offsets = Vec::new();
            wd.materialize_dict(&mut dict_data, &mut dict_offsets);
            for (idx, want) in dict.iter().enumerate() {
                let got = &dict_data[dict_offsets[idx] as usize..dict_offsets[idx + 1] as usize];
                assert_eq!(got, want.as_bytes());
            }
            let mut out = Vec::new();
            let mut offs = Vec::new();
            page.decode().all(&mut out, &mut offs);
            for (idx, want) in rows.iter().enumerate() {
                assert_eq!(&out[offs[idx] as usize..offs[idx + 1] as usize], *want);
            }
        }
    }
}

/// `FLAG_ALL_ASCII` (`1 << 8`) flag & `is_ascii()` accessor:
/// - `true` on empty, all-NULL, pure-ASCII `WholeDictionary` and `Framed` blocks, and when only
///   `NULL` rows carry non-ASCII bytes in the encode input.
/// - `false` when even a single valid row contains a non-ASCII byte (e.g. `"\u{212A}"`, `"café"`),
///   across `Slices` and `Offsets` encode inputs.
/// - Roundtrips identically through `open_untrusted`, `open_trusted`, and `open_checksummed`.
/// - `open_untrusted` rejects forged `FLAG_ALL_ASCII` bits on non-ASCII `WholeDictionary`,
///   `Framed+Raw`, `Framed+Symbol`, and `Framed+Radix` blocks with `FrseError::CorruptBlock`.
#[test]
fn ext_all_ascii_roundtrip_and_corrupt_wire_rejection() {
    let opts = DecodeOptions::default();
    let check_roundtrip = |buf: &FrseBuf<Vec<u8>>, expect_ascii: bool| {
        let page = buf.as_page();
        assert_eq!(page.is_ascii(), expect_ascii);
        let wire = buf.as_bytes();
        assert_eq!((read_flags(wire) & FLAG_ALL_ASCII) != 0, expect_ascii);
        let untrusted = FrsePage::open(wire, &opts).unwrap();
        let trusted = FrsePage::open_trusted(wire).unwrap();
        assert_eq!(untrusted.is_ascii(), expect_ascii);
        assert_eq!(trusted.is_ascii(), expect_ascii);
        if (read_flags(wire) & FLAG_HAS_CHECKSUM) != 0 {
            let checked =
                FrsePage::open(wire, &DecodeOptions::new().with_require_checksum(true)).unwrap();
            assert_eq!(checked.is_ascii(), expect_ascii);
        }
    };

    // 1. Empty and all-NULL blocks are vacuously ASCII.
    let empty = FrseCodec::default().encode(&[]).unwrap();
    check_roundtrip(&empty, true);

    let all_null_slices = FrseCodec::with_config(CodecConfig::default().with_checksum(true))
        .encode_with(
            EncodeInput::slices(&["café".as_bytes(), "\u{212A}".as_bytes()]).with_validity(&[0b00]),
        )
        .unwrap();
    check_roundtrip(&all_null_slices, true);

    // 2. Non-ASCII bytes in a NULL row are ignored -> `is_ascii() == true`.
    let null_non_ascii = FrseCodec::default()
        .encode_with(
            EncodeInput::slices(&[b"alpha", "café".as_bytes(), b"beta", "\u{212A}".as_bytes()])
                .with_validity(&[0b0101]),
        )
        .unwrap();
    check_roundtrip(&null_non_ascii, true);

    // 3. Pure-ASCII WholeDictionary and Framed blocks (with checksum enabled too).
    let ascii_wd_rows: Vec<&[u8]> = [b"alpha".as_slice(), b"beta", b"gamma"].repeat(32);
    let ascii_wd = FrseCodec::with_config(CodecConfig::default().with_checksum(true))
        .encode(&ascii_wd_rows)
        .unwrap();
    assert_eq!(
        ascii_wd.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    check_roundtrip(&ascii_wd, true);

    let ascii_framed_owned: Vec<String> = (0..128)
        .map(|i| format!("https://example.com/items/{i:06}/details?tab=overview"))
        .collect();
    let ascii_framed_rows: Vec<&[u8]> = ascii_framed_owned.iter().map(String::as_bytes).collect();
    let ascii_framed = FrseCodec::with_config(
        CodecConfig::default()
            .with_whole_dictionary(false)
            .with_checksum(true),
    )
    .encode(&ascii_framed_rows)
    .unwrap();
    assert_ne!(
        ascii_framed.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    check_roundtrip(&ascii_framed, true);

    // 4. Single non-ASCII valid row flips `is_ascii()` to `false` across all input sources.
    let mut mixed_owned = ascii_framed_owned.clone();
    mixed_owned[77] = "https://example.com/items/café/details".to_owned();
    let mixed_rows: Vec<&[u8]> = mixed_owned.iter().map(String::as_bytes).collect();
    let mixed_slices = FrseCodec::default().encode(&mixed_rows).unwrap();
    check_roundtrip(&mixed_slices, false);

    // Flat offsets input.
    let mut flat_data = Vec::new();
    let mut flat_offsets: Vec<u32> = vec![0];
    for row in &mixed_rows {
        flat_data.extend_from_slice(row);
        flat_offsets.push(u32::try_from(flat_data.len()).unwrap());
    }
    let mixed_offsets = FrseCodec::default()
        .encode_with(EncodeInput::offsets(&flat_data, &flat_offsets))
        .unwrap();
    check_roundtrip(&mixed_offsets, false);

    // Pure-ASCII flat offsets input.
    let mut ascii_flat_data = Vec::new();
    let mut ascii_flat_offsets: Vec<u32> = vec![0];
    for row in &ascii_framed_rows {
        ascii_flat_data.extend_from_slice(row);
        ascii_flat_offsets.push(u32::try_from(ascii_flat_data.len()).unwrap());
    }
    let ascii_offsets = FrseCodec::default()
        .encode_with(EncodeInput::offsets(&ascii_flat_data, &ascii_flat_offsets))
        .unwrap();
    check_roundtrip(&ascii_offsets, true);

    // 5. Corrupt wire: setting `FLAG_ALL_ASCII` on non-ASCII blocks must be rejected by
    //    `FrsePage::open_untrusted` across WholeDictionary, Framed+Raw, Framed+Symbol, and
    //    Framed+Radix (with PFOR exception).
    let non_ascii_wd_rows: Vec<&[u8]> = [b"plain".as_slice(), "\u{212A}".as_bytes()].repeat(16);
    let non_ascii_wd = FrseCodec::default().encode(&non_ascii_wd_rows).unwrap();
    assert_eq!(
        non_ascii_wd.as_page().anchor_mode(),
        AnchorMode::WholeDictionary
    );
    check_roundtrip(&non_ascii_wd, false);

    let non_ascii_raw = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&[b"abc".as_slice(), "café".as_bytes()])
        .unwrap();
    assert_eq!(non_ascii_raw.as_page().residual_mode(), ResidualMode::Raw);
    check_roundtrip(&non_ascii_raw, false);

    let non_ascii_symbol_owned: Vec<String> = (0..128)
        .map(|i| format!("record_prefix_section_{i:04}_payload_café_tail_{i:02}"))
        .collect();
    let non_ascii_symbol_rows: Vec<&[u8]> = non_ascii_symbol_owned
        .iter()
        .map(String::as_bytes)
        .collect();
    let non_ascii_symbol =
        FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&non_ascii_symbol_rows)
            .unwrap();
    assert_eq!(
        non_ascii_symbol.as_page().residual_mode(),
        ResidualMode::Symbol
    );
    check_roundtrip(&non_ascii_symbol, false);

    let mut non_ascii_radix_owned: Vec<String> = (0..64u64)
        .map(|i| format!("{:016x}", i.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    non_ascii_radix_owned[3] = "café_exception!!".to_owned();
    let non_ascii_radix_rows: Vec<&[u8]> =
        non_ascii_radix_owned.iter().map(String::as_bytes).collect();
    let non_ascii_radix =
        FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&non_ascii_radix_rows)
            .unwrap();
    assert!(matches!(
        non_ascii_radix.as_page().residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16 | ResidualMode::Radix64
    ));
    check_roundtrip(&non_ascii_radix, false);

    for (label, buf) in [
        ("WholeDictionary", non_ascii_wd),
        ("Framed+Raw", non_ascii_raw),
        ("Framed+Symbol", non_ascii_symbol),
        ("Framed+Radix", non_ascii_radix),
    ] {
        let mut forged = buf.into_inner();
        assert_eq!(
            read_flags(&forged) & FLAG_ALL_ASCII,
            0,
            "{label} must not set FLAG_ALL_ASCII"
        );
        set_flag(&mut forged, FLAG_ALL_ASCII);
        assert!(
            matches!(
                FrsePage::open(&forged, &opts),
                Err(FrseError::CorruptBlock { .. })
            ),
            "open_untrusted must reject forged FLAG_ALL_ASCII on {label}"
        );
    }
}

fn build_frse_v1_page(
    flags: u16,
    num_rows: u32,
    total_raw_bytes: u32,
    sections: &[(u8, &[u8])],
) -> Vec<u8> {
    let mut section_mask = 0u8;
    for &(slot, data) in sections {
        assert!(!data.is_empty(), "present sections must be non-empty");
        section_mask |= 1u8 << slot;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"FRSE");
    out.push(1u8);
    out.push(section_mask);
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&num_rows.to_le_bytes());
    out.extend_from_slice(&total_raw_bytes.to_le_bytes());
    for &(_, data) in sections {
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_le_bytes());
    }
    for &(_, data) in sections {
        out.extend_from_slice(data);
    }
    out
}

fn indexed_packed_const(value: u32) -> [u8; 5] {
    let b = value.to_le_bytes();
    [0u8, b[0], b[1], b[2], b[3]]
}

#[test]
fn rejects_delta16_symbol_with_long_prefixes() {
    let opts = DecodeOptions::default();
    let long_prefix = b"abcdefghijk012345";
    assert_eq!(long_prefix.len(), 17);

    // Valid U8 SymbolTable with 1 body phrase (`b"a"`) and 1 LongPrefix (`long_prefix`).
    let mut sym_table = Vec::new();
    sym_table.extend_from_slice(&1u16.to_le_bytes()); // body_count = 1
    sym_table.push(0x80u8); // U8 | HAS_LONG_PREFIXES_FLAG
    sym_table.extend_from_slice(&1u16.to_le_bytes()); // prefix_count = 1
    sym_table.push(0u8); // len - 17 = 0 -> 17 B
    sym_table.extend_from_slice(long_prefix);
    sym_table.push(1u8); // body phrase lens = [1]
    sym_table.push(b'a'); // body phrase bytes

    let row_lens = indexed_packed_const(17);
    let aux_plens = indexed_packed_const(0);
    let mut residuals = Vec::new();
    residuals.extend_from_slice(&1u32.to_le_bytes()); // stream_len = 1
    residuals.push(1u8); // token 0 = LongPrefix code (body_count + 0 = 1)
    residuals.extend_from_slice(&indexed_packed_const(1)); // tok_index = const(1)
    residuals.extend_from_slice(&[0u8; 16]); // SYMBOL_WIRE_TAIL_PAD

    // Baseline Direct + Symbol + LongPrefix is valid and decodes cleanly.
    let direct_flags = (2u16 << 2) | FLAG_ALL_ASCII;
    let valid_direct = build_frse_v1_page(
        direct_flags,
        1,
        17,
        &[(1, &row_lens), (4, &sym_table), (5, &residuals)],
    );
    let page = FrsePage::open(&valid_direct, &opts).expect("Direct+LongPrefix must be valid");
    let mut row = Vec::new();
    page.decode().row(0, &mut row).unwrap();
    assert_eq!(row.as_slice(), long_prefix);

    // Same payload with FLAG_PREFIX_DELTA16 + [2] AUX must be rejected.
    let delta16_flags = FLAG_PREFIX_DELTA16 | (2u16 << 2) | FLAG_ALL_ASCII;
    let invalid_delta16 = build_frse_v1_page(
        delta16_flags,
        1,
        17,
        &[
            (1, &row_lens),
            (2, &aux_plens),
            (4, &sym_table),
            (5, &residuals),
        ],
    );
    assert!(
        matches!(
            FrsePage::open(&invalid_delta16, &opts),
            Err(FrseError::CorruptBlock { .. })
        ),
        "Delta16 + Symbol with HAS_LONG_PREFIXES_FLAG must be rejected"
    );
}

#[test]
fn rejects_symbol_block_with_zero_body_count_even_with_zero_tokens() {
    let opts = DecodeOptions::default();
    let flag_has_const_prefix: u16 = 1 << 10;
    let flags = (2u16 << 2) | flag_has_const_prefix | FLAG_ALL_ASCII;
    let cp = b"abc";
    let row_lens = indexed_packed_const(3);
    let mut residuals = Vec::new();
    residuals.extend_from_slice(&0u32.to_le_bytes()); // stream_len = 0
    residuals.extend_from_slice(&indexed_packed_const(0)); // tok_index = const(0)
    residuals.extend_from_slice(&[0u8; 16]); // SYMBOL_WIRE_TAIL_PAD

    // Baseline with body_count == 1 is accepted and decodes `"abc"`.
    let valid_sym_table = [1u8, 0, 0, 1, b'a'];
    let valid = build_frse_v1_page(
        flags,
        1,
        3,
        &[
            (1, &row_lens),
            (4, &valid_sym_table),
            (5, &residuals),
            (7, cp),
        ],
    );
    let page = FrsePage::open(&valid, &opts).expect("non-empty symbol dict must open");
    let mut row = Vec::new();
    page.decode().row(0, &mut row).unwrap();
    assert_eq!(row.as_slice(), b"abc");

    // Same page with body_count == 0 must be rejected even though total_tokens == 0.
    let empty_sym_table = [0u8, 0];
    let invalid = build_frse_v1_page(
        flags,
        1,
        3,
        &[
            (1, &row_lens),
            (4, &empty_sym_table),
            (5, &residuals),
            (7, cp),
        ],
    );
    assert!(
        matches!(
            FrsePage::open(&invalid, &opts),
            Err(FrseError::CorruptBlock { .. })
        ),
        "Symbol block with body_count == 0 must be rejected even when total_tokens == 0"
    );
}

#[test]
fn whole_dictionary_compute_min_max_ignores_unreferenced_dict_extremes() {
    let opts = DecodeOptions::default();
    let flag_is_whole_dict: u16 = 1 << 0;
    let flag_has_nulls: u16 = 1 << 5;

    // 1. Non-null WholeDictionary whose sorted dict_page has 4 entries ["aaa", "bbb", "ccc", "ddd"]
    //    but DICT_IDS only references IDs 1 ("bbb") and 2 ("ccc").
    let dict_row_lens = indexed_packed_const(3);
    let dict_page = build_frse_v1_page(
        (1u16 << 2) | FLAG_SORTED_UNIQUE | FLAG_ALL_ASCII,
        4,
        12,
        &[(1, &dict_row_lens), (5, b"aaabbbcccddd")],
    );
    let mut dict_ids = Vec::new();
    dict_ids.extend_from_slice(&[2u8, 0x06, 0, 0]); // bit_width = 2, CONST_U16 | OFFSET_U16
    dict_ids.extend_from_slice(&u16::MAX.to_le_bytes()); // PACKED_GROUP_U16
    dict_ids.extend_from_slice(&0u16.to_le_bytes()); // packed offset = 0
    dict_ids.push(1 | (2 << 2) | (1 << 4) | (2 << 6)); // [1, 2, 1, 2]
    dict_ids.extend_from_slice(&[0u8; 8]); // MINI_TAIL_PAD
    let wire_non_null = build_frse_v1_page(
        flag_is_whole_dict | FLAG_ALL_ASCII,
        4,
        12,
        &[(1, &dict_page), (2, &dict_ids)],
    );
    let page = FrsePage::open(&wire_non_null, &opts).expect("valid WholeDictionary wire");
    assert_eq!(
        page.compute_min_max(),
        Some((b"bbb".to_vec(), b"ccc".to_vec())),
        "compute_min_max must ignore unreferenced dict entries 0 and dict_count - 1"
    );

    // 2. Nullable WholeDictionary where dict_page is ["", "aaa", "bbb", "ccc"] (ID 0 is NULL-only,
    //    ID 3 is unreferenced, valid rows reference only IDs 1 and 2).
    let mut nullable_dict =
        FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&[b"".as_slice(), b"aaa", b"bbb", b"ccc"])
            .unwrap()
            .into_inner();
    set_flag(&mut nullable_dict, FLAG_SORTED_UNIQUE);
    let mut nullable_ids = Vec::new();
    nullable_ids.extend_from_slice(&[2u8, 0x06, 0, 0]); // bit_width = 2, CONST_U16 | OFFSET_U16
    nullable_ids.extend_from_slice(&u16::MAX.to_le_bytes()); // PACKED_GROUP_U16
    nullable_ids.extend_from_slice(&0u16.to_le_bytes());
    nullable_ids.push((1 << 2) | (2 << 4) | (1 << 6)); // [0 (NULL), 1, 2, 1]
    nullable_ids.extend_from_slice(&[0u8; 8]); // MINI_TAIL_PAD
    let validity = [0b1110u8]; // row 0 is NULL, rows 1..=3 valid
    let wire_nullable = build_frse_v1_page(
        flag_is_whole_dict | flag_has_nulls | FLAG_ALL_ASCII,
        4,
        9,
        &[(0, &validity), (1, &nullable_dict), (2, &nullable_ids)],
    );
    let nullable_page =
        FrsePage::open(&wire_nullable, &opts).expect("valid nullable WholeDictionary wire");
    assert_eq!(
        nullable_page.compute_min_max(),
        Some((b"aaa".to_vec(), b"bbb".to_vec())),
    );
}

#[test]
fn rejects_empty_page_without_all_ascii_and_non_empty_residuals_on_empty_or_all_null_pages() {
    let opts = DecodeOptions::default();
    let flag_has_nulls: u16 = 1 << 5;
    let flag_all_null: u16 = 1 << 6;

    // 1. Empty (0-row) page without FLAG_ALL_ASCII must fail both open and open_trusted.
    let empty_no_ascii = build_frse_v1_page(0, 0, 0, &[]);
    assert_eq!(
        FrsePage::open(&empty_no_ascii, &opts).err(),
        Some(FrseError::InvalidHeader)
    );
    assert_eq!(
        FrsePage::open_trusted(&empty_no_ascii).err(),
        Some(FrseError::InvalidHeader)
    );

    // 2. Empty (0-row) pages with any non-Empty residual mode (including smuggled metadata) must
    //    fail both open and open_trusted.
    let sym_table = [1u8, 0, 0, 1, 1, b'a'];
    let mut alphabet16 = [0u8; 16];
    alphabet16[0] = b'a';
    let smuggled_dict = vec![b'x'; 256];
    let mut row_lz_smuggled = Vec::new();
    row_lz_smuggled.extend_from_slice(&u16::try_from(smuggled_dict.len()).unwrap().to_le_bytes());
    row_lz_smuggled.extend_from_slice(&smuggled_dict);
    row_lz_smuggled.extend_from_slice(&0u32.to_le_bytes());

    let empty_bad_modes = [
        build_frse_v1_page((1u16 << 2) | FLAG_ALL_ASCII, 0, 0, &[]),
        build_frse_v1_page((2u16 << 2) | FLAG_ALL_ASCII, 0, 0, &[(4, &sym_table)]),
        build_frse_v1_page((4u16 << 2) | FLAG_ALL_ASCII, 0, 0, &[(3, &alphabet16)]),
        build_frse_v1_page((6u16 << 2) | FLAG_ALL_ASCII, 0, 0, &[]),
    ];
    for wire in empty_bad_modes {
        assert_eq!(
            FrsePage::open(&wire, &opts).err(),
            Some(FrseError::InvalidHeader)
        );
        assert_eq!(
            FrsePage::open_trusted(&wire).err(),
            Some(FrseError::InvalidHeader)
        );
    }

    // 3. All-NULL framed pages with any non-Empty residual mode (smuggled Symbol/RowLz/Radix
    //    dictionaries or Raw mode) must fail both open and open_trusted.
    let all_null_base = flag_has_nulls | flag_all_null | FLAG_ALL_ASCII;
    let zero_row_lens = indexed_packed_const(0);
    let mut sym_zero_res = Vec::new();
    sym_zero_res.extend_from_slice(&0u32.to_le_bytes());
    sym_zero_res.extend_from_slice(&indexed_packed_const(0));
    let mut row_lz_all_null = row_lz_smuggled;
    row_lz_all_null.extend_from_slice(&indexed_packed_const(0));
    let radix_zero_res = [0u8; 4]; // 1 group offset = 0

    let all_null_bad_modes = [
        build_frse_v1_page(all_null_base | (1u16 << 2), 4, 0, &[(1, &zero_row_lens)]),
        build_frse_v1_page(
            all_null_base | (2u16 << 2),
            4,
            0,
            &[(1, &zero_row_lens), (4, &sym_table), (5, &sym_zero_res)],
        ),
        build_frse_v1_page(
            all_null_base | (4u16 << 2),
            4,
            0,
            &[(1, &zero_row_lens), (3, &alphabet16), (5, &radix_zero_res)],
        ),
        build_frse_v1_page(
            all_null_base | (6u16 << 2),
            4,
            0,
            &[(1, &zero_row_lens), (5, &row_lz_all_null)],
        ),
    ];
    for wire in all_null_bad_modes {
        assert_eq!(
            FrsePage::open(&wire, &opts).err(),
            Some(FrseError::InvalidHeader)
        );
        assert_eq!(
            FrsePage::open_trusted(&wire).err(),
            Some(FrseError::InvalidHeader)
        );
    }
}

#[test]
fn rejects_radix_page_with_empty_exception_entry() {
    let opts = DecodeOptions::default();
    let alphabet16 = [2u8, b'a', b'b'];
    // 2 rows: row 0 = "" (len 0), row 1 = "ab" (len 2).
    // ROW_LENS = MODE_INDEXED(1), dir=[(off=0, cum=0)], group=[min=0, bw=2, deltas=[0, 2]=0x08].
    let row_lens = [1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0x02, 0x08];
    // Nibble16 payload: group_offset[0]=0, row 0 emits 0 bytes, row 1 "ab" -> nibbles (0, 1) = 0x10,
    // followed by 32 zero tail pad bytes (`RADIX_WIRE_TAIL_PAD`).
    let mut residuals = vec![0u8, 0, 0, 0, 0x10];
    residuals.resize(residuals.len() + 32, 0);

    // Baseline without exceptions opens and decodes ["", "ab"].
    let baseline = build_frse_v1_page(
        (4u16 << 2) | FLAG_ALL_ASCII,
        2,
        2,
        &[(1, &row_lens), (3, &alphabet16), (5, &residuals)],
    );
    let page = FrsePage::open(&baseline, &opts).expect("valid Nibble16 page");
    let mut row = Vec::new();
    page.decode().row(0, &mut row).unwrap();
    assert!(row.is_empty());
    page.decode().row(1, &mut row).unwrap();
    assert_eq!(row.as_slice(), b"ab");

    // Same page with [6] EXCEPTIONS containing 1 empty (0-byte) entry for row 0 must be rejected.
    // RadixExceptions wire: count=1, ids_len=5 + MODE_CONSTANT(0), lens_len=5 + MODE_CONSTANT(0), data=[].
    let empty_exc = [
        1u8, 0, 0, 0, // exception_count = 1
        5, 0, 0, 0, 0, 0, 0, 0, 0, // ids: len=5, MODE_CONSTANT(0)
        5, 0, 0, 0, 0, 0, 0, 0, 0, // lens: len=5, MODE_CONSTANT(0)
    ];
    let with_empty_exc = build_frse_v1_page(
        (4u16 << 2) | FLAG_HAS_EXCEPTIONS | FLAG_ALL_ASCII,
        2,
        2,
        &[
            (1, &row_lens),
            (3, &alphabet16),
            (5, &residuals),
            (6, &empty_exc),
        ],
    );
    assert!(
        matches!(
            FrsePage::open(&with_empty_exc, &opts),
            Err(FrseError::CorruptBlock { .. })
        ),
        "RadixExceptions with a 0-byte exception entry must be rejected"
    );
}

#[test]
fn rejects_row_lz_page_with_trailing_zero_token() {
    let opts = DecodeOptions::default();
    let row_lens = indexed_packed_const(4);
    let build_row_lz_page = |lz_stream: &[u8]| {
        let mut residuals = Vec::new();
        residuals.extend_from_slice(&4u16.to_le_bytes()); // dict_len = 4
        residuals.extend_from_slice(b"abcd"); // dict_bytes
        residuals.extend_from_slice(&u32::try_from(lz_stream.len()).unwrap().to_le_bytes());
        residuals.extend_from_slice(lz_stream);
        residuals.extend_from_slice(&indexed_packed_const(
            u32::try_from(lz_stream.len()).unwrap(),
        ));
        build_frse_v1_page(
            (6u16 << 2) | FLAG_ALL_ASCII,
            1,
            4,
            &[(1, &row_lens), (5, &residuals)],
        )
    };

    // Baseline: single 4-byte match copying "abcd" from preset dict (offset = 4, match_len = 4).
    let valid = build_row_lz_page(&[0x00, 4, 0]);
    let page = FrsePage::open(&valid, &opts).expect("valid RowLz page");
    let mut row = Vec::new();
    page.decode().row(0, &mut row).unwrap();
    assert_eq!(row.as_slice(), b"abcd");

    // Non-canonical trailing 0x00 token (0 literals, 0 match nibble at end of stream) rejected.
    let trailing_zero = build_row_lz_page(&[0x00, 4, 0, 0x00]);
    assert!(
        matches!(
            FrsePage::open(&trailing_zero, &opts),
            Err(FrseError::CorruptBlock { .. })
        ),
        "RowLz stream with trailing 0x00 token must be rejected"
    );
}

#[test]
fn rejects_non_canonical_row_lens_constant_mode_and_dense_for_group() {
    let opts = DecodeOptions::default();

    // 1. Constant [3, 3] encoded as MODE_INDEXED (1 constant group) instead of MODE_CONSTANT.
    let non_canon_single = [1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0x40, 3];
    let page_single = build_frse_v1_page(
        (1u16 << 2) | FLAG_ALL_ASCII,
        2,
        6,
        &[(1, &non_canon_single), (5, b"abcdef")],
    );
    assert!(matches!(
        FrsePage::open(&page_single, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));

    // 2. Constant [0; 65] encoded as MODE_INDEXED with two constant-0 groups instead of MODE_CONSTANT.
    let mut non_canon_indexed = Vec::new();
    non_canon_indexed.push(1u8); // MODE_INDEXED
    non_canon_indexed.extend_from_slice(&0u32.to_le_bytes());
    non_canon_indexed.extend_from_slice(&0u32.to_le_bytes());
    non_canon_indexed.extend_from_slice(&1u32.to_le_bytes());
    non_canon_indexed.extend_from_slice(&0u32.to_le_bytes());
    non_canon_indexed.extend_from_slice(&[0x00, 0x00]);
    let page_indexed = build_frse_v1_page(FLAG_ALL_ASCII, 65, 0, &[(1, &non_canon_indexed)]);
    assert!(matches!(
        FrsePage::open(&page_indexed, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));

    // 3. 64 rows: row 0 has len 200, rows 1..64 have len 0. Dense FoR (bw=8 -> 64 B) is strictly
    //    larger than Sparse FoR (2 + 1 + 1 = 4 B), so dense encoding must be rejected.
    let mut dense_row_lens = vec![0u8; 1 + 8 + 1 + 64];
    dense_row_lens[0] = 1; // MODE_INDEXED
    dense_row_lens[9] = 8; // min_code = 0, dense bit_width = 8
    dense_row_lens[10] = 200; // lane 0 = 200, lanes 1..64 = 0
    let payload = vec![b'a'; 200];
    let page_dense = build_frse_v1_page(
        (1u16 << 2) | FLAG_ALL_ASCII,
        64,
        200,
        &[(1, &dense_row_lens), (5, &payload)],
    );
    assert!(matches!(
        FrsePage::open(&page_dense, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));
}

#[test]
fn rejects_whole_dictionary_with_non_canonical_mini_block_sparse_or_rle() {
    let opts = DecodeOptions::default();
    let flag_is_whole_dict: u16 = 1 << 0;

    // Sorted-unique dictionary with 200 distinct 3-byte ASCII entries (width = 8).
    let dict_entries: Vec<[u8; 3]> = (0..200u8)
        .map(|i| [b'a' + (i / 26), b'a' + (i % 26), b'0'])
        .collect();
    let dict_refs: Vec<&[u8]> = dict_entries.iter().map(<[u8; 3]>::as_slice).collect();
    let mut dict_page = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&dict_refs)
        .unwrap()
        .into_inner();
    set_flag(&mut dict_page, FLAG_SORTED_UNIQUE);

    let build_wd = |kind: u16, payload: &[u8]| {
        let mut dict_ids = Vec::new();
        dict_ids.extend_from_slice(&[8u8, 0x06, 0, 0]); // width = 8, CONST_U16 | OFFSET_U16
        dict_ids.extend_from_slice(&kind.to_le_bytes());
        dict_ids.extend_from_slice(&0u16.to_le_bytes());
        dict_ids.extend_from_slice(payload);
        build_frse_v1_page(
            flag_is_whole_dict | FLAG_ALL_ASCII,
            64,
            64 * 3,
            &[(1, &dict_page), (2, &dict_ids)],
        )
    };

    // 1. Non-canonical Sparse beaten by RLE (56 x ID 0, 8 x ID 1).
    let mut sparse_payload = Vec::new();
    sparse_payload.extend_from_slice(&0xFF00_0000_0000_0000u64.to_le_bytes());
    sparse_payload.extend([1u8; 8]);
    let bad_sparse = build_wd(0x8000u16, &sparse_payload);
    assert!(matches!(
        FrsePage::open(&bad_sparse, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));

    // 2. Non-canonical RLE tying Sparse (3 exceptions at lanes 0, 20, 63 -> 11 B == 11 B).
    let rle_tie = [5u8, 0, 18, 0, 41, 0, 1, 0, 2, 0, 3];
    let bad_rle = build_wd(u16::MAX - 1, &rle_tie);
    assert!(matches!(
        FrsePage::open(&bad_rle, &opts),
        Err(FrseError::CorruptBlock { .. })
    ));
}

/// Adversarial multi-byte mutations, section-header corruptions, zeroed symbol counts, and
/// `open_trusted` structural header/cross-section forgeries across all `AnchorMode x ResidualMode`
/// combinations must never panic or read OOB on any filter, prune, or decode path.
#[test]
fn adversarial_wire_mutations_and_open_trusted_forgeries_never_panic() {
    let mut rng_state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u64 = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };
    let opts = DecodeOptions::new();

    for (name, wire) in sample_wires(96) {
        // 1. Multi-byte random mutations across all sections through untrusted `FrsePage::open`.
        for _ in 0..48 {
            let mut mutated = wire.clone();
            let flips = 2 + usize::try_from(next_u64() % 5).unwrap();
            for _ in 0..flips {
                let pos = usize::try_from(next_u64() % mutated.len() as u64).unwrap();
                mutated[pos] ^= ((next_u64() & 0xFE) as u8) | 1;
            }
            if let Ok(page) = FrsePage::open(&mutated, &opts) {
                exercise_page_panic_free(page);
            }
        }

        // 2. Forged `total_raw_bytes` + flipped `FLAG_ALL_ASCII` through `FrsePage::open_trusted`.
        for forged_total in [0u32, 12, u32::MAX] {
            let mut mutated = wire.clone();
            mutated[12..16].copy_from_slice(&forged_total.to_le_bytes());
            if let Ok(page) = FrsePage::open_trusted(&mutated) {
                // `filter`, `prune`, `rows`, and `decode().row` must never panic on forged header
                // `total_raw_bytes` (`decode().all` explicitly documents panicking on corrupt
                // `open_trusted` buffers whose inner lengths disagree with `total_raw_bytes`).
                exercise_filter_prune_and_row_panic_free(page);
            }
        }
        {
            let mut mutated = wire.clone();
            let flags = read_flags(&mutated) ^ FLAG_ALL_ASCII;
            mutated[6..8].copy_from_slice(&flags.to_le_bytes());
            if let Ok(page) = FrsePage::open_trusted(&mutated) {
                exercise_page_panic_free(page);
            }
        }

        // 3. Zeroed `SymbolTable` (`symbol_count = 0`, valid empty `[4] SYMBOL_TABLE` = `[0; 4]`)
        //    on Symbol pages: rejected by `open`, and must never panic via `open_trusted` on any
        //    filter, prune, or single-row path.
        if let Some((sym_off, sym_len)) = crate::section_span(&wire, 4) {
            let mut zero_sym = wire.clone();
            let flags = read_flags(&wire) & !FLAG_HAS_CHECKSUM;
            let num_rows = u32::from_le_bytes(wire[8..12].try_into().unwrap());
            let total_raw = u32::from_le_bytes(wire[12..16].try_into().unwrap());
            let mut sections: Vec<(u8, Vec<u8>)> = Vec::new();
            for slot in 0u8..8 {
                if let Some((off, len)) = crate::section_span(&wire, slot) {
                    if slot == 4 {
                        sections.push((4, vec![0u8, 0, 0, 0]));
                    } else {
                        sections.push((slot, wire[off..off + len].to_vec()));
                    }
                }
            }
            let sec_refs: Vec<(u8, &[u8])> =
                sections.iter().map(|(s, b)| (*s, b.as_slice())).collect();
            let forged = build_frse_v1_page(flags, num_rows, total_raw, &sec_refs);
            assert!(
                FrsePage::open(&forged, &opts).is_err(),
                "{name}: zeroed symbol table must be rejected by open"
            );
            if let Ok(page) = FrsePage::open_trusted(&forged) {
                exercise_filter_prune_and_row_panic_free(page);
            }
            if sym_len >= 4 {
                zero_sym[sym_off..sym_off + 4].fill(0);
                if let Ok(page) = FrsePage::open(&zero_sym, &opts) {
                    exercise_page_panic_free(page);
                }
            }
        }

        // 4. Targeted section-header & group-metadata mutations in slots 1, 2, 5, 6 through `open`,
        //    plus mismatched valid `MODE_CONSTANT` `row_lens` (`0` and `1`) through `open` & `open_trusted`.
        for target_slot in [1u8, 2, 5, 6] {
            if let Some((off, len)) = crate::section_span(&wire, target_slot) {
                for delta_off in [0usize, 1, 4, 8, len.saturating_sub(1)] {
                    if delta_off < len {
                        let mut m = wire.clone();
                        m[off + delta_off] ^= 0xFF;
                        if let Ok(page) = FrsePage::open(&m, &opts) {
                            exercise_page_panic_free(page);
                        }
                    }
                }
            }
        }
        if crate::section_span(&wire, 1).is_some()
            && crate::section_span(&wire, 2).is_none()
            && (read_flags(&wire) & 1) == 0
        {
            let flags = read_flags(&wire) & !FLAG_HAS_CHECKSUM;
            let num_rows = u32::from_le_bytes(wire[8..12].try_into().unwrap());
            let total_raw = u32::from_le_bytes(wire[12..16].try_into().unwrap());
            for bad_len in [0u32, 1] {
                let mut sections: Vec<(u8, Vec<u8>)> = Vec::new();
                for slot in 0u8..8 {
                    if let Some((off, len)) = crate::section_span(&wire, slot) {
                        if slot == 1 {
                            sections.push((1, indexed_packed_const(bad_len).to_vec()));
                        } else {
                            sections.push((slot, wire[off..off + len].to_vec()));
                        }
                    }
                }
                let sec_refs: Vec<(u8, &[u8])> =
                    sections.iter().map(|(s, b)| (*s, b.as_slice())).collect();
                let forged = build_frse_v1_page(flags, num_rows, total_raw, &sec_refs);
                if let Ok(page) = FrsePage::open(&forged, &opts) {
                    exercise_page_panic_free(page);
                }
                if let Ok(page) = FrsePage::open_trusted(&forged)
                    && page.residual_mode() != ResidualMode::RowLz
                {
                    // `RowLz` inner LZ77 stream decode requires `row_lens` to match token output
                    // length (enforced by `FrsePage::open`); all other framed modes stay panic-free.
                    exercise_filter_prune_and_row_panic_free(page);
                }
            }
        }
    }
}
