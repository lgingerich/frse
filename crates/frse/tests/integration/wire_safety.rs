use crate::corpus::{Regime, generate_column};
use frse::{AnchorMode, CodecConfig, DecodeOptions, FrseBlock, FrseCodec, FrseError, ResidualMode};

fn configs() -> [CodecConfig; 3] {
    [
        crate::test_config(256, 2),
        crate::test_config(1024, 3),
        crate::test_config(4096, 4),
    ]
}

fn corrupt(detail: &'static str) -> Option<FrseError> {
    Some(FrseError::CorruptBlock { detail })
}

fn header_flags(
    anchor: AnchorMode,
    anchor_compressed: bool,
    ext_seed: bool,
    residual: ResidualMode,
    has_exceptions: bool,
) -> u8 {
    (anchor as u8)
        | (u8::from(anchor_compressed) << 2)
        | (u8::from(ext_seed) << 3)
        | ((residual as u8) << 4)
        | (u8::from(has_exceptions) << 7)
}

fn push_header(wire: &mut Vec<u8>, flags: u8, num_rows: u32) {
    wire.extend_from_slice(b"FRSE");
    wire.push(1); // version = 1
    wire.push(flags);
    wire.push(0); // ext_flags = 0
    wire.extend_from_slice(&num_rows.to_le_bytes());
}

/// Encode a `u32` slice into canonical `PackedU32` (64-element FOR mini-blocks) for hand-crafted
/// wire tests.
fn push_packed_u32(wire: &mut Vec<u8>, values: &[u32]) {
    let encode_group = |chunk: &[u32], out: &mut Vec<u8>| {
        let min_val = chunk.iter().copied().min().unwrap();
        let max_val = chunk.iter().copied().max().unwrap();
        let max_delta = max_val - min_val;
        let bw = if max_delta == 0 {
            0u8
        } else {
            u8::try_from(u32::BITS - max_delta.leading_zeros()).unwrap()
        };
        let min_code = if min_val == 0 {
            0u8
        } else if min_val < 256 {
            1
        } else if min_val < 65_536 {
            2
        } else {
            3
        };
        out.push((min_code << 6) | bw);
        match min_code {
            0 => {}
            1 => out.push(u8::try_from(min_val).unwrap()),
            2 => out.extend_from_slice(&u16::try_from(min_val).unwrap().to_le_bytes()),
            _ => out.extend_from_slice(&min_val.to_le_bytes()),
        }
        if bw > 0 {
            let mut bit_buf = 0u64;
            let mut bits = 0u32;
            for &val in chunk {
                bit_buf |= u64::from(val - min_val) << bits;
                bits += u32::from(bw);
                while bits >= 8 {
                    out.push(bit_buf.to_le_bytes()[0]);
                    bit_buf >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push(bit_buf.to_le_bytes()[0]);
            }
        }
    };
    if values.is_empty() {
        return;
    }
    if values.len() <= 64 {
        encode_group(values, wire);
        return;
    }
    let mut payload = Vec::new();
    for chunk in values.chunks(64) {
        encode_group(chunk, &mut payload);
    }
    wire.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
    wire.extend_from_slice(&payload);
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
                .to_bytes();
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
    assert_eq!(radix64_block.residual_mode(), ResidualMode::Radix64);
    wires.push(("Direct/Radix64".to_string(), radix64_block.to_bytes()));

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
        dirty_skeleton_block.residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    assert_eq!(dirty_skeleton_block.radix_exception_count(), 2);
    wires.push((
        "Direct/SkeletonNibble16+PFOR".to_string(),
        dirty_skeleton_block.to_bytes(),
    ));

    // Dirty Radix64 (Base64url with "<null>" exception).
    let mut dirty_base64_storage = base64_storage;
    dirty_base64_storage[5] = b"<null>".to_vec();
    let dirty_base64_refs: Vec<&[u8]> = dirty_base64_storage.iter().map(Vec::as_slice).collect();
    let dirty_radix64_block = FrseCodec::default().encode(&dirty_base64_refs).unwrap();
    assert_eq!(dirty_radix64_block.residual_mode(), ResidualMode::Radix64);
    assert_eq!(dirty_radix64_block.radix_exception_count(), 1);
    wires.push((
        "Direct/Radix64+PFOR".to_string(),
        dirty_radix64_block.to_bytes(),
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
    assert_eq!(pdict_block.anchor_mode(), AnchorMode::PrefixDictionary);
    wires.push(("PrefixDictionary/Sym".to_string(), pdict_block.to_bytes()));

    wires
}

/// Exercise every public read/query path on a deserialized block to prove it can never panic.
fn exercise_block_panic_free(block: &FrseBlock) {
    let mut decoded_data = Vec::new();
    let mut offsets = Vec::new();
    block.decode().all(&mut decoded_data, &mut offsets);
    assert_eq!(offsets.len(), block.row_count() as usize + 1);

    let mut bitmap = Vec::new();
    block
        .filter()
        .eq(b"probe", &mut bitmap)
        .expect("selection mask covers every row");
    block
        .filter()
        .starts_with(b"pr", &mut bitmap)
        .expect("selection mask covers every row");
    block
        .filter()
        .lt(b"m", &mut bitmap)
        .expect("selection mask covers every row");
    block
        .filter()
        .contains(b"abc", &mut bitmap)
        .expect("selection mask covers every row");

    let mut row_buf = Vec::new();
    let step = (block.row_count() as usize / 16).max(1);
    for row_idx in (0..block.row_count()).step_by(step) {
        let _ = block.rows().byte_len(row_idx).unwrap();
        block.decode().row(row_idx, &mut row_buf).unwrap();
        let _ = block.rows().eq(row_idx, b"probe").unwrap();
        let _ = block.rows().starts_with(row_idx, b"pr").unwrap();
        let _ = block.rows().lt(row_idx, b"m").unwrap();
        let _ = block.rows().contains(row_idx, b"abc").unwrap();
        let _ = block.rows().row_eq(0, row_idx).unwrap();
        let _ = block.rows().compare(0, row_idx).unwrap();
    }
}

/// Truncated headers, bad magic/version, reserved flag bits, and trailing wire bytes are rejected
/// with typed `FrseError`s.
#[test]
fn rejects_bad_headers_reserved_flags_and_trailing_bytes() {
    assert_eq!(
        FrseBlock::from_bytes(&[], &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"FRSE", &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"FRSE\x01\x00\x00\x00\x00\x00", &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"FRS00000000", &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"BAD!0000000", &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );

    let valid = FrseCodec::default().encode(&[]).unwrap().to_bytes();

    // Unsupported wire format version (byte 4 != 1) must fail with InvalidHeader.
    for bad_version in [0u8, 2u8, 255u8] {
        let mut wire = valid.clone();
        wire[4] = bad_version;
        assert_eq!(
            FrseBlock::from_bytes(&wire, &DecodeOptions::default()).err(),
            Some(FrseError::InvalidHeader)
        );
    }

    // Valid empty block (ResidualMode::Empty) with has_exceptions bit 7 set in flags (byte 5)
    // must fail with InvalidHeader.
    let mut bad_flags = valid.clone();
    bad_flags[5] |= 0x80;
    assert_eq!(
        FrseBlock::from_bytes(&bad_flags, &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );

    // Reserved extension flags (bits 4..=7) must fail with InvalidHeader.
    for bad_ext_flags in [0x10u8, 0x20u8, 0x80u8, 0xFFu8] {
        let mut wire = valid.clone();
        wire[6] = bad_ext_flags;
        assert_eq!(
            FrseBlock::from_bytes(&wire, &DecodeOptions::default()).err(),
            Some(FrseError::InvalidHeader)
        );
    }

    // Direct Raw block with has_exceptions bit 7 set must also fail with InvalidHeader.
    let mut bad_raw_flags = Vec::new();
    push_header(
        &mut bad_raw_flags,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, true),
        1,
    );
    assert_eq!(
        FrseBlock::from_bytes(&bad_raw_flags, &DecodeOptions::default()).err(),
        Some(FrseError::InvalidHeader)
    );

    // Trailing bytes must be rejected explicitly.
    let mut with_trailing = valid;
    with_trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert_eq!(
        FrseBlock::from_bytes(&with_trailing, &DecodeOptions::default()).err(),
        Some(FrseError::TrailingBytes { remaining: 2 })
    );
}

/// Forged wire blocks claiming huge row counts, lengths, or offsets are rejected without
/// panicking or allocating unbounded memory.
#[test]
fn rejects_oom_and_overflow_bombs() {
    // 1. Direct Raw block claiming 2 billion rows in tiny buffers -> must reject without OOM.
    let mut bomb = Vec::new();
    push_header(
        &mut bomb,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, false),
        2_000_000_000,
    );
    bomb.push(1);
    assert_eq!(
        FrseBlock::from_bytes(&bomb, &DecodeOptions::default()).err(),
        Some(FrseError::Truncated {
            expected: 15,
            actual: 12
        })
    );
    // Forged `payload_len = 0` for 2B rows (< 31_250_000 groups) rejected before allocation.
    let mut bomb_zero_payload = Vec::new();
    push_header(
        &mut bomb_zero_payload,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, false),
        2_000_000_000,
    );
    bomb_zero_payload.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        FrseBlock::from_bytes(&bomb_zero_payload, &DecodeOptions::default()).err(),
        corrupt("packed integer payload too short for group count")
    );
    // Forged `payload_len = 31_250_000` in 15B buffer rejected as Truncated before allocation.
    let mut bomb_huge_payload = Vec::new();
    push_header(
        &mut bomb_huge_payload,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, false),
        2_000_000_000,
    );
    bomb_huge_payload.extend_from_slice(&31_250_000u32.to_le_bytes());
    assert_eq!(
        FrseBlock::from_bytes(&bomb_huge_payload, &DecodeOptions::default()).err(),
        Some(FrseError::Truncated {
            expected: 31_250_015,
            actual: 15
        })
    );

    // 2. Direct Sym block claiming 10_000 symbols (> SYMBOLS_MAX = 4096).
    let mut sym_bomb = Vec::new();
    push_header(
        &mut sym_bomb,
        header_flags(
            AnchorMode::Direct,
            false,
            false,
            ResidualMode::Symbol,
            false,
        ),
        1,
    );
    sym_bomb.extend_from_slice(&10_000u16.to_le_bytes());
    assert!(matches!(
        FrseBlock::from_bytes(&sym_bomb, &DecodeOptions::default()),
        Err(FrseError::CorruptBlock { .. })
    ));

    // 3. WholeDictionary block claiming 100 rows and 0 anchors.
    let mut whole_dict_zero_anchors = Vec::new();
    push_header(
        &mut whole_dict_zero_anchors,
        header_flags(
            AnchorMode::WholeDictionary,
            false,
            false,
            ResidualMode::Empty,
            false,
        ),
        100,
    );
    whole_dict_zero_anchors.extend_from_slice(&0u32.to_le_bytes()); // num_anchors = 0
    whole_dict_zero_anchors.extend_from_slice(&0u32.to_le_bytes()); // wire_len = 0
    assert_eq!(
        FrseBlock::from_bytes(&whole_dict_zero_anchors, &DecodeOptions::default()).err(),
        corrupt("WholeDictionary block has rows but zero anchors")
    );

    // 4. WholeDictionary compressed anchor claiming huge raw_anchor_len with 0 compressed bytes.
    let mut anchor_bomb = Vec::new();
    push_header(
        &mut anchor_bomb,
        header_flags(
            AnchorMode::WholeDictionary,
            true,
            false,
            ResidualMode::Empty,
            false,
        ),
        1,
    );
    // Valid 1-symbol U8 dictionary ("a")
    anchor_bomb.extend_from_slice(&1u16.to_le_bytes()); // num_syms = 1
    anchor_bomb.push(0); // width_tag = U8
    anchor_bomb.push(1); // max_len = 1
    anchor_bomb.push(1); // lens[0] = 1
    anchor_bomb.push(b'a'); // phrase bytes
    // Anchor table: num_anchors = 1, raw_anchor_len = 1_000_000_000, wire_len = 0
    anchor_bomb.extend_from_slice(&1u32.to_le_bytes());
    push_packed_u32(&mut anchor_bomb, &[1_000_000_000]);
    anchor_bomb.extend_from_slice(&0u32.to_le_bytes()); // wire_len = 0
    // Must be rejected by O(1) expansion check *before* allocating `raw_anchor_len` bytes.
    assert_eq!(
        FrseBlock::from_bytes(&anchor_bomb, &DecodeOptions::default()).err(),
        corrupt("anchor table length exceeds what its symbol payload can decode to")
    );

    // 5. WholeDictionary constant-run block with 100_000 identical rows deserializes in
    //    O(wire_bytes) memory without allocating per-row arrays.
    let many_identical = vec![b"constant_value".as_slice(); 100_000];
    let block = FrseCodec::default().encode(&many_identical).unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
    let wire = block.to_bytes();
    assert!(
        wire.len() < 12_000,
        "WholeDictionary constant runs must stay tiny: {}B",
        wire.len()
    );
    let Ok(roundtrip) = FrseBlock::from_bytes(&wire, &DecodeOptions::default()) else {
        panic!("WholeDictionary constant-run wire must parse");
    };
    assert_eq!(roundtrip.row_count(), 100_000);
    assert_eq!(
        roundtrip.rows().byte_len(99_999).unwrap() as usize,
        b"constant_value".len()
    );
    let mut row_buf = Vec::new();
    roundtrip.decode().row(99_999, &mut row_buf).unwrap();
    assert_eq!(row_buf, b"constant_value");
}

/// Wires that parse but are not what `to_bytes` emits would break `compressed_bytes()` or let
/// compressed-domain queries disagree with decoded rows, so they must be rejected.
#[test]
fn rejects_non_canonical_encodings() {
    // Direct block, 1 Raw row "ab": header, row_lens, payload (no inline SymbolTable!).
    let direct_raw = |row_lens: &[u8]| {
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, false),
            1,
        );
        wire.extend_from_slice(row_lens);
        wire.extend_from_slice(&2u32.to_le_bytes());
        wire.extend_from_slice(b"ab");
        wire
    };
    let canonical_raw = direct_raw(&[0x40, 2]);
    let Ok(block) = FrseBlock::from_bytes(&canonical_raw, &DecodeOptions::default()) else {
        panic!("canonical control wire must parse");
    };
    assert_eq!(block.compressed_bytes(), canonical_raw.len() as u64);
    assert_eq!(
        FrseBlock::from_bytes(&direct_raw(&[0x80, 2, 0]), &DecodeOptions::default()).err(),
        corrupt("non-canonical packed integer base width")
    );

    // Non-canonical SymbolTable header `max_len` (claims 5 when actual max phrase len is 2).
    let mut bad_max_len = Vec::new();
    push_header(
        &mut bad_max_len,
        header_flags(
            AnchorMode::Direct,
            false,
            false,
            ResidualMode::Symbol,
            false,
        ),
        1,
    );
    bad_max_len.extend_from_slice(&1u16.to_le_bytes()); // num_syms = 1
    bad_max_len.push(0); // width_tag = U8
    bad_max_len.push(5); // non-canonical max_len (actual is 2)
    bad_max_len.push(2); // lens[0] = 2
    bad_max_len.extend_from_slice(b"ab");
    push_packed_u32(&mut bad_max_len, &[2]); // row_lens
    push_packed_u32(&mut bad_max_len, &[1]); // token_counts
    bad_max_len.extend_from_slice(&1u32.to_le_bytes()); // payload len
    bad_max_len.push(0); // sym 0
    assert_eq!(
        FrseBlock::from_bytes(&bad_max_len, &DecodeOptions::default()).err(),
        corrupt("symbol dictionary max_len does not match phrases")
    );

    // WholeDictionary with 2 rows and uncompressed anchors; duplicate values break ID equality.
    let whole_dict = |anchors: &[u8; 2]| {
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::WholeDictionary,
                false,
                false,
                ResidualMode::Empty,
                false,
            ),
            2,
        );
        wire.extend_from_slice(&2u32.to_le_bytes()); // num_anchors
        push_packed_u32(&mut wire, &[1, 1]); // packed anchor lengths
        wire.extend_from_slice(&2u32.to_le_bytes()); // wire_len
        wire.extend_from_slice(anchors);
        wire.push(1); // mini-block bit_width for 2 anchors
        wire.extend_from_slice(&1u32.to_le_bytes()); // num_groups
        wire.push(0); // group 0 is packed
        wire.extend_from_slice(&1u32.to_le_bytes()); // packed length
        wire.push(0b10); // ids [0, 1]
        wire
    };
    let Ok(whole_dictionary_block) =
        FrseBlock::from_bytes(&whole_dict(b"xy"), &DecodeOptions::default())
    else {
        panic!("canonical WholeDictionary control wire must parse");
    };
    assert!(!whole_dictionary_block.rows().row_eq(0, 1).unwrap());
    assert_eq!(
        FrseBlock::from_bytes(&whole_dict(b"xx"), &DecodeOptions::default()).err(),
        corrupt("WholeDictionary anchor table is not strictly sorted")
    );
    assert_eq!(
        FrseBlock::from_bytes(&whole_dict(b"yx"), &DecodeOptions::default()).err(),
        corrupt("WholeDictionary anchor table is not strictly sorted")
    );

    // Direct Nibble16 row of 3 chars over the alphabet "abc" (+ zero padding entries).
    let nibble = |packed: [u8; 2]| {
        let mut alphabet = [0u8; 16];
        alphabet[..3].copy_from_slice(b"abc");
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Nibble16,
                false,
            ),
            1,
        );
        wire.extend_from_slice(&alphabet);
        push_packed_u32(&mut wire, &[3]); // row_lens
        wire.extend_from_slice(&2u32.to_le_bytes());
        wire.extend_from_slice(&packed);
        wire
    };
    let Ok(nibble_block) = FrseBlock::from_bytes(&nibble([0x10, 0x02]), &DecodeOptions::default())
    else {
        panic!("canonical Nibble16 control wire must parse");
    };
    let mut row = Vec::new();
    nibble_block.decode().row(0, &mut row).unwrap();
    assert_eq!(row, b"abc");
    let mut bitmap = Vec::new();
    nibble_block
        .filter()
        .eq(b"abc", &mut bitmap)
        .expect("selection mask covers every row");
    assert_eq!(bitmap, [1]);
    let bad_nibble = corrupt("Nibble16 payload has out-of-alphabet digit or non-zero padding");
    // Non-zero padding nibble after the odd final character.
    assert_eq!(
        FrseBlock::from_bytes(&nibble([0x10, 0xF2]), &DecodeOptions::default()).err(),
        bad_nibble
    );
    // Digit 5 decodes to the zero padding byte that digit 3 already encodes.
    assert_eq!(
        FrseBlock::from_bytes(&nibble([0x50, 0x02]), &DecodeOptions::default()).err(),
        bad_nibble
    );

    // Direct Nibble16 with PFOR exception sidecar: row 0 = "abc" (normal), row 1 = "N/A"
    // (exception).
    let nibble_with_exception = |exception_bytes: &[u8]| {
        let mut alphabet = [0u8; 16];
        alphabet[..3].copy_from_slice(b"abc");
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Nibble16,
                true,
            ),
            2,
        );
        wire.extend_from_slice(&alphabet);
        push_packed_u32(&mut wire, &[3, 3]); // row_lens = [3, 3]
        // RadixExceptions: count=1, row_ids=[1], lens=[exception_bytes.len()], data=exception_bytes
        wire.extend_from_slice(&1u32.to_le_bytes());
        push_packed_u32(&mut wire, &[1]);
        push_packed_u32(&mut wire, &[u32::try_from(exception_bytes.len()).unwrap()]);
        wire.extend_from_slice(exception_bytes);
        // Nibble payload for row 0 only (2 bytes); row 1 has 0 compressed bytes.
        wire.extend_from_slice(&2u32.to_le_bytes());
        wire.extend_from_slice(&[0x10, 0x02]);
        wire
    };
    let Ok(exception_block) =
        FrseBlock::from_bytes(&nibble_with_exception(b"N/A"), &DecodeOptions::default())
    else {
        panic!("canonical Nibble16+PFOR control wire must parse");
    };
    assert_eq!(exception_block.radix_exception_count(), 1);
    exception_block.decode().row(1, &mut row).unwrap();
    assert_eq!(row, b"N/A");
    assert_eq!(
        FrseBlock::from_bytes(&nibble_with_exception(b"NA"), &DecodeOptions::default()).err(),
        corrupt("radix exception byte length does not match row residual length")
    );

    // Direct Radix64 row of 2 chars ("ab") packed into 12 bits (2 bytes) with 4 trailing pad bits.
    let radix64 = |packed: [u8; 2]| {
        let mut alphabet = [0u8; 64];
        alphabet[..3].copy_from_slice(b"abc");
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Radix64,
                false,
            ),
            1,
        );
        wire.extend_from_slice(&alphabet);
        push_packed_u32(&mut wire, &[2]); // row_lens = [2]
        wire.extend_from_slice(&2u32.to_le_bytes());
        wire.extend_from_slice(&packed);
        wire
    };
    // digit 0 ('a') | (digit 1 ('b') << 6) = 0x0040 -> [0x40, 0x00].
    let Ok(radix64_block) =
        FrseBlock::from_bytes(&radix64([0x40, 0x00]), &DecodeOptions::default())
    else {
        panic!("canonical Radix64 control wire must parse");
    };
    radix64_block.decode().row(0, &mut row).unwrap();
    assert_eq!(row, b"ab");
    let bad_radix64 = corrupt("Radix64 payload has out-of-alphabet digit or non-zero padding");
    // Non-zero trailing padding bits in high nibble of byte 1.
    assert_eq!(
        FrseBlock::from_bytes(&radix64([0x40, 0x10]), &DecodeOptions::default()).err(),
        bad_radix64
    );
    // Out-of-alphabet digit 10 (>= 3 distinct leading digits).
    assert_eq!(
        FrseBlock::from_bytes(&radix64([0x4A, 0x00]), &DecodeOptions::default()).err(),
        bad_radix64
    );

    // PrefixDictionary invariants: anchor 0 must be "", and row_anchors must stay in bounds.
    let prefix_dict = |anchor0_len: u8, row_anchor: u8| {
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::PrefixDictionary,
                false,
                false,
                ResidualMode::Raw,
                false,
            ),
            1,
        );
        wire.extend_from_slice(&2u32.to_le_bytes()); // num_anchors = 2
        push_packed_u32(&mut wire, &[u32::from(anchor0_len), 2]); // packed anchor lengths
        let anchor_bytes = if anchor0_len == 0 {
            b"hi".as_slice()
        } else {
            b"xhi".as_slice()
        };
        wire.extend_from_slice(&u32::try_from(anchor_bytes.len()).unwrap().to_le_bytes());
        wire.extend_from_slice(anchor_bytes);
        push_packed_u32(&mut wire, &[3]); // row_lens = [3]
        wire.push(row_anchor); // row_anchors = [row_anchor]
        wire.extend_from_slice(&1u32.to_le_bytes()); // residual len = 1
        wire.push(b'!');
        wire
    };
    let Ok(pdict_block) = FrseBlock::from_bytes(&prefix_dict(0, 1), &DecodeOptions::default())
    else {
        panic!("canonical PrefixDictionary control wire must parse");
    };
    pdict_block.decode().row(0, &mut row).unwrap();
    assert_eq!(row, b"hi!");
    assert_eq!(
        FrseBlock::from_bytes(&prefix_dict(1, 1), &DecodeOptions::default()).err(),
        corrupt("PrefixDictionary anchor 0 must be the empty prefix")
    );
    assert_eq!(
        FrseBlock::from_bytes(&prefix_dict(0, 2), &DecodeOptions::default()).err(),
        corrupt("PrefixDictionary row anchor ID out of bounds")
    );
}

/// Truncating valid wire blocks of every layout at every byte offset returns an error and never
/// panics.
#[test]
fn truncation_at_every_offset_never_panics() {
    let wires = sample_wires(128);
    let opts = DecodeOptions::new();
    for (name, wire) in wires {
        assert!(FrseBlock::from_bytes(&wire, &opts).is_ok());
        for cut in 0..wire.len() {
            assert!(
                FrseBlock::from_bytes(&wire[..cut], &opts).is_err(),
                "truncated wire at {cut}/{} for {name} must fail",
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
        // Single-byte mutations across header, metadata, and payload.
        for trial in 0..120 {
            let mut mutated = wire.clone();
            let pos = if trial < 64 {
                trial % mutated.len()
            } else {
                usize::try_from(next_u64() % mutated.len() as u64).unwrap()
            };
            let delta = ((next_u64() & 0xFE) as u8) | 1;
            mutated[pos] ^= delta;

            if let Ok(block) = FrseBlock::from_bytes(&mutated, &opts) {
                assert_eq!(block.compressed_bytes(), block.to_bytes().len() as u64);
                exercise_block_panic_free(&block);
            }
        }
    }
}

/// Non-canonical continuous `U12` token streams (trailing nonzero padding nibble, short/long
/// payload, or mismatched decoded length) are rejected on parse.
#[test]
fn rejects_non_canonical_continuous_u12_stream() {
    // Build a minimal canonical Direct/Sym/U12 block with 2 symbols ("ab", "cd"), 2 rows:
    //   row 0 = "ab"   (1 token: [0] at token offset 0)
    //   row 1 = "cdab" (2 tokens: [1, 0] at odd token offset 1)
    // Total = 3 tokens -> ceil(3 * 3 / 2) = 5 packed bytes:
    //   tok 0 = 0x000, tok 1 = 0x001, tok 2 = 0x000 -> [0x00, 0x10, 0x00, 0x00, 0x00].
    let make_u12_wire = |row_lens: [u8; 2], token_counts: [u8; 2], payload: &[u8]| {
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Symbol,
                false,
            ),
            2,
        );
        // Inline U12 SymbolTable with 2 symbols: sym 0 = "ab", sym 1 = "cd".
        wire.extend_from_slice(&2u16.to_le_bytes()); // num_syms = 2
        wire.push(1); // width_tag = U12
        wire.push(2); // max_len = 2
        wire.extend_from_slice(&[2, 2]); // lens
        wire.extend_from_slice(b"abcd"); // phrase bytes
        // Packed row_lens: [len0, len1]
        push_packed_u32(&mut wire, &[u32::from(row_lens[0]), u32::from(row_lens[1])]);
        // Packed per-row token counts: [tc0, tc1]
        push_packed_u32(
            &mut wire,
            &[u32::from(token_counts[0]), u32::from(token_counts[1])],
        );
        // Continuous U12 payload length + bytes
        wire.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        wire.extend_from_slice(payload);
        wire
    };

    let good_payload = [0x00u8, 0x10, 0x00, 0x00, 0x00];
    let ok_wire = make_u12_wire([2, 4], [1, 2], &good_payload);
    let Ok(block) = FrseBlock::from_bytes(&ok_wire, &DecodeOptions::default()) else {
        panic!("canonical continuous U12 control wire must parse");
    };
    assert_eq!(block.compressed_bytes(), ok_wire.len() as u64);
    let mut row = Vec::new();
    block.decode().row(0, &mut row).unwrap();
    assert_eq!(row, b"ab");
    block.decode().row(1, &mut row).unwrap();
    assert_eq!(row, b"cdab");
    assert!(block.rows().eq(1, b"cdab").unwrap());
    assert!(!block.rows().row_eq(0, 1).unwrap());
    let mut bitmap = Vec::new();
    block
        .filter()
        .contains(b"da", &mut bitmap)
        .expect("selection mask covers every row");
    assert_eq!(bitmap, [0b10]);

    // 1. Non-zero trailing padding nibble after odd total_tokens (= 3).
    let bad_pad = [0x00u8, 0x10, 0x00, 0x00, 0x10];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &bad_pad),
            &DecodeOptions::default()
        )
        .err(),
        corrupt("non-zero padding nibble after trailing U12 symbol code")
    );

    // 2. Payload byte length mismatch (6 bytes instead of ceil(3*3/2) = 5).
    let bad_len = [0x00u8, 0x10, 0x00, 0x00, 0x00, 0x00];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &bad_len),
            &DecodeOptions::default()
        )
        .err(),
        corrupt("residual payload length does not match sum of row payload lengths")
    );

    // 3. Out-of-bounds U12 symbol code at odd token index 1 (code = 2 >= num_syms = 2).
    let oob_odd_token = [0x00u8, 0x20, 0x00, 0x00, 0x00];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &oob_odd_token),
            &DecodeOptions::default()
        )
        .err(),
        corrupt("U12 symbol code out of dictionary bounds")
    );

    // 4. Out-of-bounds trailing U12 symbol code at token index 2 (code = 5 >= num_syms = 2).
    let oob_tail_token = [0x00u8, 0x10, 0x00, 0x05, 0x00];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &oob_tail_token),
            &DecodeOptions::default()
        )
        .err(),
        corrupt("trailing U12 symbol code out of dictionary bounds")
    );

    // 5. Row decoded length mismatch (row 1 claims 3 bytes but 2 tokens decode to 4 bytes).
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 3], [1, 2], &good_payload),
            &DecodeOptions::default()
        )
        .err(),
        corrupt("symbol payload decoded length does not match row length")
    );
}

/// Regression tests for canonical wire validation:
/// - Reserved `ext_flags` bits (bits `2..=7`, including `0x04`) rejected by both `FrseBlock` and
///   `FrseBlockRef`
/// - Non-zero trailing padding bits in partial `MiniBlockIds` packed groups rejected
/// - Non-zero garbage bytes after duplicate in `Alphabet16` / `Alphabet64` rejected
/// - `SkeletonTemplate` with `var_len == 0` rejected by both `FrseBlock` and `FrseBlockRef`
#[test]
fn rejects_reserved_ext_flags_and_non_canonical_mini_block_alphabet_skeleton() {
    use frse::FrseBlockRef;

    // 1. Reserved ext_flags bits (bits 4..=7, e.g. 0x10..=0x80) must be rejected with
    //    InvalidHeader, and bit 2 (EXT_ANCHOR_FRONT_CODED) must be rejected on non-WholeDictionary.
    let valid_wire = FrseCodec::default()
        .encode(&[b"apple", b"zebra"])
        .unwrap()
        .to_bytes();
    for bit in 4u8..8 {
        let mut corrupted = valid_wire.clone();
        corrupted[6] |= 1u8 << bit;
        assert_eq!(
            FrseBlock::from_bytes(&corrupted, &DecodeOptions::default()).err(),
            Some(FrseError::InvalidHeader),
            "FrseBlock must reject reserved ext_flags bit {bit}"
        );
        assert_eq!(
            FrseBlockRef::from_bytes_trusted(&corrupted, &DecodeOptions::default()).err(),
            Some(FrseError::InvalidHeader),
            "FrseBlockRef must reject reserved ext_flags bit {bit}"
        );
    }
    let mut bad_flag = valid_wire.clone();
    bad_flag[6] |= 0x04;
    assert!(matches!(
        FrseBlock::from_bytes(&bad_flag, &DecodeOptions::default()),
        Err(FrseError::CorruptBlock { .. })
    ));
    assert!(matches!(
        FrseBlockRef::from_bytes_trusted(&bad_flag, &DecodeOptions::default()),
        Err(FrseError::CorruptBlock { .. })
    ));

    // 2. Non-zero trailing padding bits in a partial packed MiniBlockIds group.
    let mut mini_block_wire = Vec::new();
    push_header(
        &mut mini_block_wire,
        header_flags(
            AnchorMode::WholeDictionary,
            false,
            false,
            ResidualMode::Empty,
            false,
        ),
        2,
    );
    mini_block_wire.extend_from_slice(&2u32.to_le_bytes()); // num_anchors = 2
    push_packed_u32(&mut mini_block_wire, &[1, 1]); // lens = [1, 1]
    mini_block_wire.extend_from_slice(&2u32.to_le_bytes());
    mini_block_wire.extend_from_slice(b"xy");
    mini_block_wire.push(1); // bit_width = 1
    mini_block_wire.extend_from_slice(&1u32.to_le_bytes()); // num_groups = 1
    mini_block_wire.push(0); // group 0 packed
    mini_block_wire.extend_from_slice(&1u32.to_le_bytes()); // packed_len = 1
    mini_block_wire.push(0b1000_0010); // rows [0, 1], illegal high pad bit 7 set!
    assert_eq!(
        FrseBlock::from_bytes(&mini_block_wire, &DecodeOptions::default()).err(),
        corrupt("mini-block packed group has non-zero padding bits")
    );

    // 3. Non-zero garbage bytes after duplicate in Alphabet16 and Alphabet64.
    let mut bad_alpha16 = Vec::new();
    push_header(
        &mut bad_alpha16,
        header_flags(
            AnchorMode::Direct,
            false,
            false,
            ResidualMode::Nibble16,
            false,
        ),
        1,
    );
    let mut alpha16 = [0u8; 16];
    alpha16[0] = b'a';
    alpha16[1] = b'a'; // duplicate!
    alpha16[2] = b'z'; // illegal trailing garbage!
    bad_alpha16.extend_from_slice(&alpha16);
    push_packed_u32(&mut bad_alpha16, &[1]);
    bad_alpha16.extend_from_slice(&1u32.to_le_bytes());
    bad_alpha16.push(0x00);
    assert_eq!(
        FrseBlock::from_bytes(&bad_alpha16, &DecodeOptions::default()).err(),
        corrupt("alphabet has non-zero entries after first duplicate")
    );

    let mut bad_alpha64 = Vec::new();
    push_header(
        &mut bad_alpha64,
        header_flags(
            AnchorMode::Direct,
            false,
            false,
            ResidualMode::Radix64,
            false,
        ),
        1,
    );
    let mut alpha64 = [0u8; 64];
    alpha64[0] = b'a';
    alpha64[1] = 0;
    alpha64[2] = 0; // duplicate 0
    alpha64[5] = b'Z'; // illegal trailing garbage!
    bad_alpha64.extend_from_slice(&alpha64);
    push_packed_u32(&mut bad_alpha64, &[1]);
    bad_alpha64.extend_from_slice(&1u32.to_le_bytes());
    bad_alpha64.push(0x00);
    assert_eq!(
        FrseBlock::from_bytes(&bad_alpha64, &DecodeOptions::default()).err(),
        corrupt("alphabet has non-zero entries after first duplicate")
    );

    // 4. SkeletonTemplate with var_len == 0 rejected by BOTH FrseBlock and
    //    FrseBlockRef::from_bytes_trusted.
    let mut zero_var_skeleton = Vec::new();
    push_header(
        &mut zero_var_skeleton,
        header_flags(
            AnchorMode::Direct,
            false,
            false,
            ResidualMode::SkeletonNibble16,
            false,
        ),
        1,
    );
    zero_var_skeleton.extend_from_slice(b"0123456789abcdef"); // valid Alphabet16
    zero_var_skeleton.push(4); // total_len = 4
    // All 4 positions constant, so var_len == 0.
    zero_var_skeleton.extend_from_slice(&0b1111u64.to_le_bytes());
    zero_var_skeleton.extend_from_slice(b"----");
    push_packed_u32(&mut zero_var_skeleton, &[4]);
    zero_var_skeleton.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        FrseBlock::from_bytes(&zero_var_skeleton, &DecodeOptions::default()).err(),
        corrupt("skeleton template has zero variable positions")
    );
    assert_eq!(
        FrseBlockRef::from_bytes_trusted(&zero_var_skeleton, &DecodeOptions::default()).err(),
        corrupt("skeleton template has zero variable positions")
    );
}

/// `row_eq` must compare decoded row content even when an adversarial/non-greedy `Symbol` wire
/// spells the same bytes with different valid symbol sequences (both `U8` and `U12`, including
/// mixed token-offset parity and `PrefixDictionary + Symbol`).
#[test]
fn row_eq_handles_non_canonical_sym_tokenizations() {
    // 6-symbol dictionary with overlapping phrases:
    //   0 = "a", 1 = "b", 2 = "c", 3 = "ab", 4 = "bc", 5 = "d"
    let push_dict = |wire: &mut Vec<u8>, width_tag: u8| {
        wire.extend_from_slice(&6u16.to_le_bytes());
        wire.push(width_tag);
        wire.push(2); // max_len
        wire.extend_from_slice(&[1, 1, 1, 2, 2, 1]);
        wire.extend_from_slice(b"abcabbcd");
    };

    // Rows (note odd/even token counts to exercise both U12 parities):
    //   0: "abc"  -> [3 ("ab"), 2 ("c")]             (2 tokens, off 0)
    //   1: "abc"  -> [0 ("a"), 4 ("bc")]             (2 tokens, off 2)
    //   2: "abc"  -> [0 ("a"), 1 ("b"), 2 ("c")]     (3 tokens, off 4)
    //   3: "abc"  -> [3 ("ab"), 2 ("c")]             (2 tokens, off 7 — odd start!)
    //   4: "abd"  -> [3 ("ab"), 5 ("d")]             (2 tokens, off 9 — odd start!)
    //   5: "aba"  -> [0 ("a"), 1 ("b"), 0 ("a")]     (3 tokens, off 11 — odd start!)
    //   6: "abca" -> [3 ("ab"), 2 ("c"), 0 ("a")]    (3 tokens, off 14)
    let expected: [&[u8]; 7] = [b"abc", b"abc", b"abc", b"abc", b"abd", b"aba", b"abca"];
    let row_tokens: [&[u16]; 7] = [
        &[3, 2],
        &[0, 4],
        &[0, 1, 2],
        &[3, 2],
        &[3, 5],
        &[0, 1, 0],
        &[3, 2, 0],
    ];
    let row_lens: Vec<u8> = expected
        .iter()
        .map(|row| u8::try_from(row.len()).unwrap())
        .collect();
    let token_counts: Vec<u8> = row_tokens
        .iter()
        .map(|tokens| u8::try_from(tokens.len()).unwrap())
        .collect();

    let pack_u12 = |tokens: &[u16]| -> Vec<u8> {
        let mut out = Vec::new();
        let mut idx = 0;
        while idx + 2 <= tokens.len() {
            let code0 = tokens[idx];
            let code1 = tokens[idx + 1];
            out.push(code0.to_le_bytes()[0]);
            out.push(((code0 >> 8) as u8) | (code1.to_le_bytes()[0] << 4));
            out.push(u8::try_from(code1 >> 4).unwrap());
            idx += 2;
        }
        if idx < tokens.len() {
            let code0 = tokens[idx];
            out.push(code0.to_le_bytes()[0]);
            out.push((code0 >> 8) as u8);
        }
        out
    };
    let flat_tokens: Vec<u16> = row_tokens.iter().copied().flatten().copied().collect();

    for (label, width_tag, payload) in [
        (
            "Direct+U8",
            0u8,
            flat_tokens
                .iter()
                .map(|&token| u8::try_from(token).unwrap())
                .collect::<Vec<u8>>(),
        ),
        ("Direct+U12", 1u8, pack_u12(&flat_tokens)),
    ] {
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Symbol,
                false,
            ),
            u32::try_from(expected.len()).unwrap(),
        );
        push_dict(&mut wire, width_tag);
        let row_lens_u32: Vec<u32> = row_lens.iter().map(|&v| u32::from(v)).collect();
        let token_counts_u32: Vec<u32> = token_counts.iter().map(|&v| u32::from(v)).collect();
        push_packed_u32(&mut wire, &row_lens_u32);
        push_packed_u32(&mut wire, &token_counts_u32);
        wire.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        wire.extend_from_slice(&payload);

        let Ok(block) = FrseBlock::from_bytes(&wire, &DecodeOptions::default()) else {
            panic!("{label}: valid non-greedy Sym wire must deserialize");
        };
        let mut row_buf = Vec::new();
        for (row_idx, &expected_row) in (0u32..).zip(expected.iter()) {
            block.decode().row(row_idx, &mut row_buf).unwrap();
            assert_eq!(
                row_buf.as_slice(),
                expected_row,
                "{label}: decode_row({row_idx})"
            );
        }
        for (row_a, expected_a) in (0u32..).zip(expected.iter()) {
            for (row_b, expected_b) in (0u32..).zip(expected.iter()) {
                assert_eq!(
                    block.rows().row_eq(row_a, row_b).unwrap(),
                    expected_a == expected_b,
                    "{label}: row_eq({row_a}, {row_b})"
                );
            }
        }
    }

    // PrefixDictionary + Symbol (U8) with shared prefix "pre_" and differently tokenized residuals:
    //   0: "pre_abc" -> anchor 1 ("pre_") + [3 ("ab"), 2 ("c")]
    //   1: "pre_abc" -> anchor 1 ("pre_") + [0 ("a"), 4 ("bc")]
    //   2: "pre_abd" -> anchor 1 ("pre_") + [3 ("ab"), 5 ("d")]
    let mut prefix_wire = Vec::new();
    push_header(
        &mut prefix_wire,
        header_flags(
            AnchorMode::PrefixDictionary,
            false,
            false,
            ResidualMode::Symbol,
            false,
        ),
        3,
    );
    push_dict(&mut prefix_wire, 0);
    // Anchor table: anchor 0 = "", anchor 1 = "pre_"
    prefix_wire.extend_from_slice(&2u32.to_le_bytes());
    push_packed_u32(&mut prefix_wire, &[0, 4]);
    prefix_wire.extend_from_slice(&4u32.to_le_bytes());
    prefix_wire.extend_from_slice(b"pre_");
    // row_lens = [7, 7, 7]
    push_packed_u32(&mut prefix_wire, &[7, 7, 7]);
    // row_anchors = [1, 1, 1]
    prefix_wire.extend_from_slice(&[1, 1, 1]);
    // token_counts = [2, 2, 2], payload = [3, 2, 0, 4, 3, 5]
    push_packed_u32(&mut prefix_wire, &[2, 2, 2]);
    prefix_wire.extend_from_slice(&6u32.to_le_bytes());
    prefix_wire.extend_from_slice(&[3, 2, 0, 4, 3, 5]);

    let Ok(block) = FrseBlock::from_bytes(&prefix_wire, &DecodeOptions::default()) else {
        panic!("PrefixDictionary+U8: valid non-greedy Sym wire must deserialize");
    };
    assert!(block.rows().row_eq(0, 1).unwrap());
    assert!(block.rows().row_eq(1, 0).unwrap());
    assert!(!block.rows().row_eq(0, 2).unwrap());
    assert!(!block.rows().row_eq(1, 2).unwrap());
}

/// Front-coded `WholeDictionary` (`EXT_ANCHOR_FRONT_CODED = 0x04`):
/// - Roundtrips byte-exact (both raw-suffix and Symbol-compressed-suffix variants) with
///   `compressed_bytes() == to_bytes().len()` and full `FrseBlockRef` zero-copy parity
/// - Rejects `anchor_count < 2`, `lcp > prev_len`/`cur_len`, non-canonical LCP
///   (`prev[lcp] == suf[0]`), unsorted/duplicate suffixes, and decompression bombs exceeding
///   `DecodeOptions::decoded_bytes_max`.
#[test]
fn front_coded_whole_dictionary_roundtrip_and_wire_safety() {
    use frse::FrseBlockRef;

    // A. Front-coded raw suffixes (< 128B anchor_data, long shared prefix -> front-coded without
    // Symbol).
    let raw_dict_values: &[&[u8]] = &[
        b"https://cdn.example.org/assets/v1/alpha",
        b"https://cdn.example.org/assets/v1/beta",
        b"https://cdn.example.org/assets/v1/gamma",
    ];
    let raw_rows: Vec<&[u8]> = (0..128)
        .map(|i| raw_dict_values[i % raw_dict_values.len()])
        .collect();
    let raw_block = FrseCodec::default().encode(&raw_rows).unwrap();
    assert_eq!(raw_block.anchor_mode(), AnchorMode::WholeDictionary);
    let raw_wire = raw_block.to_bytes();
    assert_eq!(raw_block.compressed_bytes(), raw_wire.len() as u64);
    assert_ne!(
        raw_wire[6] & 0x04,
        0,
        "expected EXT_ANCHOR_FRONT_CODED on shared-prefix raw WholeDictionary"
    );
    assert_eq!(
        raw_wire[5] & 0x04,
        0,
        "expected raw suffixes (no SymbolTable) on tiny WholeDictionary"
    );
    let raw_re = FrseBlock::from_bytes(&raw_wire, &DecodeOptions::default()).unwrap();
    assert_eq!(raw_re.to_bytes(), raw_wire);
    let raw_ref = FrseBlockRef::from_bytes_trusted(&raw_wire, &DecodeOptions::default()).unwrap();
    assert_eq!(
        raw_ref.total_raw_bytes().unwrap(),
        raw_block.total_raw_bytes()
    );
    let mut out = Vec::new();
    let mut offs = Vec::new();
    raw_re.decode().all(&mut out, &mut offs);
    for (idx, want) in raw_rows.iter().enumerate() {
        assert_eq!(&out[offs[idx] as usize..offs[idx + 1] as usize], *want);
    }

    // B. Front-coded Symbol-compressed suffixes (large shared-prefix URL dictionary + NULLs).
    let sym_dict_values: Vec<Vec<u8>> = (0..64)
        .map(|i| {
            format!(
                "https://storage.example.net/tenant-prod-01/warehouse/events/2026/12/\
                 part_{i:04}_payload.parquet"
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
    let sym_block = FrseCodec::default()
        .encode_with(frse::EncodeInput::slices(&sym_rows).with_validity(&validity))
        .unwrap();
    assert_eq!(sym_block.anchor_mode(), AnchorMode::WholeDictionary);
    let sym_wire = sym_block.to_bytes();
    assert_eq!(sym_block.compressed_bytes(), sym_wire.len() as u64);
    assert_ne!(
        sym_wire[6] & 0x04,
        0,
        "expected EXT_ANCHOR_FRONT_CODED on large shared-prefix WholeDictionary"
    );
    assert_ne!(
        sym_wire[5] & 0x04,
        0,
        "expected Symbol-compressed front-coded suffixes"
    );
    let sym_re = FrseBlock::from_bytes(&sym_wire, &DecodeOptions::default()).unwrap();
    assert_eq!(sym_re.to_bytes(), sym_wire);
    let sym_ref = FrseBlockRef::from_bytes_trusted(&sym_wire, &DecodeOptions::default()).unwrap();
    assert_eq!(
        sym_ref.total_raw_bytes().unwrap(),
        sym_block.total_raw_bytes()
    );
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

    // Helper to build a minimal front-coded WholeDictionary wire block (raw suffixes, 2 rows).
    let build_fc_wire = |anchor_lens: &[u8], lcp_lens: &[u8], suffix_bytes: &[u8]| -> Vec<u8> {
        let mut w = Vec::new();
        w.extend_from_slice(b"FRSE");
        w.push(1);
        w.push(header_flags(
            AnchorMode::WholeDictionary,
            false,
            false,
            ResidualMode::Empty,
            false,
        ));
        w.push(0x04); // EXT_ANCHOR_FRONT_CODED
        w.extend_from_slice(&2u32.to_le_bytes()); // num_rows = 2
        w.extend_from_slice(&u32::try_from(anchor_lens.len()).unwrap().to_le_bytes());
        let anchor_lens_u32: Vec<u32> = anchor_lens.iter().map(|&v| u32::from(v)).collect();
        push_packed_u32(&mut w, &anchor_lens_u32);
        if anchor_lens.len() >= 2 {
            let lcp_lens_u32: Vec<u32> = lcp_lens.iter().map(|&v| u32::from(v)).collect();
            push_packed_u32(&mut w, &lcp_lens_u32);
        }
        w.extend_from_slice(&u32::try_from(suffix_bytes.len()).unwrap().to_le_bytes());
        w.extend_from_slice(suffix_bytes);
        // Minimal valid MiniBlockIds (bit_width = 0 or 1, 1 constant group = anchor 0).
        let bw = if anchor_lens.len() <= 1 { 0u8 } else { 1u8 };
        w.push(bw);
        w.extend_from_slice(&1u32.to_le_bytes()); // 1 group
        w.push(1); // constant
        w.push(0); // const_id = 0
        w.extend_from_slice(&0u32.to_le_bytes()); // packed_len = 0
        w
    };

    // 1. anchor_count < 2 rejected by both FrseBlock and FrseBlockRef.
    let too_few = build_fc_wire(&[3], &[], b"abc");
    assert_eq!(
        FrseBlock::from_bytes(&too_few, &DecodeOptions::default()).err(),
        corrupt("front-coded anchor table requires at least 2 anchors")
    );
    assert_eq!(
        FrseBlockRef::from_bytes_trusted(&too_few, &DecodeOptions::default()).err(),
        corrupt("front-coded anchor table requires at least 2 anchors")
    );

    // 2. lcp > prev_len / cur_len rejected.
    let bad_lcp = build_fc_wire(&[3, 4], &[4], b"abc");
    assert_eq!(
        FrseBlock::from_bytes(&bad_lcp, &DecodeOptions::default()).err(),
        corrupt("front-coded anchor LCP exceeds anchor length")
    );

    // 3. Non-canonical under-reported LCP (`prev = "abx"`, `cur = "aby"`, forged lcp = 1 -> prev[1]
    //    == suf[0] == 'b').
    let non_canon = build_fc_wire(&[3, 3], &[1], b"abxby");
    assert_eq!(
        FrseBlock::from_bytes(&non_canon, &DecodeOptions::default()).err(),
        corrupt("WholeDictionary anchor table is not canonically strictly sorted")
    );

    // 4. Out-of-order suffix (`prev = "abz"`, `cur = "aby"`, lcp = 2 -> prev[2] > suf[0]).
    let unsorted = build_fc_wire(&[3, 3], &[2], b"abzy");
    assert_eq!(
        FrseBlock::from_bytes(&unsorted, &DecodeOptions::default()).err(),
        corrupt("WholeDictionary anchor table is not canonically strictly sorted")
    );

    // 5. Duplicate anchor (`suf_len == 0`: `prev = "abc"`, `cur = "abc"`, lcp = 3).
    let dup = build_fc_wire(&[3, 3], &[3], b"abc");
    assert_eq!(
        FrseBlock::from_bytes(&dup, &DecodeOptions::default()).err(),
        corrupt("WholeDictionary anchor table is not canonically strictly sorted")
    );

    // 6. Front-coding decompression bomb rejected by DecodeOptions::decoded_bytes_max BEFORE
    //    allocation. 200 anchors of length 250 each (= 50,000 raw anchor bytes) encoded with only
    //    ~450 wire bytes!
    let mut bomb_lens = vec![250u8; 200];
    bomb_lens[0] = 249;
    let bomb_lcps = vec![249u8; 199];
    let mut bomb_suf = vec![b'a'; 249];
    for idx in 1..200u8 {
        bomb_suf.push(idx);
    }
    let bomb_wire = build_fc_wire(&bomb_lens, &bomb_lcps, &bomb_suf);
    let tight = DecodeOptions::new().with_decoded_bytes_max(4_096);
    assert!(matches!(
        FrseBlock::from_bytes(&bomb_wire, &tight),
        Err(FrseError::LimitExceeded { .. })
    ));

    // 7. Non-front-coded anchor table exceeding DecodeOptions::decoded_bytes_max is also rejected
    //    before allocating/decoding AnchorTable::data (even when num_rows = 1 references only a
    //    tiny anchor and another unreferenced anchor inflates raw_anchor_bytes).
    let mut non_fc_wire = Vec::new();
    push_header(
        &mut non_fc_wire,
        header_flags(
            AnchorMode::WholeDictionary,
            false,
            false,
            ResidualMode::Empty,
            false,
        ),
        1,
    );
    non_fc_wire.extend_from_slice(&2u32.to_le_bytes()); // anchor_count = 2
    push_packed_u32(&mut non_fc_wire, &[1, 8_192]); // raw_anchor_bytes = 8,193 > 4,096
    non_fc_wire.extend_from_slice(&8_193u32.to_le_bytes());
    non_fc_wire.push(b'a');
    non_fc_wire.extend_from_slice(&vec![b'b'; 8_192]);
    // MiniBlockIds: 1 row referencing anchor 0 (1 byte total payload).
    non_fc_wire.push(1); // bit_width = 1
    non_fc_wire.extend_from_slice(&1u32.to_le_bytes()); // group_count = 1
    non_fc_wire.push(1); // const bitmap bit 0 set
    non_fc_wire.push(0); // const id = 0
    non_fc_wire.extend_from_slice(&0u32.to_le_bytes()); // packed_len = 0
    // Under default limits it parses cleanly (total_raw_bytes = 1), while tight decoded_bytes_max
    // rejects raw_anchor_bytes = 8,193 before allocating the anchor buffer.
    assert_eq!(
        FrseBlock::from_bytes(&non_fc_wire, &DecodeOptions::default())
            .unwrap()
            .total_raw_bytes(),
        1
    );
    assert!(matches!(
        FrseBlock::from_bytes(&non_fc_wire, &tight),
        Err(FrseError::LimitExceeded { .. })
    ));
}

#[test]
fn front_coded_inline_copy_length_tiers_and_restart_points() {
    // Exercise every inline-copy length tier in `copy_inline_padded` (0-len restart prefix,
    // 1..=16 padded & unpadded tail, 17..=32, 33..=64, 65..=256, and >256 bytes) across both
    // trusted and untrusted loads and repeated TLS scratch reuse.
    let prefix_20 = "a".repeat(20);
    let prefix_48 = "b".repeat(48);
    let prefix_120 = "c".repeat(120);
    let prefix_300 = "d".repeat(300);
    let long_suffix_300 = "z".repeat(300);

    let dict: Vec<String> = vec![
        // Restart point (prefix 0) + tiny suffix
        "!".to_string(),
        // Short prefix (<= 16) + various suffix tiers
        format!("{prefix_20}0"),
        format!("{prefix_20}1_suffix_10b"),
        format!("{prefix_20}2_{}", "x".repeat(24)),
        format!("{prefix_20}3_{}", "y".repeat(50)),
        format!("{prefix_20}4_{}", "w".repeat(140)),
        format!("{prefix_20}5_{long_suffix_300}"),
        // 0-len prefix restart to `b` + 33..=64 prefix tier
        format!("{prefix_48}a"),
        format!("{prefix_48}bcdefghijklm"),
        // 0-len prefix restart to `c` + 65..=256 prefix tier
        format!("{prefix_120}a"),
        format!("{prefix_120}b_{}", "m".repeat(80)),
        // 0-len prefix restart to `d` + >256 prefix tier + 1-byte final suffix (unpadded tail)
        format!("{prefix_300}a"),
        format!("{prefix_300}b"),
    ];
    let rows: Vec<&[u8]> = (0..512).map(|i| dict[i % dict.len()].as_bytes()).collect();
    let block = FrseCodec::default().encode(&rows).unwrap();
    assert_eq!(block.anchor_mode(), AnchorMode::WholeDictionary);
    let wire = block.to_bytes();
    assert_ne!(
        wire[6] & 0x04,
        0,
        "expected EXT_ANCHOR_FRONT_CODED on tiered-prefix WholeDictionary"
    );

    let opts = DecodeOptions::default();
    // Load twice each (trusted + untrusted) to exercise warm TLS scratch reuse.
    for _ in 0..2 {
        for loaded in [
            FrseBlock::from_bytes(&wire, &opts).unwrap(),
            FrseBlock::from_bytes_trusted(&wire, &opts).unwrap(),
        ] {
            let wd = loaded.as_whole_dictionary().unwrap();
            assert_eq!(wd.dictionary_count() as usize, dict.len());
            let dict_data = wd.dictionary_data();
            let dict_offsets = wd.dictionary_offsets();
            for (idx, want) in dict.iter().enumerate() {
                let got = &dict_data[dict_offsets[idx] as usize..dict_offsets[idx + 1] as usize];
                assert_eq!(got, want.as_bytes());
            }
            let mut out = Vec::new();
            let mut offs = Vec::new();
            loaded.decode().all(&mut out, &mut offs);
            for (idx, want) in rows.iter().enumerate() {
                assert_eq!(&out[offs[idx] as usize..offs[idx + 1] as usize], *want);
            }
        }
    }
}

/// `EXT_ALL_ASCII` (`0x08`) flag & `is_ascii()` accessor:
/// - `true` on empty, all-NULL, pure-ASCII `WholeDictionary` and `Framed` blocks, and when only
///   `NULL` rows carry non-ASCII bytes in the encode input.
/// - `false` when even a single valid row contains a non-ASCII byte (e.g. `"\u{212A}"`, `"café"`),
///   across `Slices`, `Offsets`, and `Views` encode inputs.
/// - Roundtrips identically through `to_bytes()` -> `from_bytes()`, `from_bytes_trusted()`,
///   `FrseBlockRef::from_bytes_trusted()`, and `FrseBlockRef::from_bytes_checksummed()`.
/// - `from_bytes()` rejects forged `EXT_ALL_ASCII` bits on non-ASCII `WholeDictionary`,
///   `Framed+Raw`, `Framed+Symbol`, and `Framed+Radix` blocks with `FrseError::CorruptBlock`.
#[test]
fn ext_all_ascii_roundtrip_and_corrupt_wire_rejection() {
    use frse::{EncodeInput, FrseBlockRef, ResidualMode};

    let opts = DecodeOptions::default();
    let check_roundtrip = |block: &FrseBlock, expect_ascii: bool| {
        assert_eq!(block.is_ascii(), expect_ascii);
        let wire = block.to_bytes();
        assert_eq!((wire[6] & 0x08) != 0, expect_ascii);
        let untrusted = FrseBlock::from_bytes(&wire, &opts).unwrap();
        let trusted = FrseBlock::from_bytes_trusted(&wire, &opts).unwrap();
        let block_ref = FrseBlockRef::from_bytes_trusted(&wire, &opts).unwrap();
        assert_eq!(untrusted.is_ascii(), expect_ascii);
        assert_eq!(trusted.is_ascii(), expect_ascii);
        assert_eq!(block_ref.is_ascii(), expect_ascii);
        if block.has_checksum() {
            let checked_ref = FrseBlockRef::from_bytes_checksummed(&wire, &opts).unwrap();
            assert_eq!(checked_ref.is_ascii(), expect_ascii);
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
    assert_eq!(ascii_wd.anchor_mode(), AnchorMode::WholeDictionary);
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
    assert_ne!(ascii_framed.anchor_mode(), AnchorMode::WholeDictionary);
    check_roundtrip(&ascii_framed, true);

    // 4. Single non-ASCII valid row flips `is_ascii()` to `false` across all input sources.
    let mut mixed_owned = ascii_framed_owned.clone();
    mixed_owned[77] = "https://example.com/items/café/details".to_owned();
    let mixed_rows: Vec<&[u8]> = mixed_owned.iter().map(String::as_bytes).collect();
    let mixed_slices = FrseCodec::default().encode(&mixed_rows).unwrap();
    check_roundtrip(&mixed_slices, false);

    // Flat offsets input (contiguous non-null fast path in `FlatRows::all_ascii`).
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

    // 5. Corrupt wire: setting `EXT_ALL_ASCII` on non-ASCII blocks must be rejected by
    //    `FrseBlock::from_bytes` across WholeDictionary, Framed+Raw, Framed+Symbol, and
    //    Framed+Radix (with PFOR exception).
    let non_ascii_wd_rows: Vec<&[u8]> = [b"plain".as_slice(), "\u{212A}".as_bytes()].repeat(16);
    let non_ascii_wd = FrseCodec::default().encode(&non_ascii_wd_rows).unwrap();
    assert_eq!(non_ascii_wd.anchor_mode(), AnchorMode::WholeDictionary);
    check_roundtrip(&non_ascii_wd, false);

    let non_ascii_raw = FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
        .encode(&[b"abc".as_slice(), "café".as_bytes()])
        .unwrap();
    assert_eq!(non_ascii_raw.residual_mode(), ResidualMode::Raw);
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
    assert_eq!(non_ascii_symbol.residual_mode(), ResidualMode::Symbol);
    check_roundtrip(&non_ascii_symbol, false);

    let mut non_ascii_radix_owned: Vec<String> = (0..64)
        .map(|i| format!("{:016x}", (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
        .collect();
    non_ascii_radix_owned[3] = "café_exception!!".to_owned();
    let non_ascii_radix_rows: Vec<&[u8]> =
        non_ascii_radix_owned.iter().map(String::as_bytes).collect();
    let non_ascii_radix =
        FrseCodec::with_config(CodecConfig::default().with_whole_dictionary(false))
            .encode(&non_ascii_radix_rows)
            .unwrap();
    assert!(matches!(
        non_ascii_radix.residual_mode(),
        ResidualMode::Nibble16 | ResidualMode::SkeletonNibble16 | ResidualMode::Radix64
    ));
    check_roundtrip(&non_ascii_radix, false);

    for (label, block) in [
        ("WholeDictionary", non_ascii_wd),
        ("Framed+Raw", non_ascii_raw),
        ("Framed+Symbol", non_ascii_symbol),
        ("Framed+Radix", non_ascii_radix),
    ] {
        let mut forged = block.to_bytes();
        assert_eq!(forged[6] & 0x08, 0, "{label} must not set EXT_ALL_ASCII");
        forged[6] |= 0x08;
        assert!(
            matches!(
                FrseBlock::from_bytes(&forged, &opts),
                Err(FrseError::CorruptBlock { .. })
            ),
            "from_bytes must reject forged EXT_ALL_ASCII on {label}"
        );
    }
}
