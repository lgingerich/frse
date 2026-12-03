use crate::corpus::{Regime, generate_column};
use frse::{
    AnchorMode, CodecConfig, CodecError, FrseBlock, FrseCodec, ReadOptions, ResidualMode,
    SeedDictionary,
};

fn configs() -> [CodecConfig; 3] {
    [
        crate::test_config(256, 2),
        crate::test_config(1024, 3),
        crate::test_config(4096, 4),
    ]
}

fn corrupt(detail: &'static str) -> Option<CodecError> {
    Some(CodecError::CorruptBlock { detail })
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

fn push_header(w: &mut Vec<u8>, flags: u8, num_rows: u32) {
    w.extend_from_slice(b"FRSE");
    w.push(1); // version = 1
    w.push(flags);
    w.push(0); // ext_flags = 0
    w.extend_from_slice(&num_rows.to_le_bytes());
}

/// Honest wires for every regime under every config, plus `Radix64`, `PrefixDict`, dirty PFOR
/// radix blocks, and seeded wires.
fn sample_wires(rows_per_block: usize) -> Vec<(String, Vec<u8>, Option<SeedDictionary>)> {
    let mut wires = Vec::new();
    for regime in Regime::ALL {
        let col = generate_column(regime, 32 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(rows_per_block)];
        for cfg in configs() {
            let wire = FrseCodec::with_config(cfg)
                .encode(slice)
                .unwrap()
                .to_bytes();
            wires.push((format!("{regime:?}/{cfg:?}"), wire, None));
        }
        let cfg = CodecConfig::default();
        let seed = SeedDictionary::train(&rows, &cfg);
        let blk = FrseCodec::with_config(cfg)
            .encode_with_seed(slice, &seed)
            .unwrap();
        if blk.uses_external_seed() {
            wires.push((format!("{regime:?}/seeded"), blk.to_bytes(), Some(seed)));
        }
    }

    // Explicitly include Direct+Radix64, PrefixDict, and PFOR dirty radix wires in fuzzing.
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng
    };
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let b64_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
        .map(|i| {
            (0..24 + (i % 13))
                .map(|_| B64[((next_u64() >> 58) & 63) as usize])
                .collect()
        })
        .collect();
    let b64_refs: Vec<&[u8]> = b64_storage.iter().map(Vec::as_slice).collect();
    let r64_blk = FrseCodec::default().encode(&b64_refs).unwrap();
    assert_eq!(r64_blk.residual_mode(), ResidualMode::Radix64);
    wires.push(("Direct/Radix64".to_string(), r64_blk.to_bytes(), None));

    // Dirty SkeletonNibble16 (UUIDs with "N/A" and "" exceptions).
    let mut next_hex = |n: usize| -> String {
        (0..n)
            .map(|_| char::from(b"0123456789abcdef"[(next_u64() >> 60) as usize]))
            .collect()
    };
    let dirty_uuid_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
        .map(|i| match i {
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
    let dirty_skel_blk = FrseCodec::default().encode(&dirty_uuid_refs).unwrap();
    assert_eq!(
        dirty_skel_blk.residual_mode(),
        ResidualMode::SkeletonNibble16
    );
    assert_eq!(dirty_skel_blk.radix_exception_count(), 2);
    wires.push((
        "Direct/SkeletonNibble16+PFOR".to_string(),
        dirty_skel_blk.to_bytes(),
        None,
    ));

    // Dirty Radix64 (Base64url with "<null>" exception).
    let mut dirty_b64_storage = b64_storage;
    dirty_b64_storage[5] = b"<null>".to_vec();
    let dirty_b64_refs: Vec<&[u8]> = dirty_b64_storage.iter().map(Vec::as_slice).collect();
    let dirty_r64_blk = FrseCodec::default().encode(&dirty_b64_refs).unwrap();
    assert_eq!(dirty_r64_blk.residual_mode(), ResidualMode::Radix64);
    assert_eq!(dirty_r64_blk.radix_exception_count(), 1);
    wires.push((
        "Direct/Radix64+PFOR".to_string(),
        dirty_r64_blk.to_bytes(),
        None,
    ));

    let prefixes = [
        "arn:aws:s3:::prod-analytics-warehouse-us-east-1/events/",
        "https://cdn.global-storage.example.com/v2/blobs/immutable/",
        "gs://ml-training-artifacts-europe-west4/checkpoints/run-",
    ];
    let pd_storage: Vec<Vec<u8>> = (0..rows_per_block.max(64))
        .map(|i| {
            let p = prefixes[(i * 7 + 1) % prefixes.len()];
            format!("{p}tenant={}/item_{i:06}", i % 19).into_bytes()
        })
        .collect();
    let pd_refs: Vec<&[u8]> = pd_storage.iter().map(Vec::as_slice).collect();
    let pd_blk = FrseCodec::default().encode(&pd_refs).unwrap();
    assert_eq!(pd_blk.anchor_mode(), AnchorMode::PrefixDict);
    wires.push(("PrefixDict/Sym".to_string(), pd_blk.to_bytes(), None));

    wires
}

/// Exercise every public read/query path on a deserialized block to prove it can never panic.
fn exercise_block_panic_free(blk: &FrseBlock) {
    let mut out = Vec::new();
    let mut offs = Vec::new();
    blk.decode_all(&mut out, &mut offs);
    assert_eq!(offs.len(), blk.num_rows() + 1);

    let mut bm = Vec::new();
    blk.filter_eq(b"probe", None, &mut bm);
    blk.filter_starts_with(b"pr", None, &mut bm);
    blk.filter_lt(b"m", None, &mut bm);
    blk.filter_contains(b"abc", None, &mut bm);

    let mut row_buf = Vec::new();
    let step = (blk.num_rows() / 16).max(1);
    for r in (0..blk.num_rows()).step_by(step) {
        let _ = blk.byte_len(r).unwrap();
        blk.decode_row(r, &mut row_buf).unwrap();
        let _ = blk.eq(r, b"probe").unwrap();
        let _ = blk.starts_with(r, b"pr").unwrap();
        let _ = blk.lt(r, b"m").unwrap();
        let _ = blk.hash_row(r).unwrap();
        let _ = blk.contains(r, b"abc").unwrap();
        let _ = blk.row_eq(0, r).unwrap();
        let _ = blk.cmp_rows(0, r).unwrap();
    }
}

#[test]
fn rejects_bad_headers_reserved_flags_and_trailing_bytes() {
    assert_eq!(
        FrseBlock::from_bytes(&[], &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"FRSE", &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"FRSE\x01\x00\x00\x00\x00\x00", &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"FRS00000000", &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );
    assert_eq!(
        FrseBlock::from_bytes(b"BAD!0000000", &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );

    let valid = FrseCodec::default().encode(&[]).unwrap().to_bytes();

    // Unsupported wire format version (byte 4 != 1) must fail with InvalidHeader.
    for bad_ver in [0u8, 2u8, 255u8] {
        let mut w = valid.clone();
        w[4] = bad_ver;
        assert_eq!(
            FrseBlock::from_bytes(&w, &ReadOptions::default()).err(),
            Some(CodecError::InvalidHeader)
        );
    }

    // Valid empty block (ResidualMode::Empty) with has_exceptions bit 7 set in flags (byte 5)
    // must fail with InvalidHeader.
    let mut bad_flags = valid.clone();
    bad_flags[5] |= 0x80;
    assert_eq!(
        FrseBlock::from_bytes(&bad_flags, &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );

    // Reserved extension flags (byte 6 != 0) must fail with InvalidHeader.
    for bad_ext in [0x08u8, 0x10u8, 0x80u8, 0xFFu8] {
        let mut w = valid.clone();
        w[6] = bad_ext;
        assert_eq!(
            FrseBlock::from_bytes(&w, &ReadOptions::default()).err(),
            Some(CodecError::InvalidHeader)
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
        FrseBlock::from_bytes(&bad_raw_flags, &ReadOptions::default()).err(),
        Some(CodecError::InvalidHeader)
    );

    // Trailing bytes must be rejected explicitly.
    let mut with_trailing = valid;
    with_trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert_eq!(
        FrseBlock::from_bytes(&with_trailing, &ReadOptions::default()).err(),
        Some(CodecError::TrailingBytes { remaining: 2 })
    );
}

#[test]
fn rejects_missing_and_mismatched_external_seed() {
    let col = generate_column(Regime::JsonLogs, 128 * 1024);
    let rows = col.rows();
    let sample = &rows[..rows.len().min(600)];
    let cfg = CodecConfig::default();
    let seed = SeedDictionary::train(sample, &cfg);
    let codec = FrseCodec::with_config(cfg);
    let blk = codec.encode_with_seed(sample, &seed).unwrap();
    assert!(blk.uses_external_seed());

    let wire = blk.to_bytes();
    assert_eq!(
        FrseBlock::from_bytes(&wire, &ReadOptions::default()).err(),
        Some(CodecError::MissingExternalSeed)
    );

    // Passing a different SeedDictionary must fail with SeedMismatch (not silently decode garbage).
    let other_col = generate_column(Regime::NaturalText, 64 * 1024);
    let other_rows = other_col.rows();
    let wrong_seed = SeedDictionary::train(&other_rows[..other_rows.len().min(400)], &cfg);
    assert_ne!(wrong_seed.fingerprint(), seed.fingerprint());
    assert_eq!(
        FrseBlock::from_bytes(&wire, &ReadOptions::new().with_seed(&wrong_seed)).err(),
        Some(CodecError::SeedMismatch {
            expected: seed.fingerprint(),
            actual: wrong_seed.fingerprint(),
        })
    );

    // Corrupting the seed wire itself must fail cleanly.
    let seed_wire = seed.to_bytes();
    assert_eq!(
        SeedDictionary::from_bytes(&seed_wire[..3]).err(),
        Some(CodecError::InvalidHeader)
    );
    let mut bad_seed = seed_wire.clone();
    bad_seed.push(0);
    assert_eq!(
        SeedDictionary::from_bytes(&bad_seed).err(),
        Some(CodecError::TrailingBytes { remaining: 1 })
    );

    assert!(FrseBlock::from_bytes(&wire, &ReadOptions::new().with_seed(&seed)).is_ok());
}

#[test]
fn rejects_oom_and_overflow_bombs() {
    // 1. Direct Raw block claiming 2 billion rows in 12 bytes -> must reject without OOM.
    let mut bomb = Vec::new();
    push_header(
        &mut bomb,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, false),
        2_000_000_000,
    );
    bomb.push(1); // compact width = 1
    assert_eq!(
        FrseBlock::from_bytes(&bomb, &ReadOptions::default()).err(),
        Some(CodecError::Truncated {
            expected: 2_000_000_012,
            actual: 12
        })
    );

    // 2. Direct Sym block claiming 10_000 symbols (> MAX_SYMS = 4096).
    let mut sym_bomb = Vec::new();
    push_header(
        &mut sym_bomb,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Sym, false),
        1,
    );
    sym_bomb.extend_from_slice(&10_000u16.to_le_bytes());
    assert!(matches!(
        FrseBlock::from_bytes(&sym_bomb, &ReadOptions::default()),
        Err(CodecError::CorruptBlock { .. })
    ));

    // 3. WholeDict block claiming 100 rows and 0 anchors.
    let mut wd_zero_anc = Vec::new();
    push_header(
        &mut wd_zero_anc,
        header_flags(
            AnchorMode::WholeDict,
            false,
            false,
            ResidualMode::Empty,
            false,
        ),
        100,
    );
    wd_zero_anc.extend_from_slice(&0u32.to_le_bytes()); // n_anc = 0
    wd_zero_anc.push(1); // compact width
    wd_zero_anc.extend_from_slice(&0u32.to_le_bytes()); // wlen = 0
    assert_eq!(
        FrseBlock::from_bytes(&wd_zero_anc, &ReadOptions::default()).err(),
        corrupt("WholeDict block has rows but zero anchors")
    );

    // 4. WholeDict compressed anchor claiming huge raw_anc_len with 0 compressed bytes.
    let mut anc_bomb = Vec::new();
    push_header(
        &mut anc_bomb,
        header_flags(
            AnchorMode::WholeDict,
            true,
            false,
            ResidualMode::Empty,
            false,
        ),
        1,
    );
    // Valid 1-symbol U8 dictionary ("a")
    anc_bomb.extend_from_slice(&1u16.to_le_bytes()); // n_syms = 1
    anc_bomb.push(0); // wtag = U8
    anc_bomb.push(1); // max_len = 1
    anc_bomb.push(1); // lens[0] = 1
    anc_bomb.push(b'a'); // phrase bytes
    // Anchor table: n_anc = 1, raw_anc_len = 1_000_000_000, wlen = 0
    anc_bomb.extend_from_slice(&1u32.to_le_bytes());
    anc_bomb.push(4); // compact width 4
    anc_bomb.extend_from_slice(&1_000_000_000u32.to_le_bytes());
    anc_bomb.extend_from_slice(&0u32.to_le_bytes()); // wlen = 0
    // Must be rejected by O(1) expansion check *before* allocating `raw_anc_len` bytes.
    assert_eq!(
        FrseBlock::from_bytes(&anc_bomb, &ReadOptions::default()).err(),
        corrupt("symbol payload decoded length does not match row length")
    );

    // 5. WholeDict constant-run block with 100_000 identical rows deserializes in O(wire_bytes)
    //    memory without allocating per-row arrays.
    let many_identical = vec![b"constant_value".as_slice(); 100_000];
    let blk = FrseCodec::default().encode(&many_identical).unwrap();
    assert_eq!(blk.anchor_mode(), AnchorMode::WholeDict);
    let wire = blk.to_bytes();
    assert!(
        wire.len() < 12_000,
        "WholeDict constant runs must stay tiny: {}B",
        wire.len()
    );
    let Ok(rt) = FrseBlock::from_bytes(&wire, &ReadOptions::default()) else {
        panic!("WholeDict constant-run wire must parse");
    };
    assert_eq!(rt.num_rows(), 100_000);
    assert_eq!(rt.byte_len(99_999).unwrap(), b"constant_value".len());
    let mut row_buf = Vec::new();
    rt.decode_row(99_999, &mut row_buf).unwrap();
    assert_eq!(row_buf, b"constant_value");
}

/// Wires that parse but are not what `to_bytes` emits would break `compressed_bytes()` or let
/// compressed-domain queries disagree with decoded rows, so they must be rejected.
#[test]
fn rejects_non_canonical_encodings() {
    // Direct block, 1 Raw row "ab": header, row_lens, payload (no inline SymDict!).
    let direct_raw = |row_lens: &[u8]| {
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(AnchorMode::Direct, false, false, ResidualMode::Raw, false),
            1,
        );
        w.extend_from_slice(row_lens);
        w.extend_from_slice(&2u32.to_le_bytes());
        w.extend_from_slice(b"ab");
        w
    };
    let ok = direct_raw(&[1, 2]);
    let Ok(blk) = FrseBlock::from_bytes(&ok, &ReadOptions::default()) else {
        panic!("canonical control wire must parse");
    };
    assert_eq!(blk.compressed_bytes(), ok.len());
    assert_eq!(
        FrseBlock::from_bytes(&direct_raw(&[2, 2, 0]), &ReadOptions::default()).err(),
        corrupt("non-canonical compact integer width")
    );

    // Non-canonical SymDict header `max_len` (claims 5 when actual max phrase len is 2).
    let mut bad_max_len = Vec::new();
    push_header(
        &mut bad_max_len,
        header_flags(AnchorMode::Direct, false, false, ResidualMode::Sym, false),
        1,
    );
    bad_max_len.extend_from_slice(&1u16.to_le_bytes()); // n_syms = 1
    bad_max_len.push(0); // wtag = U8
    bad_max_len.push(5); // non-canonical max_len (actual is 2)
    bad_max_len.push(2); // lens[0] = 2
    bad_max_len.extend_from_slice(b"ab");
    bad_max_len.extend_from_slice(&[1, 2]); // row_lens
    bad_max_len.extend_from_slice(&[1, 1]); // tok_counts
    bad_max_len.extend_from_slice(&1u32.to_le_bytes()); // payload len
    bad_max_len.push(0); // sym 0
    assert_eq!(
        FrseBlock::from_bytes(&bad_max_len, &ReadOptions::default()).err(),
        corrupt("symbol dictionary max_len does not match phrases")
    );

    // WholeDict with 2 rows and uncompressed anchors; duplicate values break ID equality.
    let whole_dict = |anchors: &[u8; 2]| {
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(
                AnchorMode::WholeDict,
                false,
                false,
                ResidualMode::Empty,
                false,
            ),
            2,
        );
        w.extend_from_slice(&2u32.to_le_bytes()); // n_anc
        w.extend_from_slice(&[1, 1, 1]); // compact anchor lengths
        w.extend_from_slice(&2u32.to_le_bytes()); // wlen
        w.extend_from_slice(anchors);
        w.push(1); // mini-block bit_width for 2 anchors
        w.extend_from_slice(&1u32.to_le_bytes()); // n_groups
        w.push(0); // group 0 is packed
        w.extend_from_slice(&1u32.to_le_bytes()); // packed length
        w.push(0b10); // ids [0, 1]
        w
    };
    let Ok(blk) = FrseBlock::from_bytes(&whole_dict(b"xy"), &ReadOptions::default()) else {
        panic!("canonical WholeDict control wire must parse");
    };
    assert!(!blk.row_eq(0, 1).unwrap());
    assert_eq!(
        FrseBlock::from_bytes(&whole_dict(b"xx"), &ReadOptions::default()).err(),
        corrupt("WholeDict anchor table contains duplicate values")
    );

    // Direct Nibble16 row of 3 chars over the alphabet "abc" (+ zero padding entries).
    let nibble = |packed: [u8; 2]| {
        let mut alpha = [0u8; 16];
        alpha[..3].copy_from_slice(b"abc");
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Nibble16,
                false,
            ),
            1,
        );
        w.extend_from_slice(&alpha);
        w.extend_from_slice(&[1, 3]); // row_lens
        w.extend_from_slice(&2u32.to_le_bytes());
        w.extend_from_slice(&packed);
        w
    };
    let Ok(blk) = FrseBlock::from_bytes(&nibble([0x10, 0x02]), &ReadOptions::default()) else {
        panic!("canonical Nibble16 control wire must parse");
    };
    let mut row = Vec::new();
    blk.decode_row(0, &mut row).unwrap();
    assert_eq!(row, b"abc");
    let mut bm = Vec::new();
    blk.filter_eq(b"abc", None, &mut bm);
    assert_eq!(bm, [1]);
    let bad_nibble = corrupt("Nibble16 payload has out-of-alphabet digit or non-zero padding");
    // Non-zero padding nibble after the odd final character.
    assert_eq!(
        FrseBlock::from_bytes(&nibble([0x10, 0xF2]), &ReadOptions::default()).err(),
        bad_nibble
    );
    // Digit 5 decodes to the zero padding byte that digit 3 already encodes.
    assert_eq!(
        FrseBlock::from_bytes(&nibble([0x50, 0x02]), &ReadOptions::default()).err(),
        bad_nibble
    );

    // Direct Nibble16 with PFOR exception sidecar: row 0 = "abc" (normal), row 1 = "N/A" (exception).
    let nibble_with_ex = |ex_bytes: &[u8]| {
        let mut alpha = [0u8; 16];
        alpha[..3].copy_from_slice(b"abc");
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Nibble16,
                true,
            ),
            2,
        );
        w.extend_from_slice(&alpha);
        w.extend_from_slice(&[1, 3, 3]); // row_lens = [3, 3]
        // RadixExceptions: count=1, row_ids=[1], lens=[ex_bytes.len()], data=ex_bytes
        w.extend_from_slice(&1u32.to_le_bytes());
        w.extend_from_slice(&[1, 1]);
        w.extend_from_slice(&[1, ex_bytes.len() as u8]);
        w.extend_from_slice(ex_bytes);
        // Nibble payload for row 0 only (2 bytes); row 1 has 0 compressed bytes.
        w.extend_from_slice(&2u32.to_le_bytes());
        w.extend_from_slice(&[0x10, 0x02]);
        w
    };
    let Ok(ex_blk) = FrseBlock::from_bytes(&nibble_with_ex(b"N/A"), &ReadOptions::default()) else {
        panic!("canonical Nibble16+PFOR control wire must parse");
    };
    assert_eq!(ex_blk.radix_exception_count(), 1);
    ex_blk.decode_row(1, &mut row).unwrap();
    assert_eq!(row, b"N/A");
    assert_eq!(
        FrseBlock::from_bytes(&nibble_with_ex(b"NA"), &ReadOptions::default()).err(),
        corrupt("radix exception byte length does not match row residual length")
    );

    // Direct Radix64 row of 2 chars ("ab") packed into 12 bits (2 bytes) with 4 trailing pad bits.
    let radix64 = |packed: [u8; 2]| {
        let mut alpha = [0u8; 64];
        alpha[..3].copy_from_slice(b"abc");
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(
                AnchorMode::Direct,
                false,
                false,
                ResidualMode::Radix64,
                false,
            ),
            1,
        );
        w.extend_from_slice(&alpha);
        w.extend_from_slice(&[1, 2]); // row_lens = [2]
        w.extend_from_slice(&2u32.to_le_bytes());
        w.extend_from_slice(&packed);
        w
    };
    // digit 0 ('a') | (digit 1 ('b') << 6) = 0x0040 -> [0x40, 0x00].
    let Ok(r64_blk) = FrseBlock::from_bytes(&radix64([0x40, 0x00]), &ReadOptions::default()) else {
        panic!("canonical Radix64 control wire must parse");
    };
    r64_blk.decode_row(0, &mut row).unwrap();
    assert_eq!(row, b"ab");
    let bad_r64 = corrupt("Radix64 payload has out-of-alphabet digit or non-zero padding");
    // Non-zero trailing padding bits in high nibble of byte 1.
    assert_eq!(
        FrseBlock::from_bytes(&radix64([0x40, 0x10]), &ReadOptions::default()).err(),
        bad_r64
    );
    // Out-of-alphabet digit 10 (>= 3 distinct leading digits).
    assert_eq!(
        FrseBlock::from_bytes(&radix64([0x4A, 0x00]), &ReadOptions::default()).err(),
        bad_r64
    );

    // PrefixDict invariants: anchor 0 must be "", and row_anchors must stay in bounds.
    let prefix_dict = |anc0_len: u8, row_anc: u8| {
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(
                AnchorMode::PrefixDict,
                false,
                false,
                ResidualMode::Raw,
                false,
            ),
            1,
        );
        w.extend_from_slice(&2u32.to_le_bytes()); // n_anc = 2
        w.extend_from_slice(&[1, anc0_len, 2]); // compact anchor lengths
        let anc_bytes = if anc0_len == 0 {
            b"hi".as_slice()
        } else {
            b"xhi".as_slice()
        };
        w.extend_from_slice(&(anc_bytes.len() as u32).to_le_bytes());
        w.extend_from_slice(anc_bytes);
        w.extend_from_slice(&[1, 3]); // row_lens = [3]
        w.push(row_anc); // row_anchors = [row_anc]
        w.extend_from_slice(&1u32.to_le_bytes()); // residual len = 1
        w.push(b'!');
        w
    };
    let Ok(pd_blk) = FrseBlock::from_bytes(&prefix_dict(0, 1), &ReadOptions::default()) else {
        panic!("canonical PrefixDict control wire must parse");
    };
    pd_blk.decode_row(0, &mut row).unwrap();
    assert_eq!(row, b"hi!");
    assert_eq!(
        FrseBlock::from_bytes(&prefix_dict(1, 1), &ReadOptions::default()).err(),
        corrupt("PrefixDict anchor 0 must be the empty prefix")
    );
    assert_eq!(
        FrseBlock::from_bytes(&prefix_dict(0, 2), &ReadOptions::default()).err(),
        corrupt("PrefixDict row anchor ID out of bounds")
    );
}

#[test]
fn truncation_at_every_offset_never_panics() {
    let wires = sample_wires(128);
    assert!(wires.iter().any(|(_, _, seed)| seed.is_some()));
    for (name, wire, seed) in wires {
        assert!(
            FrseBlock::from_bytes(&wire, &ReadOptions::new().with_optional_seed(seed.as_ref()))
                .is_ok()
        );
        for cut in 0..wire.len() {
            assert!(
                FrseBlock::from_bytes(
                    &wire[..cut],
                    &ReadOptions::new().with_optional_seed(seed.as_ref())
                )
                .is_err(),
                "truncated wire at {cut}/{} for {name} must fail",
                wire.len()
            );
        }
    }
}

#[test]
fn mutated_wire_bytes_never_panic_on_decode_or_query() {
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for (_, wire, seed) in sample_wires(96) {
        // Single-byte mutations across header, metadata, and payload.
        for trial in 0..120 {
            let mut mutated = wire.clone();
            let pos = if trial < 64 {
                trial % mutated.len()
            } else {
                (next_u64() as usize) % mutated.len()
            };
            let delta = ((next_u64() & 0xFE) as u8) | 1;
            mutated[pos] ^= delta;

            if let Ok(blk) = FrseBlock::from_bytes(
                &mutated,
                &ReadOptions::new().with_optional_seed(seed.as_ref()),
            ) {
                assert_eq!(blk.compressed_bytes(), blk.to_bytes().len());
                exercise_block_panic_free(&blk);
            }
        }
    }
}

#[test]
fn rejects_non_canonical_continuous_u12_stream() {
    // Build a minimal canonical Direct/Sym/U12 block with 2 symbols ("ab", "cd"), 2 rows:
    //   row 0 = "ab"   (1 token: [0] at token offset 0)
    //   row 1 = "cdab" (2 tokens: [1, 0] at odd token offset 1)
    // Total = 3 tokens -> ceil(3 * 3 / 2) = 5 packed bytes:
    //   tok 0 = 0x000, tok 1 = 0x001, tok 2 = 0x000 -> [0x00, 0x10, 0x00, 0x00, 0x00].
    let make_u12_wire = |row_lens: [u8; 2], tok_counts: [u8; 2], payload: &[u8]| {
        let mut w = Vec::new();
        push_header(
            &mut w,
            header_flags(AnchorMode::Direct, false, false, ResidualMode::Sym, false),
            2,
        );
        // Inline U12 SymDict with 2 symbols: sym 0 = "ab", sym 1 = "cd".
        w.extend_from_slice(&2u16.to_le_bytes()); // n_syms = 2
        w.push(1); // wtag = U12
        w.push(2); // max_len = 2
        w.extend_from_slice(&[2, 2]); // lens
        w.extend_from_slice(b"abcd"); // phrase bytes
        // Compact row_lens (width 1): [len0, len1]
        w.push(1);
        w.extend_from_slice(&row_lens);
        // Compact per-row token counts (width 1): [tc0, tc1]
        w.push(1);
        w.extend_from_slice(&tok_counts);
        // Continuous U12 payload length + bytes
        w.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        w.extend_from_slice(payload);
        w
    };

    let good_payload = [0x00u8, 0x10, 0x00, 0x00, 0x00];
    let ok_wire = make_u12_wire([2, 4], [1, 2], &good_payload);
    let Ok(blk) = FrseBlock::from_bytes(&ok_wire, &ReadOptions::default()) else {
        panic!("canonical continuous U12 control wire must parse");
    };
    assert_eq!(blk.compressed_bytes(), ok_wire.len());
    let mut row = Vec::new();
    blk.decode_row(0, &mut row).unwrap();
    assert_eq!(row, b"ab");
    blk.decode_row(1, &mut row).unwrap();
    assert_eq!(row, b"cdab");
    assert!(blk.eq(1, b"cdab").unwrap());
    assert!(!blk.row_eq(0, 1).unwrap());
    let mut bm = Vec::new();
    blk.filter_contains(b"da", None, &mut bm);
    assert_eq!(bm, [0b10]);

    // 1. Non-zero trailing padding nibble after odd total_tokens (= 3).
    let bad_pad = [0x00u8, 0x10, 0x00, 0x00, 0x10];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &bad_pad),
            &ReadOptions::default()
        )
        .err(),
        corrupt("non-zero padding nibble after trailing U12 symbol code")
    );

    // 2. Payload byte length mismatch (6 bytes instead of ceil(3*3/2) = 5).
    let bad_len = [0x00u8, 0x10, 0x00, 0x00, 0x00, 0x00];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &bad_len),
            &ReadOptions::default()
        )
        .err(),
        corrupt("residual payload length does not match sum of row payload lengths")
    );

    // 3. Out-of-bounds U12 symbol code at odd token index 1 (code = 2 >= n_syms = 2).
    let oob_odd_tok = [0x00u8, 0x20, 0x00, 0x00, 0x00];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &oob_odd_tok),
            &ReadOptions::default()
        )
        .err(),
        corrupt("U12 symbol code out of dictionary bounds")
    );

    // 4. Out-of-bounds trailing U12 symbol code at token index 2 (code = 5 >= n_syms = 2).
    let oob_tail_tok = [0x00u8, 0x10, 0x00, 0x05, 0x00];
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 4], [1, 2], &oob_tail_tok),
            &ReadOptions::default()
        )
        .err(),
        corrupt("trailing U12 symbol code out of dictionary bounds")
    );

    // 5. Row decoded length mismatch (row 1 claims 3 bytes but 2 tokens decode to 4 bytes).
    assert_eq!(
        FrseBlock::from_bytes(
            &make_u12_wire([2, 3], [1, 2], &good_payload),
            &ReadOptions::default()
        )
        .err(),
        corrupt("symbol payload decoded length does not match row length")
    );
}

/// Regression tests for canonical wire validation:
/// - Reserved `ext_flags` bits (bits `2..=7`, including `0x04`) rejected by both `FrseBlock` and `FrseBlockRef`
/// - Non-zero trailing padding bits in partial `MiniBlockIds` packed groups rejected
/// - Non-zero garbage bytes after duplicate in `Alpha16` / `Alpha64` rejected
/// - `SkeletonTemplate` with `var_len == 0` rejected by both `FrseBlock` and `FrseBlockRef`
#[test]
fn rejects_reserved_ext_flags_and_non_canonical_mini_block_alphabet_skeleton() {
    use frse::FrseBlockRef;

    // 1. Reserved ext_flags bits (bits 2..=7, e.g. 0x04, 0x08, 0x80) must be rejected.
    let valid_wire = FrseCodec::default()
        .encode(&[b"apple", b"zebra"])
        .unwrap()
        .to_bytes();
    for bit in 2u8..8 {
        let mut bad = valid_wire.clone();
        bad[6] |= 1u8 << bit;
        assert_eq!(
            FrseBlock::from_bytes(&bad, &ReadOptions::default()).err(),
            Some(CodecError::InvalidHeader),
            "FrseBlock must reject reserved ext_flags bit {bit}"
        );
        assert_eq!(
            FrseBlockRef::from_bytes_trusted(&bad, &ReadOptions::default()).err(),
            Some(CodecError::InvalidHeader),
            "FrseBlockRef must reject reserved ext_flags bit {bit}"
        );
    }

    // 2. Non-zero trailing padding bits in a partial packed MiniBlockIds group.
    let mut mb_wire = Vec::new();
    push_header(
        &mut mb_wire,
        header_flags(
            AnchorMode::WholeDict,
            false,
            false,
            ResidualMode::Empty,
            false,
        ),
        2,
    );
    mb_wire.extend_from_slice(&2u32.to_le_bytes()); // n_anc = 2
    mb_wire.extend_from_slice(&[1, 1, 1]); // lens = [1, 1]
    mb_wire.extend_from_slice(&2u32.to_le_bytes());
    mb_wire.extend_from_slice(b"xy");
    mb_wire.push(1); // bw = 1
    mb_wire.extend_from_slice(&1u32.to_le_bytes()); // n_groups = 1
    mb_wire.push(0); // group 0 packed
    mb_wire.extend_from_slice(&1u32.to_le_bytes()); // packed_len = 1
    mb_wire.push(0b1000_0010); // rows [0, 1], illegal high pad bit 7 set!
    assert_eq!(
        FrseBlock::from_bytes(&mb_wire, &ReadOptions::default()).err(),
        corrupt("mini-block packed group has non-zero padding bits")
    );

    // 3. Non-zero garbage bytes after duplicate in Alpha16 and Alpha64.
    let mut bad_a16 = Vec::new();
    push_header(
        &mut bad_a16,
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
    bad_a16.extend_from_slice(&alpha16);
    bad_a16.extend_from_slice(&[1, 1]);
    bad_a16.extend_from_slice(&1u32.to_le_bytes());
    bad_a16.push(0x00);
    assert_eq!(
        FrseBlock::from_bytes(&bad_a16, &ReadOptions::default()).err(),
        corrupt("alphabet has non-zero entries after first duplicate")
    );

    let mut bad_a64 = Vec::new();
    push_header(
        &mut bad_a64,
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
    bad_a64.extend_from_slice(&alpha64);
    bad_a64.extend_from_slice(&[1, 1]);
    bad_a64.extend_from_slice(&1u32.to_le_bytes());
    bad_a64.push(0x00);
    assert_eq!(
        FrseBlock::from_bytes(&bad_a64, &ReadOptions::default()).err(),
        corrupt("alphabet has non-zero entries after first duplicate")
    );

    // 4. SkeletonTemplate with var_len == 0 rejected by BOTH FrseBlock and FrseBlockRef::from_bytes_trusted.
    let mut zero_var_skel = Vec::new();
    push_header(
        &mut zero_var_skel,
        header_flags(
            AnchorMode::Direct,
            false,
            false,
            ResidualMode::SkeletonNibble16,
            false,
        ),
        1,
    );
    zero_var_skel.extend_from_slice(b"0123456789abcdef"); // valid Alpha16
    zero_var_skel.push(4); // total_len = 4
    zero_var_skel.extend_from_slice(&0b1111u64.to_le_bytes()); // all 4 positions constant -> var_len == 0!
    zero_var_skel.extend_from_slice(b"----");
    zero_var_skel.extend_from_slice(&[1, 4]);
    zero_var_skel.extend_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        FrseBlock::from_bytes(&zero_var_skel, &ReadOptions::default()).err(),
        corrupt("skeleton template has zero variable positions")
    );
    assert_eq!(
        FrseBlockRef::from_bytes_trusted(&zero_var_skel, &ReadOptions::default()).err(),
        corrupt("skeleton template has zero variable positions")
    );
}

/// `row_eq` must compare decoded row content even when an adversarial/non-greedy `Sym` wire
/// spells the same bytes with different valid symbol sequences (both `U8` and `U12`, including
/// mixed token-offset parity and `PrefixDict + Sym`).
#[test]
fn row_eq_handles_non_canonical_sym_tokenizations() {
    // 6-symbol dictionary with overlapping phrases:
    //   0 = "a", 1 = "b", 2 = "c", 3 = "ab", 4 = "bc", 5 = "d"
    let push_dict = |w: &mut Vec<u8>, wtag: u8| {
        w.extend_from_slice(&6u16.to_le_bytes());
        w.push(wtag);
        w.push(2); // max_len
        w.extend_from_slice(&[1, 1, 1, 2, 2, 1]);
        w.extend_from_slice(b"abcabbcd");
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
    let row_lens: Vec<u8> = expected.iter().map(|r| r.len() as u8).collect();
    let tok_counts: Vec<u8> = row_tokens.iter().map(|t| t.len() as u8).collect();

    let pack_u12 = |tokens: &[u16]| -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 2 <= tokens.len() {
            let c0 = tokens[i];
            let c1 = tokens[i + 1];
            out.push(c0 as u8);
            out.push(((c0 >> 8) as u8) | ((c1 as u8) << 4));
            out.push((c1 >> 4) as u8);
            i += 2;
        }
        if i < tokens.len() {
            let c0 = tokens[i];
            out.push(c0 as u8);
            out.push((c0 >> 8) as u8);
        }
        out
    };
    let flat_tokens: Vec<u16> = row_tokens.iter().copied().flatten().copied().collect();

    for (label, wtag, payload) in [
        (
            "Direct+U8",
            0u8,
            flat_tokens.iter().map(|&t| t as u8).collect::<Vec<u8>>(),
        ),
        ("Direct+U12", 1u8, pack_u12(&flat_tokens)),
    ] {
        let mut wire = Vec::new();
        push_header(
            &mut wire,
            header_flags(AnchorMode::Direct, false, false, ResidualMode::Sym, false),
            expected.len() as u32,
        );
        push_dict(&mut wire, wtag);
        wire.push(1);
        wire.extend_from_slice(&row_lens);
        wire.push(1);
        wire.extend_from_slice(&tok_counts);
        wire.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        wire.extend_from_slice(&payload);

        let Ok(blk) = FrseBlock::from_bytes(&wire, &ReadOptions::default()) else {
            panic!("{label}: valid non-greedy Sym wire must deserialize");
        };
        let mut row_buf = Vec::new();
        for (i, &exp) in expected.iter().enumerate() {
            blk.decode_row(i, &mut row_buf).unwrap();
            assert_eq!(row_buf.as_slice(), exp, "{label}: decode_row({i})");
        }
        for i in 0..expected.len() {
            for j in 0..expected.len() {
                assert_eq!(
                    blk.row_eq(i, j).unwrap(),
                    expected[i] == expected[j],
                    "{label}: row_eq({i}, {j})"
                );
            }
        }
    }

    // PrefixDict + Sym (U8) with shared prefix "pre_" and differently tokenized residuals:
    //   0: "pre_abc" -> anchor 1 ("pre_") + [3 ("ab"), 2 ("c")]
    //   1: "pre_abc" -> anchor 1 ("pre_") + [0 ("a"), 4 ("bc")]
    //   2: "pre_abd" -> anchor 1 ("pre_") + [3 ("ab"), 5 ("d")]
    let mut pref_wire = Vec::new();
    push_header(
        &mut pref_wire,
        header_flags(
            AnchorMode::PrefixDict,
            false,
            false,
            ResidualMode::Sym,
            false,
        ),
        3,
    );
    push_dict(&mut pref_wire, 0);
    // Anchor table: anchor 0 = "", anchor 1 = "pre_"
    pref_wire.extend_from_slice(&2u32.to_le_bytes());
    pref_wire.extend_from_slice(&[1, 0, 4]);
    pref_wire.extend_from_slice(&4u32.to_le_bytes());
    pref_wire.extend_from_slice(b"pre_");
    // row_lens = [7, 7, 7]
    pref_wire.extend_from_slice(&[1, 7, 7, 7]);
    // row_anchors = [1, 1, 1]
    pref_wire.extend_from_slice(&[1, 1, 1]);
    // tok_counts = [2, 2, 2], payload = [3, 2, 0, 4, 3, 5]
    pref_wire.extend_from_slice(&[1, 2, 2, 2]);
    pref_wire.extend_from_slice(&6u32.to_le_bytes());
    pref_wire.extend_from_slice(&[3, 2, 0, 4, 3, 5]);

    let Ok(blk) = FrseBlock::from_bytes(&pref_wire, &ReadOptions::default()) else {
        panic!("PrefixDict+U8: valid non-greedy Sym wire must deserialize");
    };
    assert!(blk.row_eq(0, 1).unwrap());
    assert!(blk.row_eq(1, 0).unwrap());
    assert!(!blk.row_eq(0, 2).unwrap());
    assert!(!blk.row_eq(1, 2).unwrap());
}
