use baselines::corpus::{Regime, generate_column};
use codec::{AnchorMode, CodecError, SlaObjective, VectraBlock, VectraCodec, WarehouseProfiler};

/// Exercise every public read/query path on a deserialized block to prove it can never panic.
fn exercise_block_panic_free(blk: &VectraBlock) {
    let mut out = Vec::new();
    let mut offs = Vec::new();
    blk.decode_all(&mut out, &mut offs);
    assert_eq!(offs.len(), blk.num_rows() + 1);

    let mut bm = Vec::new();
    blk.filter_eq(b"probe", &mut bm);
    blk.filter_starts_with(b"pr", &mut bm);
    blk.filter_lt(b"m", &mut bm);
    blk.filter_contains(b"abc", &mut bm);

    let mut row_buf = Vec::new();
    let step = (blk.num_rows() / 16).max(1);
    for r in (0..blk.num_rows()).step_by(step) {
        let _ = blk.byte_len(r);
        blk.decode_row(r, &mut row_buf);
        let _ = blk.eq(r, b"probe");
        let _ = blk.starts_with(r, b"pr");
        let _ = blk.lt(r, b"m");
        let _ = blk.hash_row(r);
        let _ = blk.contains(r, b"abc");
        let _ = blk.row_eq(0, r);
        let _ = blk.cmp_rows(0, r);
    }
}

#[test]
fn rejects_bad_headers_reserved_flags_and_trailing_bytes() {
    assert_eq!(
        VectraBlock::from_bytes(&[], None).err(),
        Some(CodecError::InvalidHeader)
    );
    assert_eq!(
        VectraBlock::from_bytes(b"VCT1", None).err(),
        Some(CodecError::InvalidHeader)
    );
    assert_eq!(
        VectraBlock::from_bytes(b"BAD!00000", None).err(),
        Some(CodecError::InvalidHeader)
    );

    // Valid empty block with reserved flag bit 7 set must fail.
    let valid = VectraBlock::encode_default(&[]).to_bytes();
    let mut bad_flags = valid.clone();
    bad_flags[4] |= 0x80;
    assert_eq!(
        VectraBlock::from_bytes(&bad_flags, None).err(),
        Some(CodecError::InvalidHeader)
    );

    // Trailing bytes must be rejected explicitly.
    let mut with_trailing = valid;
    with_trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert_eq!(
        VectraBlock::from_bytes(&with_trailing, None).err(),
        Some(CodecError::TrailingBytes { remaining: 2 })
    );
}

#[test]
fn rejects_missing_external_seed() {
    let col = generate_column(Regime::JsonLogs, 128 * 1024);
    let rows = col.rows();
    let sample = &rows[..rows.len().min(600)];
    let report = WarehouseProfiler::analyze(sample, SlaObjective::MaxCompressionRatio);
    let Some(seed) = report.seed_dictionary.as_ref() else {
        panic!("JsonLogs should produce a seed dictionary");
    };
    let codec = VectraCodec::with_config(report.recommended_config);
    let blk = codec.encode_with_seed(sample, seed);
    assert!(blk.uses_external_seed());

    let wire = blk.to_bytes();
    assert_eq!(
        VectraBlock::from_bytes(&wire, None).err(),
        Some(CodecError::MissingExternalSeed)
    );
    assert!(VectraBlock::from_bytes(&wire, Some(seed)).is_ok());
}

#[test]
fn rejects_oom_and_overflow_bombs() {
    // 1. Direct block claiming 2 billion rows in 12 bytes -> must reject without OOM.
    let mut bomb = Vec::new();
    bomb.extend_from_slice(b"VCT1");
    bomb.push(AnchorMode::Direct as u8);
    bomb.extend_from_slice(&2_000_000_000u32.to_le_bytes()); // num_rows
    bomb.extend_from_slice(&0u16.to_le_bytes()); // n_syms = 0
    bomb.push(1); // compact width = 1
    assert!(VectraBlock::from_bytes(&bomb, None).is_err());

    // 2. Direct block claiming 10_000 symbols (> MAX_SYMS = 4096).
    let mut sym_bomb = Vec::new();
    sym_bomb.extend_from_slice(b"VCT1");
    sym_bomb.push(AnchorMode::Direct as u8);
    sym_bomb.extend_from_slice(&1u32.to_le_bytes());
    sym_bomb.extend_from_slice(&10_000u16.to_le_bytes());
    assert!(VectraBlock::from_bytes(&sym_bomb, None).is_err());

    // 3. WholeDict block claiming 100 rows and 0 anchors.
    let mut wd_zero_anc = Vec::new();
    wd_zero_anc.extend_from_slice(b"VCT1");
    wd_zero_anc.push(AnchorMode::WholeDict as u8);
    wd_zero_anc.extend_from_slice(&100u32.to_le_bytes());
    wd_zero_anc.extend_from_slice(&0u16.to_le_bytes()); // empty sym dict
    wd_zero_anc.extend_from_slice(&0u32.to_le_bytes()); // n_anc = 0
    wd_zero_anc.push(1); // compact width
    wd_zero_anc.extend_from_slice(&0u32.to_le_bytes()); // wlen = 0
    assert!(VectraBlock::from_bytes(&wd_zero_anc, None).is_err());

    // 4. WholeDict compressed anchor claiming huge raw_anc_len with 0 compressed bytes.
    let mut anc_bomb = Vec::new();
    anc_bomb.extend_from_slice(b"VCT1");
    anc_bomb.push((AnchorMode::WholeDict as u8) | (1 << 2)); // anchor_wire_compressed = 1
    anc_bomb.extend_from_slice(&1u32.to_le_bytes()); // num_rows = 1
    // Valid 1-symbol U8 dictionary ("a")
    anc_bomb.extend_from_slice(&1u16.to_le_bytes()); // n_syms = 1
    anc_bomb.push(0); // wtag = U8
    anc_bomb.push(1); // max_len = 1
    anc_bomb.push(1); // lens[0] = 1
    anc_bomb.extend_from_slice(&1u32.to_le_bytes()); // blen = 1
    anc_bomb.push(b'a');
    // Anchor table: n_anc = 1, raw_anc_len = 1_000_000_000, wlen = 0
    anc_bomb.extend_from_slice(&1u32.to_le_bytes());
    anc_bomb.push(4); // compact width 4
    anc_bomb.extend_from_slice(&1_000_000_000u32.to_le_bytes());
    anc_bomb.extend_from_slice(&0u32.to_le_bytes()); // wlen = 0
    assert!(VectraBlock::from_bytes(&anc_bomb, None).is_err());
}

#[test]
fn truncation_at_every_offset_never_panics() {
    let codec = VectraCodec::default();
    for regime in Regime::ALL {
        let col = generate_column(regime, 16 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(128)];
        let wire = codec.encode(slice).to_bytes();

        for cut in 0..wire.len() {
            assert!(
                VectraBlock::from_bytes(&wire[..cut], None).is_err(),
                "truncated wire at {cut}/{} for {regime:?} must fail",
                wire.len()
            );
        }
    }
}

#[test]
fn mutated_wire_bytes_never_panic_on_decode_or_query() {
    let codec = VectraCodec::default();
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for regime in Regime::ALL {
        let col = generate_column(regime, 16 * 1024);
        let rows = col.rows();
        let slice = &rows[..rows.len().min(96)];
        let wire = codec.encode(slice).to_bytes();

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

            if let Ok(blk) = VectraBlock::from_bytes(&mutated, None) {
                exercise_block_panic_free(&blk);
            }
        }
    }
}
