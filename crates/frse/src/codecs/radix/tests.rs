use fearless_simd::{Level, dispatch};

use super::*;
use crate::config::DECODE_BUFFER_PADDING;
use crate::util::bytes::PreparedNeedle;
use crate::util::input::SliceRows;

/// The exception length array `[1, 255]` packs with a 1-byte base, which a `[0, max]`
/// range estimate misses; the pre-check must still agree with the encoder at every ceiling.
#[test]
fn radix64_ceiling_check_agrees_with_encoder_at_every_ceiling() {
    let body = vec![b'a'; 100];
    let short_exception = b"!".to_vec();
    let long_exception = vec![b'!'; 255];
    let mut owned = vec![short_exception, long_exception];
    owned.extend(std::iter::repeat_n(body, 40));
    let rows: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let source = SliceRows::new(&rows, None).expect("valid rows");
    let total_raw_bytes: usize = rows.iter().map(|row| row.len()).sum();
    let mut mask = [0u64; 4];
    for byte in b'a'..=b'z' {
        mask[usize::from(byte >> 6)] |= 1 << (byte & 63);
    }
    let alphabet = Alphabet64::from_mask(mask);
    let sizes = |ceiling: usize| PforSizes {
        total_raw_bytes: narrow(total_raw_bytes),
        payload_estimate: 0,
        meta_bytes: narrow(Alphabet64::WIRE_LEN),
        ceiling_bytes: narrow(ceiling),
    };
    let encoded = |ceiling: usize| {
        encode_with_pfor_exceptions(&source, &sizes(ceiling), |row, out| {
            alphabet.try_encode_row::<false>(row, out)
        })
    };
    let RadixEncoded {
        payload,
        exceptions,
        ..
    } = encoded(usize::MAX).expect("within the exception budget");
    let exact = payload.len() + 64 + exceptions.map_or(0, |exception| exception.wire_len());
    for ceiling in exact - 3..=exact + 3 {
        assert_eq!(
            count_with_pfor_exceptions(&source, &sizes(ceiling), |row, out| {
                alphabet.try_encode_row::<true>(row, out)
            })
            .is_some(),
            encoded(ceiling).is_some(),
            "ceiling {ceiling}, exact wire {exact}"
        );
    }
}

#[test]
fn nibble16_roundtrip_all_lengths() {
    let hex: Vec<&[u8]> = vec![
        b"0123456789abcdef0123456789abcdef",
        b"fedcba9876543210fedcba9876543210",
        b"deadbeefcafebabe0123456789abcdef",
        b"00112233445566778899aabbccddeeff",
    ];
    let sample = RadixSample::from_rows(hex.as_slice());
    let Some(Radix4Candidate::Nibble16 { alphabet, .. }) =
        Radix4Candidate::discover(&sample, &hex.as_slice())
    else {
        panic!("hex rows should discover uniform Nibble16");
    };

    let full = b"0123456789abcdefdeadbeefcafebabe0123456789abcdef00112233445566778899aabbccddeeff";
    for len in 1..=full.len() {
        let source = &full[..len];
        let mut packed = Vec::new();
        alphabet.encode(source, &mut packed);
        assert!(alphabet.is_canonical(&packed, len, alphabet.digits()));
        for (char_index, &byte) in source.iter().enumerate() {
            assert_eq!(alphabet.byte_at(&packed, char_index), byte);
        }
        packed.resize(packed.len() + 32, 0);
        let mut target = vec![0u8; len + DECODE_BUFFER_PADDING as usize];
        dispatch!(Level::new(), simd => {
            let registers = NibbleSimdRegisters::load(simd, &alphabet);
            decode_nibble16_simd(simd, &packed, len, registers, &mut target);
        });
        assert_eq!(&target[..len], source, "nibble16 mismatch at len={len}");
    }
}

/// Template bytes and constant mask for a `total_len`-byte skeleton row with `variable_len`
/// variable bytes: constant delimiters are spread across the row (including chunk boundaries
/// 15/16/32/48), and any still missing fill the last free positions.
fn spread_constant_template(total_len: usize, variable_len: usize) -> ([u8; 64], u64) {
    let constant_count = total_len - variable_len;
    let mut template_bytes = [0u8; 64];
    let mut constant_mask = 0u64;
    let mut placed = 0usize;
    for (position, slot) in template_bytes.iter_mut().enumerate().take(total_len) {
        if placed < constant_count && (position % (total_len / constant_count.max(1)).max(1) == 0) {
            constant_mask |= 1u64 << position;
            *slot = b'-';
            placed += 1;
        }
    }
    for position in (0..total_len).rev() {
        if placed == constant_count {
            break;
        }
        if ((constant_mask >> position) & 1) == 0 {
            constant_mask |= 1u64 << position;
            template_bytes[position] = b':';
            placed += 1;
        }
    }
    (template_bytes, constant_mask)
}

#[test]
fn skeleton_decode_row_simd_all_length_boundaries() {
    let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
    // Cover variable_len <= 30 (previously hit scalar fallback), exact fast-path ceiling
    // (variable_len == 32, total_len == 48), and general 64B scatter (> 32 variable / > 48
    // total).
    let shapes: &[(usize, usize)] = &[
        (16, 12),
        (24, 19),
        (32, 30),
        (36, 32),
        (48, 32),
        (48, 33),
        (49, 32),
        (54, 46),
        (64, 56),
        (64, 63),
    ];
    for &(total_len, variable_len) in shapes {
        let (template_bytes, constant_mask) = spread_constant_template(total_len, variable_len);
        let skeleton =
            SkeletonTemplate::from_parts(narrow(total_len), template_bytes, constant_mask);
        assert_eq!(usize::from(skeleton.variable_len), variable_len);

        let mut row = Vec::with_capacity(total_len);
        let mut variable_index = 0usize;
        for (position, &template_byte) in template_bytes.iter().enumerate().take(total_len) {
            if ((constant_mask >> position) & 1) != 0 {
                row.push(template_byte);
            } else {
                row.push(alphabet.digit_bytes[(variable_index * 7 + 3) % 16]);
                variable_index += 1;
            }
        }
        assert!(skeleton.matches_row(&row, &alphabet));

        let mut packed = Vec::new();
        let encoded = skeleton.try_encode_row::<false>(&row, &alphabet, &mut packed);
        assert!(encoded.is_some());
        packed.resize(packed.len() + 32, 0);

        // Both padded target (64B) and exact unpadded target (total_len) must decode bit-exact.
        let mut padded_target = [0xAAu8; 64];
        let mut exact_target = vec![0x55u8; total_len];
        dispatch!(Level::new(), simd => {
            let nibble_registers = NibbleSimdRegisters::load(simd, &alphabet);
            let skeleton_registers = SkeletonSimdRegisters::load(simd, &skeleton);
            assert_eq!(
                skeleton_registers.uses_fast_path(),
                variable_len <= 32 && total_len <= 48
            );
            skeleton.decode_row_simd(
                simd,
                &packed,
                nibble_registers,
                skeleton_registers,
                &mut padded_target,
            );
            skeleton.decode_row_simd(
                simd,
                &packed,
                nibble_registers,
                skeleton_registers,
                &mut exact_target,
            );
        });
        assert_eq!(
            &padded_target[..total_len],
            row.as_slice(),
            "padded mismatch for total_len={total_len}, variable_len={variable_len}"
        );
        assert_eq!(
            exact_target.as_slice(),
            row.as_slice(),
            "exact mismatch for total_len={total_len}, variable_len={variable_len}"
        );
    }
}

#[test]
fn nibble16_compressed_contains_simd_all_lengths_and_boundaries() {
    let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
    // Deterministic non-repeating hex stream of length 140 (covers compressed.len() up to 70).
    let mut stream = Vec::with_capacity(140);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..140 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        stream.push(alphabet.digit_bytes[((state >> 60) as usize) & 0x0F]);
    }

    // Cover compressed.len() across <16, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 64, 65.
    let row_lengths = [
        15usize, 16, 31, 32, 33, 34, 35, 45, 46, 47, 48, 61, 62, 63, 64, 65, 66, 94, 95, 96, 97,
        98, 127, 128, 129, 130,
    ];
    for &row_len in &row_lengths {
        let row = &stream[..row_len];
        let mut packed = Vec::new();
        alphabet.encode(row, &mut packed);

        // Collect needles covering start, 16B compressed-chunk crossings (decoded ~30..34,
        // ~62..66, ~94..98), very tail bytes, and odd-length trailing-nibble traps (appending
        // digit_bytes[0] == b'0' after the last real byte).
        let mut needles: Vec<Vec<u8>> = vec![
            b"0".to_vec(),
            b"f".to_vec(),
            b"00".to_vec(),
            b"ff".to_vec(),
            b"dead".to_vec(),
            b"0123456".to_vec(),
            [row[row_len - 1], alphabet.digit_bytes[0]].to_vec(),
            [row[row_len - 2], row[row_len - 1], alphabet.digit_bytes[0]].to_vec(),
        ];
        for needle_len in [1usize, 2, 3, 4, 5, 7, 16] {
            if needle_len <= row_len {
                for raw_offset in [
                    0usize,
                    1,
                    row_len / 2,
                    30,
                    31,
                    32,
                    62,
                    63,
                    row_len - needle_len,
                ] {
                    let position = raw_offset.min(row_len - needle_len);
                    needles.push(row[position..position + needle_len].to_vec());
                }
            }
        }

        dispatch!(Level::new(), simd => {
            for needle in &needles {
                let pattern = NibbleNeedleSimd::prepare(simd, needle, &alphabet);
                let got = nibble16_compressed_contains_simd(
                    simd,
                    &packed,
                    row_len,
                    needle,
                    &alphabet,
                    &pattern,
                );
                let want = PreparedNeedle::new(needle).contains(row);
                assert_eq!(
                    got, want,
                    "nibble16_compressed_contains_simd mismatch at row_len={row_len} \
                     (comp={}) needle={:?}",
                    packed.len(),
                    std::str::from_utf8(needle)
                );
            }
        });
    }
}

#[test]
fn nibble16_compressed_contains_simd_adversarial_long_needles_even_and_odd() {
    let alphabet = Alphabet16::from_digit_bytes(*b"0123456789abcdef");

    // Repetitive row that passes the 2-pair SIMD prefilter and triggers O(L*M) in naive code.
    let mut row = vec![b'0'; 4_000];
    row.extend_from_slice(b"01");
    let mut packed = Vec::new();
    alphabet.encode(&row, &mut packed);

    for needle_len in [4usize, 5, 63, 64, 65, 500, 501] {
        let mut miss_needle = vec![b'0'; needle_len - 1];
        miss_needle.push(b'2');
        dispatch!(Level::new(), simd => {
            let pattern = NibbleNeedleSimd::prepare(simd, &miss_needle, &alphabet);
            assert!(!nibble16_compressed_contains_simd(
                simd,
                &packed,
                row.len(),
                &miss_needle,
                &alphabet,
                &pattern,
            ));
        });

        for offset in [
            0usize,
            1,
            100,
            101,
            row.len() - needle_len - 1,
            row.len() - needle_len,
        ] {
            let mut hit_row = row.clone();
            let mut hit_needle = vec![b'0'; needle_len - 2];
            hit_needle.extend_from_slice(b"ab");
            hit_row[offset..offset + needle_len].copy_from_slice(&hit_needle);
            let mut hit_packed = Vec::new();
            alphabet.encode(&hit_row, &mut hit_packed);
            dispatch!(Level::new(), simd => {
                let pattern = NibbleNeedleSimd::prepare(simd, &hit_needle, &alphabet);
                assert!(
                    nibble16_compressed_contains_simd(
                        simd,
                        &hit_packed,
                        hit_row.len(),
                        &hit_needle,
                        &alphabet,
                        &pattern,
                    ),
                    "expected match at offset={offset} needle_len={needle_len}"
                );
            });
        }
    }
}

#[test]
fn radix64_roundtrip_all_lengths() {
    let base64_rows: Vec<&[u8]> = vec![
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
        b"9876543210zyxwvutsrqponmlkjihgfedcbaZYXWVUTSRQPONMLKJIHGFEDCBA/+",
    ];
    let sample = RadixSample::from_rows(&base64_rows);
    let Some(candidate) = discover_radix64_sample(&sample) else {
        panic!("base64 rows should discover uniform Radix64");
    };
    let full = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/0123456789abcdef";
    for len in 1..=full.len() {
        let source = &full[..len];
        let mut packed = Vec::new();
        candidate.alphabet.encode(source, &mut packed);
        let compressed_len = packed.len();
        assert!(
            candidate
                .alphabet
                .is_canonical(&packed, len, candidate.alphabet.digits())
        );
        for (char_index, &byte) in source.iter().enumerate() {
            assert_eq!(candidate.alphabet.byte_at(&packed, char_index), byte);
        }
        packed.resize(compressed_len + 32, 0);
        let mut target = vec![0u8; len + DECODE_BUFFER_PADDING as usize];
        dispatch!(Level::new(), simd => {
            let registers = Radix64SimdRegisters::load(simd, &candidate.alphabet);
            decode_radix64_simd(
                &packed,
                0..compressed_len,
                len,
                registers,
                &candidate.alphabet,
                &mut target,
            );
        });
        assert_eq!(&target[..len], source, "radix64 mismatch at len={len}");
    }
}

#[test]
fn skeleton_read_wire_roundtrips_and_rejects_invalid_inputs() {
    for &(total_len, variable_len) in &[(1usize, 1usize), (16, 12), (36, 32), (64, 56)] {
        let (template_bytes, constant_mask) = spread_constant_template(total_len, variable_len);
        let skeleton =
            SkeletonTemplate::from_parts(narrow(total_len), template_bytes, constant_mask);
        let mut wire = Vec::new();
        skeleton.write_wire(&mut wire);
        wire.push(0xAA);

        let mut rc = WireReader::new(&wire);
        let decoded = SkeletonTemplate::read_wire(&mut rc).expect("read_wire");
        assert_eq!(
            (decoded.total_len(), decoded.constant_mask()),
            (skeleton.total_len(), skeleton.constant_mask())
        );
        assert_eq!(rc.read_u8().expect("sentinel"), 0xAA);
        rc.finish().expect("no extra bytes");
    }

    // Invalid headers: len 0, len 65, mask bit past len, all-constant len 8 & 64.
    for (len, mask, extra) in [
        (0u8, 0u64, 0usize),
        (65, 0, 0),
        (8, 1u64 << 8, 1),
        (8, 0xFF, 8),
        (64, u64::MAX, 64),
    ] {
        let mut bad = vec![len];
        bad.extend_from_slice(&mask.to_le_bytes());
        bad.resize(bad.len() + extra, b'-');
        assert!(matches!(
            SkeletonTemplate::read_wire(&mut WireReader::new(&bad)),
            Err(FrseError::CorruptBlock { .. })
        ));
    }

    // Truncated header and truncated constant bytes.
    let (tb, cm) = spread_constant_template(36, 32);
    let mut full = Vec::new();
    SkeletonTemplate::from_parts(36, tb, cm).write_wire(&mut full);
    for t in [0, 1, 8, 9, full.len() - 1] {
        assert!(matches!(
            SkeletonTemplate::read_wire(&mut WireReader::new(&full[..t])),
            Err(FrseError::Truncated { .. })
        ));
    }
}

#[test]
fn radix_exceptions_wire_roundtrip_and_rejects_unsorted_or_empty() {
    let exceptions = RadixExceptions::new(vec![2, 17, 40], vec![0, 3, 4, 8], b"N/A!null".to_vec());
    let mut wire = Vec::new();
    exceptions.write_wire(&mut wire);
    assert_eq!(wire.len(), exceptions.wire_len());
    let mut reader = WireReader::new(&wire);
    let roundtrip = RadixExceptions::read_wire(&mut reader, 64).expect("valid exceptions");
    reader.finish().expect("no trailing bytes");
    assert_eq!(roundtrip.get(2), Some(&b"N/A"[..]));
    assert_eq!(roundtrip.get(17), Some(&b"!"[..]));
    assert_eq!(roundtrip.get(40), Some(&b"null"[..]));
    assert_eq!(roundtrip.get(3), None);

    // Empty (0-byte) exception entries are non-canonical and must be rejected.
    let with_empty = RadixExceptions::new(vec![2, 17, 40], vec![0, 3, 3, 7], b"N/Anull".to_vec());
    let mut empty_wire = Vec::new();
    with_empty.write_wire(&mut empty_wire);
    let mut empty_reader = WireReader::new(&empty_wire);
    assert!(matches!(
        RadixExceptions::read_wire(&mut empty_reader, 64),
        Err(FrseError::CorruptBlock {
            detail: "radix exception entry cannot be empty"
        })
    ));

    // Out-of-bounds row_id (row_ids = [5, 70] in a 64-row page) must be rejected.
    let oob = RadixExceptions::new(vec![5, 70], vec![0, 1, 2], b"ab".to_vec());
    let mut bad_wire = Vec::new();
    oob.write_wire(&mut bad_wire);
    let mut bad_reader = WireReader::new(&bad_wire);
    assert!(matches!(
        RadixExceptions::read_wire(&mut bad_reader, 64),
        Err(FrseError::LimitExceeded { .. } | FrseError::CorruptBlock { .. })
    ));
}

fn assert_pfor_matches(
    source: &SliceRows<'_>,
    meta_bytes: usize,
    matches_fn: impl Fn(&[u8]) -> bool,
    encode_fn: impl Fn(&[u8], &mut Vec<u8>),
    try_alloc: impl FnMut(&[u8], &mut Vec<u8>) -> Option<usize>,
    try_count: impl FnMut(&[u8], &mut Vec<u8>) -> Option<usize>,
) {
    use super::encode::TEST_RADIX_PADDING_BYTES;
    use crate::util::input::RowSource;

    let (mut ref_off, mut ref_pay, mut exc_ids, mut exc_off, mut exc_data) =
        (Vec::new(), Vec::new(), Vec::new(), vec![0u32], Vec::new());
    let mut total_raw = 0usize;
    for i in 0..source.len() {
        ref_off.push(narrow(ref_pay.len()));
        let Some(row) = source.row_opt(i) else {
            continue;
        };
        total_raw += row.len();
        if matches_fn(row) {
            encode_fn(row, &mut ref_pay);
        } else {
            exc_ids.push(narrow(i));
            exc_data.extend_from_slice(row);
            exc_off.push(narrow(exc_data.len()));
        }
    }
    ref_off.push(narrow(ref_pay.len()));
    let sizes = PforSizes {
        total_raw_bytes: narrow(total_raw),
        payload_estimate: 0,
        meta_bytes: narrow(meta_bytes),
        ceiling_bytes: u64::MAX,
    };
    let enc = encode_with_pfor_exceptions(source, &sizes, try_alloc).expect("pfor");
    let cnt = count_with_pfor_exceptions(source, &sizes, try_count).expect("count");
    let exc = enc.exceptions.as_deref().expect("exceptions");
    let mut ref_group_off: Vec<u32> =
        (0..source.len().div_ceil(crate::util::wire::PACKED_GROUP_SIZE))
            .map(|g| ref_off[g * crate::util::wire::PACKED_GROUP_SIZE])
            .collect();
    ref_group_off.push(*ref_off.last().expect("final offset"));
    assert_eq!(enc.group_offsets, ref_group_off);
    assert_eq!(
        &enc.payload[..enc.payload.len() - TEST_RADIX_PADDING_BYTES],
        ref_pay.as_slice()
    );
    assert_eq!(
        (
            exc.row_ids(),
            exc.byte_offsets.as_slice(),
            exc.data.as_slice()
        ),
        (exc_ids.as_slice(), exc_off.as_slice(), exc_data.as_slice())
    );
    assert_eq!(
        (cnt.payload_bytes, cnt.exception_wire_bytes),
        (narrow(ref_pay.len()), narrow(exc.wire_len()))
    );
}

#[test]
fn try_encode_row_pfor_rollback_matches_two_pass_reference() {
    // 1. Nibble16: odd/even clean, NULL, mid-row and final-byte exceptions.
    let hex = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
    let mut n16: Vec<&[u8]> = vec![b"0123456789abcdef0123456789abcdef"; 64];
    n16[1] = b"0123456789abcde";
    n16[2] = b"012345Z789";
    n16[5] = b"ignored_null!";
    n16[20] = b"0123456789abX";
    n16[40] = b"0123456789aYcd";
    let mut val = vec![0xFFu8; 8];
    val[0] &= !(1u8 << 5);
    let src = SliceRows::new(&n16, Some(&val)).expect("rows");
    assert_pfor_matches(
        &src,
        Alphabet16::WIRE_LEN,
        |r| hex.covers(r),
        |r, o| hex.encode(r, o),
        |r, s| hex.try_encode_row::<false>(r, s),
        |r, s| hex.try_encode_row::<true>(r, s),
    );

    // 2. SkeletonNibble16: wrong-len, bad-delimiter, mid-row and final variable-byte exceptions.
    let mut tpl = [0u8; 64];
    for i in [4, 9, 14] {
        tpl[i] = b'-';
    }
    let sk = SkeletonTemplate::from_parts(19, tpl, (1 << 4) | (1 << 9) | (1 << 14));
    let mut sk_rows: Vec<&[u8]> = vec![b"0123-4567-89ab-cdef"; 64];
    sk_rows[3] = b"0123-4567-89Zb-cdef";
    sk_rows[10] = b"0123_4567-89ab-cdef";
    sk_rows[25] = b"short";
    sk_rows[30] = b"0123-4567-89ab-cde!";
    let sk_src = SliceRows::new(&sk_rows, None).expect("rows");
    assert_pfor_matches(
        &sk_src,
        Alphabet16::WIRE_LEN + sk.wire_len(),
        |r| sk.matches_row(r, &hex),
        |r, o| assert!(sk.try_encode_row::<false>(r, &hex, o).is_some()),
        |r, s| sk.try_encode_row::<false>(r, &hex, s),
        |r, s| sk.try_encode_row::<true>(r, &hex, s),
    );

    // 3. Radix64: mod 4 in 0..4, mid-chunk and remainder exceptions.
    let b64 = Alphabet64::from_digit_bytes(
        *b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
    );
    let mut r64: Vec<&[u8]> = vec![b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"; 64];
    r64[0] = b"ABCDE";
    r64[1] = b"ABCDEF";
    r64[2] = b"ABCDEFG";
    r64[4] = b"ABCDEFGH!IJK";
    r64[15] = b"ABCDEFGH@";
    r64[33] = b"ABCDEFGH#I";
    let r64_src = SliceRows::new(&r64, None).expect("rows");
    assert_pfor_matches(
        &r64_src,
        Alphabet64::WIRE_LEN,
        |r| b64.covers(r),
        |r, o| b64.encode(r, o),
        |r, s| b64.try_encode_row::<false>(r, s),
        |r, s| b64.try_encode_row::<true>(r, s),
    );
}

#[test]
fn alphabets_is_canonical_tail_lengths_and_rejections() {
    let mut a16_b = [0u8; 16];
    a16_b[..10].copy_from_slice(b"0123456789");
    let a16 = Alphabet16::from_digit_bytes(a16_b);
    let d16 = a16.digits();
    assert_eq!(d16, 11);
    for len in 0..=9usize {
        let inp: Vec<u8> = (0..len).map(|i| b'0' + narrow::<u8, _>(i % 10)).collect();
        let mut pk = Vec::new();
        a16.encode(&inp, &mut pk);
        assert!(a16.is_canonical(&pk, len, d16) && a16.is_canonical(&pk, len, 16));
        if len % 2 == 1 {
            let mut bad = pk.clone();
            *bad.last_mut().expect("non-empty") |= 0x10;
            assert!(!a16.is_canonical(&bad, len, d16) && !a16.is_canonical(&bad, len, 16));
        }
        for pos in 0..len {
            let mut bad = pk.clone();
            let s = (pos & 1) * 4;
            bad[pos >> 1] = (bad[pos >> 1] & !(0x0F << s)) | (narrow::<u8, _>(d16) << s);
            assert!(!a16.is_canonical(&bad, len, d16));
        }
    }

    let mut a64_b = [0u8; 64];
    a64_b[..36].copy_from_slice(b"0123456789abcdefghijklmnopqrstuvwxyz");
    let a64 = Alphabet64::from_digit_bytes(a64_b);
    let d64 = a64.digits();
    assert_eq!(d64, 37);
    let pack64 = |digits: &[u8]| -> Vec<u8> {
        let mut out = vec![0u8; (digits.len() * 6).div_ceil(8)];
        for (i, &d) in digits.iter().enumerate() {
            let (b, s) = ((i * 6) >> 3, (i * 6) & 7);
            out[b] |= d << s;
            if s > 2 {
                out[b + 1] |= d >> (8 - s);
            }
        }
        out
    };
    for len in 0..=9usize {
        let digits: Vec<u8> = (0..len).map(|i| narrow::<u8, _>((i * 7) % d64)).collect();
        let pk = pack64(&digits);
        assert!(a64.is_canonical(&pk, len, d64) && a64.is_canonical(&pk, len, 64));
        let tail_bits = (len * 6) & 7;
        if tail_bits != 0 {
            let mut bad = pk.clone();
            *bad.last_mut().expect("non-empty") |= 1u8 << tail_bits;
            assert!(!a64.is_canonical(&bad, len, d64) && !a64.is_canonical(&bad, len, 64));
        }
        for pos in 0..len {
            let mut bad = digits.clone();
            bad[pos] = narrow::<u8, _>(d64);
            assert!(!a64.is_canonical(&pack64(&bad), len, d64));
        }
    }
}

#[test]
fn radix_exceptions_rejects_constant_run_bomb_without_oom() {
    // Forge `exception_count = u32::MAX` using 5-byte `MODE_CONSTANT` IndexedPackedU32 arrays:
    // must fail immediately without allocating 16 GiB.
    let huge_count = u32::MAX as usize;
    let mut wire = Vec::new();
    wire.extend_from_slice(&u32::MAX.to_le_bytes());
    // ids: MODE_CONSTANT(0) -> gaps all 0 (valid sum = 0 <= row_count - exception_count)
    wire.extend_from_slice(&5u32.to_le_bytes());
    wire.extend_from_slice(&[0u8, 0, 0, 0, 0]);
    // lens: MODE_CONSTANT(1) -> sum = u32::MAX > remaining bytes
    wire.extend_from_slice(&5u32.to_le_bytes());
    wire.extend_from_slice(&[0u8, 1, 0, 0, 0]);
    assert!(matches!(
        RadixExceptions::read_wire(&mut WireReader::new(&wire), huge_count),
        Err(FrseError::LimitExceeded { .. } | FrseError::CorruptBlock { .. })
    ));
}

#[test]
fn skeleton_decode_simd_covers_all_64_var_positions_and_constants() {
    use fearless_simd::{Level, dispatch};

    use super::decode::NibbleSimdRegisters;

    let hex = Alphabet16::from_digit_bytes(*b"0123456789abcdef");
    // Test total lengths 33..=64 with variable counts spanning 0..32 and 32..63 plus constants
    // at chunk/32-byte boundaries (0, 15, 16, 31, 32, 47, 48, 63).
    let const_masks: [u64; 5] = [
        1u64 << 0,
        (1u64 << 15) | (1u64 << 31) | (1u64 << 32),
        (1u64 << 8) | (1u64 << 24) | (1u64 << 40) | (1u64 << 56),
        (1u64 << 0) | (1u64 << 16) | (1u64 << 32) | (1u64 << 48) | (1u64 << 63),
        0b1010_0001_0010_0000_0000_1000_0000_0001u64,
    ];
    for total_len in [33usize, 47, 48, 49, 55, 63, 64] {
        let len_mask = if total_len == 64 {
            u64::MAX
        } else {
            (1u64 << total_len) - 1
        };
        for &raw_mask in &const_masks {
            let cm = raw_mask & len_mask;
            if cm == 0 || cm.count_ones() as usize >= total_len {
                continue;
            }
            let mut tpl = [0u8; 64];
            let mut row = Vec::with_capacity(total_len);
            for (pos, tpl_slot) in tpl.iter_mut().enumerate().take(total_len) {
                if ((cm >> pos) & 1) != 0 {
                    let c = b'-' + narrow::<u8, _>(pos % 13);
                    *tpl_slot = c;
                    row.push(c);
                } else {
                    row.push(hex.digit_bytes()[(pos * 7 + 3) % 16]);
                }
            }
            let sk = SkeletonTemplate::from_parts(narrow(total_len), tpl, cm);
            let mut packed = Vec::new();
            assert!(
                sk.try_encode_row::<false>(&row, &hex, &mut packed)
                    .is_some()
            );
            let mut packed_padded = packed.clone();
            packed_padded.resize(packed.len() + 32, 0);

            let mut scalar_out = vec![0xAAu8; total_len];
            sk.decode_row_scalar(&packed, &hex, &mut scalar_out);
            assert_eq!(scalar_out, row);

            // Both exact-sized target (`target.len() == total_len`) and padded target (`>= 64`).
            dispatch!(Level::new(), simd => {
                let nregs = NibbleSimdRegisters::load(simd, &hex);
                let mut simd_exact = vec![0x55u8; total_len];
                sk.decode_simd(simd, &packed_padded, nregs, &mut simd_exact);
                assert_eq!(
                    simd_exact, row,
                    "exact decode_simd mismatch for total_len={total_len}, var_len={}",
                    sk.variable_len()
                );

                let mut simd_padded = vec![0x55u8; 64];
                sk.decode_simd(simd, &packed_padded, nregs, &mut simd_padded);
                assert_eq!(
                    &simd_padded[..total_len],
                    row.as_slice(),
                    "padded decode_simd mismatch for total_len={total_len}, var_len={}",
                    sk.variable_len()
                );
            });
        }
    }
}
