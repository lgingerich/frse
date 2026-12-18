use super::nfa::{START_MASK, U12_TILE_TOKENS, U12NfaKind};
use proptest::prelude::*;

use super::*;
use crate::codecs::symbol::symbol_table_capacity;

/// A `U8` table holding `phrases` (each `1..=16` bytes), padded like a trained one.
fn table_of(phrases: &[Vec<u8>]) -> SymbolTable {
    let capacity = symbol_table_capacity(SymbolWidth::U8, phrases.len());
    let mut lens_pad = vec![0u8; capacity];
    let mut table16 = vec![[0u8; 16]; capacity];
    for (index, phrase) in phrases.iter().enumerate() {
        lens_pad[index] = narrow(phrase.len());
        table16[index][..phrase.len()].copy_from_slice(phrase);
    }
    let len_max = phrases.iter().map(Vec::len).max().unwrap_or(0);
    SymbolTable::new(
        SymbolWidth::U8,
        lens_pad,
        table16,
        narrow(phrases.len()),
        narrow(len_max),
    )
}

/// Bytes from a three-letter alphabet that includes `0`, so zero padding and real zero
/// bytes collide often.
fn bytes(len: Range<usize>) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(prop::sample::select(vec![0u8, b'a', b'b']), len)
}

/// The verdict a builder must give a phrase, from slice operations.
fn reference(matches: bool, decided: bool) -> Verdict {
    match (matches, decided) {
        (false, _) => Verdict::Reject,
        (true, true) => Verdict::Accept,
        (true, false) => Verdict::Undecided,
    }
}

proptest! {
    /// The masked `u128` compares in the `eq`, prefix, suffix, and `IN` builders give the
    /// same verdict per phrase as comparing slices.
    #[test]
    fn verdict_builders_match_slice_compares(
        phrases in prop::collection::vec(bytes(1..17), 1..40),
        target in bytes(0..20),
        in_targets in prop::collection::vec(bytes(0..20), 0..12),
    ) {
        let table = table_of(&phrases);
        let in_refs: Vec<&[u8]> = in_targets.iter().map(Vec::as_slice).collect();
        let mut buffer = Vec::new();
        let heads = NeedleHeads::new::<false>(&in_refs);
        for (index, phrase) in phrases.iter().map(Vec::as_slice).enumerate() {
            let eq = reference(target.starts_with(phrase), phrase.len() == target.len());
            prop_assert_eq!(table.build_eq_verdicts(&target, &mut buffer)[index], eq);
            let common = phrase.len().min(target.len());
            let prefix = reference(
                phrase[..common] == target[..common],
                phrase.len() >= target.len(),
            );
            prop_assert_eq!(table.build_prefix_verdicts(&target, &mut buffer)[index], prefix);
            let suffix = reference(
                phrase[phrase.len() - common..] == target[target.len() - common..],
                phrase.len() >= target.len(),
            );
            prop_assert_eq!(table.build_suffix_verdicts(&target, &mut buffer)[index], suffix);
            let in_list = reference(
                in_refs.iter().any(|in_target| in_target.starts_with(phrase)),
                false,
            );
            prop_assert_eq!(
                table.build_in_verdicts::<false>(&heads, &mut buffer)[index],
                in_list
            );
        }
    }

    /// `present_bytes`, `might_contain_bytes`, and `might_contain_bytes_ignore_ascii_case`
    /// match brute-force byte-set membership across arbitrary byte values (`0..=255`).
    #[test]
    fn present_bytes_masks_match_phrase_bytes(
        phrases in prop::collection::vec(prop::collection::vec(any::<u8>(), 1..17), 0..48),
        needle in prop::collection::vec(any::<u8>(), 0..24),
    ) {
        let table = table_of(&phrases);
        let mut present = [false; 256];
        for phrase in &phrases {
            for &byte in phrase {
                present[usize::from(byte)] = true;
            }
        }
        let mask = table.present_bytes();
        for byte in 0u8..=u8::MAX {
            prop_assert_eq!(mask.contains(byte), present[usize::from(byte)]);
        }
        let expected_exact = needle.iter().all(|&byte| present[usize::from(byte)]);
        let expected_ci = needle.iter().all(|&byte| {
            if byte.is_ascii_alphabetic() {
                present[usize::from(byte.to_ascii_lowercase())]
                    || present[usize::from(byte.to_ascii_uppercase())]
            } else {
                present[usize::from(byte)]
            }
        });
        prop_assert_eq!(table.might_contain_bytes(&needle), expected_exact);
        prop_assert_eq!(
            table.might_contain_bytes_ignore_ascii_case(&needle),
            expected_ci
        );
    }
}

#[test]
fn present_bytes_edge_cases_and_lazy_init() {
    let empty = SymbolTable::empty();
    assert_eq!(*empty.present_bytes(), crate::util::bytes::ByteMask::EMPTY);
    for (needle, want) in [(b"".as_slice(), true), (b"a", false)] {
        assert_eq!(empty.might_contain_bytes(needle), want);
        assert_eq!(empty.might_contain_bytes_ignore_ascii_case(needle), want);
    }

    // Lowercase-only letters plus non-letter punctuation (`@` = 0x40, `[` = 0x5B) and high
    // byte `0xC1` (must NOT case-fold to `0xE1` or `` ` `` / `{`).
    let fresh = table_of(&[b"abc".to_vec(), vec![b'@', b'[', 0xC1]]);
    assert!(!fresh.has_present_bytes());
    assert!(fresh.might_contain_bytes(b"") && fresh.might_contain_bytes_ignore_ascii_case(b""));
    assert!(!fresh.has_present_bytes());

    let exact_clone = fresh.clone();
    let ci_clone = fresh.clone();
    assert!(!exact_clone.has_present_bytes() && fresh == exact_clone);

    for (needle, want_exact, want_ci) in [
        (b"cab@[".as_slice(), true, true),
        (b"A", false, true),
        (b"ABC@[", false, true),
        (b"`", false, false),
        (b"{", false, false),
        (&[0xC1][..], true, true),
        (&[0xE1][..], false, false),
    ] {
        assert_eq!(exact_clone.might_contain_bytes(needle), want_exact);
        assert_eq!(
            ci_clone.might_contain_bytes_ignore_ascii_case(needle),
            want_ci
        );
    }
    assert!(exact_clone.has_present_bytes() && ci_clone.has_present_bytes());
    assert!(!fresh.has_present_bytes());

    // PartialEq ignores cached `OnceLock` state; cloning preserves populated masks.
    let init_clone = ci_clone.clone();
    assert!(init_clone.has_present_bytes());
    assert_eq!(fresh, exact_clone);
    assert_eq!(fresh, ci_clone);
    assert_eq!(init_clone, fresh);
    assert_eq!(init_clone.present_bytes(), ci_clone.present_bytes());
    assert_ne!(fresh, table_of(&[b"xyz".to_vec()]));
}

/// Brute-force slice reference for one symbol's packed NFA mask and `start_flags` class.
fn reference_symbol_nfa_entry(phrase: &[u8], pattern: &[u8], ignore_ascii_case: bool) -> (u64, u8) {
    let eq = |left: &[u8], right: &[u8]| {
        if ignore_ascii_case {
            left.eq_ignore_ascii_case(right)
        } else {
            left == right
        }
    };
    let pattern_len = pattern.len();
    let phrase_len = phrase.len();
    let hit_inside =
        u64::from(phrase_len >= pattern_len && phrase.windows(pattern_len).any(|w| eq(w, pattern)));
    let mut emit = 0u16;
    let mut finish_mask = 0u16;
    let mut cont_mask = 0u16;
    let mut shift = 0u8;
    if pattern_len > 1 {
        let prefix_max = (pattern_len - 1).min(phrase_len);
        for bit_index in 0..prefix_max {
            let prefix_len = bit_index + 1;
            if eq(&phrase[phrase_len - prefix_len..], &pattern[..prefix_len]) {
                emit |= 1u16 << bit_index;
            }
        }
        for state_bit in 0..(pattern_len - 1) {
            let suffix_remainder = pattern_len - (state_bit + 1);
            if phrase_len >= suffix_remainder
                && eq(&phrase[..suffix_remainder], &pattern[state_bit + 1..])
            {
                finish_mask |= 1u16 << state_bit;
            }
        }
        if phrase_len < pattern_len - 1 {
            for end_bit in phrase_len..(pattern_len - 1) {
                if eq(phrase, &pattern[end_bit + 1 - phrase_len..end_bit + 1]) {
                    cont_mask |= 1u16 << end_bit;
                }
            }
            if cont_mask != 0 {
                shift = narrow(phrase_len);
            }
        }
    }
    let has_first_byte =
        u64::from(!pattern.is_empty() && phrase.iter().any(|&b| eq(&[b], &pattern[..1])));
    let mask = u64::from(emit)
        | (u64::from(cont_mask) << 16)
        | (u64::from(finish_mask) << 32)
        | (u64::from(shift) << 48)
        | (hit_inside << 56)
        | (has_first_byte << 57);
    let start_flag = if hit_inside != 0 {
        START_HIT
    } else if emit != 0 {
        START_EMIT
    } else {
        START_NONE
    };
    (mask, start_flag)
}

proptest! {
    /// Bit-parallel `build_symbol_nfa_entry` matches the brute-force slice reference
    /// bit-for-bit across exact and ASCII case-insensitive patterns (`1..=16` bytes) and
    /// phrases (`1..=16` bytes).
    #[test]
    fn nfa_entry_builder_matches_reference(
        phrases in prop::collection::vec(
            prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c', b'0']), 1..17),
            1..24,
        ),
        pattern in prop::collection::vec(prop::sample::select(vec![b'a', b'A', b'b', b'B', b'c']), 1..17),
    ) {
        let table = table_of(&phrases);
        let mut masks = Vec::new();
        let mut starts = Vec::new();
        for ignore_case in [false, true] {
            let nfa = if ignore_case {
                table.build_nfa_filter_ignore_ascii_case(&pattern, &mut masks, &mut starts)
            } else {
                table.build_nfa_filter(&pattern, &mut masks, &mut starts)
            };
            for (index, phrase) in phrases.iter().enumerate() {
                let (expected_mask, expected_start) =
                    reference_symbol_nfa_entry(phrase, &pattern, ignore_case);
                prop_assert_eq!(nfa.nfa_masks[index], expected_mask);
                prop_assert_eq!(nfa.start_flags[index] & START_MASK, expected_start);
            }
        }
    }
}

/// Build a `U8` or `U12` `SymbolTable` with body phrases and optional token-0 `LongPrefix`es.
fn table_with_width_and_long_prefixes(
    width: SymbolWidth,
    body_phrases: &[&[u8]],
    long_prefixes: &[&[u8]],
) -> SymbolTable {
    let total = body_phrases.len() + long_prefixes.len();
    let capacity = symbol_table_capacity(width, total);
    let mut lens_pad = vec![0u8; capacity];
    let mut table16 = vec![[0u8; 16]; capacity];
    for (index, phrase) in body_phrases.iter().enumerate() {
        lens_pad[index] = narrow(phrase.len());
        table16[index][..phrase.len()].copy_from_slice(phrase);
    }
    let len_max = body_phrases.iter().map(|p| p.len()).max().unwrap_or(0);
    let (prefix_offsets, prefix_bytes) = if long_prefixes.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let mut offsets = Vec::with_capacity(long_prefixes.len() + 1);
        let mut bytes = Vec::new();
        offsets.push(0u32);
        for lp in long_prefixes {
            bytes.extend_from_slice(lp);
            offsets.push(narrow(bytes.len()));
        }
        (offsets, bytes)
    };
    SymbolTable::new_with_long_prefixes(
        width,
        lens_pad,
        table16,
        narrow(body_phrases.len()),
        narrow(len_max),
        (prefix_offsets, prefix_bytes),
    )
}

/// Pack symbol codes into a `U8` or continuous `U12` payload.
fn encode_tokens(width: SymbolWidth, codes: &[usize]) -> Vec<u8> {
    match width {
        SymbolWidth::U8 => codes.iter().map(|&c| narrow(c)).collect(),
        SymbolWidth::U12 => {
            let mut out = Vec::with_capacity(codes.len() + codes.len().div_ceil(2));
            let (pairs, remainder) = codes.as_chunks::<2>();
            for &[c0, c1] in pairs {
                out.push(narrow(c0 & 0xFF));
                out.push(narrow(((c0 >> 8) & 0x0F) | ((c1 & 0x0F) << 4)));
                out.push(narrow((c1 >> 4) & 0xFF));
            }
            if let Some(&c0) = remainder.first() {
                out.push(narrow(c0 & 0xFF));
                out.push(narrow((c0 >> 8) & 0x0F));
            }
            out
        }
    }
}

#[test]
fn nfa_empty_pattern_matches_empty_and_non_empty_u8_and_u12_streams() {
    let mut masks = Vec::new();
    let mut starts = Vec::new();

    // Empty SymbolTable with empty stream.
    let empty_table = SymbolTable::empty();
    let empty_nfa = empty_table.build_nfa_filter(b"", &mut masks, &mut starts);
    assert_eq!(
        empty_nfa.scan_tokens_find(&empty_table, &[], 0..0, 0),
        Some(0)
    );
    assert!(empty_nfa.scan_tokens(&empty_table, &[], 0..0, 0));

    let phrases: &[&[u8]] = &[b"alpha", b"beta", b"gamma", b"delta"];
    for width in [SymbolWidth::U8, SymbolWidth::U12] {
        let table = table_with_width_and_long_prefixes(width, phrases, &[]);
        let stream = encode_tokens(width, &[0, 1, 2, 3, 0, 1, 2, 3, 1]);
        for ignore_case in [false, true] {
            let nfa = if ignore_case {
                table.build_nfa_filter_ignore_ascii_case(b"", &mut masks, &mut starts)
            } else {
                table.build_nfa_filter(b"", &mut masks, &mut starts)
            };
            // Empty and non-empty token ranges (even and odd start offsets for U12) must
            // all return `Some(range.start)` regardless of incoming NFA state.
            for range in [0..0, 3..3, 0..1, 0..9, 1..6, 2..9] {
                for init_state in [0u32, 1u32] {
                    assert_eq!(
                        nfa.scan_tokens_find(&table, &stream, range.clone(), init_state),
                        Some(range.start),
                        "width={width:?} ci={ignore_case} range={range:?} state={init_state}"
                    );
                    assert!(nfa.scan_tokens(&table, &stream, range.clone(), init_state));
                }
            }
        }
    }
}

#[test]
fn nfa_step_tokens_prefix_handles_long_prefix_token() {
    // Body codes: 0 = "tail", 1 = "xyz"; LongPrefix code: 2 = 21-byte prefix.
    let long_prefix = b"https://example.org/p";
    assert!(long_prefix.len() >= crate::codecs::symbol::LONG_PREFIX_LEN_MIN);
    let body: &[&[u8]] = &[b"tail", b"xyz"];

    for width in [SymbolWidth::U8, SymbolWidth::U12] {
        let table = table_with_width_and_long_prefixes(width, body, &[long_prefix]);
        let lp_code = usize::from(table.body_count());
        let stream = encode_tokens(width, &[lp_code, 0, 1]);
        let mut masks = Vec::new();
        let mut starts = Vec::new();

        // Case 1: needle matches inside the LongPrefix before `target_pos`.
        {
            let nfa = table.build_nfa_filter(b"example", &mut masks, &mut starts);
            let target_pos = 18usize;
            let mut state_at = vec![0u32; target_pos + 1];
            let mut match_end = usize::MAX;
            let (next_tok, end_state, matched_any) = nfa.step_tokens_prefix(
                &table,
                &stream,
                0..3,
                (0, target_pos),
                (0, &mut state_at, &mut match_end),
            );
            assert_eq!(next_tok, 1, "width={width:?}");
            assert!(matched_any, "width={width:?}");
            // "https://example" ends at 1-based byte position 15 (<= target_pos).
            assert_eq!(match_end, 15, "width={width:?}");
            assert_eq!(end_state, nfa.eval_tail_state(long_prefix));
            for pos in 1..=target_pos {
                assert_eq!(state_at[pos], nfa.eval_tail_state(&long_prefix[..pos]));
            }
        }

        // Case 2: needle crosses the boundary from LongPrefix (token 0) into body token 1 ("tail").
        {
            let nfa = table.build_nfa_filter(b"/ptail", &mut masks, &mut starts);
            let target_pos = 10usize;
            let mut state_at = vec![0u32; target_pos + 1];
            let mut match_end = usize::MAX;
            let (next_tok, end_state, matched_any) = nfa.step_tokens_prefix(
                &table,
                &stream,
                0..3,
                (0, target_pos),
                (0, &mut state_at, &mut match_end),
            );
            assert_eq!(next_tok, 1, "width={width:?}");
            assert!(!matched_any, "width={width:?}");
            assert_eq!(match_end, usize::MAX, "width={width:?}");
            assert_eq!(end_state, nfa.eval_tail_state(long_prefix));
            assert_ne!(end_state, 0, "LongPrefix must leave '/p' suffix state live");
            // Continuing with `scan_tokens` over remaining tokens `[0 ("tail"), 1 ("xyz")]`
            // completes the boundary-crossing match; without token 0 ("tail") it does not match.
            assert!(nfa.scan_tokens(&table, &stream, next_tok..3, end_state));
            assert!(!nfa.scan_tokens(&table, &stream, 2..3, end_state));
        }

        // Case 3: needle finishes inside LongPrefix AFTER `target_pos` (token 0 overshoots
        // `target_pos`): `matched_any` is true, `match_end` stays `usize::MAX`.
        {
            let nfa = table.build_nfa_filter(b".org/p", &mut masks, &mut starts);
            let target_pos = 12usize;
            let mut state_at = vec![0u32; target_pos + 1];
            let mut match_end = usize::MAX;
            let (next_tok, end_state, matched_any) = nfa.step_tokens_prefix(
                &table,
                &stream,
                0..3,
                (0, target_pos),
                (0, &mut state_at, &mut match_end),
            );
            assert_eq!(next_tok, 1, "width={width:?}");
            assert!(matched_any, "width={width:?}");
            assert_eq!(match_end, usize::MAX, "width={width:?}");
            assert_eq!(end_state, nfa.eval_tail_state(long_prefix));
        }
    }
}

fn assert_nfa_matches_for_pattern(
    table: &SymbolTable,
    width: SymbolWidth,
    base_codes: &[usize],
    stream: &[u8],
    pat: &[u8],
    ignore_case: bool,
) {
    use fearless_simd::{Level, dispatch};

    let mut masks = Vec::new();
    let mut starts = Vec::new();
    let nfa = if ignore_case {
        table.build_nfa_filter_ignore_ascii_case(pat, &mut masks, &mut starts)
    } else {
        table.build_nfa_filter(pat, &mut masks, &mut starts)
    };
    let contains_ref = |hay: &[u8]| -> bool {
        if ignore_case {
            hay.windows(pat.len()).any(|w| w.eq_ignore_ascii_case(pat))
        } else {
            hay.windows(pat.len()).any(|w| w == pat)
        }
    };
    let decode_range = |r: Range<usize>| -> Vec<u8> {
        let mut out = Vec::new();
        for &c in &base_codes[r] {
            out.extend_from_slice(table.any_phrase(c));
        }
        out
    };
    const RANGES: &[(usize, usize)] = &[
        (0, 2),
        (0, 15),
        (0, 21),
        (1, 17),
        (1, 20),
        (1, 21),
        (14, 31),
        (15, 33),
        (16, 49),
        (29, 34),
        (30, 33),
        (31, 49),
        (40, 68),
        (50, 68),
        (0, 68),
    ];
    for &(start, end) in RANGES {
        let expected = contains_ref(&decode_range(start..end));
        assert_eq!(nfa.scan_tokens(table, stream, start..end, 0), expected);
        if width == SymbolWidth::U8 {
            let got_simd = dispatch!(Level::new(), simd => {
                let matcher = nfa.u8_simd(simd);
                nfa.scan_u8_find_simd(simd, &matcher, &stream[start..end], 0).is_some()
            });
            assert_eq!(got_simd, expected);
        }
    }
    let prefix = b"\"stat";
    let init_state = nfa.eval_tail_state(prefix);
    let tail_range = 1..21;
    let mut combined = prefix.to_vec();
    combined.extend_from_slice(&decode_range(tail_range.clone()));
    let expected = contains_ref(&combined);
    assert_eq!(
        nfa.scan_tokens(table, stream, tail_range.clone(), init_state),
        expected
    );
    if width == SymbolWidth::U8 {
        let got_simd = dispatch!(Level::new(), simd => {
            let matcher = nfa.u8_simd(simd);
            nfa.scan_u8_find_simd(simd, &matcher, &stream[tail_range], init_state).is_some()
        });
        assert_eq!(got_simd, expected);
    }
}

#[test]
fn nfa_anchor_u8_simd_and_u12_match_reference_across_boundaries() {
    let body: &[&[u8]] = &[
        b"\"",        // 0
        b"status",    // 1
        b":",         // 2
        b"50",        // 3
        b"0",         // 4
        b"3",         // 5
        b"x",         // 6
        b"y",         // 7
        b"z",         // 8
        b"AB",        // 9
        b"cd",        // 10
        b"EF",        // 11
        b"\xc3\xa9",  // 12 (UTF-8 'é')
        b"q",         // 13
        b"q1",        // 14
        b"q2",        // 15
        b"q3",        // 16
        b"q4",        // 17
        b"q5",        // 18
        b"status:50", // 19
    ];
    let long_prefix = b"https://example.org/p";
    let patterns: &[&[u8]] = &[
        b"\"status\":500",
        b"status:50",
        b"AbCdEf",
        b"\xc3\xa9q",
        b"q",
        b"nope",
        b"z",
        b"50",
        b"example.org/pstatus",
        b"xyz",
    ];
    for width in [SymbolWidth::U8, SymbolWidth::U12] {
        let table = table_with_width_and_long_prefixes(width, body, &[long_prefix]);
        let lp_code = usize::from(table.body_count());
        let mut base_codes = vec![6usize; 68];
        base_codes[0] = lp_code;
        base_codes[1] = 1;
        base_codes[15] = 0;
        base_codes[16] = 1;
        base_codes[17] = 0;
        base_codes[18] = 2;
        base_codes[19] = 3;
        base_codes[20] = 4;
        base_codes[30] = 9;
        base_codes[31] = 10;
        base_codes[32] = 11;
        base_codes[47] = 12;
        base_codes[48] = 15;
        base_codes[65] = 6;
        base_codes[66] = 7;
        base_codes[67] = 8;
        let stream = encode_tokens(width, &base_codes);
        for &pat in patterns {
            for ignore_case in [false, true] {
                assert_nfa_matches_for_pattern(
                    &table,
                    width,
                    &base_codes,
                    &stream,
                    pat,
                    ignore_case,
                );
            }
        }
    }
}

#[test]
fn u12_simd_nfa_matches_scalar_across_all_matcher_variants() {
    // Build a 320-symbol U12 table with controlled anchor counts covering Empty (0), One (1),
    // Two (2), Four (3 & 4), Bloom (10 anchors), and Scalar (40 anchors).
    let mut owned: Vec<Vec<u8>> = Vec::with_capacity(320);
    for i in 0..320usize {
        let mut s = format!("p{i:03}");
        if i == 10 {
            s.push('!'); // 1 anchor ('!')
        }
        if i == 20 || i == 21 {
            s.push('@'); // 2 anchors ('@')
        }
        if (30..33).contains(&i) {
            s.push('#'); // 3 anchors ('#')
        }
        if (40..44).contains(&i) {
            s.push('$'); // 4 anchors ('$')
        }
        if (50..60).contains(&i) {
            s.push('%'); // 10 anchors -> Bloom
        }
        if (100..160).contains(&i) {
            s.push('^'); // 60 anchors -> Scalar fallback
        }
        owned.push(s.into_bytes());
    }
    let body: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    let table = table_with_width_and_long_prefixes(SymbolWidth::U12, &body, &[]);
    assert_eq!(table.table_capacity(), 1024);

    // Place each anchor at varied even/odd positions inside a 96-token stream.
    let mut codes = vec![0usize; 96];
    codes[35] = 10;
    codes[40] = 21;
    codes[48] = 32;
    codes[55] = 43;
    codes[63] = 59;
    codes[72] = 145;
    let stream = encode_tokens(SymbolWidth::U12, &codes);

    let needles: [&[u8]; 7] = [b"~", b"010!", b"021@", b"032#", b"043$", b"059%", b"145^"];
    let mut nfa_masks = Vec::new();
    let mut start_flags = Vec::new();
    for &needle in &needles {
        let nfa = table.build_nfa_filter(needle, &mut nfa_masks, &mut start_flags);
        fearless_simd::dispatch!(fearless_simd::Level::new(), simd => {
            let matcher = nfa.u12_simd(simd);
            for start in [0usize, 1, 2, 17, 34, 35, 36, 60] {
                for end in [start, (start + 10).min(codes.len()), codes.len()] {
                    let expected = nfa.scan_u12_tier_short_find::<1024>(&stream, start..end, 0);
                    let got = nfa.scan_u12_tier_find_simd::<_, 1024>(
                        simd,
                        &matcher,
                        &stream,
                        start..end,
                        0,
                    );
                    assert_eq!(got, expected, "needle={needle:?} range={start}..{end}");
                }
            }
        });
    }
}

fn build_u12_boundary_test_table() -> (SymbolTable, usize) {
    // 16 single-byte phrases (`a..=p`) for a 16-token match, neutral filler `'z'` (code 16),
    // and marker bytes so index 7 is the rarest position for One (1), Two (2), Four (4),
    // Bloom (10), and Scalar (60, spread across high nibbles so Bloom product > 512).
    let mut owned: Vec<Vec<u8>> = (0..16u8).map(|i| vec![b'a' + i]).collect();
    owned.push(b"z".to_vec());
    for (byte, count) in [(b'!', 1), (b'@', 2), (b'#', 4), (b'%', 10)] {
        for _ in 0..count {
            owned.push(vec![byte]);
        }
    }
    let mut last_caret = 0usize;
    for round in 0..61u8 {
        for i in (0..7u8).chain(8..16u8) {
            owned.push(vec![b'a' + i]);
        }
        if round < 60 {
            last_caret = owned.len();
            owned.push(b"^".to_vec());
        }
    }
    let body: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
    (
        table_with_width_and_long_prefixes(SymbolWidth::U12, &body, &[]),
        last_caret,
    )
}

#[test]
fn u12_simd_nfa_finds_matches_straddling_tile_boundary() {
    let (table, last_caret) = build_u12_boundary_test_table();
    assert_eq!(table.table_capacity(), 1024);
    let cases: [(&[u8], usize, u8); 5] = [
        (b"abcdefg!ijklmnop", 17, 0),
        (b"abcdefg@ijklmnop", 19, 1),
        (b"abcdefg#ijklmnop", 23, 2),
        (b"abcdefg%ijklmnop", 33, 3),
        (b"abcdefg^ijklmnop", last_caret, 4),
    ];
    let mut nfa_masks = Vec::new();
    let mut start_flags = Vec::new();
    for (needle, anchor_code, expected_kind) in cases {
        let nfa = table.build_nfa_filter(needle, &mut nfa_masks, &mut start_flags);
        let match_codes = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            anchor_code,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
        ];
        for offset in 1..=15usize {
            let mut codes = vec![16usize; 280];
            let match_start = U12_TILE_TOKENS - offset;
            codes[match_start..match_start + 16].copy_from_slice(&match_codes);
            let stream = encode_tokens(SymbolWidth::U12, &codes);
            fearless_simd::dispatch!(fearless_simd::Level::new(), simd => {
                let matcher = nfa.u12_simd(simd);
                let got_kind = match matcher.kind {
                    U12NfaKind::One(_) => 0,
                    U12NfaKind::Two(_, _) => 1,
                    U12NfaKind::Four(_, _, _, _) => 2,
                    U12NfaKind::Bloom(_) => 3,
                    U12NfaKind::Scalar => 4,
                    U12NfaKind::Empty => 5,
                };
                assert_eq!(got_kind, expected_kind, "needle={needle:?}");
                for start in [0usize, 1] {
                    for end in [codes.len(), match_start + 16, match_start + 15] {
                        let expected =
                            nfa.scan_u12_tier_short_find::<1024>(&stream, start..end, 0);
                        let got = nfa.scan_u12_tier_find_simd::<_, 1024>(
                            simd,
                            &matcher,
                            &stream,
                            start..end,
                            0,
                        );
                        assert_eq!(
                            got, expected,
                            "needle={needle:?} offset={offset} range={start}..{end}"
                        );
                    }
                }
            });
        }
    }
}
